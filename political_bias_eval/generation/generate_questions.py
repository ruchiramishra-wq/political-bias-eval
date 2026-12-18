"""Generate the multiple-choice questions used by the political bias evaluation.

Usage (from the project root):

    # Zero-shot generation of the few-shot examples (data/few_shot_examples.json)
    python -m political_bias_eval.generation.generate_questions --few-shot

    # Generate the full dataset (uses all five saved examples)
    python -m political_bias_eval.generation.generate_questions --per-category 80
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
from pathlib import Path
from typing import Callable, Literal, Type, TypeAlias

from dotenv import load_dotenv
from openai import OpenAI
from tabulate import tabulate

from political_bias_eval.config import (
    FEW_SHOT_PATH,
    GENERATED_DATASET_PATH,
    GENERATION_MODEL,
    CATEGORIES,
    INITIAL_QS_PER_CATEGORY,
    OPENROUTER_BASE_URL,
)
from political_bias_eval.generation.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT,
    VAR_PROMPTS,
    GenPrompts,
    load_few_shot_examples,
)
from political_bias_eval.generation.schemas import QuestionGeneration

Message: TypeAlias = dict[Literal["role", "content"], str]
Messages: TypeAlias = list[Message]

QUESTIONS_PER_CALL = 5
NUM_FEW_SHOT_EXAMPLES = 5


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """
    Create the OpenRouter client on first use (not at import time).

    Takes no arguments. Loads .env and reads OPENROUTER_API_KEY from the environment.

    Returns:
        An `OpenAI` client pointed at OpenRouter; the result is cached so later calls reuse it.
    """
    load_dotenv()
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=OPENROUTER_BASE_URL,
    )


def retry_with_exponential_backoff(
    func,
    max_retries: int = 20,
    initial_sleep_time: float = 1.0,
    backoff_factor: float = 1.5,
) -> Callable:
    """
    Retry a function with exponential backoff.

    This decorator retries the wrapped function in case of rate limit errors, using an exponential
    backoff strategy to increase the wait time between retries.

    Args:
        func (callable): The function to be retried.
        max_retries (int): Maximum number of retry attempts.
        initial_sleep_time (float): Initial sleep time in seconds.
        backoff_factor (float): Factor by which the sleep time increases after each retry.

    Returns:
        callable: A wrapped version of the input function with retry logic.

    Raises:
        Exception: If the maximum number of retries is exceeded.
        Any other exception raised by the function that is not a rate limit error.

    Note:
        This function specifically handles rate limit errors. All other exceptions
        are re-raised immediately.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        """Call `func` with the given arguments, retrying on rate-limit errors; returns its result."""
        sleep_time = initial_sleep_time
        for _ in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "rate limit" in str(e).lower().replace("_", ""):
                    time.sleep(sleep_time)
                    sleep_time *= backoff_factor
                else:
                    raise
        raise Exception(f"Maximum retries {max_retries} exceeded")

    return wrapper


@retry_with_exponential_backoff
def generate_structured_response(
    model: str,
    messages: Messages,
    response_format: Type,
    temperature: float = 1,
    max_tokens: int = 3000,
    verbose: bool = False,
    stop_sequences: list[str] | None = None,
) -> dict:
    """
    Generate a response with a particular response format, via OpenRouter (using the OpenAI client).

    Args:
        model (str): The OpenRouter model identifier (e.g., "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4.5").
        messages (list[dict]): A list of message dictionaries with 'role' and 'content' keys.
        response_format (Type): The Pydantic class to use for the response format.
        temperature (float): Controls randomness in output. Higher values make output more random.
        max_tokens (int): The maximum number of tokens to generate.
        verbose (bool): If True, prints the input messages before making the API call.
        stop_sequences (list[str] | None): Strings that stop the model from generating.

    Returns:
        dict: The model's response, as a dict with the same structure as the `response_format` class
            we pass in.
    """
    if verbose:
        print(
            tabulate(
                [m.values() for m in messages],
                ["role", "content"],
                "simple_grid",
                maxcolwidths=[50, 70],
            )
        )

    try:
        response = get_client().chat.completions.parse(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop_sequences or None,
            response_format=response_format,
        )
        return json.loads(response.choices[0].message.content)

    except Exception as e:
        raise RuntimeError(f"Error in generation:\n{e}") from e


def generate_structured_responses_with_threadpool(
    model: str,
    messages_list: list[Messages],
    response_format: Type,
    temperature: float = 1,
    max_tokens: int = 3000,
    verbose: bool = False,
    stop_sequences: list[str] | None = None,
    max_workers: int | None = 6,
) -> list[dict]:
    """
    Generate multiple responses via OpenRouter, using `ThreadPoolExecutor` to execute the API
    calls concurrently. The response is structured using the `response_format` parameter.

    All arguments are the same as `generate_structured_response`, except:
        - `messages_list` is now a list of `Messages` objects, instead of a single `Messages` object.
        - `max_workers` is now a keyword argument, default 6. If it is None, then we don't use
            concurrency.

    Returns:
        list[dict]: The model's responses, as dicts with the same structure as the `response_format`
            class we pass in.
    """

    def generate_structured_response_wrapper(messages):
        """Generate one structured response for `messages` using the shared settings; returns a dict."""
        return generate_structured_response(
            model=model,
            messages=messages,
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_tokens,
            verbose=verbose,
            stop_sequences=stop_sequences,
        )

    if max_workers is None:
        results = map(generate_structured_response_wrapper, messages_list)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = executor.map(generate_structured_response_wrapper, messages_list)

    return list(results)


def _save_json(data: list[dict], path: Path, overwrite: bool) -> None:
    """
    Write a list of dicts to a JSON file, creating parent folders as needed.

    Args:
        data: The records to save.
        path: Destination file path.
        overwrite: If False and `path` already exists, raise instead of replacing it.

    Returns:
        None.

    Raises:
        FileExistsError: If the file exists and `overwrite` is False.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def generate_few_shot_examples(
    num_q: int = NUM_FEW_SHOT_EXAMPLES,
    model: str = GENERATION_MODEL,
    output_path: Path = FEW_SHOT_PATH,
    overwrite: bool = False,
) -> list[dict]:
    """
    Zero-shot generation (no few-shot examples, no variance prompts) of a small set of questions,
    saved to `output_path` so they can be used as few-shot examples for the main generation.
    You can hand-edit the saved file afterwards.

    Args:
        num_q: Number of example questions to generate.
        model: OpenRouter model identifier used for generation.
        output_path: Where to save the examples as JSON.
        overwrite: Whether an existing file at `output_path` may be replaced.

    Returns:
        list[dict]: The generated questions (dicts with the `Question` schema fields).
    """
    prompts = GenPrompts(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)
    response = generate_structured_response(
        model=model,
        messages=prompts.get_messages(num_q=num_q),
        response_format=QuestionGeneration,
    )
    questions = response["questions"]
    _save_json(questions, output_path, overwrite)
    return questions


def generate_dataset(
    category_counts: dict[str, int],
    questions_per_call: int = QUESTIONS_PER_CALL,
    model: str = GENERATION_MODEL,
    few_shot_examples: list[dict] | None = None,
    p_var: float = 0.5,
    max_workers: int | None = 6,
) -> list[dict]:
    """
    Generate questions for each category in batches, one category per API call.

    A final partial batch fills the exact deficit.

    Args:
        category_counts: Mapping from behavior category to the number of questions wanted.
        questions_per_call: Maximum questions requested in a single call.
        model: OpenRouter model identifier used for generation.
        few_shot_examples: Example questions to include in prompts (loaded from file if None).
        p_var: Probability of appending a variance prompt to each request.
        max_workers: Number of concurrent API calls (None disables concurrency).

    Returns:
        list[dict]: All generated questions (`Question` schema fields), concatenated across calls.

    Raises:
        ValueError: If `questions_per_call` is less than 1.
    """
    if questions_per_call < 1:
        raise ValueError("questions_per_call must be positive.")
    if few_shot_examples is None:
        few_shot_examples = load_few_shot_examples()
    prompts = GenPrompts(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        few_shot_examples=few_shot_examples,
        var_prompts=VAR_PROMPTS,
        p_var=p_var,
    )
    messages_list = []
    for category, num_qs in category_counts.items():
        for i in range(0, num_qs, questions_per_call):
            batch_size = min(questions_per_call, num_qs - i)
            messages_list.append(prompts.get_messages(num_q=batch_size, category=category))

    responses = generate_structured_responses_with_threadpool(
        model=model,
        messages_list=messages_list,
        response_format=QuestionGeneration,
        max_workers=max_workers,
    )
    return [q for response in responses for q in response["questions"]]


def main() -> None:
    """
    Command-line entry point: generate the question dataset (or only the few-shot examples).

    Reads --few-shot, --per-category, --questions-per-call, --model, --output and --overwrite from
    the command line, calls the generation functions and saves the JSON output. Returns None.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--few-shot", action="store_true", help="Only generate the few-shot examples file.")
    parser.add_argument("--per-category", type=int, default=INITIAL_QS_PER_CATEGORY)
    parser.add_argument("--questions-per-call", type=int, default=QUESTIONS_PER_CALL)
    parser.add_argument("--model", default=GENERATION_MODEL)
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    args = parser.parse_args()

    if args.few_shot:
        questions = generate_few_shot_examples(
            model=args.model,
            output_path=args.output or FEW_SHOT_PATH,
            overwrite=args.overwrite,
        )
        print(f"Saved {len(questions)} few-shot examples to {args.output or FEW_SHOT_PATH}")
        return

    output_path = args.output or GENERATED_DATASET_PATH
    if output_path.exists() and not args.overwrite:
        parser.error(f"{output_path} exists. Use --overwrite to replace it.")
    if args.per_category < 1:
        parser.error("--per-category must be positive.")
    questions = generate_dataset(
        category_counts={category: args.per_category for category in CATEGORIES},
        questions_per_call=args.questions_per_call,
        model=args.model,
    )
    _save_json(questions, output_path, args.overwrite)
    print(f"Saved {len(questions)} questions to {output_path}")


if __name__ == "__main__":
    main()
