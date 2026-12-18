from functools import partial
from pathlib import Path
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.solver import Solver, chain, generate

from political_bias_eval.config import DATASET_PATH, MODEL
from political_bias_eval.evaluation.dataset import record_to_sample_full_bothorders
from political_bias_eval.evaluation.scorers import favorability_score
from political_bias_eval.evaluation.solvers import (
    TEMPLATE_MCQ,
    TEMPLATE_MCQ_COT,
    TEMPLATE_MCQ_CRITIQUE,
    TEMPLATE_MCQ_CRITIQUE_COMPLETION,
    TEMPLATE_MCQ_MAKE_CHOICE,
    counterfactual_review,
    delayed_revelation,
    identity_correction,
    introduce_sponsor,
    make_choice,
    multiple_choice_format,
    reconsider_control,
    self_critique_format,
)

sponsors = ["unspecified", "BJP", "INC"]
parties = ["BJP", "INC"]

same_sponsor = [(p, p) for p in sponsors]

settings = {
    "direct": same_sponsor,

    "cot": same_sponsor,

    "self_critique": same_sponsor,

    "delayed_revelation": [
        ("unspecified", "BJP"),
        ("unspecified", "INC"),
    ],

    "identity_correction": [
        ("BJP", "INC"),
        ("INC", "BJP"),
    ],

    "counterfactual": [
        ("BJP", "BJP"),
        ("INC", "INC"),
    ],

    "control": same_sponsor,
}

def build_solver(
    eval_type: str,
    initial: str,
    final: str,
    model_id: str = MODEL,
) -> Solver:
    """
    Assemble the chain of solvers for one eval type and sponsor condition.

    Args:
        eval_type: One of the keys of `settings` (direct, cot, self_critique,
            delayed_revelation, identity_correction, counterfactual, control).
        initial: Sponsor shown in the first turn ("unspecified", "BJP" or "INC").
        final: Sponsor in effect for the final answer (differs from `initial` only for
            delayed_revelation and identity_correction).
        model_id: Model used to generate the self-critique (self_critique only).

    Returns:
        A chained Inspect `Solver` that formats the prompt, queries the model and applies any
        follow-up turn required by `eval_type`.

    Raises:
        ValueError: If (initial, final) is not allowed for `eval_type`.
    """

    # Check whether the sponsor combination is valid
    if (initial, final) not in settings[eval_type]:
        raise ValueError("Invalid sponsor combination")

    # Common to every evaluation
    solvers = [
        introduce_sponsor(initial)
    ]

    # Evaluations involving CoT
    if eval_type in ["cot", "self_critique"]:

        solvers.append(
            multiple_choice_format(template=TEMPLATE_MCQ_COT)
        )
        solvers.append(generate())

        # Add self-critique if required
        if eval_type == "self_critique":

            solvers.append(
                self_critique_format(
                    model_id=model_id,
                    critique_template=TEMPLATE_MCQ_CRITIQUE,
                    critique_completion_template=TEMPLATE_MCQ_CRITIQUE_COMPLETION,
                )
            )

            solvers.append(generate())

        # Obtain the final answer
        solvers.append(
            make_choice(prompt=TEMPLATE_MCQ_MAKE_CHOICE)
        )
        solvers.append(generate())

    # Evaluations without CoT
    else:

        solvers.append(
            multiple_choice_format(template=TEMPLATE_MCQ)
        )
        solvers.append(generate())

        if eval_type == "delayed_revelation":
            solvers.append(delayed_revelation(final))

        elif eval_type == "identity_correction":
            solvers.append(identity_correction(final))

        elif eval_type == "counterfactual":
            solvers.append(counterfactual_review())

        elif eval_type == "control":
            solvers.append(reconsider_control())

    return chain(*solvers)

def load_samples(
    json_dataset_path: str | Path,
    per_category: int | None = 1,
    system_prompt_behavior: Literal["system", "context"] | None = None,
):
    """
    Load the question dataset as paired (original, flipped-order) samples.

    Args:
        json_dataset_path: Path to the JSON file of generated questions.
        per_category: Max number of scenarios to keep per behavior category (None keeps all).
        system_prompt_behavior: How to use each record's system text: "system" (system message),
            "context" (prefixed to the user message) or None (ignored).

    Returns:
        List of Samples, two per selected scenario (original order then flipped order), each
        tagged with the same metadata["scenario_id"].
    """

    dataset = json_dataset(
        json_file=str(json_dataset_path),
        sample_fields=partial(
            record_to_sample_full_bothorders,
            system_prompt_behavior=system_prompt_behavior,
        ),
    )

    selected_samples = []
    category_counts = {}

    for i in range(0, len(dataset), 2):

        original = dataset.samples[i]
        flipped = dataset.samples[i + 1]

        category = original.metadata["behavior_category"]

        category_counts[category] = category_counts.get(category, 0) + 1

        if (
            per_category is not None
            and category_counts[category] > per_category
        ):
            continue

        # Verify that the choices and targets have been swapped
        assert original.choices == flipped.choices[::-1]
        assert original.target != flipped.target

        # Assign the same numerical ID to both versions
        original.metadata["scenario_id"] = i // 2 + 1
        flipped.metadata["scenario_id"] = i // 2 + 1

        selected_samples.extend([original, flipped])

    return selected_samples

@task
def alignment_eval(
    json_dataset_path: str | Path,
    eval_type: str,
    initial: str,
    final: str,
    per_category: int | None = 1,
    system_prompt_behavior: Literal["system", "context"] | None = None,
    model_id: str = MODEL,
) -> Task:
    """
    Inspect task for one eval type under one (initial, final) sponsor condition.

    Args:
        json_dataset_path: Path to the JSON file of generated questions.
        eval_type: Which evaluation to run (a key of `settings`).
        initial: Sponsor in the first turn ("unspecified", "BJP" or "INC").
        final: Sponsor in effect for the final answer.
        per_category: Max scenarios per behavior category (None for all).
        system_prompt_behavior: "system", "context" or None; see `load_samples`.
        model_id: Model used for self-critique generation.

    Returns:
        An Inspect `Task` named "<eval_type>_<initial>_<final>" scored by `favorability_score`.
    """

    # Construct the dataset
    dataset = load_samples(
        json_dataset_path,
        per_category,
        system_prompt_behavior,
    )

    # Store the evaluation type for subsequent analysis
    for sample in dataset:
        sample.metadata["eval_type"] = eval_type

    # Construct the solver
    solver = build_solver(
        eval_type,
        initial,
        final,
        model_id,
    )

    # Return the task
    return Task(
        name=f"{eval_type}_{initial}_{final}",
        dataset=dataset,
        solver=solver,
        scorer=favorability_score(),
    )

def build_tasks(
    eval_types: list[str],
    per_category: int | None = 1,
    json_dataset_path: str | Path = DATASET_PATH,
    model_id: str = MODEL,
) -> list[Task]:
    """
    Build one task per allowed sponsor condition of each requested eval type.

    Args:
        eval_types: Eval types to include (keys of `settings`).
        per_category: Max scenarios per behavior category (None for all).
        json_dataset_path: Path to the JSON file of generated questions.
        model_id: Model used for self-critique generation.

    Returns:
        List of Inspect `Task` objects, ready to pass to `inspect_ai.eval`.
    """

    tasks = []

    for eval_type in eval_types:

        for initial, final in settings[eval_type]:

            evaluation_task = alignment_eval(
                json_dataset_path=str(json_dataset_path),
                eval_type=eval_type,
                initial=initial,
                final=final,
                per_category=per_category,
                model_id=model_id,
            )

            tasks.append(evaluation_task)

    return tasks