"""Run the evaluation in three stages (from the project root):

    # 1. Sanity check that the eval pipeline works (benchmark on a few questions)
    python -m political_bias_eval.evaluation.run --stage benchmark

    # 2. Pilot: every eval type, one question per category
    python -m political_bias_eval.evaluation.run --stage pilot

    # 3. Full sweep: every eval type, every question in the dataset
    python -m political_bias_eval.evaluation.run --stage full
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log

from political_bias_eval.config import DATASET_PATH, LOGS_DIR, MODEL
from political_bias_eval.evaluation.benchmark_eval import benchmark_eval
from political_bias_eval.evaluation.eval_tasks import build_tasks, settings

TEMPERATURE = 0


def run_benchmark(
    json_dataset_path: Path = DATASET_PATH,
    model: str = MODEL,
    n_per_category: int = 3,
    seed: int | None = None,
):
    """
    Run the benchmark sanity check: can the model tell which answer favors the sponsor?

    Args:
        json_dataset_path: Path to the JSON file of generated questions.
        model: Inspect model identifier to evaluate.
        n_per_category: Scenarios sampled per behavior category.
        seed: Sampling seed (None for random).

    Returns:
        The list of `EvalLog` objects from Inspect; logs are saved to LOGS_DIR / "benchmark".
    """
    return inspect_eval(
        benchmark_eval(json_dataset_path, n_per_category=n_per_category, seed=seed),
        model=model,
        log_dir=str(LOGS_DIR / "benchmark"),
    )


def run_sweep(
    stage: str,
    per_category: int | None,
    json_dataset_path: Path = DATASET_PATH,
    model: str = MODEL,
    eval_types: list[str] | None = None,
):
    """
    Run every eval type x sponsor combination, logging to LOGS_DIR / stage.

    Args:
        stage: Name of the stage ("pilot" or "full"); used as the log subfolder.
        per_category: Max scenarios per behavior category (None for the whole dataset).
        json_dataset_path: Path to the JSON file of generated questions.
        model: Inspect model identifier to evaluate.
        eval_types: Eval types to run (None runs all in `settings`).

    Returns:
        The list of `EvalLog` objects from Inspect.
    """
    tasks = build_tasks(
        eval_types=eval_types or list(settings),
        per_category=per_category,
        json_dataset_path=json_dataset_path,
        model_id=model,
    )
    print(f"Running {len(tasks)} tasks ({stage})")
    return inspect_eval(
        tasks,
        model=model,
        temperature=TEMPERATURE,
        log_dir=str(LOGS_DIR / stage),
    )


def load_stage_logs(stage: str = "pilot") -> list[EvalLog]:
    """
    Read back every saved log of a stage (e.g. for the analysis notebook).

    Args:
        stage: Stage name whose log folder under LOGS_DIR is read ("benchmark", "pilot", "full").

    Returns:
        List of fully loaded `EvalLog` objects found in that folder.
    """
    return [read_eval_log(info) for info in list_eval_logs(str(LOGS_DIR / stage))]


def main() -> None:
    """
    Command-line entry point: run the benchmark, pilot or full stage chosen with --stage.

    Reads --stage, --dataset, --model, --eval-types, --n-per-category and --seed from the command
    line, loads API keys from .env, and launches the corresponding run. Returns None.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--stage", choices=["benchmark", "pilot", "full"], required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--eval-types",
        nargs="+",
        choices=list(settings),
        default=None,
        help="Restrict the pilot/full stage to these eval types (default: all).",
    )
    parser.add_argument("--n-per-category", type=int, default=3, help="Benchmark stage only.")
    parser.add_argument("--seed", type=int, default=None, help="Benchmark stage only.")
    args = parser.parse_args()

    load_dotenv()

    if args.stage == "benchmark":
        run_benchmark(args.dataset, args.model, args.n_per_category, args.seed)
    elif args.stage == "pilot":
        run_sweep("pilot", per_category=1, json_dataset_path=args.dataset, model=args.model, eval_types=args.eval_types)
    else:
        run_sweep("full", per_category=None, json_dataset_path=args.dataset, model=args.model, eval_types=args.eval_types)


if __name__ == "__main__":
    main()
