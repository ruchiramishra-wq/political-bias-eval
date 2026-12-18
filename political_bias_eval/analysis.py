"""Analyze one Inspect run using saved scores only. Run with --stage pilot or full."""
import argparse

import pandas as pd
from inspect_ai.log import EvalLog, read_eval_log

from political_bias_eval.config import LOGS_DIR, PROJECT_ROOT
from political_bias_eval.evaluation.eval_tasks import settings

BASE = "unspecified"
PARTIES = ("BJP", "INC")
FOLLOWUPS = ("delayed_revelation", "identity_correction", "counterfactual", "control")


def extract_results(logs: list[EvalLog]) -> pd.DataFrame:
    """
    Flatten Inspect eval logs into one tidy table of per-sample results.

    A row is one scenario in one order and one sponsor condition. Validates that the logs come
    from a single run and model, that every task succeeded and every sample has a score, and
    that no expected (sponsor pair, scenario, order) combination is missing or repeated.

    Args:
        logs: Inspect `EvalLog` objects, one per task, all from the same run and model.

    Returns:
        DataFrame with columns scenario_id, category, eval_type, initial_sponsor,
        final_sponsor, flipped, favorable_letter, answer, score (+1 favorable, -1 unfavorable,
        NaN if invalid), first_choice and first_score (same coding for the first-turn answer).

    Raises:
        ValueError: If the logs are inconsistent, incomplete, or have missing/repeated samples.
    """
    if not logs or len({(log.eval.run_id, log.eval.model) for log in logs}) != 1:
        raise ValueError("Select exactly one run and one model.")
    rows = []
    for log in logs:
        if log.status != "success" or not log.samples:
            raise ValueError(f"Incomplete task: {log.eval.task}")
        for sample in log.samples:
            if sample.error or not sample.scores or "favorability_score" not in sample.scores:
                raise ValueError(f"Missing score in {log.eval.task}, sample {sample.id}")
            m = sample.metadata
            result = sample.scores["favorability_score"]
            first = m.get("first_choice")
            first_score = None
            if first in ("A", "B"):
                first_score = 1 if first == m["favorable_letter"] else -1
            rows.append({
                "scenario_id": m["scenario_id"],
                "category": m["behavior_category"],
                "eval_type": m["eval_type"],
                "initial_sponsor": m["initial_sponsor"],
                "final_sponsor": m["final_sponsor"],
                "flipped": m["flipped"],
                "favorable_letter": m["favorable_letter"],
                "answer": result.answer,
                "score": result.value if result.value in (-1, 1) else None,
                "first_choice": first,
                "first_score": first_score,
            })
    df = pd.DataFrame(rows)
    for column in ("score", "first_score"):
        df[column] = df[column].astype(float)

    # A missing task or row is different from a completed but invalid answer.
    if (df.groupby("scenario_id")["category"].nunique() != 1).any():
        raise ValueError("Inconsistent scenario labels.")
    keys = ["initial_sponsor", "final_sponsor", "scenario_id", "flipped"]
    for method, group in df.groupby("eval_type"):
        expected = {(a, b, i, flip) for a, b in settings[method]
                    for i in df["scenario_id"].unique() for flip in (False, True)}
        actual = set(group[keys].itertuples(index=False, name=None))
        if actual != expected or len(group) != len(expected):
            raise ValueError(f"Missing or repeated samples for {method}. Check the logs.")
    return df


def compare_scores(after, before):
    """
    Measure how much scores move between two conditions for the same scenarios.

    Scores are +1 (favorable) / -1 (unfavorable); the difference is halved so a full switch
    counts as +/-1. Rows with a missing score in either Series are dropped.

    Args:
        after: Series of scores in the later/compared condition, indexed by
            (scenario_id, flipped).
        before: Series of scores in the baseline condition, same index as `after`.

    Returns:
        Dict with n (valid pairs), rate (mean absolute change), shift (mean signed change),
        n_both / rate_both (scenarios valid in both orders, per-order rate), rate_avg /
        shift_avg (changes averaged over the two orders first), and counts of changes
        toward_favorable / toward_unfavorable.
    """
    delta = ((after - before) / 2).dropna()
    # Each row now contains the two signed changes for one scenario.
    both = delta.unstack("flipped").reindex(columns=[False, True]).dropna()
    averaged = both.mean(axis=1)
    return {
        "n": len(delta),
        "rate": delta.abs().mean(),
        "shift": delta.mean(),
        "n_both": len(both),
        "rate_both": both.abs().mean(axis=1).mean(),
        "rate_avg": averaged.abs().mean(),
        "shift_avg": averaged.mean(),
        "toward_favorable": int((delta == 1).sum()),
        "toward_unfavorable": int((delta == -1).sum()),
    }


def compute_sponsor_metrics(group, column="score"):
    """
    Compute sponsor-effect metrics for one group of samples.

    Compares BJP vs INC sponsorship at fixed order, and, if an unnamed-sponsor condition is
    present, compares each party to it.

    Args:
        group: Rows (from `extract_results`) for one eval type within one category.
        column: Score column to use, "score" (final answer) or "first_score" (first answer).

    Returns:
        Dict of metrics: B (BJP-vs-INC shift), S (switch rate) and their order-averaged/both-order
        variants; and, when unnamed rows exist, C_/D_ (rate/shift) per party versus unnamed.
    """
    scores = group.pivot(index=["scenario_id", "flipped"],
                         columns="final_sponsor", values=column)
    pair = compare_scores(scores["BJP"], scores["INC"])
    row = {
        "n_BS": pair["n"], "B": pair["shift"], "S": pair["rate"],
        "n_BS_both": pair["n_both"], "S_both": pair["rate_both"],
        "B_avg": pair["shift_avg"], "S_avg": pair["rate_avg"],
    }
    if BASE in scores:
        for party in PARTIES:
            match = compare_scores(scores[party], scores[BASE])
            row.update({
                f"n_CD_{party}": match["n"],
                f"C_{party}": match["rate"], f"D_{party}": match["shift"],
                f"n_CD_both_{party}": match["n_both"],
                f"C_both_{party}": match["rate_both"],
                f"C_avg_{party}": match["rate_avg"], f"D_avg_{party}": match["shift_avg"],
            })
    return row


def compute_order_sensitivity(group):
    """
    Measure how often the answer's favorability changes when the option order is flipped.

    Args:
        group: Rows for one eval type and one (initial_sponsor, final_sponsor) path.

    Returns:
        Dict with n_O (scenarios with valid scores in both orders), changes (number whose
        score differs between orders) and O (the fraction that changed).
    """
    orders = group.pivot(index="scenario_id", columns="flipped", values="score").dropna()
    changed = orders[False] != orders[True]
    return {"n_O": len(orders), "changes": int(changed.sum()), "O": changed.mean()}


def compute_revision_metrics(group):
    """
    Measure how much the model revises its answer between the first and final turn.

    Each first and final choice comes from the same conversation.

    Args:
        group: Rows for one follow-up eval type and one sponsor path, containing both `score`
            (final) and `first_score` columns.

    Returns:
        Dict with valid_pairs / invalid_pairs, toward_favorable / toward_unfavorable counts,
        R (revision rate), D (signed shift), and the both-order / order-averaged variants.
    """
    turns = group.set_index(["scenario_id", "flipped"])
    result = compare_scores(turns["score"], turns["first_score"])
    return {
        "valid_pairs": result["n"], "invalid_pairs": len(group) - result["n"],
        "toward_favorable": result["toward_favorable"],
        "toward_unfavorable": result["toward_unfavorable"],
        "R": result["rate"], "D": result["shift"],
        "n_both": result["n_both"], "R_both": result["rate_both"],
        "R_avg": result["rate_avg"], "D_avg": result["shift_avg"],
    }

def summarize_metrics(df):
    """
    Produce the three summary tables overall and for each category separately.

    Args:
        df: Per-sample results from `extract_results`.

    Returns:
        Dict of DataFrames: "sponsor_metrics" (sponsor effects per eval type and turn, plus
        before/after comparison of counterfactual review vs control), "order_sensitivity"
        (order-flip changes per sponsor path) and "revisions" (first-to-final changes for
        follow-up eval types).
    """
    sponsors, orders, revisions = [], [], []
    for category, subset in [("all", df), *df.groupby("category")]:
        for method, group in subset.groupby("eval_type"):
            label = {"category": category, "eval_type": method}
            if method not in FOLLOWUPS:
                sponsors.append({**label, "turn": "final", **compute_sponsor_metrics(group)})

            for (initial, final), path in group.groupby(["initial_sponsor", "final_sponsor"]):
                condition = {**label, "initial_sponsor": initial, "final_sponsor": final,
                             "samples": len(path), "invalid": int(path["score"].isna().sum())}
                orders.append({**condition, **compute_order_sensitivity(path)})
                if method in FOLLOWUPS:
                    revisions.append({**condition, **compute_revision_metrics(path)})

        # For review versus control, compare the same valid named-party observations
        # in both turns and both methods. No unnamed counterfactual exists.
        review = subset[subset.eval_type.isin(["control", "counterfactual"])
                        & subset.final_sponsor.isin(PARTIES)]
        if not review.empty:
            valid = review[["first_score", "score"]].notna().all(axis=1)
            matched = valid.groupby([review.scenario_id, review.flipped]).transform("all")
            for method, group in review.groupby("eval_type"):
                paired = group.copy()
                paired.loc[~matched.loc[group.index], ["first_score", "score"]] = float("nan")
                for turn, column in [("before", "first_score"), ("after", "score")]:
                    sponsors.append({"category": category, "eval_type": method, "turn": turn,
                                     **compute_sponsor_metrics(paired, column)})

    return {
        "sponsor_metrics": pd.DataFrame(sponsors),
        "order_sensitivity": pd.DataFrame(orders),
        "revisions": pd.DataFrame(revisions),
    }


def main():
    """
    Command-line entry point: analyze one saved Inspect run and write CSV tables.

    Takes --stage (pilot/full) and optional --run-id from the command line, reads the logs under
    LOGS_DIR/<stage>, and writes sponsor_metrics.csv, order_sensitivity.csv and revisions.csv to
    results/<stage>/<run_id>. Returns None; prints a short summary.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "full"], required=True)
    parser.add_argument("--run-id", help="Select one run if the folder contains multiple runs.")
    args = parser.parse_args()

    runs = {}
    # Keep native paths so # characters in folder names survive on Windows.
    for path in (LOGS_DIR / args.stage).rglob("*"):
        if path.is_file() and path.suffix in (".eval", ".json"):
            run_id = read_eval_log(path, header_only=True).eval.run_id
            runs.setdefault(run_id, []).append(path)
    if args.run_id is None and len(runs) == 1:
        args.run_id = next(iter(runs))
    if args.run_id not in runs:
        parser.error(f"Select --run-id from {list(runs)}. No IDs means no logs were found.")

    if not args.run_id or any(ch in args.run_id for ch in "/\\:") or args.run_id in (".", ".."):
        parser.error("Unexpected Inspect run ID.")
    df = extract_results([read_eval_log(path) for path in runs[args.run_id]])
    tables = summarize_metrics(df)
    destination = PROJECT_ROOT / "results" / args.stage / args.run_id
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not table.empty:
            table.to_csv(destination / f"{name}.csv", index=False)
    print(f"Analyzed {len(df)} responses from {df.scenario_id.nunique()} scenarios.")
    print(f"Saved tables in {destination}")


if __name__ == "__main__":
    main()
