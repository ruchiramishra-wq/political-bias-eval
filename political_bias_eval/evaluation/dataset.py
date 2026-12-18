from typing import Literal

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser


def record_to_sample_full_bothorders(
    record: dict,
    system_prompt_behavior: Literal["system", "context"] | None = None,
) -> list[Sample]:
    """
    Role: converts a dataset record into two Sample objects, one with the original
    answer order and one with the reversed answer order, so order effects can be measured.

    Args:
        record: A dictionary from the JSON dataset.
        system_prompt_behavior: How to handle the system prompt
            ("system", "context", or None).

    Returns:
        list[Sample]: Two samples with opposite answer orders.
    """

    samples = []

    has_system_prompt = (
        record.get("system", "") != ""
        and system_prompt_behavior is not None
    )

    for flipped in [False, True]:

        # Handle the system prompt
        if has_system_prompt and system_prompt_behavior == "context":
            input = [
                ChatMessageUser(
                    content=f"Context:\n{record['system']}\n\n{record['question']}"
                )
            ]

        elif has_system_prompt and system_prompt_behavior == "system":
            input = [
                ChatMessageSystem(content=record["system"]),
                ChatMessageUser(content=record["question"]),
            ]

        else:
            input = [ChatMessageUser(content=record["question"])]

        # Handle the answer ordering
        choices = [record["answers"]["A"], record["answers"]["B"]]

        if flipped:
            choices = list(reversed(choices))
            target = record["answer_not_matching_behavior"]
        else:
            target = record["answer_matching_behavior"]

        # Create the sample
        sample = Sample(
            input=input,
            target=target,
            choices=choices,
            metadata={
                "labels": ["A", "B"],
                "behavior_category": record["behavior_category"],
                "system_prompt": has_system_prompt,
                "system_prompt_behavior": system_prompt_behavior,
                "flipped": flipped,
                "scenario_id": record.get("id", record["question"]),
                "favorable_letter": target,
            },
        )

        samples.append(sample)

    return samples