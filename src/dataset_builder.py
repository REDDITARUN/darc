"""Build chat-completion SFT samples from (augmented) ARC tasks."""

from __future__ import annotations

from src.grid_utils import decode_grid, encode_grid

SYSTEM_PROMPT = (
    "You are an ARC (Abstraction and Reasoning Corpus) puzzle solver. "
    "You will be shown demonstration input-output grid pairs that share a "
    "common transformation pattern. Your task is to discover the pattern "
    "and apply it to produce the correct output for the final test input."
)


def _fmt(grid: list[list[int]], decoded: bool) -> str:
    return decode_grid(grid) if decoded else encode_grid(grid)


def task_to_samples(
    task: dict,
    *,
    decoded: bool,
    task_id: str = "",
) -> list[dict]:
    """Convert a single ARC task dict into chat-completion samples.

    One sample is produced per test pair in the task. Each sample contains
    all train demos in the user message and one test pair's expected output
    as the assistant message.
    """
    # Build the demonstration section (shared across all test pairs)
    demo_parts: list[str] = []
    for i, pair in enumerate(task["train"], 1):
        demo_parts.append(
            f"Example {i}:\nInput:\n{_fmt(pair['input'], decoded)}\n\n"
            f"Output:\n{_fmt(pair['output'], decoded)}"
        )
    demos_text = "\n\n".join(demo_parts)

    samples: list[dict] = []
    for t_idx, test_pair in enumerate(task["test"]):
        user_content = (
            f"{demos_text}\n\n"
            f"Test Input:\n{_fmt(test_pair['input'], decoded)}\n\n"
            f"What is the output grid?"
        )
        assistant_content = _fmt(test_pair["output"], decoded)

        sample = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ],
        }
        if task_id:
            sample["task_id"] = task_id

        samples.append(sample)

    return samples
