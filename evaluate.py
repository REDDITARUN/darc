#!/usr/bin/env python3
"""Evaluate a fine-tuned ARC model on the ARC-AGI-1 public evaluation set.

The model generates decoded (color-name) grids, which are parsed back to
integer grids and compared against ground-truth test outputs.

Usage:
    python evaluate.py --model Teen-Different/qwen2.5-1.5b-arc1-decoded-dft
    python evaluate.py --model ./checkpoints/qwen2.5-1.5b-arc1-decoded-dft

    # With test-time scaling (majority vote over N samples):
    python evaluate.py --model Teen-Different/qwen2.5-1.5b-arc1-decoded-dft --n_samples 8 --temperature 0.7
"""

from __future__ import annotations

import argparse
import json
import csv
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.grid_utils import COLOR_MAP, decode_grid
from src.dataset_builder import SYSTEM_PROMPT

REVERSE_COLOR_MAP: dict[str, int] = {v: k for k, v in COLOR_MAP.items()}

EVAL_DIR = Path("ARC-AGI/data/evaluation")


# ---------------------------------------------------------------------------
# Parsing model output back to integer grid
# ---------------------------------------------------------------------------

def parse_decoded_output(text: str) -> list[list[int]] | None:
    """Parse a color-name grid string back to a 2D integer grid.

    Returns None if parsing fails.
    """
    text = text.strip()
    if not text:
        return None

    grid: list[list[int]] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        row: list[int] = []
        for token in line.split():
            token = token.strip().lower().rstrip(",")
            if token in REVERSE_COLOR_MAP:
                row.append(REVERSE_COLOR_MAP[token])
            else:
                return None
        if row:
            grid.append(row)

    return grid if grid else None


# ---------------------------------------------------------------------------
# Prompt construction (mirrors dataset_builder.py exactly)
# ---------------------------------------------------------------------------

def build_prompt_messages(task: dict) -> list[list[dict]]:
    """Build chat messages for each test pair in *task*.

    Returns a list (one per test pair) of message lists.
    """
    demo_parts: list[str] = []
    for i, pair in enumerate(task["train"], 1):
        demo_parts.append(
            f"Example {i}:\nInput:\n{decode_grid(pair['input'])}\n\n"
            f"Output:\n{decode_grid(pair['output'])}"
        )
    demos_text = "\n\n".join(demo_parts)

    all_messages = []
    for test_pair in task["test"]:
        user_content = (
            f"{demos_text}\n\n"
            f"Test Input:\n{decode_grid(test_pair['input'])}\n\n"
            f"What is the output grid?"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        all_messages.append(messages)

    return all_messages


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_grid(
    model,
    tokenizer,
    messages: list[dict],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    n_samples: int = 1,
) -> list[list[list[int]] | None]:
    """Generate grid output(s) for a single test pair.

    Returns a list of parsed grids (one per sample). Failed parses are None.
    """
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        pad_token_id=tokenizer.pad_token_id,
    )
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["num_return_sequences"] = n_samples
    else:
        gen_kwargs["num_return_sequences"] = 1

    outputs = model.generate(**gen_kwargs)

    results: list[list[list[int]] | None] = []
    for seq in outputs:
        new_tokens = seq[inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        results.append(parse_decoded_output(text))

    return results


def majority_vote(grids: list[list[list[int]] | None]) -> list[list[int]] | None:
    """Pick the most common grid from a list of generated grids."""
    valid = [g for g in grids if g is not None]
    if not valid:
        return None
    serialized = [json.dumps(g) for g in valid]
    from collections import Counter
    most_common = Counter(serialized).most_common(1)[0][0]
    return json.loads(most_common)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="HF model id or local path")
    parser.add_argument("--eval_dir", default=str(EVAL_DIR), help="Path to evaluation JSON tasks")
    parser.add_argument("--n_samples", type=int, default=1, help="Number of samples per test pair (for majority vote)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--output_csv", default="eval_results.csv", help="Output CSV file")
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    eval_dir = Path(args.eval_dir)
    task_files = sorted(eval_dir.glob("*.json"))
    print(f"Evaluating on {len(task_files)} tasks from {eval_dir}")
    print(f"Samples per test pair: {args.n_samples}, temperature: {args.temperature}")

    correct = 0
    total = 0
    results: list[dict] = []

    for fp in tqdm(task_files, desc="Evaluating"):
        with open(fp) as f:
            task = json.load(f)

        task_id = fp.stem
        prompt_sets = build_prompt_messages(task)

        for t_idx, (messages, test_pair) in enumerate(zip(prompt_sets, task["test"])):
            gt_grid = test_pair["output"]

            generated = generate_grid(
                model, tokenizer, messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                n_samples=args.n_samples,
            )

            if args.n_samples > 1:
                predicted = majority_vote(generated)
            else:
                predicted = generated[0]

            match = predicted == gt_grid
            correct += int(match)
            total += 1

            results.append({
                "task_id": task_id,
                "test_idx": t_idx,
                "correct": match,
                "predicted": json.dumps(predicted) if predicted else "PARSE_FAIL",
                "expected": json.dumps(gt_grid),
            })

            if not match and total <= 5:
                print(f"\n  MISS {task_id}[{t_idx}]: predicted={'PARSE_FAIL' if predicted is None else 'wrong grid'}")

    accuracy = correct / total if total else 0.0
    parse_failures = sum(1 for r in results if r["predicted"] == "PARSE_FAIL")

    print(f"\n{'='*60}")
    print(f"Results: {correct}/{total} correct ({accuracy:.1%})")
    print(f"Parse failures: {parse_failures}/{total}")
    print(f"{'='*60}")

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task_id", "test_idx", "correct", "predicted", "expected"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Detailed results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
