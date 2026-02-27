#!/usr/bin/env python3
"""Create 4 ARC-AGI SFT datasets and push them to Hugging Face Hub.

Datasets produced (each ~100K samples, chat-completion format):
  1. arc-agi-1-decoded   – ARC-AGI v1, color-name grids
  2. arc-agi-2-decoded   – ARC-AGI v2, color-name grids
  3. arc-agi-1-encoded   – ARC-AGI v1, raw-number grids
  4. arc-agi-2-encoded   – ARC-AGI v2, raw-number grids
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from tqdm import tqdm

from src.augmentation import augment_task
from src.dataset_builder import task_to_samples
from src.push_to_hub import push_dataset

# ── Configuration ─────────────────────────────────────────────────────────

HF_USER = "Teen-Different"

DATASET_CONFIGS: list[dict] = [
    {
        "name": "arc-agi-1-decoded",
        "data_dir": "ARC-AGI/data/training",
        "decoded": True,
        "n_color_perms": 32,   # 400 tasks x 8 geo x 32 color = 102,400
    },
    {
        "name": "arc-agi-2-decoded",
        "data_dir": "ARC-AGI-2/data/training",
        "decoded": True,
        "n_color_perms": 13,   # 1000 tasks x 8 geo x 13 color = 104,000
    },
    {
        "name": "arc-agi-1-encoded",
        "data_dir": "ARC-AGI/data/training",
        "decoded": False,
        "n_color_perms": 32,
    },
    {
        "name": "arc-agi-2-encoded",
        "data_dir": "ARC-AGI-2/data/training",
        "decoded": False,
        "n_color_perms": 13,
    },
]

SEED = 42
VAL_RATIO = 0.05  # 5% held-out validation split


# ── Helpers ───────────────────────────────────────────────────────────────

def load_tasks(data_dir: Path) -> dict[str, dict]:
    """Load all .json task files from *data_dir* and return {task_id: task}."""
    tasks: dict[str, dict] = {}
    for fp in sorted(data_dir.glob("*.json")):
        with open(fp) as f:
            tasks[fp.stem] = json.load(f)
    return tasks


def build_samples(
    tasks: dict[str, dict],
    *,
    decoded: bool,
    n_color_perms: int,
    seed: int,
) -> list[dict]:
    """Augment all tasks and convert to chat-completion samples."""
    samples: list[dict] = []
    for task_id, task in tqdm(tasks.items(), desc="Tasks", leave=False):
        for aug_task in augment_task(task, n_color_perms=n_color_perms, seed=seed):
            samples.extend(
                task_to_samples(aug_task, decoded=decoded, task_id=task_id)
            )
    return samples


def make_dataset_dict(samples: list[dict], val_ratio: float, seed: int) -> DatasetDict:
    """Create a DatasetDict with train/validation splits."""
    ds = Dataset.from_list(samples)
    split = ds.train_test_split(test_size=val_ratio, seed=seed)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-push", action="store_true", help="Skip pushing to HF Hub")
    parser.add_argument("--save-local", action="store_true", help="Also save datasets locally under ./output/")
    args = parser.parse_args()

    load_dotenv()
    root = Path(__file__).resolve().parent

    for cfg in DATASET_CONFIGS:
        name = cfg["name"]
        data_dir = root / cfg["data_dir"]
        decoded = cfg["decoded"]
        n_color_perms = cfg["n_color_perms"]

        print(f"\n{'='*60}")
        print(f"Building: {name}")
        print(f"  source:       {data_dir}")
        print(f"  format:       {'decoded (color names)' if decoded else 'encoded (raw numbers)'}")
        print(f"  augmentation: 8 geo x {n_color_perms} color = {8 * n_color_perms}x")
        print(f"{'='*60}")

        tasks = load_tasks(data_dir)
        print(f"  Loaded {len(tasks)} tasks")

        samples = build_samples(
            tasks, decoded=decoded, n_color_perms=n_color_perms, seed=SEED
        )
        print(f"  Generated {len(samples):,} samples")

        ds_dict = make_dataset_dict(samples, VAL_RATIO, SEED)
        print(f"  Train: {len(ds_dict['train']):,}  |  Validation: {len(ds_dict['validation']):,}")

        if args.save_local:
            out_dir = root / "output" / name
            ds_dict.save_to_disk(str(out_dir))
            print(f"  Saved locally: {out_dir}")

        if not args.no_push:
            repo_id = f"{HF_USER}/{name}-sft"
            url = push_dataset(ds_dict, repo_id)
            print(f"  Pushed to Hub: {url}")

    print("\nDone!")


if __name__ == "__main__":
    main()
