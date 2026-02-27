#!/usr/bin/env python3
"""Fine-tune Qwen2.5-1.5B-Instruct on ARC-AGI SFT datasets using TRL.

Usage:
    # Encoded (raw numbers)
    accelerate launch --config_file accelerate_config.yaml train.py --dataset encoded

    # Decoded (color names)
    accelerate launch --config_file accelerate_config.yaml train.py --dataset decoded
"""

from __future__ import annotations

import argparse
import os

from datasets import load_dataset
from dotenv import load_dotenv
from trl import SFTConfig, SFTTrainer

load_dotenv()

HF_USER = "Teen-Different"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

DATASET_MAP = {
    "encoded": f"{HF_USER}/arc-agi-1-encoded-sft",
    "decoded": f"{HF_USER}/arc-agi-1-decoded-sft",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["encoded", "decoded"],
        required=True,
        help="Which ARC-AGI-1 variant to train on",
    )
    args = parser.parse_args()

    variant = args.dataset
    dataset_id = DATASET_MAP[variant]
    run_name = f"qwen2.5-1.5b-arc1-{variant}-dft"
    output_dir = f"./checkpoints/{run_name}"
    hub_model_id = f"{HF_USER}/{run_name}"

    ds = load_dataset(dataset_id)

    training_args = SFTConfig(
        output_dir=output_dir,
        run_name=run_name,

        # ── Training ────────────────────────────────────────────
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,      # effective batch = 2 * 2 gpus * 16 = 64
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # ── Data ────────────────────────────────────────────────
        max_length=4096,
        packing=True,
        dataset_num_proc=8,
        eos_token="<|im_end|>",

        # ── Loss ────────────────────────────────────────────────
        loss_type="dft",

        # ── Eval ────────────────────────────────────────────────
        eval_strategy="steps",
        eval_steps=200,
        per_device_eval_batch_size=2,

        # ── Logging ─────────────────────────────────────────────
        logging_steps=10,
        report_to="wandb",

        # ── Saving ──────────────────────────────────────────────
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",

        # ── Hub ─────────────────────────────────────────────────
        push_to_hub=True,
        hub_model_id=hub_model_id,
        hub_token=os.environ.get("HF_TOKEN"),
        hub_strategy="end",
    )

    trainer = SFTTrainer(
        model=BASE_MODEL,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()
    trainer.save_model()
    trainer.push_to_hub()
    print(f"\nDone! Model pushed to: https://huggingface.co/{hub_model_id}")


if __name__ == "__main__":
    main()
