"""Push HuggingFace Dataset objects to the Hub."""

from __future__ import annotations

import os

from datasets import DatasetDict
from dotenv import load_dotenv
from huggingface_hub import HfApi


def push_dataset(
    dataset_dict: DatasetDict,
    repo_id: str,
    *,
    private: bool = False,
) -> str:
    """Push *dataset_dict* to HF Hub under *repo_id* and return the URL."""
    load_dotenv()
    token = os.environ["HF_TOKEN"]

    dataset_dict.push_to_hub(repo_id, token=token, private=private)
    return f"https://huggingface.co/datasets/{repo_id}"
