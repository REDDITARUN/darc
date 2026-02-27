# darc — Dataset & Training for ARC-AGI

Fine-tune language models on ARC-AGI (Abstraction and Reasoning Corpus) puzzles using supervised fine-tuning with TRL.

## What's Inside

**4 SFT datasets** (~100K samples each) built from ARC-AGI v1 and v2, augmented with geometric transforms and color permutations, in chat-completion format:

| Dataset | Format | Samples | HF Hub |
|---------|--------|--------:|--------|
| arc-agi-1-decoded | Color names (`black orange orange`) | 106,496 | [link](https://huggingface.co/datasets/Teen-Different/arc-agi-1-decoded-sft) |
| arc-agi-2-decoded | Color names | 111,904 | [link](https://huggingface.co/datasets/Teen-Different/arc-agi-2-decoded-sft) |
| arc-agi-1-encoded | Raw numbers (`0 7 7`) | 106,496 | [link](https://huggingface.co/datasets/Teen-Different/arc-agi-1-encoded-sft) |
| arc-agi-2-encoded | Raw numbers | 111,904 | [link](https://huggingface.co/datasets/Teen-Different/arc-agi-2-encoded-sft) |

**Trained models** (Qwen2.5-1.5B-Instruct, DFT loss):

| Model | Eval Accuracy (greedy) | HF Hub |
|-------|:----------------------:|--------|
| arc1-decoded | 3.8% (16/419) | [link](https://huggingface.co/Teen-Different/qwen2.5-1.5b-arc1-decoded-dft) |
| arc1-encoded | — | [link](https://huggingface.co/Teen-Different/qwen2.5-1.5b-arc1-encoded-dft) |

## Augmentation Strategy

Each task is augmented to reach ~100K samples per dataset:

- **8 geometric transforms**: 4 rotations (0/90/180/270) x 2 flip variants
- **N color permutations**: bijective remappings of the 10 ARC colors (0-9), seeded for reproducibility
- ARC-AGI-1 (400 tasks): 8 x 32 = 256x augmentation
- ARC-AGI-2 (1000 tasks): 8 x 13 = 104x augmentation
- Transforms are applied consistently across all pairs within a task

## Project Structure

    darc/
    ├── create_datasets.py       # Build all 4 datasets and push to HF Hub
    ├── train.py                 # SFT training with TRL (Qwen2.5-1.5B)
    ├── evaluate.py              # Eval on ARC-AGI-1 public eval set
    ├── accelerate_config.yaml   # Multi-GPU config
    ├── requirements.txt
    └── src/
        ├── grid_utils.py        # Encode (numbers) / decode (color names)
        ├── augmentation.py      # Geometric + color permutation augmentation
        ├── dataset_builder.py   # Chat-completion prompt builder
        └── push_to_hub.py       # HF Hub upload utility

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Usage

### Build datasets

    python create_datasets.py --save-local

### Train (multi-GPU)

    # Decoded variant
    PYTORCH_ALLOC_CONF=expandable_segments:True WANDB_PROJECT=darc \
      accelerate launch --config_file accelerate_config.yaml train.py --dataset decoded

    # Encoded variant
    PYTORCH_ALLOC_CONF=expandable_segments:True WANDB_PROJECT=darc \
      accelerate launch --config_file accelerate_config.yaml train.py --dataset encoded

### Evaluate

    # Greedy decoding
    python evaluate.py --model Teen-Different/qwen2.5-1.5b-arc1-decoded-dft

    # Test-time scaling (majority vote, 8 samples)
    python evaluate.py --model Teen-Different/qwen2.5-1.5b-arc1-decoded-dft \
      --n_samples 8 --temperature 0.7

## Training Details

- **Base model**: Qwen/Qwen2.5-1.5B-Instruct
- **Loss**: Dynamic Fine-Tuning (DFT) — rectified reward for better generalization
- **Effective batch size**: 64 (2 per device x 4 GPUs x 8 gradient accumulation)
- **Epochs**: 3
- **Sequence length**: 4096 (packed)
- **Precision**: BF16
- **Hardware**: NVIDIA H100 80GB

## Grid Encoding

**Decoded** (color names):

    black orange orange
    orange orange orange
    black orange orange

**Encoded** (raw integers):

    0 7 7
    7 7 7
    0 7 7

Color map: 0=black, 1=blue, 2=red, 3=green, 4=yellow, 5=gray, 6=magenta, 7=orange, 8=cyan, 9=maroon

## License

ARC-AGI data is licensed under Apache 2.0 by Francois Chollet / ARC Prize Foundation.
