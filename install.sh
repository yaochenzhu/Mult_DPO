#!/bin/bash
# One-shot installer for Mult-DPO. Creates a Python env, installs trl, then
# patches it to expose MultDPOTrainer / MultDPOConfig.
#
# Requires: uv (https://github.com/astral-sh/uv) or replace with pip.

set -e

echo "=== Step 1: Installing PyTorch (CUDA 12.8 wheels) ==="
uv pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu128

echo "=== Step 2: Installing trl, bitsandbytes, deepspeed ==="
uv pip install trl==0.25.1 bitsandbytes deepspeed

echo "=== Step 3: Other dependencies ==="
uv pip install transformers datasets accelerate peft wandb editdistance

echo "=== Step 4: Patching installed trl with MultDPOTrainer ==="
python trl_patch/apply_patch.py

echo "=== Done ==="
echo "Verify with:"
echo "  python -c 'from trl import MultDPOConfig, MultDPOTrainer; print(\"OK\")'"
