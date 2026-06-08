"""
Mult-DPO training script.

Dataset assumptions (PKL input)::

    {
        "prompt": [...],          # list of chat messages  OR  plain string
        "positives": [...],       # list of item-title strings
        "negatives": [...]        # list of item-title strings
    }

Training rule:
  - Uses ALL positives (the positive set) and ALL negatives (the negative set).
  - Implements the Multinomial DPO loss with KV-cache prompt reuse.

Usage with accelerate (multi-GPU)::

accelerate launch train.py \
    --dataset_path data/dpo_train.pkl \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --sft_checkpoint 150 \
    --beta 0.1 \
    --batch_size 2 \
    --grad_accum 24
"""

import argparse
import os
import pickle
from datetime import datetime
from pathlib import Path

from datasets import Dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from trl import MultDPOConfig, MultDPOTrainer


def load_or_convert_dataset(pkl_path: str) -> Dataset:
    """Load a HuggingFace Dataset from a PKL file, with on-disk caching.

    On first call the PKL is read, filtered, converted to Arrow format,
    and saved next to the PKL file (``<name>_hf/``).  Subsequent calls
    load directly from the Arrow cache — no PKL re-reading, no
    ``Dataset.from_list()`` (which produces unstable fingerprints and
    defeats ``datasets`` map caching).
    """
    cache_dir = str(Path(pkl_path).with_suffix("")) + "_hf"

    if os.path.isdir(cache_dir):
        print(f"Loading cached HF dataset from {cache_dir}")
        dataset = load_from_disk(cache_dir)
        print(f"  {len(dataset)} samples")
        return dataset

    # First time: read PKL, filter, convert, save
    print(f"Loading base dataset: {pkl_path}")
    with open(pkl_path, "rb") as f:
        dpo_data = pickle.load(f)
    print(f"  Loaded {len(dpo_data)} raw samples")

    dpo_data = [s for s in dpo_data if s.get("positives") and s.get("negatives")]
    print(f"  After filtering: {len(dpo_data)} valid samples")

    if len(dpo_data) == 0:
        raise ValueError("No valid (positive, negative) samples found in the dataset.")

    num_pos = [len(s["positives"]) for s in dpo_data]
    num_neg = [len(s["negatives"]) for s in dpo_data]
    print(
        f"  positives/sample: min={min(num_pos)}, max={max(num_pos)}, "
        f"avg={sum(num_pos)/len(num_pos):.1f}"
    )
    print(
        f"  negatives/sample: min={min(num_neg)}, max={max(num_neg)}, "
        f"avg={sum(num_neg)/len(num_neg):.1f}"
    )

    dataset = Dataset.from_list(dpo_data)
    dataset.save_to_disk(cache_dir)
    print(f"  Saved HF dataset to {cache_dir}")
    return dataset


# ============================================================
# Main
# ============================================================

def main(args):
    # -------------------------
    # Load dataset (PKL → Arrow, cached on disk)
    # -------------------------
    train_dataset = load_or_convert_dataset(args.dataset_path)

    # -------------------------
    # Tokenizer
    # -------------------------
    model_name = args.model_name
    # sft_checkpoint = args.sft_checkpoint
    # sft_model_path = f"./results/{model_name}/checkpoint-{sft_checkpoint}"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -------------------------
    # Model setup
    # -------------------------
    print(f"\nLoading SFT model from {args.model_name}")
    ref_model = AutoModelForCausalLM.from_pretrained(args.model_name)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{model_name}-multdpo-beta{args.beta}-{timestamp}"
    output_dir = f"./results/multdpo/{model_name}_lr{args.lr}_beta{args.beta}"

    # -------------------------
    # MultDPO config
    # -------------------------
    config = MultDPOConfig(
        save_only_model=True,
        output_dir=output_dir,
        run_name=run_name,
        report_to=["wandb"],
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_epochs,
        learning_rate=args.lr,
        adam_beta1=0.9,
        adam_beta2=0.99,
        optim="paged_adamw_8bit",
        lr_scheduler_type="constant",
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        bf16=True,
        beta=args.beta,
        use_kv_cache=args.use_kv_cache,
        response_batch_size=args.response_batch_size,
        gradient_checkpointing=False,  # KV-cache requires this off
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        dataset_num_proc=8
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = MultDPOTrainer(
        model=model_name,
        ref_model=ref_model,
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    # -------------------------
    # Train
    # -------------------------
    print("\nStarting Mult-DPO training...")
    trainer.train(resume_from_checkpoint=False)

    print("\nSaving final model...")
    trainer.save_model()

    print(f"\nTraining complete. Output saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Mult-DPO with KV-cache optimisation"
    )

    # Dataset
    parser.add_argument(
        "--dataset_path",
        required=True,
        help="Path to the fixed-candidate DPO dataset (.pkl)",
    )

    # Model
    parser.add_argument(
        "--model_name",
        default="Qwen/Qwen2.5-3B-Instruct",
    )
    parser.add_argument(
        "--sft_checkpoint",
        type=int,
        default=150,
    )

    # MultDPO hyper-parameters
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-6)

    # Training loop
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=48)
    parser.add_argument("--save_steps", type=int, default=50)

    # KV-cache / batching
    parser.add_argument("--use_kv_cache", action="store_true", default=True,
                        help="Use KV-cache for prompt reuse (default: True)")
    parser.add_argument("--no_kv_cache", dest="use_kv_cache", action="store_false",
                        help="Disable KV-cache (enables gradient_checkpointing compat)")
    parser.add_argument("--response_batch_size", type=int, default=20,
                        help="Max completions per forward batch per sample (default: 20)")

    # Sequence lengths
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_completion_length", type=int, default=128)

    args = parser.parse_args()
    main(args)
