# Mult-DPO: Multinomial Direct Preference Optimization for Recommendation

This repository contains the reference implementation of **Mult-DPO**, including the
training and evaluation pipeline.

> **Mult-DPO: Multinomial Direct Preference Optimization for Recommendation**
> Yaochen Zhu, Harald Steck, James McInerney, Aditya Sinha, Yinhan He, Nathan Kallus, Jundong Li
> University of Virginia · Netflix · Cornell University

## What is Mult-DPO?

Mult-DPO generalizes Direct Preference Optimization to the *list* setting, where
each prompt has multiple positive and multiple negative responses drawn from a
candidate pool. It optimizes a multinomial preference objective over all of them
jointly, reusing the prompt's KV cache across responses to keep training tractable.
It ships as a `MultDPOConfig` / `MultDPOTrainer` pair that extends 🤗 `trl`.

## ⚙️ Environment Setup

```bash
# Create a dedicated conda environment
conda create -n mult-dpo python==3.10.0
conda activate mult-dpo

# Install dependencies and patch trl with MultDPOTrainer / MultDPOConfig
bash install.sh
```

`install.sh` installs the dependencies and then runs `trl_patch/apply_patch.py`,
which copies `MultDPOTrainer` into the installed `trl` package and registers it so
that the trainer is importable. Verify the installation with:

```bash
python -c "from trl import MultDPOConfig, MultDPOTrainer; print('OK')"
```

## 📂 Repository Layout

```
.
├── install.sh                       # one-shot setup
├── trl_patch/
│   ├── multdpo_trainer.py           # the only TRL file we add
│   └── apply_patch.py               # registers the trainer into installed trl
├── configs/                         # accelerate launch configs
│   └── dpo_qwen25_{0.5b,3b}.yaml
├── train_dpo_qwen25_{0.5b,3b}.py
├── libs/                            # shared metric / utility helpers
└── evaluate/                        # checkpoint scoring + watchers
```

## 🧩 Data Format

Training reads a single pickle file passed via `--dataset_path`. Each record is a
prompt paired with its positive and negative candidate sets:

```python
{
    "prompt":    [...],   # list of chat messages OR a plain string
    "positives": [...],   # list of item-title strings (the positive set)
    "negatives": [...],   # list of item-title strings (the negative set)
}
```

The pickle is loaded, filtered (records must have at least one positive and one
negative), and cached to disk in Arrow format next to the input file on first use.

## 🚀 Training

Training is launched via 🤗 `accelerate`. Pick the entry point that matches your
backbone size and adjust the config so the **effective batch size** fits your GPUs.

```bash
accelerate launch --config_file configs/dpo_qwen25_3b.yaml train_dpo_qwen25_3b.py \
    --dataset_path /path/to/dpo_dataset/train_candidate20.pkl \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --beta 0.1 \
    --lr 1e-6 \
    --num_epochs 5
```

Available training entry points (one per backbone size):

| Script                       | Backbone               |
|------------------------------|------------------------|
| `train_dpo_qwen25_0.5b.py`   | Qwen2.5-0.5B-Instruct  |
| `train_dpo_qwen25_3b.py`     | Qwen2.5-3B-Instruct    |

Key flags (full list via `--help`): `--beta`, `--lr`, `--batch_size`,
`--grad_accum`, `--num_epochs`, `--use_kv_cache` / `--no_kv_cache`,
`--response_batch_size`, `--max_prompt_length`, `--max_completion_length`.

## 📊 Evaluation

The watchers under `evaluate/` periodically scan a training directory, score the
held-out candidate sets for each new checkpoint, and compute top-K Recall / NDCG.
Validation, test, and catalog files are all supplied as arguments.

**Validation (training dynamics)**

```bash
python evaluate/watch_dpo_scoring_mult.py \
    --model-name Qwen/Qwen2.5-3B-Instruct \
    --sft-model-root /path/to/sft_model_root \
    --dpo-model-root /path/to/results/multdpo/<your_run> \
    --validation-dir /path/to/validation_with_neg \
    --catalog-path /path/to/gt_catalog.pkl
```

**Final evaluation on the test set**

```bash
python evaluate/watch_dpo_scoring_test.py \
    --model-name Qwen/Qwen2.5-3B-Instruct \
    --checkpoint-path /path/to/results/multdpo/<your_run>/checkpoint-XXXX \
    --test-dir /path/to/test_with_neg \
    --catalog-path /path/to/gt_catalog.pkl
```

## 🌟 Citation

If you find this work helpful, please consider citing our paper:

```
@article{zhu2026multdpo,
  title={Mult-DPO: Multinomial Direct Preference Optimization for Recommendation},
  author={Zhu, Yaochen and Steck, Harald and McInerney, James and Sinha, Aditya and He, Yinhan and Kallus, Nathan and Li, Jundong},
  journal={arXiv preprint},
  year={2026}
}
```

**Thanks for your interest in our work!**
