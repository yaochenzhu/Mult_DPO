#!/usr/bin/env python3
"""
Watch a DPO training directory and evaluate checkpoints using
candidate-based evaluation from a HuggingFace Dataset
(saved via save_to_disk as validation_with_neg).

- Loads validation_with_neg using load_from_disk
- Uses pos_idxes / neg_idxes (indices into gt_catalog)
- Scores ONLY candidate titles per sample
- Evaluates SFT first (step=0), then DPO checkpoints
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import re
import gc
import time
import pickle
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
from tqdm import tqdm
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

# ============================================================
# Checkpoint utilities
# ============================================================

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def list_checkpoint_dirs(root: str) -> List[Tuple[int, str]]:
    if not root or not os.path.isdir(root):
        return []
    out = []
    for name in os.listdir(root):
        m = _CKPT_RE.match(name)
        if m:
            step = int(m.group(1))
            path = os.path.join(root, name)
            if os.path.isdir(path):
                out.append((step, path))
    return sorted(out)


def is_checkpoint_ready(path: str, *, min_age_seconds: int = 60) -> bool:
    """
    A checkpoint is "ready" if:
      - directory exists
      - config.json exists
      - at least one weight file exists (*.safetensors or *.bin)
      - the most recently modified relevant file in the directory is older
        than `min_age_seconds` (helps avoid partial writes)
    """
    if not os.path.isdir(path):
        return False

    cfg = os.path.join(path, "config.json")
    if not os.path.isfile(cfg):
        return False

    # Gather relevant files we care about for readiness + freshness.
    weight_files = []
    other_files = []

    for f in os.listdir(path):
        fp = os.path.join(path, f)
        if not os.path.isfile(fp):
            continue
        if f.endswith(".safetensors") or f.endswith(".bin"):
            weight_files.append(fp)
        # common HF checkpoint metadata files that may be written late
        if f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                 "special_tokens_map.json", "generation_config.json",
                 "model.safetensors.index.json", "pytorch_model.bin.index.json"):
            other_files.append(fp)

    if not weight_files:
        return False

    # If some checkpoints don't copy tokenizer each time, that's fine;
    # we only use these for the "min age" check when present.
    relevant = [cfg] + weight_files + other_files

    # Require that the newest relevant file hasn't been touched recently.
    newest_mtime = max(os.path.getmtime(fp) for fp in relevant)
    age = time.time() - newest_mtime
    return age >= float(min_age_seconds)



def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def atomic_pickle_dump(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)

# ============================================================
# KV-cache helpers
# ============================================================

def _cache_num_layers(batched_kv):
    if hasattr(batched_kv, "to_legacy_cache"):
        return len(batched_kv.to_legacy_cache())
    if hasattr(batched_kv, "layers"):
        return len(batched_kv.layers)
    return len(batched_kv)


def _cache_get_layer_kv(batched_kv, layer_idx):
    if hasattr(batched_kv, "to_legacy_cache"):
        return batched_kv.to_legacy_cache()[layer_idx]
    if hasattr(batched_kv, "layers"):
        layer = batched_kv.layers[layer_idx]
        return layer.keys, layer.values
    return batched_kv[layer_idx]


def _expand_cache(batched_kv, conv_i, prefix_len, bsz):
    cache = DynamicCache()
    L = _cache_num_layers(batched_kv)
    for l in range(L):
        k_all, v_all = _cache_get_layer_kv(batched_kv, l)
        k = k_all[conv_i:conv_i+1, :, :prefix_len, :].expand(bsz, -1, -1, -1).contiguous()
        v = v_all[conv_i:conv_i+1, :, :prefix_len, :].expand(bsz, -1, -1, -1).contiguous()
        cache.update(k, v, l, cache_kwargs={})
    return cache

# ============================================================
# Candidate-based KV scoring
# ============================================================

def score_candidates_kv(
    model,
    tokenizer,
    conv,
    candidate_titles,
    *,
    title_batch_size=256,
    score_mode="mean",
):
    """
    Scores P(title | prompt) for candidate_titles using KV-cache.
    Returns np.ndarray [num_candidates]
    """
    assert score_mode in ("mean", "sum")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    # tokenize prompt
    conv_ids = tokenizer.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True
    )
    prefix_ids, last_token = conv_ids[:-1], conv_ids[-1]

    prefix_tensor = torch.tensor([prefix_ids], device="cuda")
    prefix_attn = torch.ones_like(prefix_tensor)

    with torch.no_grad():
        out = model(
            input_ids=prefix_tensor,
            attention_mask=prefix_attn,
            use_cache=True,
        )
        batched_kv = out.past_key_values

    # tokenize candidate continuations
    cand_token_ids = []
    cand_lens = []
    for t in candidate_titles:
        full = tokenizer.apply_chat_template(
            conv + [{"role": "assistant", "content": t}],
            tokenize=True,
        )
        cont = full[len(conv_ids):]
        cand_token_ids.append(cont)
        cand_lens.append(len(cont))

    scores = np.zeros(len(candidate_titles), dtype=np.float32)

    for s in range(0, len(candidate_titles), title_batch_size):
        e = min(s + title_batch_size, len(candidate_titles))
        bsz = e - s
        max_len = max(cand_lens[s:e])

        tokens = torch.full((bsz, max_len), pad_id, device="cuda")
        for i, ids in enumerate(cand_token_ids[s:e]):
            tokens[i, :len(ids)] = torch.tensor(ids, device="cuda")

        input_ids = torch.cat(
            [torch.full((bsz, 1), last_token, device="cuda"), tokens],
            dim=1,
        )

        attn = torch.zeros(
            (bsz, len(prefix_ids) + 1 + max_len),
            device="cuda",
        )
        attn[:, :len(prefix_ids)] = 1
        for i, l in enumerate(cand_lens[s:e]):
            attn[i, len(prefix_ids):len(prefix_ids)+1+l] = 1

        cache = _expand_cache(batched_kv, 0, len(prefix_ids), bsz)

        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                attention_mask=attn,
                past_key_values=cache,
                use_cache=False,
            )
            logp = torch.log_softmax(out.logits, dim=-1)

        for i, (ids, l) in enumerate(zip(cand_token_ids[s:e], cand_lens[s:e])):
            tgt = torch.tensor(ids, device="cuda")
            tok_lp = logp[i, :l].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores[s + i] = tok_lp.mean().item() if score_mode == "mean" else tok_lp.sum().item()

    return scores

# ============================================================
# Evaluate one checkpoint
# ============================================================

def evaluate_checkpoint(
    model_path: str,
    eval_samples,
    *,
    score_mode: str,
    title_batch_size: int,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
    ).cuda().eval()

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    outputs = []
    for s in tqdm(eval_samples, desc=f"Evaluating {os.path.basename(model_path)}"):
        scores = score_candidates_kv(
            model,
            tok,
            s["input_text"],
            s["candidate_titles"],
            title_batch_size=title_batch_size,
            score_mode=score_mode,
        )
        outputs.append({
            "candidate_idxes": s["candidate_idxes"],
            "scores": scores,
            "pos_idxes": s["pos_idxes"],
        })

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return outputs

# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--sft-model-root", type=str, required=True)
    parser.add_argument("--dpo-model-root", type=str, required=True)
    parser.add_argument("--validation-dir", type=str, default="../processed_datasets/sft_dataset/validation_with_neg")
    parser.add_argument("--catalog-path", type=str, required=True)
    parser.add_argument("--score-mode", choices=["mean", "sum"], default="mean")
    parser.add_argument("--title-batch-size", type=int, default=256)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    out_path = os.path.join(
        args.dpo_model_root,
        f"{sanitize(args.model_name)}_{args.score_mode}.pkl",
    )

    # ---- resume if exists ----
    llm_outputs: Dict[int, list] = {}
    if os.path.isfile(out_path):
        with open(out_path, "rb") as f:
            llm_outputs = pickle.load(f)

    # ---- load validation_with_neg (HF Dataset) ----
    val_ds = load_from_disk(args.validation_dir)

    # ---- load catalog ----
    with open(args.catalog_path, "rb") as f:
        gt_catalog = list(pickle.load(f))
    titles_all = [f"{t} ({y})" for t, y in gt_catalog]

    # ---- build eval samples ----
    eval_samples = []
    for item in val_ds:
        ctx = item["prompt"][0]["content"].replace(
            "you need to reply with 20 recommendations",
            "you need to reply with one recommendation",
        )
        cand_idxes = item["pos_idxes"] + item["neg_idxes"]
        eval_samples.append({
            "input_text": [{"role": "user", "content": ctx}],
            "candidate_idxes": cand_idxes,
            "candidate_titles": [titles_all[i] for i in cand_idxes],
            "pos_idxes": set(item["pos_idxes"]),
        })

    # ---- evaluate SFT (step 0) ----
    if 0 not in llm_outputs:
        llm_outputs[0] = evaluate_checkpoint(
            args.sft_model_root,
            eval_samples,
            score_mode=args.score_mode,
            title_batch_size=args.title_batch_size,
        )
        atomic_pickle_dump(llm_outputs, out_path)

    # ---- watch DPO checkpoints ----
    evaluated = set(llm_outputs.keys())

    while True:
        for step, ckpt_path in list_checkpoint_dirs(args.dpo_model_root):
            if step in evaluated:
                continue
            if not is_checkpoint_ready(ckpt_path):
                continue

            llm_outputs[step] = evaluate_checkpoint(
                ckpt_path,
                eval_samples,
                score_mode=args.score_mode,
                title_batch_size=args.title_batch_size,
            )
            evaluated.add(step)
            atomic_pickle_dump(llm_outputs, out_path)
            print(f"[saved] step={step}")

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()