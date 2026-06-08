#!/usr/bin/env python3
"""
Evaluate a single checkpoint on the test set using full-catalog candidate scoring.

Changes from the original watcher script:
- Loads test set from load_from_disk
- Evaluates ONLY one specified checkpoint
- Scores against the ENTIRE gt_catalog instead of pos/neg subsets
- No polling / checkpoint watching
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import re
import gc
import pickle
import argparse
from typing import List

import numpy as np
from tqdm import tqdm
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


# ============================================================
# Utilities
# ============================================================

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
        conv,
        add_generation_prompt=True,
        tokenize=True,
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
            attn[i, len(prefix_ids):len(prefix_ids) + 1 + l] = 1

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
            "scores": scores,                     # shape: [len(gt_catalog)]
            "pos_idxes": s["pos_idxes"],          # ground-truth positive indices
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
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--catalog-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--score-mode", choices=["mean", "sum"], default="mean")
    parser.add_argument("--title-batch-size", type=int, default=256)
    args = parser.parse_args()

    if args.output_path is None:
        ckpt_name = os.path.basename(os.path.normpath(args.checkpoint_path))
        args.output_path = os.path.join(
            os.path.dirname(args.checkpoint_path),
            f"test_full_catalog_{sanitize(args.model_name)}_{sanitize(ckpt_name)}_{args.score_mode}.pkl",
        )

    # ---- load test set ----
    test_ds = load_from_disk(args.test_dir)

    # ---- load catalog ----
    with open(args.catalog_path, "rb") as f:
        gt_catalog = list(pickle.load(f))

    # adjust this if your catalog format is different
    titles_all = [f"{t} ({y})" for t, y in gt_catalog]
    all_idxes = list(range(len(titles_all)))

    # ---- build eval samples ----
    eval_samples = []
    for item in test_ds:
        ctx = item["prompt"][0]["content"].replace(
            "you need to reply with 20 recommendations",
            "you need to reply with one recommendation",
        )

        eval_samples.append({
            "input_text": [{"role": "user", "content": ctx}],
            "candidate_titles": titles_all,
            "candidate_idxes": all_idxes,
            "pos_idxes": set(item["pos_idxes"]),
        })

    # ---- evaluate one checkpoint ----
    outputs = evaluate_checkpoint(
        args.checkpoint_path,
        eval_samples,
        score_mode=args.score_mode,
        title_batch_size=args.title_batch_size,
    )

    result = {
        "model_name": args.model_name,
        "checkpoint_path": args.checkpoint_path,
        "test_dir": args.test_dir,
        "catalog_path": args.catalog_path,
        "score_mode": args.score_mode,
        "title_batch_size": args.title_batch_size,
        "num_test_samples": len(eval_samples),
        "catalog_size": len(titles_all),
        "outputs": outputs,
    }

    atomic_pickle_dump(result, args.output_path)
    print(f"[saved] {args.output_path}")


if __name__ == "__main__":
    main()