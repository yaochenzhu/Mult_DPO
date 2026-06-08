#!/usr/bin/env python3
"""
Watch a DPO training directory and evaluate checkpoints using
candidate-based evaluation from a HuggingFace Dataset
(saved via save_to_disk as validation_with_neg).

Multi-GPU version:
- One model copy per GPU, eval_samples split evenly across GPUs
- Each GPU worker saves incremental per-sample results to its own partial .pkl
- Main process merges partial files after all workers finish a checkpoint
- Single atomic write to the main output .pkl
- Crash-safe: workers resume from partial files on restart

Hardening (v2):
- Fix 1: Timeout + exit-code checks on workers — no more infinite hangs
- Fix 4: Workers send only a status signal; parent reloads results from disk
- Fix 6: Tokenizer always loaded from stable SFT root, not checkpoint dirs
"""

import os
import re
import gc
import time
import pickle
import argparse
import multiprocessing as mp
from typing import Dict, List, Tuple, Set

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
    if not os.path.isdir(path):
        return False
    cfg = os.path.join(path, "config.json")
    if not os.path.isfile(cfg):
        return False

    weight_files = []
    other_files = []
    for f in os.listdir(path):
        fp = os.path.join(path, f)
        if not os.path.isfile(fp):
            continue
        if f.endswith(".safetensors") or f.endswith(".bin"):
            weight_files.append(fp)
        if f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                 "special_tokens_map.json", "generation_config.json",
                 "model.safetensors.index.json", "pytorch_model.bin.index.json"):
            other_files.append(fp)

    if not weight_files:
        return False

    relevant = [cfg] + weight_files + other_files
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


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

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
    assert score_mode in ("mean", "sum")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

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
# Partial file helpers
# ============================================================

def partial_path(partial_dir: str, step: int, gpu_id: int) -> str:
    """Path for a GPU's partial results file for a given checkpoint step."""
    return os.path.join(partial_dir, f"step{step}_gpu{gpu_id}_partial.pkl")


def load_partial(path: str) -> Dict[int, dict]:
    """
    Load partial results dict: {original_sample_index -> result_dict}.
    Returns empty dict if file doesn't exist or is corrupt.
    """
    if not os.path.isfile(path):
        return {}
    try:
        return load_pickle(path)
    except Exception:
        return {}


def save_partial(results: Dict[int, dict], path: str):
    """Atomically save partial results dict."""
    atomic_pickle_dump(results, path)

# ============================================================
# GPU worker
# ============================================================

def gpu_worker(
    gpu_id: int,
    model_path: str,
    tokenizer_path: str,            # Fix 6: always the stable SFT root, not checkpoint dir
    sample_slice: List[dict],       # list of (original_idx, sample) tuples
    partial_file: str,
    score_mode: str,
    title_batch_size: int,
    result_queue: mp.Queue,
):
    """
    Runs in a separate process. Evaluates sample_slice on gpu_id.
    Saves results incrementally to partial_file after every sample.
    On restart, skips samples already present in partial_file.

    Fix 1+4: Puts only a small status signal into result_queue:
      - (gpu_id, "ok")               on success
      - (gpu_id, "error", message)   on failure
    Parent reloads the actual results from partial_file on disk —
    nothing large is sent through the queue.
    """
    # Pin this process to one GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    try:
        # Load existing partial results for crash recovery
        partial_results: Dict[int, dict] = load_partial(partial_file)
        already_done: Set[int] = set(partial_results.keys())

        remaining = [(orig_idx, s) for orig_idx, s in sample_slice
                     if orig_idx not in already_done]

        if remaining:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
            ).cuda().eval()

            # Fix 6: load tokenizer from stable SFT root —
            # DPO checkpoints frequently omit tokenizer files
            tok = AutoTokenizer.from_pretrained(tokenizer_path)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            desc = f"GPU {gpu_id} | {os.path.basename(model_path)}"
            for orig_idx, s in tqdm(remaining, desc=desc):
                scores = score_candidates_kv(
                    model,
                    tok,
                    s["input_text"],
                    s["candidate_titles"],
                    title_batch_size=title_batch_size,
                    score_mode=score_mode,
                )
                partial_results[orig_idx] = {
                    "candidate_idxes": s["candidate_idxes"],
                    "scores": scores,
                    "pos_idxes": s["pos_idxes"],
                }
                # Incremental save after every sample
                save_partial(partial_results, partial_file)

            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

        # Fix 4: send only a tiny status signal — no bulk data over the queue
        result_queue.put((gpu_id, "ok"))

    except Exception as e:
        result_queue.put((gpu_id, "error", str(e)))

# ============================================================
# Evaluate one checkpoint across all GPUs
# ============================================================

def evaluate_checkpoint_multi_gpu(
    model_path: str,
    tokenizer_path: str,
    eval_samples: List[dict],
    partial_dir: str,
    step: int,
    *,
    num_gpus: int,
    score_mode: str,
    title_batch_size: int,
    worker_timeout: int = 7200,     # seconds to wait per worker before declaring it dead
) -> List[dict]:
    """
    Splits eval_samples across num_gpus workers.
    Each worker saves incremental partial results to disk.

    Fix 1: Collects only a small status signal per worker with a timeout.
           Checks exit codes after joining. Raises RuntimeError on any failure
           so the polling loop can log and continue rather than hang forever.
    Fix 4: Parent reloads results from partial files on disk after all workers
           finish — avoids large IPC serialization through the queue.
    """
    os.makedirs(partial_dir, exist_ok=True)

    # Assign original indices so we can reorder after collection
    indexed_samples = list(enumerate(eval_samples))

    # Round-robin split across GPUs
    slices: List[List] = [[] for _ in range(num_gpus)]
    for i, item in enumerate(indexed_samples):
        slices[i % num_gpus].append(item)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    processes = []
    for gpu_id in range(num_gpus):
        p_file = partial_path(partial_dir, step, gpu_id)
        p = ctx.Process(
            target=gpu_worker,
            args=(
                gpu_id,
                model_path,
                tokenizer_path,
                slices[gpu_id],
                p_file,
                score_mode,
                title_batch_size,
                result_queue,
            ),
        )
        p.start()
        processes.append(p)

    # Fix 1: collect status signals with timeout — never block forever.
    # Each message is tiny: (gpu_id, "ok") or (gpu_id, "error", msg).
    failed = []
    for _ in range(num_gpus):
        try:
            msg = result_queue.get(timeout=worker_timeout)
        except Exception:
            # Timeout expired — figure out which workers are dead
            dead_pids = [p.pid for p in processes if not p.is_alive()]
            failed.append(
                f"Timeout ({worker_timeout}s) waiting for a worker. "
                f"Dead PIDs: {dead_pids}"
            )
            break

        if msg[1] == "error":
            failed.append(f"GPU {msg[0]} worker raised: {msg[2]}")
        else:
            print(f"[status] GPU {msg[0]} finished OK")

    # Always join all processes to avoid zombies; terminate stragglers
    for p in processes:
        p.join(timeout=30)
        if p.is_alive():
            print(f"[warning] PID {p.pid} still alive after join — terminating")
            p.terminate()
            p.join()
        # Fix 1: non-zero exit code also counts as a failure
        if p.exitcode not in (0, None):
            failed.append(f"PID {p.pid} exited with code {p.exitcode}")

    if failed:
        raise RuntimeError(
            f"evaluate_checkpoint_multi_gpu failed for step={step}:\n" +
            "\n".join(failed)
        )

    # Fix 4: reload results from partial files on disk — no large queue transfer
    all_results: Dict[int, dict] = {}
    for gpu_id in range(num_gpus):
        p_file = partial_path(partial_dir, step, gpu_id)
        partial = load_partial(p_file)
        all_results.update(partial)
        print(f"[merged] GPU {gpu_id} — {len(partial)} samples reloaded from disk")

    # Reconstruct ordered list by original sample index
    ordered = [all_results[i] for i in range(len(eval_samples))]

    # Clean up partial files now that merge is complete
    for gpu_id in range(num_gpus):
        p_file = partial_path(partial_dir, step, gpu_id)
        if os.path.isfile(p_file):
            os.remove(p_file)

    return ordered

# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--sft-model-root", type=str, required=True)
    parser.add_argument("--dpo-model-root", type=str, required=True)
    parser.add_argument("--validation-dir", type=str,
                        default="../processed_datasets/sft_dataset/validation_with_neg")
    parser.add_argument("--catalog-path", type=str, required=True)
    parser.add_argument("--score-mode", choices=["mean", "sum"], default="mean")
    parser.add_argument("--title-batch-size", type=int, default=256)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--num-gpus", type=int, default=1,
                        help="Number of GPUs to use for parallel evaluation")
    parser.add_argument("--worker-timeout", type=int, default=7200,
                        help="Seconds to wait for each worker before declaring failure")
    parser.add_argument("--stop-step", type=int, default=1650,
                    help="Stop watching once this checkpoint step has been evaluated")
    args = parser.parse_args()

    # Directory for partial/incremental save files
    partial_dir = os.path.join(args.dpo_model_root, "eval_partials")

    out_path = os.path.join(
        args.dpo_model_root,
        f"{sanitize(args.model_name)}_{args.score_mode}.pkl",
    )

    # Fix 6: tokenizer always loaded from stable SFT root.
    # DPO checkpoint dirs frequently omit tokenizer files.
    tokenizer_path = args.sft_model_root

    # ---- resume if exists ----
    llm_outputs: Dict[int, list] = {}
    if os.path.isfile(out_path):
        with open(out_path, "rb") as f:
            llm_outputs = pickle.load(f)
    
    # If the stop checkpoint is already in the saved pkl, exit immediately.
    if args.stop_step in llm_outputs:
        print(f"[info] stop-step={args.stop_step} already evaluated in {out_path}. Exiting.")
        return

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

    print(f"[info] {len(eval_samples)} eval samples | {args.num_gpus} GPU(s) | "
          f"tokenizer from: {tokenizer_path}")

    # ---- evaluate SFT (step 0) ----
    if 0 not in llm_outputs:
        print("[info] Evaluating SFT model (step 0)...")
        llm_outputs[0] = evaluate_checkpoint_multi_gpu(
            args.sft_model_root,
            tokenizer_path,
            eval_samples,
            partial_dir,
            step=0,
            num_gpus=args.num_gpus,
            score_mode=args.score_mode,
            title_batch_size=args.title_batch_size,
            worker_timeout=args.worker_timeout,
        )
        atomic_pickle_dump(llm_outputs, out_path)
        print(f"[saved] step=0 → {out_path}")

    # ---- watch DPO checkpoints ----
    evaluated = set(llm_outputs.keys())

    while True:
        for step, ckpt_path in list_checkpoint_dirs(args.dpo_model_root):
            if step in evaluated:
                continue
            if not is_checkpoint_ready(ckpt_path):
                continue

            print(f"[info] Evaluating checkpoint step={step} at {ckpt_path}")
            try:
                llm_outputs[step] = evaluate_checkpoint_multi_gpu(
                    ckpt_path,
                    tokenizer_path,
                    eval_samples,
                    partial_dir,
                    step=step,
                    num_gpus=args.num_gpus,
                    score_mode=args.score_mode,
                    title_batch_size=args.title_batch_size,
                    worker_timeout=args.worker_timeout,
                )
            except RuntimeError as e:
                # Fix 1: don't crash the whole watcher on one bad checkpoint —
                # log the error and let the polling loop retry on the next pass
                print(f"[error] step={step} failed — will retry next poll.\n{e}")
                continue

            evaluated.add(step)
            atomic_pickle_dump(llm_outputs, out_path)
            print(f"[saved] step={step} → {out_path}")

            if step == args.stop_step:
                print(f"[info] stop-step={args.stop_step} reached. Exiting.")
                return

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()