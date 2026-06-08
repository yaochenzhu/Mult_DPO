import os, hashlib

def _stable_wandb_run_id(output_dir, model_name, checkpoint, seed):
    """
    Persist a deterministic run id under output_dir so restarts reuse it.
    """
    rid_file = os.path.join(output_dir, ".wandb_run_id")
    if os.path.exists(rid_file):
        with open(rid_file, "r") as f:
            return f.read().strip()

    raw = f"{os.path.abspath(output_dir)}|{model_name}|sft{checkpoint}|seed{seed}"
    rid = hashlib.sha1(raw.encode()).hexdigest()[:16]
    os.makedirs(output_dir, exist_ok=True)
    with open(rid_file, "w") as f:
        f.write(rid)
    return rid