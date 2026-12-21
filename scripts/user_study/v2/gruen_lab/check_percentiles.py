"""Check which lower and upper input percentiles work best, per channel, for the 3d setup of the full volumes.

The model is the one of segment_full_volumes.py: hvit_s_cells run A (all channels), 'finetuned_latest', AIS sparse
in 3d with whole-z tiling and the postprocessing parameters tuned for mSA. Every channel of every tile is normalized
on its own, per slice, to [0, 1] between its lower and upper percentile; the default is 2 / 98 (also the validation
normalization in training, which drew the lower percentile from [0, 5] for augmentation).

The search runs in two stages:
1. 'global': the same (lower, upper) pair for all channels, every pair of LOWER x UPPER.
2. 'channel': starting from the best global pair, the pair of one channel at a time is varied over LOWER x UPPER
   while the other channels keep the best global pair.
A setting is chosen by the mean mSA over the 4 training crops; the validation crop (14606_crop1) is reported as
well. The postprocessing parameters stay fixed (they were tuned with 2 / 98), which favors 2 / 98 slightly.
Results: 'EXPERIMENT_ROOT/percentile_check/results.csv' (one row per setting and crop) and 'best.json'.

Several jobs can run the check at the same time (e.g. 2 h jobs on different partitions): a setting is claimed with an
atomic mkdir of 'locks/<setting>' that holds the Slurm job id, the results are appended under a file lock, and a
job waits for the settings that other running jobs hold before it moves on to the next stage. A lock of a job that
is no longer running is taken over. Settings that are already in the table are not run again.
"""

import os
import json
import time
import fcntl
import hashlib
import argparse
import subprocess
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

import evaluate_gruen_lab as ev
from train_gruen_lab import EXPERIMENT_ROOT, CHANNEL_NAMES
from micro_sam.v2.util import get_sam2_model
from segment_full_volumes import MODEL_TYPE, CHANNELS, MODEL, EVAL_DIR, load_params, predict

LOWER = (0.0, 1.0, 2.0, 5.0)
UPPER = (95.0, 98.0, 99.0, 99.5, 100.0)
DEFAULT = (2.0, 98.0)


def segment_and_score(task):
    prediction, labels, params = task
    ev.configure(MODEL_TYPE, CHANNELS)
    segmentation = ev.segment(prediction, 3, "sparse", params)
    return (*ev.score(segmentation, labels), len(np.unique(segmentation)) - 1)


def evaluate(decoder, crops, device, pairs, params, stage, out_path, pool):
    """Score one per-channel setting on all crops and append the rows to the result table.

    The crops are predicted on the GPU one after the other and segmented in parallel on the CPUs.
    """
    predictions = [predict(decoder, raw, device, pairs) for _, _, raw, _ in crops]
    scores = pool.map(segment_and_score, [(p, c[3], params) for p, c in zip(predictions, crops)])
    rows = []
    for (name, split, _, _), (msa, sa50, n_objects) in zip(crops, scores):
        rows.append({"stage": stage, "setting": json.dumps(pairs), "crop": name, "split": split, "msa": msa,
                     "sa50": sa50, "n_objects": n_objects,
                     **{f"{c}_lower": p[0] for c, p in zip(CHANNEL_NAMES, pairs)},
                     **{f"{c}_upper": p[1] for c, p in zip(CHANNEL_NAMES, pairs)}})
    df = pd.DataFrame(rows)
    with open(f"{out_path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        df.to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
    train, val = df[df.split == "train"].msa.mean(), df[df.split == "val"].msa.mean()
    print(f"{stage} {pairs}: train mSA {train:.4f}, val mSA {val:.4f}", flush=True)
    return train


JOB = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")


def job_running(job):
    """Whether the Slurm job is still pending or running (a non-Slurm owner counts as running)."""
    if not job.isdigit():
        return True
    out = subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True).stdout
    return bool(out.strip())


def claim(lock_dir, key):
    """Claim a setting with an atomic mkdir; take over the lock of a job that is no longer running."""
    path = os.path.join(lock_dir, hashlib.md5(key.encode()).hexdigest())
    try:
        os.mkdir(path)
    except FileExistsError:
        try:
            with open(os.path.join(path, "owner")) as f:
                owner = f.read().strip()
        except FileNotFoundError:
            return None  # just created by another job
        if job_running(owner):
            return None
        os.rename(path, f"{path}.stale.{JOB}.{time.time():.0f}")
        return claim(lock_dir, key)
    with open(os.path.join(path, "owner"), "w") as f:
        f.write(JOB)
    return path


def read_done(out_path):
    """The mean training mSA of every setting in the result table."""
    if not os.path.exists(out_path):
        return {}
    old = pd.read_csv(out_path)
    return old[old.split == "train"].groupby("setting").msa.mean().to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default=os.path.join(EXPERIMENT_ROOT, "percentile_check"))
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "results.csv")

    ev.configure(MODEL_TYPE, CHANNELS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    crops = ev.load_crops(ev.default_dirs(MODEL_TYPE, CHANNELS)[0], CHANNELS)
    params = load_params("msa")
    interactive_path, decoder_path, _ = ev.get_weights(MODEL, os.path.join(EVAL_DIR, "weights"))
    model = get_sam2_model(model_type=ev.BACKBONE, input_type="images", device=device, checkpoint_path=interactive_path)
    decoder = ev.load_decoder(interactive_path, decoder_path, model, device)

    lock_dir = os.path.join(args.output_dir, "locks")
    os.makedirs(lock_dir, exist_ok=True)
    pool = get_context("spawn").Pool(len(crops))  # spawn: the parent holds CUDA

    def run_stage(settings, stage):
        """Score all settings of a stage, shared with the other running jobs; returns {setting key: train mSA}."""
        keys = [json.dumps(pairs) for pairs in settings]
        while True:
            done = read_done(out_path)
            missing = [(k, p) for k, p in zip(keys, settings) if k not in done]
            if not missing:
                return {k: done[k] for k in keys}
            ran = False
            for key, pairs in missing:
                if key in read_done(out_path):
                    continue
                lock = claim(lock_dir, key)
                if lock is None:
                    continue
                try:
                    if key not in read_done(out_path):
                        evaluate(decoder, crops, device, pairs, params, stage, out_path, pool)
                finally:
                    subprocess.run(["rm", "-rf", lock])
                ran = True
            if not ran:
                time.sleep(30)  # the missing settings are held by other running jobs

    n = len(CHANNEL_NAMES)
    # 2 / 98 first: it reproduces the evaluation (validation mSA 0.314) and checks the pipeline.
    pairs_global = sorted(([lo, up] for lo in LOWER for up in UPPER), key=lambda p: tuple(p) != DEFAULT)
    scores = run_stage([[p] * n for p in pairs_global], "global")
    best_global = max(pairs_global, key=lambda p: scores[json.dumps([p] * n)])
    best = [list(best_global)] * n
    for c in range(n):
        settings = []
        for lo in LOWER:
            for up in UPPER:
                pairs = [list(p) for p in best]
                pairs[c] = [lo, up]
                settings.append(pairs)
        channel_scores = run_stage(settings, f"channel_{CHANNEL_NAMES[c]}")
        best[c] = max(settings, key=lambda s: channel_scores[json.dumps(s)])[c]

    final = run_stage([best], "final")
    result = {"per_channel": dict(zip(CHANNEL_NAMES, best)), "best_global": list(best_global),
              "train_msa": final[json.dumps(best)],
              "train_msa_default": scores[json.dumps([list(DEFAULT)] * n)]}
    with open(os.path.join(args.output_dir, "best.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
