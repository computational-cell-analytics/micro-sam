"""Score every tuned AIS setting on the validation crop, with the focus on the small cells.

For every 'tuned_parameters*.json' of the evaluation folders (evaluate_gruen_lab.py, tune_postprocessing.py) the
stored validation prediction is segmented with the tuned parameters and scored: mSA, SA50, the small cell score
(mean IoU of the small cells with their best matching object) and the number of small cells that are detected
(IoU > 0.5), per slice in 2d and as objects in 3d. The table is written to
'EXPERIMENT_ROOT/validation_summary.csv' and printed.
"""

import os
import json
import argparse
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd

import evaluate_gruen_lab as ev
from train_gruen_lab import EXPERIMENT_ROOT
from tune_postprocessing import small_cell_score

# The evaluation folders and the model family and channel set that they belong to.
FOLDERS = {
    "evaluation": ("hvit_t_cells", "all"),
    "evaluation_hvit_s_cells": ("hvit_s_cells", "all"),
    "evaluation_hvit_s_cells_membrane_nuclei": ("hvit_s_cells", "membrane_nuclei"),
}
VAL_CROP = "14606_crop1"
SMALL_VOLUME = 20000


def parse_name(path):
    """The inference mode and the objective of a parameter file."""
    name = os.path.basename(path)[len("tuned_parameters"):-len(".json")]
    inference = next((inf for inf in sorted(ev.INFERENCE, key=len, reverse=True) if name.startswith(f"_{inf}")),
                     "tiled")
    return inference, "small" if "small" in name else "msa"


def detected(segmentation, labels, ids):
    """The number of cells (of 'ids') whose best matching object has an IoU above 0.5, and the number of cells."""
    n, total = 0, 0
    for i in ids:
        mask = labels == i
        if not mask.any():
            continue
        total += 1
        candidates, overlaps = np.unique(segmentation[mask], return_counts=True)
        for c, o in zip(candidates, overlaps):
            if c and o / (mask.sum() + (segmentation == c).sum() - o) > 0.5:
                n += 1
                break
    return n, total


def score_entry(task):
    folder, path, inference, objective, model, method, params = task
    model_type, channels = FOLDERS[folder]
    ev.configure(model_type, channels)
    ndim = int(method[-2])
    tag = "" if inference == "tiled" else f"_{inference}"
    prediction_path = os.path.join(EXPERIMENT_ROOT, folder, f"predictions{tag}", model, f"{VAL_CROP}_{ndim}d.h5")
    if not os.path.exists(prediction_path):
        return None
    with h5py.File(prediction_path, "r") as f:
        prediction = f["prediction"][:].astype("float32")
    data_dir = ev.default_dirs(model_type, channels)[0]
    with h5py.File(os.path.join(data_dir, f"{VAL_CROP}.h5"), "r") as f:
        labels = f["labels"][:]
    ids, volumes = np.unique(labels, return_counts=True)
    small = ids[(ids != 0) & (volumes < SMALL_VOLUME)]

    segmentation = ev.segment(prediction, ndim, ev.AUTOMATIC_METHODS[method.rsplit("_", 1)[0]], params)
    msa, sa50 = (ev.score_slices if ndim == 2 else ev.score)(segmentation, labels)
    if ndim == 2:
        counts = [detected(segmentation[z], labels[z], small) for z in range(labels.shape[0])]
        n_small, n_total = sum(c[0] for c in counts), sum(c[1] for c in counts)
    else:
        n_small, n_total = detected(segmentation, labels, small)
    return {
        "model_type": model_type, "channels": channels, "model": model, "method": method, "inference": inference,
        "objective": objective, "msa": msa, "sa50": sa50,
        "small_score": small_cell_score(segmentation, labels, small, ndim),
        "small_detected": n_small, "small_total": n_total, "params": json.dumps(params), "file": path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_workers", type=int, default=os.cpu_count())
    parser.add_argument("--models", nargs="+", default=["finetuned_latest", "finetuned_best"])
    args = parser.parse_args()

    tasks = []
    for folder in FOLDERS:
        for path in sorted(glob(os.path.join(EXPERIMENT_ROOT, folder, "tuned_parameters*.json"))):
            inference, objective = parse_name(path)
            with open(path) as f:
                tuned = json.load(f)
            for model, methods in tuned.items():
                if model not in args.models:
                    continue
                for method, params in methods.items():
                    if method.startswith("ais_sparse"):
                        tasks.append((folder, path, inference, objective, model, method, params))
    print(f"Scoring {len(tasks)} settings.", flush=True)
    with Pool(args.n_workers) as pool:
        rows = [row for row in pool.map(score_entry, tasks, chunksize=1) if row is not None]
    table = pd.DataFrame(rows).sort_values(["method", "small_score"], ascending=[True, False])
    table.to_csv(os.path.join(EXPERIMENT_ROOT, "validation_summary.csv"), index=False)
    columns = ["model_type", "channels", "model", "method", "inference", "objective", "msa", "sa50", "small_score",
               "small_detected", "small_total"]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(table[columns].to_string(index=False))


if __name__ == "__main__":
    main()
