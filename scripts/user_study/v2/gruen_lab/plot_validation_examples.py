"""Plot the validation crop with the ground truth and the segmentations of selected models and settings.

The segmentations are computed from the stored decoder predictions (evaluate_gruen_lab.py --predict_only) with the
tuned postprocessing parameters (tune_postprocessing.py), as summarize_validation.py scores them. Each panel shows
the raw slice (every channel normalized by its 2nd and 98th percentile, as the model input) with the object
outlines on top; the small ground truth cells (fewer than SMALL_VOLUME voxels) are marked in the ground truth panel.
The figures are written to 'EXPERIMENT_ROOT/figures'.
"""

import os
import json
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries

import evaluate_gruen_lab as ev
from train_gruen_lab import EXPERIMENT_ROOT
from summarize_validation import VAL_CROP, SMALL_VOLUME

# (title, evaluation folder, inference, model, ndim, parameter file or None for the default parameters)
SETTINGS = [
    ("Registry hvit_s_cells\n(default parameters)", "evaluation_hvit_s_cells", "tiled", "registry", 2, None),
    ("hvit_s run A, best mSA\n(2D, best checkpoint)", "evaluation_hvit_s_cells", "tiled", "finetuned_best", 2,
     "tuned_parameters_msa_finetuned_best_ais_sparse_2d.json"),
    ("hvit_s run A, small cells\n(2D, 384 px tiles)", "evaluation_hvit_s_cells", "tiled_t384", "finetuned_latest", 2,
     "tuned_parameters_tiled_t384_small_finetuned_latest_ais_sparse_2d.json"),
    ("hvit_s run A, best mSA\n(3D, whole-z tiling)", "evaluation_hvit_s_cells", "tiled_zall", "finetuned_latest", 3,
     "tuned_parameters_tiled_zall_msa_finetuned_latest_ais_sparse_3d.json"),
]


def normalize(raw):
    """Normalize every channel of a (C, Y, X) slice by its 2nd and 98th percentile to [0, 1], as (Y, X, C)."""
    lo, hi = np.percentile(raw, (2, 98), axis=(1, 2), keepdims=True)
    return np.clip((raw - lo) / np.maximum(hi - lo, 1e-6), 0, 1).transpose(1, 2, 0)


def paint(segmentation, seed=0):
    """Fill every object of the segmentation with a random color, on a black background, as (Y, X, 3)."""
    ids = np.unique(segmentation)
    colors = np.random.default_rng(seed).uniform(0.2, 1.0, size=(int(ids.max()) + 1, 3))
    colors[0] = 0
    painted = colors[segmentation]
    painted[find_boundaries(segmentation, mode="inner")] *= 0.5  # darker outlines separate touching objects
    return painted


def show(ax, image, title, marks=None):
    """Show an image with a title and optional circles at the marker positions."""
    ax.imshow(image)
    if marks is not None and len(marks):
        ax.scatter(marks[:, 1], marks[:, 0], s=80, facecolors="none", edgecolors="white", linewidths=1.5)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def segmentations(labels):
    """Compute the segmentation of every setting, scored like summarize_validation.py."""
    results = []
    for title, folder, inference, model, ndim, param_file in SETTINGS:
        model_type = "hvit_s_cells" if "hvit_s" in folder else "hvit_t_cells"
        channels = "membrane_nuclei" if folder.endswith("membrane_nuclei") else "all"
        ev.configure(model_type, channels)
        tag = "" if inference == "tiled" else f"_{inference}"
        path = os.path.join(EXPERIMENT_ROOT, folder, f"predictions{tag}", model, f"{VAL_CROP}_{ndim}d.h5")
        with h5py.File(path, "r") as f:
            prediction = f["prediction"][:].astype("float32")
        params = None
        if param_file is not None:
            with open(os.path.join(EXPERIMENT_ROOT, folder, param_file)) as f:
                params = json.load(f)[model][f"ais_sparse_{ndim}d"]
        segmentation = ev.segment(prediction, ndim, "sparse", params)
        msa, sa50 = (ev.score_slices if ndim == 2 else ev.score)(segmentation, labels)
        print(f"{title.replace(chr(10), ' ')}: mSA {msa:.3f}, SA50 {sa50:.3f}")
        results.append((f"{title}\nmSA {msa:.2f}, SA50 {sa50:.2f}", segmentation))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slices", type=int, nargs="+", default=None,
                        help="The z slices to plot. Default: the middle slice and the slice with most small cells.")
    args = parser.parse_args()

    with h5py.File(os.path.join(ev.default_dirs("hvit_s_cells", "all")[0], f"{VAL_CROP}.h5"), "r") as f:
        raw, labels = f["raw"][:].astype("float32"), f["labels"][:]
    ids, volumes = np.unique(labels, return_counts=True)
    small = ids[(ids != 0) & (volumes < SMALL_VOLUME)]
    n_small = [len(np.intersect1d(np.unique(labels[z]), small)) for z in range(labels.shape[0])]
    slices = args.slices or sorted({labels.shape[0] // 2, int(np.argmax(n_small))})

    results = segmentations(labels)
    out_dir = os.path.join(EXPERIMENT_ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    for z in slices:
        image = normalize(raw[:, z])
        marks = np.array([np.argwhere(labels[z] == i).mean(axis=0) for i in small if (labels[z] == i).any()])
        # One row per segmentation: the raw slice, the painted objects and the painted ground truth for comparison.
        # White circles mark the small ground truth cells in all panels.
        gt_title = f"Ground truth ({len(np.unique(labels[z])) - 1} objects)"
        gt_painted = paint(labels[z])
        fig, axes = plt.subplots(len(results), 3, figsize=(16.5, 5.9 * len(results)))
        for (title, segmentation), (ax_raw, ax_seg, ax_gt) in zip(results, axes):
            show(ax_raw, image, f"Raw, {VAL_CROP} z={z}", marks)
            n = len(np.unique(segmentation[z])) - 1
            show(ax_seg, paint(segmentation[z]), f"{title} ({n} objects)", marks)
            show(ax_gt, gt_painted, f"{gt_title}\nwhite circles: small cells", marks)
        fig.tight_layout()
        out_path = os.path.join(out_dir, f"validation_{VAL_CROP}_z{z:02d}.png")
        fig.savefig(out_path, dpi=110)
        plt.close(fig)
        print(out_path)


if __name__ == "__main__":
    main()
