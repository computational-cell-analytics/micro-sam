"""Plot the full-volume segmentations of segment_full_volumes.py: the raw slice and the 'msa' and 'small' results.

Figures in 'EXPERIMENT_ROOT/figures':
- 'full_volumes_overview.png': the middle slice of every volume (raw, msa, small). The large volume (14611) is shown
  as its central 2304 x 2304 pixels, so all rows have the same scale.
- 'full_volumes_14611_whole.png': the whole middle slice of the large volume, downsampled, with the region of the
  first figure marked.
"""

import os
from glob import glob

import numpy as np
import tifffile
import matplotlib.pyplot as plt

from train_gruen_lab import DATA_ROOT, EXPERIMENT_ROOT
from plot_validation_examples import normalize, paint, show

SEG_DIR = os.path.join(EXPERIMENT_ROOT, "full_volumes")
SIZE = 2304


def load_slice(raw_path):
    """The middle slice of the raw volume as (C, Y, X) and of both segmentations."""
    name = os.path.splitext(os.path.basename(raw_path))[0]
    with tifffile.TiffFile(raw_path) as f:
        n_slices = f.series[0].shape[0]
    z = n_slices // 2
    raw = np.moveaxis(tifffile.imread(raw_path, key=z), -1, 0).astype("float32")  # one (Y, X, 3) page per slice
    segs = {s: tifffile.imread(os.path.join(SEG_DIR, f"{name}_{s}.tif"), key=z) for s in ("msa", "small")}
    return name, z, n_slices, raw, segs


def main():
    out_dir = os.path.join(EXPERIMENT_ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob(os.path.join(DATA_ROOT, "raw_full", "RGB_*.tif")))
    fig, axes = plt.subplots(len(paths), 3, figsize=(16.5, 5.7 * len(paths)))
    for row, raw_path in zip(axes, paths):
        name, z, n_slices, raw, segs = load_slice(raw_path)
        sample = name.split("_")[-2]
        h, w = raw.shape[1:]
        y0, x0 = (h - SIZE) // 2, (w - SIZE) // 2
        region = np.s_[y0:y0 + SIZE, x0:x0 + SIZE]
        extra = "" if (h, w) == (SIZE, SIZE) else f", central {SIZE} px of {h} x {w}"
        show(row[0], normalize(raw[(slice(None),) + region]), f"{sample} raw, z {z} of {n_slices}{extra}")
        for ax, setting in zip(row[1:], ("msa", "small")):
            seg = segs[setting]
            n = len(np.unique(seg[region])) - 1
            show(ax, paint(seg[region]), f"{sample} '{setting}' ({n} objects in view, "
                                         f"{len(np.unique(seg)) - 1} in slice)")
        if (h, w) != (SIZE, SIZE):
            whole = (name, z, raw, segs, region)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "full_volumes_overview.png"), dpi=90)
    plt.close(fig)
    print(os.path.join(out_dir, "full_volumes_overview.png"))

    # The whole slice of the large volume, downsampled by 4.
    name, z, raw, segs, region = whole
    step = 4
    fig, axes = plt.subplots(1, 3, figsize=(27, 9.5))
    show(axes[0], normalize(raw[:, ::step, ::step]), f"{name.split('_')[-2]} raw, whole slice z {z} (1/{step} scale)")
    for ax, setting in zip(axes[1:], ("msa", "small")):
        show(ax, paint(segs[setting][::step, ::step]), f"'{setting}' ({len(np.unique(segs[setting])) - 1} objects)")
    for ax in axes:
        ys, xs = region
        ax.add_patch(plt.Rectangle((xs.start / step, ys.start / step), SIZE / step, SIZE / step,
                                   fill=False, edgecolor="white", linewidth=2))
    fig.tight_layout()
    out_path = os.path.join(out_dir, "full_volumes_14611_whole.png")
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    print(out_path)


if __name__ == "__main__":
    main()
