"""Plot the comparison of the library defaults with the tuned post-processing on the LICONN and MICrONS test blocks.

For each dataset it shows an example section, the expected run length (ERL), the VI split against the VI merge and the
share of the neurite length that is correct, split or merged. The points are the test blocks and the lines their mean.
The scores come from 'evaluate_test.py' and 'evaluate_erl.py'.
"""

import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/connectomics_user_study_test"
ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/connectomics_user_study/hiera_u_hvit_l_cells"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# The name, the color and the marker of each setting; the setting 'beta 0.4' has another key for each dataset.
SETTINGS = (
    ("Library defaults", "#257de0", "o", {"microns": "defaults", "liconn": "defaults"}),
    ("Tuned (β = 0.4)", "#f47230", "s", {"microns": "tuned", "liconn": "microns_tuned"}),
    ("Defaults + size filter", "#00b894", "^", {"microns": "defaults_filtered", "liconn": "defaults_filtered"}),
)
OUTCOMES = (("correct", "#c4c4c4"), ("split", "#f2a600"), ("merged", "#6a4ce2"))
# The example: block, section, start of the crop in y and x, size of the crop, pixel size in nm.
EXAMPLES = {
    "microns": ("microns_column_l23_b_test", 128, 256, 256, 512, 8),
    "liconn": ("liconn_y2745_x396_test", 32, 100, 500, 384, 18),
}
TITLES = {"microns": "MICrONS (EM)", "liconn": "LICONN (light microscopy)"}


def match_colors(labels, segmentation, rng):
    """Color the ground truth at random, and give each object the color of its best segment."""
    ids = np.unique(labels)
    colors = {i: np.append(rng.uniform(0.2, 1, 3), 0.6) for i in ids}
    colors[0] = np.zeros(4)
    if segmentation is None:
        table, image = colors, labels
    else:
        image, table = segmentation, {i: np.append(rng.uniform(0.2, 1, 3), 0.6) for i in np.unique(segmentation)}
        for i in ids[ids != 0]:
            segments, counts = np.unique(segmentation[labels == i], return_counts=True)
            table[segments[np.argmax(counts)]] = colors[i]
    keys, inverse = np.unique(image, return_inverse=True)
    return np.array([table[k] for k in keys])[inverse.ravel()].reshape(image.shape + (4,))


def plot_example(axes, dataset):
    block, z, y, x, size, pixel_nm = EXAMPLES[dataset]
    crop = np.s_[z, y:y + size, x:x + size]
    with h5py.File(os.path.join(DATA_ROOT, f"{block}.h5"), "r") as f:
        raw, labels = f["raw"][crop], f["labels/neurons"][crop]
    images = [("Raw", None), ("Ground truth", match_colors(labels, None, np.random.default_rng(1)))]
    for name, _, _, keys in SETTINGS[:2]:
        with h5py.File(os.path.join(ROOT, "test", f"{block}_{keys[dataset]}.h5"), "r") as f:
            segmentation = f["segmentation"][crop]
        images.append((name, match_colors(labels, segmentation, np.random.default_rng(1))))
    for ax, (title, overlay) in zip(axes, images):
        ax.imshow(raw, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay, interpolation="nearest")
        ax.set_axis_off()
        if dataset == "microns":
            ax.set_title(title, fontsize=12, color=INK)
    length = 1000 / pixel_nm
    axes[0].plot([size * 0.05, size * 0.05 + length], [size * 0.94] * 2, color="white", lw=4, solid_capstyle="butt")
    axes[0].text(size * 0.05, size * 0.91, "1 µm", color="white", fontsize=11)
    axes[0].text(-0.06, 0.5, TITLES[dataset], transform=axes[0].transAxes, rotation=90, va="center", ha="right",
                 fontsize=13, fontweight="bold", color=INK)


def style(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    erl = pd.read_csv(os.path.join(ROOT, "erl", "results.csv"))
    vi = pd.read_csv(os.path.join(ROOT, "test", "results.csv"))
    fig = plt.figure(figsize=(25, 7.6), facecolor="white")
    images = fig.add_gridspec(2, 4, wspace=0.03, hspace=0.05, left=0.025, right=0.54, top=0.87, bottom=0.07)
    grid = fig.add_gridspec(2, 3, width_ratios=(0.95, 0.9, 1.1), wspace=0.36, hspace=0.27, left=0.58, right=0.985,
                            top=0.87, bottom=0.08)
    for row, dataset in enumerate(("microns", "liconn")):
        plot_example([fig.add_subplot(images[row, i]) for i in range(4)], dataset)
        ax_erl, ax_vi, ax_share = (fig.add_subplot(grid[row, i]) for i in range(3))
        for i, (name, color, marker, keys) in enumerate(SETTINGS):
            scores = erl[(erl.group == f"{dataset} test") & (erl.setting == keys[dataset])]
            errors = vi[(vi.dataset == dataset) & (vi.setting == keys[dataset])]
            assert len(scores) == len(errors) == 4
            values = scores.erl_tolerant.to_numpy() / 1000
            points = dict(color=color, marker=marker, s=70, edgecolor="white", linewidth=1.2, zorder=3)
            ax_erl.scatter(i + np.linspace(-0.15, 0.15, 4), values, **points)
            ax_erl.plot([i - 0.3, i + 0.3], [values.mean()] * 2, color=INK, lw=2, zorder=4)
            ax_erl.text(i + 0.33, values.mean(), f"{values.mean():.2f}", va="center", fontsize=11, color=INK)
            ax_vi.scatter(errors.vi_split, errors.vi_merge, label=name, **points)

            split, merged = scores.split_tolerant.mean(), scores.merged_tolerant.mean()
            left = scores.omitted_tolerant.mean()
            for (outcome, fill), share in zip(OUTCOMES, (1 - left - split - merged, split, merged)):
                ax_share.barh(i, share, left=left, height=0.5, color=fill, edgecolor="white", linewidth=2)
                if share > 0.08:
                    ax_share.text(left + share / 2, i, f"{share:.0%}", ha="center", va="center", fontsize=9.5,
                                  color="white" if outcome == "merged" else INK)
                left += share
        short = ("Defaults", "Tuned", "Defaults\n+ filter")
        ax_erl.set(xlim=(-0.5, 3.0), xticks=range(3), ylim=(0, None))
        ax_erl.set_xticklabels(short)
        ax_erl.set_ylabel("ERL (µm), higher is better", color=INK, fontsize=11)
        ax_vi.set(xlim=(0, 3.2 if dataset == "microns" else 2.2), ylim=(0, 0.75))
        ax_vi.set_ylabel("VI merge", color=INK, fontsize=11)
        ax_share.set(xlim=(0, 1), yticks=range(3), xticks=(0, 0.5, 1))
        ax_share.set_yticklabels(short)
        ax_share.set_xticklabels(("0%", "50%", "100%"))
        ax_share.invert_yaxis()
        style(ax_erl)
        style(ax_vi, "both")
        style(ax_share, "x")
        if row == 0:
            for ax, title in ((ax_erl, "Expected run length"), (ax_vi, "Split and merge errors"),
                              (ax_share, "Neurite length by outcome")):
                ax.set_title(title, fontsize=12, color=INK, pad=26 if ax is ax_share else 8)
            ax_share.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in OUTCOMES], [n for n, _ in OUTCOMES],
                            loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=10)
        else:
            ax_vi.set_xlabel("VI split (lower left is better)", color=INK, fontsize=11)
            ax_share.set_xlabel("Share of ground-truth neurite length", color=INK, fontsize=11)
    handles, names = ax_vi.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=3, frameon=False, fontsize=12)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    for extension in ("png", "pdf"):
        path = os.path.join(ROOT, "figures", f"defaults_vs_tuned_draft.{extension}")
        fig.savefig(path, dpi=110)
        print(path)


if __name__ == "__main__":
    main()
