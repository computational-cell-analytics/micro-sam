"""Plots for Extended Data Figure 4 of the micro-sam2 paper: neurite segmentation for connectomics.

The automatic segmentation of micro-sam2 (size L, library defaults) on test blocks of two connectomics datasets, four
blocks each: MICrONS (EM, 256 x 1024 x 1024 voxels) and LICONN (expansion light microscopy, 64 x 1024 x 1024 voxels).
- panels a (MICrONS) and b (LICONN): a section, its segmentation, the segments of 30 of the longest neurites in 3d (for
  each neurite of the ground truth the segment with the largest overlap), and two single neurites of the 30 longest, in
  the shape of the ground truth and with their normalized ERL: the best one, and as a typical one the neurite with the
  largest extent in the middle third by normalized ERL. Each segment has its own color, the longest one is
  blue. Pieces of a segment below 3000 voxels have the color of the closest larger piece. A segment that
  counts as a merge is black.
- panel c: the normalized expected run length (nERL) with a tolerance of 500 nm: the ERL of each block over the ERL of
  a perfect segmentation of this block, which is limited by the size of the block. 1 is a perfect segmentation.
- panel d: the variation of information (VI), split against merge errors.
- panel e: the CREMI score, without the voxels that have no ground truth.
The points are the test blocks and the lines their mean.

The scores are copies of the tables of 'evaluate_erl.py' and 'evaluate_test.py' in
'scripts/user_study/v2/connectomics', and the 3d images are the renders of 'render_neurons.py' and
'render_neurite_segments.py' in the same folder.
All panels together are saved as 'extended_data_4' in 'figures/final'. The figure is 180 mm wide, the largest width of
an Extended Data figure, and its scale bars are below the images, so that no text is on an image.

Usage:

    python plot_extended_data4.py
"""

import os
import json

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import plots_for_figure2 as fig2
from plot_extended_data6 import RESULTS, add_legend, set_plot_style
from plot_style import METHOD_COLORS, TEXT_COLOR

COMBINED_NAME = "extended_data_4"
TABLES = os.path.join(RESULTS, "connectomics")
DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/connectomics_user_study_test"
SEGMENTATIONS = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/connectomics_user_study/hiera_u_hvit_l_cells"
SETTING = "defaults"
N_BLOCKS = 4

# The example of each dataset: block, section, start of the crop in y and x, its size in pixels, the pixel size in nm.
EXAMPLES = {
    "microns": ("microns_column_l23_a_test", 128, 256, 256, 700, 8),
    "liconn": ("liconn_y2745_x396_test", 32, 100, 324, 700, 18),
}
NAMES = {"microns": "MICrONS", "liconn": "LICONN"}
TITLES = {"microns": "MICrONS (EM)", "liconn": "LICONN (expansion light microscopy)"}
MAIN_COLOR = METHOD_COLORS["micro-sam2"]
METHOD_NAME = "μSAM2"  # the name of micro-sam2 in the figures, with the Greek letter as in the other figures
MARKERS = {"microns": "o", "liconn": "^"}
OVERLAY_ALPHA = 0.55

# The layout, in inches.
EXTENDED_DATA_WIDTH = 180 / 25.4
SECTION_W, IMAGE_GAP, RENDER_GAP, NEURITE_W = 1.7, 0.05, 0.1, 1.85
TITLE_H, ROW_GAP, PLOT_H, AXIS_H, AXIS_W = 0.32, 0.05, 1.45, 0.38, 0.48
# The room below the images for their scale bar, and the height of a scale bar: 1 pt.
SCALE_H, SCALE_BAR_H = 0.13, 1 / 72


def load_sections(dataset):
    """The raw data of the example section, and the overlay of the segmentation with a random color per segment."""
    block, z, y, x, size, _ = EXAMPLES[dataset]
    crop = np.s_[z, y:y + size, x:x + size]
    with h5py.File(os.path.join(DATA_ROOT, f"{block}.h5"), "r") as f:
        raw = f["raw"][crop]
    with h5py.File(os.path.join(SEGMENTATIONS, "test", f"{block}_{SETTING}.h5"), "r") as f:
        segments, index = np.unique(f["segmentation"][crop], return_inverse=True)
    colors = np.random.default_rng(1).uniform(0.2, 1, (len(segments), 3))
    alpha = np.where(segments == 0, 0, OVERLAY_ALPHA)
    return raw, np.column_stack([colors, alpha])[index.ravel()].reshape(raw.shape + (4,))


def load_render(dataset):
    """The render of the segmentation, without the white border."""
    path = os.path.join(SEGMENTATIONS, "figures", f"render_{EXAMPLES[dataset][0]}_library.png")
    return cut_border(plt.imread(path)[..., :3])


def cut_border(image):
    """Cut the white border of an image."""
    drawn = np.any(image < 0.98, axis=-1)
    rows, columns = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
    return image[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def load_neurites(dataset):
    """The renders of the single neurites, with their names, and the size of a pixel in um."""
    root, block = os.path.join(SEGMENTATIONS, "figures", "neurite_segments"), EXAMPLES[dataset][0]
    with open(os.path.join(root, f"{block}.json")) as f:
        info = json.load(f)
    images = [
        cut_border(plt.imread(os.path.join(root, f"{block}_{i}.png"))[..., :3]) for i in range(len(info["neurites"]))
    ]
    names = [f"{neurite['name'].capitalize()}, nERL {neurite['nerl']:.2f}" for neurite in info["neurites"]]
    return images, names, info["um_per_pixel"]


def load_scores(dataset):
    """The scores of the test blocks of a dataset, as one table."""
    erl = pd.read_csv(os.path.join(TABLES, "erl_scores.csv"))
    erl = erl[(erl["group"] == f"{dataset} test") & (erl["setting"] == SETTING)]
    scores = pd.read_csv(os.path.join(TABLES, "segmentation_scores.csv"))
    scores = scores[(scores["dataset"] == dataset) & (scores["setting"] == SETTING)]
    scores = erl.merge(scores, on="block", validate="one_to_one")
    assert len(scores) == N_BLOCKS, f"{dataset}: {len(scores)} blocks"
    return scores


def draw_points(ax, x, values, color, marker, width=0.3):
    """Draw the value of each block and a line at the mean. Returns the mean."""
    offsets = np.linspace(-0.5, 0.5, len(values)) * width
    ax.scatter(
        x + offsets, values, s=16, color=color, marker=marker, edgecolors="white", linewidths=0.4, zorder=3
    )
    mean = np.mean(values)
    ax.plot([x - 0.75 * width, x + 0.75 * width], [mean, mean], color=TEXT_COLOR, linewidth=1, zorder=2)
    return mean


def plot_nerl(ax):
    """The normalized ERL: the ERL of each block over the one of a perfect segmentation of this block."""
    for k, dataset in enumerate(NAMES):
        values = load_scores(dataset)["nerl_tolerant"].to_numpy()
        mean = draw_points(ax, k, values, MAIN_COLOR, MARKERS[dataset])
        ax.text(
            k, values.max() + 0.04, f"{mean:.2f}", ha="center", va="bottom", fontsize=fig2.MAX_FONT_SIZE,
            color=TEXT_COLOR
        )
    ax.set_xticks(range(len(NAMES)), NAMES.values())
    ax.set(xlim=(-0.5, 1.5), ylim=(0, 1), yticks=(0, 0.2, 0.4, 0.6, 0.8, 1))
    ax.set_ylabel("Normalized ERL ↑")


def plot_vi(ax):
    """The split errors against the merge errors."""
    for dataset, name in NAMES.items():
        scores = load_scores(dataset)
        ax.scatter(
            scores["vi_split"], scores["vi_merge"], s=20, color=MAIN_COLOR, marker=MARKERS[dataset],
            edgecolors="white", linewidths=0.4, label=name
        )
    ax.set(xlim=(0, 3.2), ylim=(0, 0.6), xticks=(0, 1, 2, 3), yticks=(0, 0.2, 0.4, 0.6))
    ax.set_xlabel("VI split ↓")
    ax.set_ylabel("VI merge ↓")
    add_legend(
        ax, fontsize=fig2.MAX_FONT_SIZE, loc="upper left", handlelength=0.8, handletextpad=0.4, labelspacing=0.3,
        borderaxespad=0.6, scatteryoffsets=[0.5]
    )


def plot_cremi(ax):
    """The CREMI score."""
    for k, dataset in enumerate(NAMES):
        values = load_scores(dataset)["cremi"].to_numpy()
        mean = draw_points(ax, k, values, MAIN_COLOR, MARKERS[dataset])
        ax.text(
            k, values.max() + 0.06, f"{mean:.2f}", ha="center", va="bottom", fontsize=fig2.MAX_FONT_SIZE,
            color=TEXT_COLOR
        )
    ax.set_xticks(range(len(NAMES)), NAMES.values())
    ax.set(xlim=(-0.5, 1.5), ylim=(0, 1.5), yticks=(0, 0.5, 1, 1.5))
    ax.set_ylabel("CREMI score ↓")


def draw_neurites(axes, text, dataset, left, bottom, width):
    """The single neurites below each other, each with its own scale bar."""
    images, names, um_per_pixel = load_neurites(dataset)
    label_h = 0.17
    cell_h = SECTION_W / len(images)
    for i, (image, name) in enumerate(zip(images, names)):
        y = bottom + (len(images) - 1 - i) * cell_h
        text(left, y + cell_h - label_h + 0.03, name, ha="left")
        image_h = cell_h - label_h - 0.04
        inch_per_pixel = min(width / image.shape[1], image_h / image.shape[0])
        w, h = inch_per_pixel * image.shape[1], inch_per_pixel * image.shape[0]
        ax = axes(left + (width - w) / 2, y + (image_h - h) / 2, w, h)
        ax.imshow(image, interpolation="antialiased")
        ax.set_axis_off()
        bar = inch_per_pixel / um_per_pixel  # 1 um, in inches
        draw_box(axes, left + width - bar, y + cell_h - label_h + 0.07, bar, SCALE_BAR_H, TEXT_COLOR)
        text(left + width - bar - 0.04, y + cell_h - label_h + 0.03, "1 µm", ha="right")


def draw_box(axes, x, y, w, h, color):
    ax = axes(x, y, w, h)
    ax.set_facecolor(color)
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def plot_combined():
    """All panels in one figure. Returns the figure and its height in inches."""
    width = fig2.FIGURE_WIDTH
    height = 0.06 + 2 * (TITLE_H + SECTION_W + SCALE_H) + ROW_GAP + 0.25 + PLOT_H + AXIS_H
    fig = plt.figure(figsize=(width, height))

    def text(x, y, content, **kwargs):
        fig.text(x / width, y / height, content, **{
            "ha": "center", "va": "bottom", "fontsize": fig2.MAX_FONT_SIZE, "color": TEXT_COLOR, **kwargs
        })

    def letter(name, x, y):
        text(x, y, name, ha="left", va="top", fontsize=fig2.PANEL_LABEL_SIZE, fontweight="bold")

    def axes(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    top = height - 0.06
    left = 0.03
    for name, dataset in zip("ab", TITLES):
        letter(name, 0, top)
        text(0.16, top, TITLES[dataset], ha="left", va="top", fontweight="bold")
        y = top - TITLE_H - SECTION_W
        raw, segmentation = load_sections(dataset)
        size, pixel_nm = EXAMPLES[dataset][4:]
        for k, (title, overlay) in enumerate((("Raw", None), (METHOD_NAME, segmentation))):
            x = left + k * (SECTION_W + IMAGE_GAP)
            ax = axes(x, y, SECTION_W, SECTION_W)
            ax.imshow(raw, cmap="gray")
            if overlay is not None:
                ax.imshow(overlay, interpolation="nearest")
            ax.set_axis_off()
            text(x + SECTION_W / 2, y + SECTION_W + 0.03, title)
        # The scale bar of the sections, below the raw data.
        bar = 1000 / pixel_nm / size * SECTION_W
        draw_box(axes, left, y - 0.09, bar, SCALE_BAR_H, TEXT_COLOR)
        text(left + bar + 0.04, y - 0.09 + SCALE_BAR_H / 2, "1 µm", ha="left", va="center")
        x = left + 2 * SECTION_W + IMAGE_GAP + RENDER_GAP
        render_w = width - x - RENDER_GAP - NEURITE_W - 0.03
        ax = axes(x, y, render_w, SECTION_W)
        ax.imshow(load_render(dataset), interpolation="antialiased")
        ax.set_axis_off()
        x += render_w + RENDER_GAP
        draw_neurites(axes, text, dataset, x, y, NEURITE_W)
        top = y - SCALE_H - ROW_GAP

    y = AXIS_H
    gap = 0.15
    plot_w = (width - 2 * gap - 3 * AXIS_W - 0.05) / 3
    for k, plot in enumerate((plot_nerl, plot_vi, plot_cremi)):
        x = k * (AXIS_W + plot_w + gap)
        letter("cde"[k], x, y + PLOT_H + 0.1)
        plot(axes(x + AXIS_W, y, plot_w, PLOT_H))
    return fig, height


def main():
    set_plot_style()
    fig2.FIGURE_WIDTH = EXTENDED_DATA_WIDTH  # also the width that 'save_combined' cuts the figure to
    plt.rcParams.update({"xtick.labelsize": fig2.MAX_FONT_SIZE, "ytick.labelsize": fig2.MAX_FONT_SIZE})
    fig, height = plot_combined()
    fig2.save_combined(fig, 0, height - 0.06, name=COMBINED_NAME, dpi=fig2.IMAGE_DPI)


if __name__ == "__main__":
    main()
