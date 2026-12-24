"""Plots for Extended Data Figure 5 of the micro-sam2 paper: two use-cases with a classification of the segmented cells.

The panels are those of the template of the figure ('ext5.svg'), in another order.
- a: the heart tissue of the Gruen lab (sample 14611): the image, the instance segmentation, the classification and
  the length of the cardiomyocytes. The image is the render of 'user_study/v2/gruen_lab/plot_for_usecase.py --tall',
  copied to 'figures/extendeddata5/heart_render'.
- b: the share of the tissue volume and of the segmented cell volume per class, for the four samples of the heart.
- c: the Ki-67 index from the classifier over the one in the pathology report, one point per slide.
- d: the Ki-67 index in histopathology (HistAI, case_13673). micro-sam2 segments the nuclei, and a classifier assigns
  each of them to the positive tumor nuclei, the negative tumor nuclei or the other cells. The whole specimen lies at
  the bottom, with an enlarged part of it above and a crop of that part with the outlines of the nuclei on the right.

The tables are in 'hiera_u/user_study', in 'histopathology' and 'heart-tissue'. The image and the instances of the
specimen are read from the OME-Zarr that Figure 1 uses too. Its instances are the same as in
'case_13673_specimen_instances.ome.tif', but its classes are older, so they are not used here.

Panel c shows the slides of the pooled set, the primary result: the main and the extended set, without the five hard
slides and the slide without a value in the report.

The quantitative panels are saved on their own in 'figures/extendeddata5', and all panels together as
'extended_data_5' in 'figures/final'.

Usage:

    python plot_extended_data5.py
    python plot_extended_data5.py --only extended_data_5
"""

import os
import json
import argparse

import cv2
import zarr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps
from PIL import Image
from scipy import ndimage
from skimage.segmentation import find_boundaries

import plot_extended_data6 as ed6
import plots_for_figure1 as fig1
import plots_for_figure2 as fig2
from plot_style import METHOD_COLORS, TEXT_COLOR

OUTPUT_DIR = os.path.join(ed6.ROOT, "figures", "extendeddata5")
COMBINED_NAME = "extended_data_5"
HISTOPATHOLOGY = os.path.join(ed6.RESULTS, "histopathology")
OBJECTS_CSV = os.path.join(HISTOPATHOLOGY, "case_13673_specimen_objects.csv")
AGREEMENT_CSV = os.path.join(HISTOPATHOLOGY, "own_call_icc_spearman.csv")
SLIDES_CSV = os.path.join(HISTOPATHOLOGY, "own_call_per_case_own_only.csv")
HEART = os.path.join(ed6.RESULTS, "heart-tissue")
HEART_RENDER = os.path.join(OUTPUT_DIR, "heart_render", "14611_pyramid_tall")

# The classes of the nuclei as class id -> (name, rgb), with the colors of Figure 1.
NUCLEUS_CLASSES = {
    k: (name, rgb) for k, (name, (_, rgb)) in enumerate(
        zip(("Positive tumor nucleus", "Negative tumor nucleus", "Other cell"), fig1.HISTAI_CLASSES), start=1
    )
}
# The two windows of the template as (x, y, width, height), in full resolution pixels of the turned specimen.
PART, CROP = (6877, 1500, 6000, 3200), (8509, 3077, 600, 600)
# The pyramid levels of the whole specimen and of the part, and the zoom of the crop.
SPECIMEN_LEVEL, PART_LEVEL, CROP_ZOOM = 3, 1, 3
# The width of the outlines of the nuclei, in pixels of the enlarged crop.
OUTLINE_PX = 7

# The sets of slides as name in the table -> (name in the plot, color).
SLIDE_SETS = {"extended": ("Extended set", METHOD_COLORS["micro-sam2"]), "main": ("Main set", "#C2557F")}
POOLED = "pooled set (main + extended), primary result"

# The colors of the classes in the render of the heart tissue, and of the tissue without a segmented cell.
HEART_CLASSES = {1: ("Cardiomyocytes", "#ff8f6b"), 2: ("Non-cardiomyocytes", "#4d96ff")}
# The names of the samples in the plot. Panel a shows the sample 14611.
HEART_VOLUMES = {"14604": "Volume 1", "14606": "Volume 2", "14607": "Volume 3", "14611": "Volume 4"}
REST_NAME, REST_COLOR = "Not segmented", "#dddcd8"
# The part of the render that is shown, as left, top, right and bottom, in its pixels.
HEART_BOX = (405, 590, 2194, 3308)
# The names of the layers of the render, from the top. They stand along the left edge of their layer. The edge of the
# uppermost layer goes from the first to the second point (x, y), in the pixels of the shown part.
LAYER_NAMES = ("Cardiomyocyte length", "Cell classification", "Instance segmentation", "Fluorescence image")
LAYER_EDGE, LAYER_NAME_GAP = ((90, 456), (590, 130)), 0.05
# The cardiomyocyte share of the heart volume (Zhou & Pu 2016, Circ Res), and of the cell volume, which follows from
# the volume fractions in the same source. See 'plot_for_usecase.py' for how.
REFERENCE_RANGES = {"tissue": (70, 85), "cells": (91, 95)}

# The resolution of the images. The pdf converter rejects images above 10 MB, so a large image is drawn as tiles of at
# most this size in pixels, with an overlap that hides the seams.
IMAGE_DPI, TILE_PX, TILE_OVERLAP = 850, 1600, 4
# The layout of the figure, in inches.
LEFT, ROW_GAP, AXIS_H = 0.14, 0.3, 0.36
PART_W, CROP_W, SPECIMEN_GAP = 4.15, 2.62, 0.42
# The specimen lies on the ground: its width, its height and the shift of its upper edge to the right.
SPECIMEN_W, SPECIMEN_H, SPECIMEN_SHIFT = 3.85, 0.52, 0.52
# The column of the plots on the right, and the heights of its plots.
PLOTS_W, SCATTER_H, BARS_H = 2.7, 2.3, 0.72
# The room over the shares for their text, the gap between the shares and the agreement with the legend of the shares,
# and the room for the legend of the agreement.
SHARES_TOP, PLOTS_GAP, LEGEND_H = 0.16, 0.34, 0.14
# The color scale of the length, along the upper edge of the uppermost enlarged block: this edge as two points (x, y),
# in the pixels of the shown part, and the height of the scale and its gap to the edge, in inches.
BLOCK_EDGE, LENGTH_BAR_H, LENGTH_BAR_GAP = ((1230, 121), (1707, 192)), 0.07, 0.045
# The names of the classes over the enlarged block of the classification: the gap to its edge, the distance of the lines
# and the size of the squares, in inches. Two lines of the largest font do not fit between the blocks.
CLASS_GAP, CLASS_LINE, CLASS_SQUARE, CLASS_FONT_SIZE = 0.03, 0.09, 0.055, 6


def open_specimen():
    return zarr.open_group(zarr.storage.ZipStore(fig1.HISTAI, mode="r"), mode="r", zarr_format=2)


def load_window(name, level, window=None):
    """Load a window of the specimen, turned by 90 degrees so that it lies horizontally.

    Args:
        name: The array, 'image' or 'labels/instances'.
        level: The pyramid level.
        window: The window as (x, y, width, height), in full resolution pixels of the turned specimen.
    """
    group = open_specimen()
    full_h = group["0"].shape[1]
    array = group[f"{level}" if name == "image" else f"{name}/{level}"]
    if window is None:
        rows, columns = slice(None), slice(None)
    else:
        x, y, w, h = window
        # The x axis of the turned specimen is the reversed y axis of the slide, its y axis is the x axis of the slide.
        rows, columns = (
            slice(start // 2 ** level, stop // 2 ** level) for start, stop in ((full_h - x - w, full_h - x), (y, y + h))
        )
    data = np.moveaxis(array[:, rows, columns], 0, -1) if name == "image" else array[rows, columns]
    return np.ascontiguousarray(np.rot90(data, -1))


def load_crop():
    """The crop, with the outline of each nucleus in the color of its class."""
    objects = pd.read_csv(OBJECTS_CSV)
    lookup = np.zeros(objects["id"].max() + 1, "uint8")
    lookup[objects["id"]] = objects["class_own_call"].where(objects["in_tissue"], 0)
    size = CROP[2] * CROP_ZOOM
    image = np.asarray(Image.fromarray(load_window("image", 0, CROP)).resize((size, size), Image.BICUBIC)).copy()
    labels = load_window("labels/instances", 0, CROP)
    ids, instances = np.unique(labels, return_inverse=True)
    instances = fig1.enlarge_labels(instances.reshape(labels.shape), size)
    edges = ndimage.binary_dilation(find_boundaries(instances, mode="inner"), iterations=OUTLINE_PX) & (instances > 0)
    classes = np.where(edges, lookup[ids][instances], 0)
    for k, (_, rgb) in NUCLEUS_CLASSES.items():
        image[classes == k] = rgb
    return image


def lay_down(image):
    """Shear the specimen as if it lies on the ground. The outside of it is white."""
    h, w = image.shape[:2]
    scale = w / SPECIMEN_W
    size = (int(round((SPECIMEN_W + SPECIMEN_SHIFT) * scale)), int(round(SPECIMEN_H * scale)))
    shift = SPECIMEN_SHIFT * scale
    source, target = np.float32([[0, 0], [w, 0], [0, h]]), np.float32([[shift, 0], [shift + w, 0], [0, size[1]]])
    matrix = cv2.getAffineTransform(source, target)
    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_AREA, borderValue=(255, 255, 255))


def on_ground(x, y):
    """The position of a pixel of the turned specimen on the sheared one, in inches from its lower left corner."""
    full_w, full_h = open_specimen()["0"].shape[1:]
    x, y = x / full_w, y / full_h
    return SPECIMEN_W * x + SPECIMEN_SHIFT * (1 - y), SPECIMEN_H * (1 - y)


def plot_agreement(ax):
    """The Ki-67 index from the classifier over the one in the pathology report, with the agreement over all slides."""
    slides = pd.read_csv(SLIDES_CSV).dropna(subset="report")
    table = pd.read_csv(AGREEMENT_CSV)
    ax.plot([0, 100], [0, 100], color=TEXT_COLOR, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    for name, (label, color) in SLIDE_SETS.items():
        members = slides[slides["set"] == name]
        ax.scatter(
            members["report"], members["own"], s=10, color=color, alpha=0.8, edgecolors="white", linewidths=0.3,
            label=f"{label} ($\\it{{n}}$ = {len(members)})", zorder=2, clip_on=False
        )
    pooled = table[table["group"] == POOLED].set_index("statistic")
    icc, rho = (pooled.loc[name, ["value", "ci_low", "ci_high"]].astype(float) for name in ("ICC(A,1)", "Spearman"))
    ax.text(
        1.0, 0.03, f"$\\it{{n}}$ = {pooled['n'].iloc[0]}\n"
        f"ICC = {icc.iloc[0]:.2f} ({icc.iloc[1]:.2f}–{icc.iloc[2]:.2f})\n"
        f"Spearman $\\it{{ρ}}$ = {rho.iloc[0]:.2f} ({rho.iloc[1]:.2f}–{rho.iloc[2]:.2f})",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
    )
    ax.set(xlim=(0, 100), ylim=(0, 100), xticks=range(0, 101, 20), yticks=range(0, 101, 20))
    ax.set_xlabel("Ki-67 index in the pathology report [%]")
    ax.set_ylabel("Ki-67 index from the classifier [%]")
    ed6.add_legend(
        ax, fontsize=fig2.MAX_FONT_SIZE,
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2,
        handlelength=0.8, handletextpad=0.4, columnspacing=1.2, markerscale=1.4, scatteryoffsets=[0.5]
    )


def heart_shares(whole):
    """The share of each class in the volume of the tissue or of the segmented cells ('whole'), in percent."""
    cells = pd.read_csv(os.path.join(HEART, "cells.csv"), dtype={"sample": str})
    volumes = cells.groupby(["sample", "cls"])["voxels"].sum().unstack()
    if whole == "cells":
        return 100 * volumes.div(volumes.sum(axis=1), axis=0)
    tissue = pd.read_csv(os.path.join(HEART, "tissue.csv"), dtype={"sample": str}).set_index("sample")["tissue_voxels"]
    shares = 100 * volumes.div(tissue, axis=0)
    return shares.assign(rest=100 - shares.sum(axis=1))


def plot_shares(ax, whole):
    """The shares of the classes per sample as stacked bars, with the reference range of the cardiomyocytes."""
    shares = heart_shares(whole)
    colors = [color for _, color in HEART_CLASSES.values()] + [REST_COLOR]
    for row, values in enumerate(shares.to_numpy()):
        ax.barh(row, values, 0.68, left=np.cumsum(values) - values, color=colors[:len(values)], linewidth=0)
        ax.text(2, row, f"{values[0]:.0f}%", ha="left", va="center", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR)
    low, high = REFERENCE_RANGES[whole]
    ax.axvspan(low, high, color=TEXT_COLOR, alpha=0.16, linewidth=0)
    ax.text(
        100, 1.03, f"Reference range {low}–{high}%", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
        fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
    )
    ax.set_yticks(range(len(shares)), [HEART_VOLUMES[sample] for sample in shares.index])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 100), ylim=(len(shares) - 0.5, -0.5), xticks=range(0, 101, 20))
    ax.set_xlabel("Share of the tissue volume [%]" if whole == "tissue" else "Share of the segmented cell volume [%]")


# The quantitative panels, as name -> (function that draws into an axes, size in inches).
PLOTS = {
    "histopathology_agreement": (plot_agreement, (3.0, 3.1)),
    "heart_tissue_shares": (lambda ax: plot_shares(ax, "tissue"), (3.4, 1.5)),
    "heart_cell_shares": (lambda ax: plot_shares(ax, "cells"), (3.4, 1.5)),
}


def plot_combined():
    """All panels in one figure. Returns the figure and its height in inches."""
    width = fig2.FIGURE_WIDTH
    part_h = PART_W * PART[3] / PART[2]
    slide_h = part_h + SPECIMEN_GAP + SPECIMEN_H
    plots_h = SHARES_TOP + 2 * (BARS_H + AXIS_H) + 0.2 + PLOTS_GAP + SCATTER_H + AXIS_H + LEGEND_H
    height = 0.06 + plots_h + ROW_GAP + slide_h
    fig = plt.figure(figsize=(width, height))

    def letter(name, x, y):
        fig.text(
            x / width, y / height, name, ha="left", va="top", fontsize=fig2.PANEL_LABEL_SIZE, fontweight="bold",
            color=TEXT_COLOR
        )

    def line(points, **kwargs):
        x, y = np.array(points, float).T
        style = {"color": TEXT_COLOR, "linewidth": 0.7, **kwargs}
        fig.add_artist(plt.Line2D(x / width, y / height, **style))

    def add_axes(x, y, w, h, **kwargs):
        return fig.add_axes([x / width, y / height, w / width, h / height], **kwargs)

    def add_image(image, x, y, w, h, frame=True):
        ax = add_axes(x, y, w, h)
        image_h, image_w = image.shape[:2]
        for upper in range(0, image_h, TILE_PX):
            for left in range(0, image_w, TILE_PX):
                tile = image[upper:upper + TILE_PX + TILE_OVERLAP, left:left + TILE_PX + TILE_OVERLAP]
                extent = (left - 0.5, left + tile.shape[1] - 0.5, upper + tile.shape[0] - 0.5, upper - 0.5)
                ax.imshow(tile, aspect="auto", interpolation="antialiased", extent=extent)
        ax.set(xticks=[], yticks=[], xlim=(-0.5, image_w - 0.5), ylim=(image_h - 0.5, -0.5))
        for spine in ax.spines.values():
            spine.set(visible=frame, color=TEXT_COLOR, linewidth=0.7)
        return ax

    def scale_bar(ax, x, y, length_um, inches_per_px):
        """A scale bar with its text, with its lower left corner at (x, y) in inches."""
        w = length_um / fig1.HISTAI_UM * inches_per_px
        ax.plot(
            np.array([x + 0.05, x + 0.05 + w]) / width, np.full(2, y + 0.045) / height, transform=fig.transFigure,
            color=TEXT_COLOR, linewidth=1.5, solid_capstyle="butt", zorder=6, scalex=False, scaley=False
        )
        ax.text(
            (x + 0.05 + w / 2) / width, (y + 0.07) / height, f"{length_um} µm", transform=fig.transFigure, ha="center",
            va="bottom", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR, zorder=6
        )

    # The plots on the right: the shares of the heart tissue, and the agreement below them.
    row_top = height - 0.06
    plots_x = width - PLOTS_W - 0.13
    letter("b", plots_x - ed6.AXIS_W, row_top)
    y = row_top - SHARES_TOP
    for whole in ("tissue", "cells"):
        y -= BARS_H
        plot_shares(add_axes(plots_x, y, PLOTS_W, BARS_H), whole)
        y -= AXIS_H + (0.2 if whole == "tissue" else 0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [c for _, c in HEART_CLASSES.values()] + [REST_COLOR]]
    ed6.add_legend(
        fig, handles, [name for name, _ in HEART_CLASSES.values()] + [REST_NAME], ncols=3, fontsize=fig2.MAX_FONT_SIZE,
        loc="upper center", bbox_to_anchor=((plots_x + PLOTS_W / 2) / width, y / height), handlelength=0.9,
        handleheight=0.9, handletextpad=0.4, columnspacing=0.7
    )
    y -= PLOTS_GAP
    letter("c", plots_x - ed6.AXIS_W, y + 0.08)
    plot_agreement(add_axes(plots_x, y - SCATTER_H, PLOTS_W, SCATTER_H))

    # The heart tissue on the left, over the full height of the plots.
    heart_w = plots_x - ed6.AXIS_W - 0.05
    letter("a", 0, row_top)
    with Image.open(f"{HEART_RENDER}.png") as render:
        render = np.asarray(render.convert("RGB").crop(HEART_BOX))
    with open(f"{HEART_RENDER}.json") as f:
        info = json.load(f)
    render_w = min(heart_w - LEFT, plots_h * render.shape[1] / render.shape[0])
    render_h = render_w * render.shape[0] / render.shape[1]
    add_image(render, LEFT, row_top - render_h, render_w, render_h, frame=False)
    # The names of the layers, parallel to their left edges.
    unit = render_w / render.shape[1]
    (x0, y0), (x1, y1) = LAYER_EDGE
    angle = np.arctan2(y0 - y1, x1 - x0)
    layer_ys = [place[1] for place in info["layers"][::-1]]
    for name, layer_y in zip(LAYER_NAMES, layer_ys):
        name_x = LEFT + (x0 + x1) / 2 * unit - LAYER_NAME_GAP * np.sin(angle)
        name_y = row_top - ((y0 + y1) / 2 + layer_y - layer_ys[0]) * unit + LAYER_NAME_GAP * np.cos(angle)
        fig.text(
            name_x / width, name_y / height, name, ha="center", va="bottom", rotation=np.degrees(angle),
            rotation_mode="anchor", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
        )
    # The color scale of the length, from short on the left to long on the right. The legend of panel b has the colors
    # of the classes. The scale is cut out of a horizontal gradient, so that it is parallel to the edge of the block.
    (x0, y0), (x1, y1) = BLOCK_EDGE
    bar_w, drop = (x1 - x0) * unit, (y1 - y0) * unit
    bar = add_axes(LEFT + x0 * unit, row_top - y1 * unit + LENGTH_BAR_GAP, bar_w, drop + LENGTH_BAR_H)
    gradient = bar.imshow(
        np.linspace(0, 1, 256)[None], aspect="auto", cmap=colormaps["viridis"], extent=(0, 1, 0, 1)
    )
    low, high = LENGTH_BAR_H / (drop + LENGTH_BAR_H), drop / (drop + LENGTH_BAR_H)
    gradient.set_clip_path(plt.Polygon([(0, high), (1, 0), (1, low), (0, 1)], transform=bar.transAxes))
    bar.set_axis_off()
    # The ends of the scale have no numbers, since the voxel size of the data is not known.
    angle = -np.arctan2(drop, bar_w)
    bar_top = row_top - y0 * unit + LENGTH_BAR_GAP + LENGTH_BAR_H + 0.025
    for name, name_x, name_y, side in (
        ("Short", LEFT + x0 * unit, bar_top, "left"), ("Long", LEFT + x1 * unit, bar_top - drop, "right")
    ):
        fig.text(
            name_x / width, name_y / height, name, ha=side, va="baseline", rotation=np.degrees(angle),
            rotation_mode="anchor", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
        )
    # The names of the classes in two lines, parallel to the same edge of the block of the classification.
    along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    corner = np.array([LEFT + x0 * unit, row_top - (y0 + layer_ys[1] - layer_ys[0]) * unit])
    for k, (name, color) in enumerate(HEART_CLASSES.values()):
        start = corner + 0.02 * along + (CLASS_GAP + CLASS_LINE * (len(HEART_CLASSES) - 1 - k)) * across
        square = [start + CLASS_SQUARE * (i * along + j * across) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
        fig.add_artist(plt.Polygon(
            np.array(square) / (width, height), transform=fig.transFigure, facecolor=color, linewidth=0
        ))
        name_x, name_y = start + (CLASS_SQUARE + 0.03) * along
        fig.text(
            name_x / width, name_y / height, name, ha="left", va="baseline", rotation=np.degrees(angle),
            rotation_mode="anchor", fontsize=CLASS_FONT_SIZE, color=TEXT_COLOR
        )

    # The specimen: the part on top, the crop to its right, the whole specimen on the ground.
    top = slide_h
    letter("d", 0, top)
    x, y = LEFT, top - part_h
    ax = add_image(load_window("image", PART_LEVEL, PART), x, y, PART_W, part_h)
    unit = PART_W / PART[2]
    scale_bar(ax, x + 0.06, y + 0.06, 500, unit)
    box_x, box_y = x + (CROP[0] - PART[0]) * unit, top - (CROP[1] - PART[1] + CROP[3]) * unit
    box = CROP[2] * unit
    line([
        (box_x, box_y), (box_x + box, box_y), (box_x + box, box_y + box), (box_x, box_y + box), (box_x, box_y)
    ], linewidth=1.0)
    crop_x, crop_y = width - CROP_W, top - CROP_W
    dotted = {"linestyle": (0, (1.5, 1.5)), "linewidth": 0.8}
    line([(box_x + box, box_y + box), (crop_x, top)], **dotted)
    line([(box_x + box, box_y), (crop_x, crop_y)], **dotted)
    ax = add_image(load_crop(), crop_x, crop_y, CROP_W, CROP_W)
    # On the pale tissue between the nuclei, where the text is readable.
    scale_bar(ax, crop_x + 1.3, crop_y + 0.06, 50, CROP_W / CROP[2])

    ground_x, ground_y = 0.05, y - SPECIMEN_GAP - SPECIMEN_H
    add_image(
        lay_down(load_window("image", SPECIMEN_LEVEL)), ground_x, ground_y, SPECIMEN_W + SPECIMEN_SHIFT, SPECIMEN_H,
        frame=False
    )
    group_h, group_w = open_specimen()["0"].shape[1:]
    for (wx, wy, w, h), style in (
        ((0, 0, group_h, group_w), {"color": "#a5a5a5", "linewidth": 0.6}), (PART, {"linewidth": 1.0})
    ):
        corners = [on_ground(*c) for c in ((wx, wy), (wx + w, wy), (wx + w, wy + h), (wx, wy + h), (wx, wy))]
        corners = np.array(corners) + (ground_x, ground_y)
        line(corners, **style)
    line([(x, y), corners[0]], **dotted)
    line([(x + PART_W, y), corners[1]], **dotted)
    # The legend of the crop, in two lines below it.
    handles = [plt.Line2D([], [], color=np.array(rgb) / 255, linewidth=1.5) for _, rgb in NUCLEUS_CLASSES.values()]
    ed6.add_legend(
        fig, handles, [name for name, _ in NUCLEUS_CLASSES.values()], ncols=2, fontsize=fig2.MAX_FONT_SIZE,
        loc="upper center", bbox_to_anchor=((crop_x + CROP_W / 2) / width, (crop_y - 0.08) / height),
        handlelength=1.4, handletextpad=0.4, columnspacing=0.9
    )
    return fig, height


def main():
    names = list(PLOTS) + [COMBINED_NAME]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=names, default=names, help="Make only these plots.")
    args = parser.parse_args()
    ed6.set_plot_style()
    plt.rcParams.update({"xtick.labelsize": fig2.MAX_FONT_SIZE, "ytick.labelsize": fig2.MAX_FONT_SIZE})
    # Matplotlib would join the tiles of an image again.
    plt.rcParams["image.composite_image"] = False
    for name, (plot, size) in PLOTS.items():
        if name in args.only:
            fig, ax = plt.subplots(figsize=size, layout="constrained")
            plot(ax)
            ed6.save(fig, OUTPUT_DIR, name)
    if COMBINED_NAME in args.only:
        fig, height = plot_combined()
        fig2.save_combined(fig, 0, height - 0.06, name=COMBINED_NAME, dpi=IMAGE_DPI)


if __name__ == "__main__":
    main()
