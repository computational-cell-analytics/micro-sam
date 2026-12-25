"""Extended Data Figure 3: the nuclei of a whole expanded Platynereis, and the MCF7 spheroids in LM.

The figure follows a drawing by Mostafa. All panels are made from our data here:
- a: all nuclei of the specimen, with the outline of the section of panel b.
- b: the nuclei of a longitudinal section, with the outlines of the blocks of panels c and d.
- c, d: the nuclei of the anterior and of the posterior block.
- e: all nuclei, colored by their volume.
- f: the nuclear volume over the distance from the anterior end, in the colors of e, with the median of each 10 µm.
- g: the histogram of the nuclear volumes, with their median and quartiles.
- h: the N/C volume ratio and the volumes of the cells of three spheroids, see 'plot_spheroids_lm.py'.

The nuclei are segmented with micro-sam2. The renders and the table of the nuclei are made by
'render_extended_data3.py'. All lengths are divided by the expansion factor of 10.
The combined figure is saved as 'extended_data_3' in 'figures/final'.

Usage:

    python plot_extended_data3.py
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import plots_for_figure2 as fig2
import plot_extended_data6 as ed6
import plot_spheroids_lm as spheroids
import render_extended_data3 as renders
from plots_for_figure2 import TEXT_COLOR

OUTPUT_DIR = os.path.join(ed6.ROOT, "figures", "extendeddata3")
COMBINED_NAME = "extended_data_3"
IMAGE_DPI, TILE_PX, TILE_OVERLAP = 850, 1600, 4

# The bins of the median over the distance, and the range and number of the bins of the histogram.
DISTANCE_BIN = 10
VOLUME_RANGE, N_VOLUME_BINS = (0.05, 1000), 45
MEDIAN_LINE = dict(color=TEXT_COLOR, linewidth=1.2)

# The layout, in the millimeters of the drawing: x, y (from the top), width and height of each panel.
DRAWING_W = 209.0
BOXES = {
    "a": (9.00, 6.50, 77.31, 116.00), "b": (108.00, 6.50, 40.95, 116.25), "c": (162.00, 6.50, 44.55, 58.83),
    "d": (162.00, 71.43, 44.55, 51.32), "e": (9.00, 128.50, 55.15, 84.33),
}
TITLES = {"b": "longitudinal section", "c": "anterior", "d": "posterior"}
# The scale bars: length in µm and the position of the left end in the drawing.
SCALE_BARS = {
    "a": (50, 13.68, 118.90), "b": (20, 110.00, 119.66), "c": (20, 192.68, 63.90), "d": (10, 163.68, 120.23),
    "e": (50, 12.00, 209.27),
}
COLOR_BAR = (74.0, 150.0, 2.6, 40.0)
SCATTER_BOX, HISTOGRAM_BOX = (105.0, 129.5, 99.5, 37.5), (105.0, 180.0, 99.5, 23.5)
# The two rows of the spheroids: the top and the height of their axes.
SPHEROIDS_LEFT, SPHEROIDS_GAP, SPHEROID_ROWS = 14.0, 5.5, ((219.5, 20.0), (250.5, 20.0))
HEIGHT = 279.5


def format_volume(value, _=None):
    return f"{value:g}"


def plot_position(ax):
    """The volume of each nucleus over its distance from the first nucleus along the body axis."""
    nuclei = renders.load_nuclei()
    distance, volume = nuclei["distance_um"].to_numpy(), nuclei["volume_um3"].to_numpy()
    # The colors are those of panel e, so that its nuclei can be found here.
    ax.scatter(distance, volume, s=2.2, c=renders.volume_colors(volume), alpha=0.85, linewidths=0, rasterized=True)
    bins = (distance // DISTANCE_BIN).astype(int)
    median = pd.Series(volume).groupby(bins).median()
    ax.plot((median.index + 0.5) * DISTANCE_BIN, median, **MEDIAN_LINE)
    ax.set_yscale("log")
    ax.set_xlim(0, 296)
    ax.set_ylim(0.05, 7000)
    ax.yaxis.set_major_locator(LogLocator(numticks=20))
    ax.set_yticks([0.1, 1, 10, 100, 1000])
    ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10), numticks=20))
    ax.yaxis.set_major_formatter(FuncFormatter(format_volume))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Distance from anterior end [µm]")
    ax.set_ylabel("Nuclear volume [µm³]")
    handles = [
        Line2D([], [], marker="o", markersize=3, linestyle="none", color=renders.volume_colors([55])[0]),
        Line2D([], [], **MEDIAN_LINE),
    ]
    ax.legend(handles, ["Individual nucleus", "Median"], loc="upper right", frameon=False, fontsize=fig2.MAX_FONT_SIZE)


def plot_volumes(ax):
    """The histogram of the nuclear volumes with their median, in the style of the histograms of panel h."""
    volume = renders.load_nuclei()["volume_um3"].to_numpy()
    bins = np.geomspace(*VOLUME_RANGE, N_VOLUME_BINS + 1)
    ax.hist(volume, bins=bins, color=ed6.BAR_COLOR, edgecolor=ed6.MAIN_COLOR, linewidth=0.6)
    median, (q25, q75) = np.median(volume), np.percentile(volume, [25, 75])
    ax.axvline(median, color=TEXT_COLOR, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(
        0.03, 0.97, f"median {median:.0f} µm³\n(quartiles {q25:.0f}–{q75:.0f} µm³)\n$\\it{{n}}$ = {len(volume):,}",
        transform=ax.transAxes, ha="left", va="top", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
    )
    ax.set_xscale("log")
    ax.set_xlim(*VOLUME_RANGE)
    ax.set_ylim(0, 1.1 * ax.get_ylim()[1])
    ax.set_yticks([0, 500, 1000, 1500])
    ax.xaxis.set_minor_locator(LogLocator(subs=range(2, 10), numticks=20))
    ax.set_xticks([0.1, 1, 10, 100, 1000])
    ax.xaxis.set_major_formatter(FuncFormatter(format_volume))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Nuclear volume [µm³]")
    ax.set_ylabel("Number of nuclei")


def draw_image(fig, image, box):
    """Draw an image as overlapping tiles, since the converter of the figure limits the size of an embedded image."""
    x, y, w, h = box
    height, width = image.shape[:2]
    for top in range(0, height, TILE_PX):
        for left in range(0, width, TILE_PX):
            tile = image[top:top + TILE_PX + TILE_OVERLAP, left:left + TILE_PX + TILE_OVERLAP]
            th, tw = tile.shape[:2]
            place = (x + left / width * w, y + top / height * h, tw / width * w, th / height * h)
            ax = fig.add_axes(to_figure(place))
            ax.imshow(tile, aspect="auto", interpolation="none")
            ax.set_axis_off()


def to_figure(box):
    """Convert a box of the drawing into the fractions of the figure."""
    x, y, w, h = box
    return x / DRAWING_W, 1 - (y + h) / HEIGHT, w / DRAWING_W, h / HEIGHT


def plot_combined():
    inch = fig2.FIGURE_WIDTH / DRAWING_W
    fig = plt.figure(figsize=(fig2.FIGURE_WIDTH, HEIGHT * inch))

    def at(x, y):
        return x / DRAWING_W, 1 - y / HEIGHT

    def text(x, y, content, **kwargs):
        style = {"color": TEXT_COLOR, "fontsize": fig2.MAX_FONT_SIZE, "va": "baseline", **kwargs}
        fig.text(*at(x, y), content, **style)

    def line(points, **kwargs):
        x, y = np.array([at(*point) for point in points]).T
        fig.add_artist(Line2D(x, y, **{"color": "#444444", "linewidth": 0.5, **kwargs}))

    def outline(name, points):
        """The outline of a cut in the panel 'name': a dark line on a white one."""
        x, y, w, h = BOXES[name]
        points = [at(x + u * w, y + v * h) for u, v in points]
        for color, width in (("white", 2.0), ("#262626", 0.9)):
            style = dict(edgecolor=color, linewidth=width, joinstyle="miter")
            fig.add_artist(Polygon(points, closed=True, fill=False, **style))

    with open(renders.VIEWS_JSON) as f:
        views = json.load(f)
    for name, box in BOXES.items():
        draw_image(fig, np.asarray(Image.open(renders.render_path(name)).convert("RGB")), box)
        if name in TITLES:
            x, y, w, h = box
            fig.add_artist(Rectangle(at(x, y + h), w / DRAWING_W, h / HEIGHT, fill=False, edgecolor="#333333", lw=0.6))
            text(x + w / 2, y - 0.9, TITLES[name], ha="center")
        length, x, y = SCALE_BARS[name]
        width = length * views[name]["um"] * box[2]
        fig.add_artist(Rectangle(at(x, y + 0.58), width / DRAWING_W, 0.58 / HEIGHT, color="#1a1a1a", lw=0))
        text(x + width / 2, y - 1.2, f"{length} µm", ha="center")
    outline("a", views["a"]["section"])
    outline("b", views["b"]["anterior"])
    outline("b", views["b"]["posterior"])
    # The lines from the outlines to the panels.
    for name, points, target in (("a", views["a"]["to_b"], "b"), ("b", views["b"]["to_c"], "c"),
                                 ("b", views["b"]["to_d"], "d")):
        x, y, w, h = BOXES[name]
        tx, ty, _, th = BOXES[target]
        for (u, v), corner in zip(points, (ty, ty + th)):
            line([(x + u * w, y + v * h), (tx, corner)])

    # The color bar of panel e: linear in the diameter of the nuclei, with arrows for the values out of its range.
    x, y, w, h = COLOR_BAR
    ax = fig.add_axes(to_figure(COLOR_BAR))
    limits = renders.volume_limits()
    ax.imshow(renders.scale_colors(np.linspace(1, 0, 256))[:, None], aspect="auto", extent=(0, 1, *np.cbrt(limits)))
    ax.set_axis_off()
    tip = 3.0
    ends = renders.scale_colors([1.0, 0.0])
    fig.add_artist(Polygon([at(x, y), at(x + w / 2, y - tip), at(x + w, y)], facecolor=ends[0], lw=0))
    fig.add_artist(Polygon([at(x, y + h), at(x + w / 2, y + h + tip), at(x + w, y + h)], facecolor=ends[1], lw=0))
    corners = [(x, y), (x + w / 2, y - tip), (x + w, y), (x + w, y + h), (x + w / 2, y + h + tip), (x, y + h)]
    fig.add_artist(Polygon([at(*c) for c in corners], closed=True, fill=False, edgecolor="#1a1a1a", linewidth=0.6))
    for value in (10, 20, 50, 100):
        ty = y + h * (np.cbrt(limits[1]) - np.cbrt(value)) / (np.cbrt(limits[1]) - np.cbrt(limits[0]))
        line([(x + w, ty), (x + w + 0.8, ty)], color="#1a1a1a", linewidth=0.6)
        text(x + w + 1.7, ty, f"{value}", va="center")
    text(x - 2.6, y + h / 2, "Nuclear volume [µm³]", rotation=90, ha="center", va="center", fontweight="bold")

    plot_position(fig.add_axes(to_figure(SCATTER_BOX)))
    plot_volumes(fig.add_axes(to_figure(HISTOGRAM_BOX)))
    width, gap = (DRAWING_W - SPHEROIDS_LEFT - 3.0 - 2 * SPHEROIDS_GAP) / 3, SPHEROIDS_GAP
    axes = np.empty((2, 3), dtype=object)
    for row, (top, h) in enumerate(SPHEROID_ROWS):
        for k in range(3):
            shared = dict(sharex=axes[row, 0], sharey=axes[row, 0]) if k else {}
            axes[row, k] = fig.add_axes(to_figure((SPHEROIDS_LEFT + k * (width + gap), top, width, h)), **shared)
            axes[row, k].tick_params(labelleft=k == 0)
    spheroids.plot_spheroids(axes)
    # The rows are low, so the label takes two lines, and the text of the shared plots gets the size of the other text.
    axes[1, 0].set_ylabel("Nucleus volume\n[10³ µm³]")
    axes[1, 0].set_yticks([0, 2, 4, 6])
    axes[1, 0].set_xticks(range(0, 15, 2))
    for ax in axes.flat:
        for label in ax.texts:
            label.set_fontsize(fig2.MAX_FONT_SIZE)
    for label, x, y in (("a", 0.4, 5.6), ("b", 104.0, 5.6), ("c", 158.0, 5.6), ("d", 158.0, 70.5), ("e", 0.4, 129.3),
                        ("f", 88.0, 129.3), ("g", 88.0, 180.0), ("h", 0.4, 217.5)):
        text(x, y, label, fontsize=8, fontweight="bold")
    return fig, HEIGHT * inch


def main():
    ed6.set_plot_style()
    plt.rcParams.update({"xtick.labelsize": fig2.MAX_FONT_SIZE, "ytick.labelsize": fig2.MAX_FONT_SIZE})
    # Matplotlib would join the tiles of an image again.
    plt.rcParams["image.composite_image"] = False
    for name, (plot, size) in {"position": (plot_position, (3.8, 2.3)), "volumes": (plot_volumes, (3.8, 1.5))}.items():
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        plot(ax)
        ed6.save(fig, OUTPUT_DIR, name)
    fig, height = plot_combined()
    fig2.save_combined(fig, 0, height - 0.04, name=COMBINED_NAME, dpi=IMAGE_DPI)


if __name__ == "__main__":
    main()
