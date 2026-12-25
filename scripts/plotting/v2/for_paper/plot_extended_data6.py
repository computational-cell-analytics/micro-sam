"""Plots for Extended Data Figure 6 of the micro-sam2 paper: two use-cases with their quantitative results.

The Platynereis time-lapse of the Huisken lab (2.5 min interval), segmented and tracked with micro-sam2:
- panel a: the tracked nuclei, ten lineage trees in colour and all other tracks in grey (drawn by 'draw_beke' of
  plots_for_figure5.py).
- panel b: the segmented cells and nuclei at the four time points of panel a (drawn by 'draw_timepoint' of
  platynereis_timelapse.py).
- panel c: the number of tracked nuclei and of segmented cells over time.
- panel d: the nucleus-to-cytoplasm (N/C) ratio over the cell cycle, pooled over all lineages: the single cycles, and
  the median and the quartiles over the cycles, so that each cycle has the same weight.
- panel e: the mid-cycle N/C ratio of each daughter over the one of its mother, colored by the depth of the daughter:
  the number of divisions since the start of the movie. Only daughters that divide in the movie too have a point.
The spheroid of the Beghin lab, imaged in EM:
- panel f: the segmented cells and nuclei (drawn by 'draw_spheroid_exploded' of plots_for_figure6.py).
- panel g: the nucleus volume over the cell volume, one point per cell.
- panel h: the histogram of the N/C ratio of the cells.

N/C ratio = nucleus volume / cytoplasm volume, with cytoplasm volume = cell volume - nucleus volume. The measurements
are the tables of 'analyze_huisken_nc_ratio_2p5min.py' and 'compute_beghin_em_nc_ratio.py' in
'scripts/user_study/v2', copied to 'hiera_u/user_study'. The cells that these analyses leave out (such as dividing
cells and incomplete cells) are left out here too. The images are the renders of the three plot scripts above, see
there for how to make them. Panels d and e show the same as 'plot_huisken_nc_ratio_panels_2p5min.py' in
'scripts/user_study/v2/huisken_lab', which also says why the cycles are not pooled by depth.

The quantitative panels are saved on their own in 'figures/extendeddata6', and all panels together as
'extended_data_6' in 'figures/final'. The N/C ratio over time is only saved on its own.

Usage:

    python plot_extended_data6.py
    python plot_extended_data6.py --only extended_data_6
"""

import os
import argparse
from functools import partial

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

import platynereis_timelapse as timelapse
import plots_for_figure2 as fig2
import plots_for_figure5 as fig5
import plots_for_figure6 as fig6
from plot_style import METHOD_COLORS, TEXT_COLOR, set_style

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "figures", "extendeddata6")
COMBINED_NAME = "extended_data_6"
SAVE_DPI = 600

# The measurements of the two use-cases, from 'results-user-study.zip' (18 December 2026), with its folder structure.
RESULTS = os.path.join(ROOT, "hiera_u", "user_study")
# The Platynereis tables are measured again on the tracks without nine false divisions, with
# 'correct_huisken_tracks_2p5min.py' in 'scripts/user_study/v2/huisken_lab'. 'platynereis-tracking' has the original.
PLATYNEREIS = os.path.join(RESULTS, "platynereis-tracking-corrected")
COUNTS_TSV = os.path.join(PLATYNEREIS, "nc_ratio", "cell_counts.tsv")
SUMMARY_TSV = os.path.join(PLATYNEREIS, "nc_ratio", "nc_ratio_summary.tsv")
CELLS_TSV = os.path.join(PLATYNEREIS, "nc_ratio", "nc_ratio_cells.tsv")
TRACKS_H5 = os.path.join(PLATYNEREIS, "nuclei_tracks_fixed.h5")
SPHEROID_CSV = os.path.join(RESULTS, "spheroids-em", "nc_ratio.csv")

# All results are from micro-sam2, so its color marks the nuclei and the N/C ratio. The cells have their own color.
MAIN_COLOR, CELL_COLOR = METHOD_COLORS["micro-sam2"], "#C2557F"
# The light tint of the main color, for the bars of the histograms.
BAR_COLOR = "#B2CBD5"
RATIO_LABEL = "N/C volume ratio"
# The rules of 'plot_huisken_nc_ratio_panels_2p5min.py' for the cell cycle: the shortest cycle in time points (shorter
# ones are mostly false divisions), the number of phase bins, and the phases of the mid-cycle ratio with the fewest
# values in them.
MIN_CYCLE_LENGTH, N_PHASE_BINS, MID_CYCLE, MIN_MID_VALUES = 10, 10, (0.25, 0.75), 3
# One hue from light to dark over the depth. The deeper cycles are pooled with the last one.
DEPTH_COLORS = {2: "#f0965a", 3: "#cc5c25", 4: "#883915", 5: "#3d1808"}
HISTOGRAM_BIN = 0.025

# The layout of the figure, in inches: the heights of the rows from top to bottom, and the gaps.
TRACKING_H, PLATYNEREIS_PLOT_H, SPHEROID_H = 2.4, 1.45, 2.3
# The room below a quantitative panel for its axis labels, and the gap between two rows.
AXIS_H, ROW_GAP, SECTION_GAP = 0.38, 0.27, 0.2
TRACKING_W, TIMEPOINT_GAP = 2.45, 0.1
# The left margin of a quantitative panel for its axis labels.
AXIS_W = 0.48
# The card around a legend.
LEGEND_CARD = {
    "frameon": True, "fancybox": True, "facecolor": "white", "edgecolor": "#b5b5b5", "framealpha": 1.0,
    "borderpad": 0.5, "borderaxespad": 0
}


def set_plot_style():
    """Set the style of the paper, with the italic symbols (n, r) in the font of the other text."""
    set_style()
    font = plt.rcParams["font.sans-serif"][0]
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": f"{font}:italic"})


def add_legend(owner, *args, **kwargs):
    """Add a legend on a card to an axes or a figure."""
    legend = owner.legend(*args, **{**LEGEND_CARD, **kwargs})
    legend.get_frame().set_linewidth(0.6)


def read_table(path, sep=","):
    """Read a table in which an empty text is a value: the cell is not left out."""
    return pd.read_csv(path, sep=sep, keep_default_na=False, na_values=["nan", "NaN"])


def plot_counts(ax):
    """The number of tracked nuclei and of segmented cells over time."""
    counts = pd.read_csv(COUNTS_TSV, sep="\t")
    for column, label, color in (("n_nuclei", "Nuclei", MAIN_COLOR), ("n_cells", "Cells", CELL_COLOR)):
        ax.plot(counts["minutes"], counts[column], color=color, linewidth=1.2, label=label)
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Number of objects")
    ax.set_xlim(0, counts["minutes"].max())
    ax.set_ylim(0, None)
    add_legend(ax, fontsize=fig2.MAX_FONT_SIZE, loc="lower right", handlelength=1.2, borderaxespad=0.6)


def plot_ratio_over_time(ax):
    """The median and the quartiles of the N/C ratio of the cells at each time point."""
    summary = pd.read_csv(SUMMARY_TSV, sep="\t")
    minutes = summary["minutes"]
    ax.fill_between(
        minutes, summary["q25_nc_ratio"], summary["q75_nc_ratio"], color=MAIN_COLOR, alpha=0.2, linewidth=0,
        label="Quartiles"
    )
    ax.plot(minutes, summary["median_nc_ratio"], color=MAIN_COLOR, linewidth=1.2, label="Median")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel(RATIO_LABEL)
    ax.set_xlim(0, minutes.max())
    ax.set_ylim(0, None)
    add_legend(ax, fontsize=fig2.MAX_FONT_SIZE, loc="lower right", handlelength=1.2, borderaxespad=0.6)


def load_lineage():
    """Load the lineage of the tracked nuclei, with the track id as index.

    The added columns are the root track of each track and its generation, the number of divisions since the root.
    """
    with h5py.File(TRACKS_H5, "r") as f:
        lineage = pd.DataFrame(f["lineage"][:], columns=["track_id", "t_start", "t_end", "parent_id"])
    lineage = lineage.set_index("track_id")
    parents = lineage["parent_id"].to_dict()
    roots, generations = [], []
    for track in lineage.index:
        generation = 0
        while parents[track] > 0:
            track, generation = parents[track], generation + 1
        roots.append(track)
        generations.append(generation)
    return lineage.assign(root=roots, generation=generations)


def load_cycles():
    """Load the kept cells of the complete cell cycles.

    A cycle is complete if its track is born from a division and divides itself. Only the lineages from the first time
    point count, because the generation of the others is unknown.

    Returns:
        The cells, with their generation and their phase in the cycle: 0 at the birth and 1 at the division.
        The cycles, with their parent and their generation.
    """
    lineage = load_lineage()
    first = lineage["t_start"].min()
    from_start = lineage["t_start"].loc[lineage["root"]].to_numpy() == first
    length = lineage["t_end"] - lineage["t_start"] + 1
    complete = (lineage["parent_id"] > 0) & lineage.index.isin(lineage["parent_id"])
    cycles = lineage[complete & from_start & (length >= MIN_CYCLE_LENGTH)]

    cells = read_table(CELLS_TSV, sep="\t")
    cells = cells[(cells["outlier"] == "") & cells["track_id"].isin(cycles.index)].copy()
    start, end = cells["track_id"].map(cycles["t_start"]), cells["track_id"].map(cycles["t_end"])
    cells["phase"] = (cells["t"] - start) / (end - start)
    cells["generation"] = cells["track_id"].map(cycles["generation"])
    return cells, cycles


def set_log_ticks(axis, ticks):
    """Set the ticks of a logarithmic axis, with plain numbers."""
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())
    axis.set_ticks(ticks)


def plot_ratio_over_cycle(ax):
    """The N/C ratio from birth to division: the single cycles, and the median and the quartiles over them."""
    cells, _ = load_cycles()
    for _, cycle in cells.sort_values("t").groupby("track_id"):
        ax.plot(cycle["phase"], cycle["nc_ratio"], color=BAR_COLOR, linewidth=0.3, zorder=1)
    bins = np.linspace(0, 1, N_PHASE_BINS + 1)
    phase_bin = pd.cut(cells["phase"], bins, include_lowest=True, labels=(bins[:-1] + bins[1:]) / 2).astype(float)
    profiles = cells.groupby(["track_id", phase_bin])["nc_ratio"].median().unstack()
    q25, median, q75 = (profiles.quantile(q) for q in (0.25, 0.5, 0.75))
    ax.fill_between(profiles.columns, q25, q75, color=MAIN_COLOR, alpha=0.3, linewidth=0, zorder=2, label="Quartiles")
    ax.plot(profiles.columns, median, color=MAIN_COLOR, linewidth=1.2, zorder=3, label="Median")
    ax.plot([], [], color=BAR_COLOR, linewidth=0.6, label="Single cycle")
    ax.set_yscale("log")
    set_log_ticks(ax.yaxis, [0.01, 0.1, 1])
    # room for the legend below the cycles
    ax.set_ylim(0.0012, None)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cell cycle (birth to division)")
    ax.set_ylabel(RATIO_LABEL)
    ax.set_title(
        f"Pooled across lineages ($\\it{{n}}$ = {len(profiles)} cell cycles)", fontweight="normal",
        fontsize=fig2.MAX_FONT_SIZE, pad=3
    )
    add_legend(
        ax, fontsize=fig2.MAX_FONT_SIZE, loc="lower right", handlelength=1.2, handletextpad=0.5,
        labelspacing=0.3, borderaxespad=0.5
    )


def load_mother_daughter_pairs():
    """The mid-cycle N/C ratio of each daughter and of its mother, if both have a complete cycle."""
    cells, cycles = load_cycles()
    mid = cells[cells["phase"].between(*MID_CYCLE)].groupby("track_id")["nc_ratio"]
    mid = mid.median()[mid.size() >= MIN_MID_VALUES]
    pairs = cycles.loc[mid.index, ["parent_id", "generation"]]
    pairs = pairs[pairs["parent_id"].isin(mid.index)]
    return pairs.assign(daughter=mid[pairs.index], mother=mid[pairs["parent_id"]].to_numpy())


def plot_mother_daughter(ax):
    """The mid-cycle N/C ratio of the daughters over the one of their mothers, colored by the depth."""
    pairs = load_mother_daughter_pairs()
    limits, last = (0.018, 1.2), max(DEPTH_COLORS)
    ax.plot(limits, limits, color=TEXT_COLOR, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    depths = pairs["generation"].clip(upper=last)
    for depth, color in DEPTH_COLORS.items():
        members = pairs[depths == depth]
        ax.scatter(
            members["mother"], members["daughter"], s=11, color=color, edgecolors="white", linewidths=0.3, zorder=2,
            label=f"{'≥' if depth == last else ''}{depth} ({len(members)})"
        )
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
    for axis in (ax.xaxis, ax.yaxis):
        set_log_ticks(axis, [0.03, 0.1, 0.3, 1])
    ax.set_xlabel("N/C ratio, mother")
    ax.set_ylabel("N/C ratio, daughter")
    factor = (pairs["daughter"] / pairs["mother"]).median()
    ax.set_title(f"Daughter / mother: median ×{factor:.2f}", fontweight="normal", fontsize=fig2.MAX_FONT_SIZE, pad=3)
    add_legend(
        ax, fontsize=fig2.MAX_FONT_SIZE, title="Cell cycle\ndepth ($\\it{n}$)", title_fontsize=fig2.MAX_FONT_SIZE,
        loc="lower right", handlelength=0.8, labelspacing=0.3, borderaxespad=0.5,
        handletextpad=0.5, markerscale=1.3, scatteryoffsets=[0.5]
    )


def load_spheroid(path=SPHEROID_CSV):
    """The cells of a spheroid table that its analysis has not left out."""
    cells = read_table(path)
    cells = cells[cells["excluded"] == ""]
    # The cells without a nucleus have an empty ratio, so the column is read as text.
    return cells.assign(nc_ratio=pd.to_numeric(cells["nc_ratio"])).dropna(subset="nc_ratio")


def plot_volumes(ax, cells=None, thousands=False):
    """The nucleus volume over the cell volume, with the Pearson correlation, by default for the EM spheroid.

    The volumes are in µm³, or in 10³ µm³ with 'thousands'.
    """
    cells = load_spheroid() if cells is None else cells
    factor, unit = (1000, "10³ µm³") if thousands else (1, "µm³")
    x, y = cells["cell_volume_um3"] / factor, cells["nucleus_volume_um3"] / factor
    ax.scatter(x, y, s=9, color=MAIN_COLOR, alpha=0.75, edgecolors="white", linewidths=0.3)
    ax.text(
        0.04, 0.97, f"$\\it{{r}}$ = {np.corrcoef(x, y)[0, 1]:.2f}\n$\\it{{n}}$ = {len(cells)}",
        transform=ax.transAxes, ha="left", va="top", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
    )
    ax.set_xlabel(f"Cell volume [{unit}]")
    ax.set_ylabel(f"Nucleus volume [{unit}]")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)


def plot_histogram(ax, cells=None, bins=None, narrow=False):
    """The histogram of the N/C ratio of the cells, with its median, by default for the EM spheroid.

    The text with the median and the quartiles takes less width with 'narrow'.
    """
    ratio = (load_spheroid() if cells is None else cells)["nc_ratio"].to_numpy()
    if bins is None:
        first, last = np.floor(ratio.min() / HISTOGRAM_BIN), np.ceil(ratio.max() / HISTOGRAM_BIN)
        bins = np.arange(first, last + 1) * HISTOGRAM_BIN
    ax.hist(ratio, bins=bins, color=BAR_COLOR, edgecolor=MAIN_COLOR, linewidth=0.6)
    median, (q25, q75) = np.median(ratio), np.percentile(ratio, [25, 75])
    ax.axvline(median, color=TEXT_COLOR, linewidth=0.8, linestyle=(0, (4, 3)))
    quartiles = f"quartiles\n{q25:.2f}–{q75:.2f}" if narrow else f"(quartiles {q25:.2f}–{q75:.2f})"
    ax.text(
        0.98, 0.97, f"median {median:.2f}\n{quartiles}\n$\\it{{n}}$ = {len(ratio)}",
        transform=ax.transAxes, ha="right", va="top", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR
    )
    ax.set_xlabel(RATIO_LABEL)
    ax.set_ylabel("Number of cells")
    ax.set_xlim(bins[0], bins[-1])
    # room for the text above the bars
    ax.set_ylim(0, 1.22 * ax.get_ylim()[1])


# The quantitative panels, as name -> function that draws into an axes.
PLOTS = {
    "platynereis_counts": plot_counts, "platynereis_nc_ratio": plot_ratio_over_time,
    "platynereis_nc_cycle": plot_ratio_over_cycle, "platynereis_nc_mother_daughter": plot_mother_daughter,
    "spheroid_volumes": plot_volumes, "spheroid_nc_ratio": partial(plot_histogram, narrow=True),
}


def plot_combined():
    """All panels in one figure. Returns the figure and its height in inches."""
    width = fig2.FIGURE_WIDTH
    height = 0.06 + TRACKING_H + ROW_GAP + PLATYNEREIS_PLOT_H + AXIS_H + SECTION_GAP + SPHEROID_H
    fig = plt.figure(figsize=(width, height))

    def letter(name, x, y):
        fig.text(
            x / width, y / height, name, ha="left", va="top", fontsize=fig2.PANEL_LABEL_SIZE, fontweight="bold",
            color=TEXT_COLOR
        )

    def panel(name, x, y, w, h):
        ax = fig.add_axes([x / width, y / height, w / width, h / height])
        PLOTS[name](ax)
        return ax

    # The Platynereis time-lapse: the tracks on the left, the four time points in a grid on the right.
    y = height - 0.06 - TRACKING_H
    letter("a", 0, y + TRACKING_H)
    fig5.draw_beke(fig, (0.14, y, TRACKING_W, TRACKING_H), label_below=True)
    left = 0.14 + TRACKING_W + 0.22
    letter("b", left - 0.14, y + TRACKING_H)
    images = [timelapse.load_timepoint(t) for t in timelapse.TIMEPOINTS]
    sizes = np.array([timelapse.timepoint_size(i) for i in images])
    cell_w = (width - left - TIMEPOINT_GAP) / 2
    scale = min(cell_w / sizes[:, 0].max(), (TRACKING_H - TIMEPOINT_GAP - 0.1) / (2 * sizes[:, 1].max()))
    cell_h = scale * sizes[:, 1].max()
    bottom = y + (TRACKING_H - 2 * cell_h - TIMEPOINT_GAP) / 2
    timelapse.TEXT_SIZE = fig2.MAX_FONT_SIZE
    for k, timepoint_images in enumerate(images):
        row, column = divmod(k, 2)
        timelapse.draw_timepoint(
            fig, timepoint_images, left + column * (cell_w + TIMEPOINT_GAP),
            bottom + (1 - row) * (cell_h + TIMEPOINT_GAP), scale
        )

    # Its three plots.
    y -= ROW_GAP + PLATYNEREIS_PLOT_H
    names = ("platynereis_counts", "platynereis_nc_cycle", "platynereis_nc_mother_daughter")
    gap = 0.12
    plot_w = (width - 2 * gap - 3 * AXIS_W - 0.08) / 3
    for k, name in enumerate(names):
        x = k * (AXIS_W + plot_w + gap)
        letter("cde"[k], x, y + PLATYNEREIS_PLOT_H + 0.1)
        panel(name, x + AXIS_W, y, plot_w, PLATYNEREIS_PLOT_H)

    # The spheroid: its render on the left, its two plots on the right.
    y -= AXIS_H + SECTION_GAP + SPHEROID_H
    letter("f", 0, y + SPHEROID_H)
    scene, _, _, raw, _, _ = fig6.load_spheroid_exploded()
    scale = (SPHEROID_H - 0.04) / fig6.spheroid_exploded_size(scene, raw)[1]
    render_w = fig6.spheroid_exploded_size(scene, raw, scale)[0]
    fig6.draw_spheroid_exploded(fig, 0.14, y, scale)
    x, gap = 0.14 + render_w + 0.16, 0.16
    plot_w = (width - x - 2 * AXIS_W - gap - 0.12) / 2
    ticks = ([0, 500, 1000, 1500], [0.3, 0.4, 0.5, 0.6, 0.7])
    for k, name in enumerate(("spheroid_volumes", "spheroid_nc_ratio")):
        left = x + k * (AXIS_W + plot_w + gap)
        letter("gh"[k], left, y + SPHEROID_H)
        ax = panel(name, left + AXIS_W, y + AXIS_H, plot_w, SPHEROID_H - AXIS_H - 0.06)
        ax.set_xticks(ticks[k])
    return fig, height


def save(fig, folder, name):
    """Save a figure as svg, pdf and png."""
    os.makedirs(folder, exist_ok=True)
    for extension in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{extension}"), dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved '{name}' to '{folder}'.")


def main():
    names = list(PLOTS) + [COMBINED_NAME]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=names, default=names, help="Make only these plots.")
    args = parser.parse_args()
    set_plot_style()
    plt.rcParams.update({"xtick.labelsize": fig2.MAX_FONT_SIZE, "ytick.labelsize": fig2.MAX_FONT_SIZE})
    for name, plot in PLOTS.items():
        if name in args.only:
            fig, ax = plt.subplots(figsize=(2.4, 2.0), layout="constrained")
            plot(ax)
            save(fig, OUTPUT_DIR, name)
    if COMBINED_NAME in args.only:
        fig, height = plot_combined()
        fig2.save_combined(fig, 0, height - 0.06, name=COMBINED_NAME, dpi=fig2.IMAGE_DPI)


if __name__ == "__main__":
    main()
