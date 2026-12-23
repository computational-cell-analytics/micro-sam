"""Plots for Extended Data Figure 1 of the micro-sam2 paper: the quantitative panels of Figures 2 and 3 for all model
sizes of micro-sam2.

The figure repeats panels a and c of Figure 2 and panels a and c of Figure 3, on the same datasets, with the four
Hiera sizes of micro-sam2 (T, S, B, L) and of SAM2. The script writes these plots to
'figures/extendeddata1/<automatic|interactive>/quantitative':
- 'automatic_2d' (panel a): the mSA of CellposeSAM and of micro-sam2 (AIS) per modality, for the in-domain and the
  out-of-domain datasets.
- 'interactive_2d' (panel b): the mean IoU of SAM2 and micro-sam2 over the correction iterations, with a point or a box
  as the first prompt.
- 'automatic_3d' (panel c): as panel a for 3d. The EM neurites compare SegNeuron instead of CellposeSAM.
- 'interactive_3d' (panel d): as panel b for 3d, with nnInteractive.
- 'extended_data_1' (in 'figures/final'): the four plots in one figure, as panels a to d.

A model size is a tint of the color of its method: T is the lightest, L has the full color, as in Figures 2 and 3.
The automatic panels show micro-sam2 with one sub-bar per size: T, S and L, as there is no Hiera-U decoder of size B.
Panels a and c also have the rows of APG, with the parameters of the 2026-12 search. Panel a reads its scores from a
table of its own (EXTRA_TABLES). In panel c the evaluation still runs (see PENDING), so these rows are bands with the
note 'pending', and 'n/a' for the EM neurites, which have no APG.

Usage:

    python plot_extended_data1.py
    python plot_extended_data1.py --only extended_data_1
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as colors

import plots_for_figure2 as fig2
import plots_for_figure3 as fig3
from plot_style import METHOD_COLORS, set_style

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "figures", "extendeddata1")
COMBINED_NAME = "extended_data_1"
# The height of a bar in the combined figure, in inches: the bars of the model sizes touch, so they need room for text.
ROW_HEIGHT = 0.14

# The height of an interactive panel in the combined figure, in inches: a little lower than in Figure 2, so that the
# figure with the APG rows stays under the page height of 247 mm.
PANEL_HEIGHT = fig2.COMBINED_PANEL_HEIGHT

# The Hiera sizes, from the smallest to the largest, with their short names and the share of the method color.
# Without the base size (user, 2026-12-23): the automatic results have no base model, so the interactive panels
# show the same three sizes.
SIZES = ["hvit_t", "hvit_s", "hvit_l"]
SIZE_NAMES = {"hvit_t": "T", "hvit_s": "S", "hvit_b": "B", "hvit_l": "L"}
SIZE_TINTS = {"hvit_t": 0.5, "hvit_s": 0.67, "hvit_b": 0.83, "hvit_l": 1.0}

# The ('method', 'model') of the automatic baselines, per dimension. micro-sam2 runs AIS with the
# Hiera-U decoders, which exist for the sizes T, S and L.
AUTOMATIC_BASELINES_2D = {"CellposeSAM": ("cellpose", "cpsam")}
AUTOMATIC_BASELINES_3D = {"CellposeSAM": ("cellpose", "cpsam_do3d"), "SegNeuron": ("segneuron", "default")}
# The baseline of each 3d modality: SegNeuron for the EM neurites, where CellposeSAM has no results.
BASELINE_3D = {"fluorescence_cells": "CellposeSAM", "fluorescence_nuclei": "CellposeSAM", "em_neurites": "SegNeuron"}
MICROSAM2_MODES = ["ais"]
# The modes of micro-sam2 with results, per dimension, and the tables with the results of the modes that are not in
# the tables of Figures 2 and 3: the APG test of the Hiera-U decoders ('hiera_u/collect_figure2_results.py --apg').
# The figure shows APG in 2d only (user, 2026-12-23). To show it in 3d too: '"3d": ["ais", "apg"]' here and
# '"3d": PENDING_3D' in PENDING.
MODES_OF = {"2d": ["ais", "apg"], "3d": ["ais"]}
EXTRA_TABLES = {
    "2d": [os.path.join(os.path.dirname(fig2.RESULTS_CSV), "cells_automatic_segmentation_2d_apg_results.csv")],
    "3d": [os.path.join(os.path.dirname(fig2.RESULTS_CSV), "cells_automatic_segmentation_3d_apg_results.csv")],
}
# The sub-bars of micro-sam2 in the automatic plots, as '<mode>_<size>', from the top to the bottom.
SIZE_MODES = [f"{mode}_{size}" for mode in MICROSAM2_MODES for size in SIZES]
# The modes of micro-sam2 without results yet, per dimension, as mode -> (sizes, note of each modality). A modality
# that is not named has the note 'pending'. The rows are drawn as bands with this note in place of a bar.
PENDING_SIZES = ["hvit_t", "hvit_s", "hvit_l"]
PENDING_3D = {"apg": (PENDING_SIZES, {"em_neurites": None, "fluorescence_nuclei": None, "fluorescence_cells": None})}
# Provisional (user, 2026-12-23): the 3d APG test of the fluorescence cells with the parameters of the 2026-12 search
# still runs, so this panel shows the earlier APG scores of micro-sam2, from the tables of October and November
# ('unisam2/'). They are from the models before the Hiera-U decoders. Set it to False when the test is complete and
# 'hiera_u/collect_figure3_results.py --apg' was run again.
OLD_APG_3D_CELLS = True
# The 3d modalities, as (category, structure), with the earlier APG scores: the fluorescence cells (see above) and the
# EM neurites (user, 2026-12-23), for which the Hiera-U decoders have no APG test.
OLD_APG_3D = [("fluorescence", "cell")] * OLD_APG_3D_CELLS + [("EM", "neurite")]
OLD_APG_3D_TABLE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "unisam2", os.path.basename(fig3.RESULTS_CSV),
)

PENDING = {"2d": {}, "3d": {}}
# The width of the name of a sub-bar with its mode, such as 'AIS T', in points.
MODE_TAG_WIDTH = 24

# The interactive methods with one size, as (method, model), and those with all sizes, as their method.
INTERACTIVE_SINGLE_3D = {"nnInteractive": ("nninteractive", "default")}
INTERACTIVE_SIZED = {"SAM2": "sam2", "micro-sam2": "micro-sam2"}


def tinted(color, tint):
    """Return the color mixed with white, with the share 'tint' of the color."""
    return colors.to_hex([1 - tint * (1 - c) for c in colors.to_rgb(color)])


def size_label(method, size):
    """The name of a method with one model size in the plots, such as 'μSAM2 T'."""
    return f"{fig2.names_of([method], set())[0]} {SIZE_NAMES[size]}"


def interactive_methods(single):
    """Return the interactive methods, as name -> ('method', models, mode), and their colors.

    Each size of a sized method is a method of its own, named '<method> <size>'.
    """
    methods, method_colors = {}, {}
    for name, (method, model) in single.items():
        methods[name] = (method, (model,), "")
        method_colors[name] = METHOD_COLORS[name]
    for name, method in INTERACTIVE_SIZED.items():
        for size in SIZES:
            key = f"{name} {size}"
            methods[key] = (method, (size,), "")
            method_colors[key] = tinted(METHOD_COLORS[name], SIZE_TINTS[size])
    return methods, method_colors


def load_automatic(path, category, structure, datasets, baselines, metric="msa", pending=None, modes=None, extra=()):
    """Load the automatic scores of the baselines and of each size of micro-sam2 for one modality.

    The column 'mode' holds the mode and size of micro-sam2, such as 'ais_hvit_t', and an empty string for the
    baselines. A mode in 'pending', given as mode -> (sizes, note), gets rows without a score for every dataset, and
    the column 'note' holds its note. The modes of micro-sam2 are 'modes' (default: MICROSAM2_MODES); the tables in
    'extra' are read with the table at 'path'.
    """
    modes = [mode for mode in (MICROSAM2_MODES if modes is None else modes) if mode not in (pending or {})]
    df = pd.concat([pd.read_csv(table) for table in [path, *extra]], ignore_index=True)
    if (category, structure) in OLD_APG_3D and (df["ndim"] == 3).all():
        old = pd.read_csv(OLD_APG_3D_TABLE)
        old = old[(old["method"] == "micro-sam2") & (old["mode"] == "apg")]
        df = pd.concat([df[~((df["method"] == "micro-sam2") & (df["mode"] == "apg"))], old], ignore_index=True)
        df = df[(df["category"] == category) & (df["structure"] == structure)]
    df = df[(df["category"] == category) & (df["structure"] == structure)]
    parts = []
    for name, (method, model) in baselines.items():
        rows = df[(df["method"] == method) & (df["model"] == model) & df["mode"].isna()]
        parts.append(rows.assign(method=name, mode=""))
    rows = df[(df["method"] == "micro-sam2") & df["model"].isin(SIZES) & df["mode"].isin(modes)]
    parts.append(rows.assign(mode=rows["mode"] + "_" + rows["model"]))
    notes = {}
    for mode, (sizes, note) in (pending or {}).items():
        names = rows["dataset"].drop_duplicates()
        for size in sizes:
            parts.append(pd.DataFrame({"dataset": names, "method": "micro-sam2", "mode": f"{mode}_{size}"}))
            notes[f"{mode}_{size}"] = note
    results = pd.concat(parts, ignore_index=True)[["dataset", "method", "mode", metric]]
    results = fig2.select_datasets(results.rename(columns={metric: "score"}), datasets)
    return results.assign(note=results["mode"].map(notes).fillna(""))


def pending_of(pending, name):
    """The pending modes of one panel, as mode -> (sizes, note). A panel with the note None has its results."""
    notes = {mode: (sizes, notes.get(name, "pending")) for mode, (sizes, notes) in pending.items()}
    return {mode: (sizes, note) for mode, (sizes, note) in notes.items() if note is not None}


class Ranks(dict):
    """The mean ranks of the (method, mode) with a score. A (method, mode) without a score has no rank."""

    def __missing__(self, key):
        return np.nan


def mean_ranks(results, lower_is_better=False):
    """As 'fig2.mean_ranks', for results in which some modes have no score yet."""
    scored = results.dropna(subset=["score"])
    return Ranks(fig2_mean_ranks(scored, lower_is_better).to_dict())


def plot_domain(ax, results, domain, methods, value_max, positions, *args, **kwargs):
    """As 'fig2.plot_domain'. A mode without a score gets a band with its note, such as 'pending', and no bar."""
    fig2_plot_domain(ax, results, domain, methods, value_max, positions, *args, **kwargs)
    rows = results[results["domain"] == domain]
    values = rows.groupby(["method", "mode"])["score"].mean()
    notes = rows.groupby(["method", "mode"])["note"].first() if "note" in rows else {}
    for yi, method in zip(positions, methods):
        modes = [mode for mode in [""] + fig2.MODES if (method, mode) in values.index]
        for k, mode in enumerate(modes):
            position = yi + fig2.BAR_HEIGHT * ((len(modes) - 1) / 2 - k)
            here = [text for text in ax.texts if abs(text.get_position()[1] - position) < 1e-6]
            if np.isnan(values[method, mode]):
                ax.barh(
                    position, value_max, height=fig2.BAR_HEIGHT, color=fig2.NOT_APPLICABLE_COLOR, linewidth=0, zorder=0,
                )
                for text in here:
                    if text.get_text() == "nan":
                        text.set_text(notes[method, mode])
                        text.set_position((value_max / 2, position))
                        text.set_ha("center")
                        text.set_style("italic")
                        text.set_color(fig2.NOT_APPLICABLE_TEXT_COLOR)
                    else:  # The name of the mode, which stands on the band and not on a bar.
                        text.set_color(fig2.GROUP_COLOR)
            elif mode:
                # The value of the largest size of each mode stands out, as the value of the last mode in Figure 2.
                color = fig2.TEXT_COLOR if mode.endswith(SIZES[-1]) else fig2.GROUP_COLOR
                for text in here:
                    if text.get_text() == f"{values[method, mode]:.3f}":
                        text.set_color(color)
    # The rank of a mode without a score.
    for child in list(ax.texts):
        if child.get_text() == "(nan)":
            child.remove()


fig2_mean_ranks, fig2_plot_domain = fig2.mean_ranks, fig2.plot_domain


def plot_automatic(dimension, region=None, compact=False):
    """Plot the automatic results of one dimension, with micro-sam2 in all sizes, in the layout of Figure 2 or 3."""
    pending, modes = PENDING[dimension], MODES_OF[dimension]
    set_size_modes(modes, pending)
    results, panels = {}, {}
    if dimension == "2d":
        for name, (category, structure, title) in fig2.PANELS.items():
            results[name] = load_automatic(
                fig2.RESULTS_CSV, category, structure, fig2.PANEL_DATASETS[name], AUTOMATIC_BASELINES_2D,
                pending=pending_of(pending, name),
                modes=modes, extra=EXTRA_TABLES.get(dimension, ()),
            )
            panels[name] = (title, fig2.SCORE_LABEL, ["CellposeSAM", "micro-sam2"])
        rows, grid, domain_offset = fig2.AUTOMATIC_ROWS, fig2.COMBINED_GRID, 0.1
    else:
        for name, (category, structure, title, metric, score_label) in fig3.PANELS.items():
            baseline = BASELINE_3D[name]
            results[name] = load_automatic(
                fig3.RESULTS_CSV, category, structure, fig3.PANEL_DATASETS[name],
                {baseline: AUTOMATIC_BASELINES_3D[baseline]}, metric,
                pending=pending_of(pending, name),
                modes=modes, extra=EXTRA_TABLES.get(dimension, ()),
            )
            panels[name] = (title, score_label, [baseline, "micro-sam2"])
        rows, grid, domain_offset = fig3.AUTOMATIC_ROWS, fig3.COMBINED_GRID, 0.27
    fig2.mean_ranks, fig2.plot_domain = mean_ranks, plot_domain
    try:
        return fig2.plot_automatic(
            results, rows, panels, starred=set(), domain_offset=domain_offset, region=region,
            row_height=ROW_HEIGHT if compact else fig2.BAR_ROW_HEIGHT,
            grid=grid if compact else None, title_line=compact, ranks=True,
            group_gap=fig2.COMBINED_GROUP_GAP if compact else fig2.GROUP_GAP,
            row_gap=fig2.COMBINED_ROW_GAP if compact else None,
        )
    finally:
        fig2.mean_ranks, fig2.plot_domain = fig2_mean_ranks, fig2_plot_domain


def add_size_legend(fig, methods, method_colors):
    """Add the legend of the interactive plot under its panels, in one row."""
    handles, labels = [], []
    for key in methods:
        name, _, size = key.partition(" ")
        handles.append(plt.Line2D(
            [], [], color=method_colors[key], marker="o", markersize=2.2, linewidth=1.0, markeredgecolor="white",
            markeredgewidth=0.4,
        ))
        labels.append(size_label(name, size) if size else fig2.names_of([name], set())[0])
    bottom = min(ax.get_position().y0 for ax in fig.axes)
    offset = (fig2.X_LABEL_OFFSET + 0.14) / fig2.height_of(fig)
    legend = fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, bottom - offset), ncol=len(labels),
        fontsize=fig2.MAX_FONT_SIZE, handlelength=1.1, handletextpad=0.3, columnspacing=0.8, borderpad=0.25,
        frameon=True, framealpha=1, facecolor="white", edgecolor=fig2.LEGEND_BORDER_COLOR,
    )
    legend.get_frame().set_linewidth(0.6)


def plot_interactive(dimension, region=None, compact=False):
    """Plot the interactive results of one dimension, with SAM2 and micro-sam2 in all sizes."""
    if dimension == "2d":
        modalities = [name for row in fig2.AUTOMATIC_ROWS for name in row]
        specs = {name: (category, structure) for name, (category, structure, _) in fig2.PANELS.items()}
        titles = {name: title for name, (_, _, title) in fig2.PANELS.items()}
        datasets, path, grid, single = fig2.PANEL_DATASETS, fig2.INTERACTIVE_CSV, fig2.COMBINED_GRID, {}
    else:
        modalities = [name for row in fig3.AUTOMATIC_ROWS for name in row]
        specs = {name: (category, structure) for name, (category, structure, _, _, _) in fig3.PANELS.items()}
        titles = {name: title for name, (_, _, title, _, _) in fig3.PANELS.items()}
        datasets, path, grid = fig3.PANEL_DATASETS, fig3.INTERACTIVE_CSV, fig3.COMBINED_GRID
        single = INTERACTIVE_SINGLE_3D
    methods, method_colors = interactive_methods(single)
    results = {
        name: fig2.load_interactive(
            category, structure, datasets[name], path=path, methods=methods,
        ).dropna(subset=["score"])
        for name, (category, structure) in specs.items()
    }
    # The interactive runs are scored per object, so every modality shows the mean IoU, as in Figures 2 and 3.
    score_labels = {name: fig2.INTERACTIVE_SCORE_LABEL for name in specs}
    # The curves look up their colors in the color table of Figure 2.
    fig2.METHOD_COLORS = {**METHOD_COLORS, **method_colors}
    try:
        fig = fig2.plot_interactive_by_domain(
            results, modalities, titles, starred=set(), methods=methods, score_labels=score_labels,
            region=region, panel_height=PANEL_HEIGHT if compact else fig2.PANEL_HEIGHT,
            grid=grid if compact else None, title_line=compact, shared_rows=True, show_titles=not compact,
            score_gap=0.32 if compact else None, row_gap=fig2.COMBINED_ROW_GAP if compact else None,
            prompts_on_top=True,
            x_label=fig2.ITERATION_LABEL,
        )
    finally:
        fig2.METHOD_COLORS = METHOD_COLORS
    if compact:
        fig2.space_value_ticks(fig.axes, PANEL_HEIGHT)
    add_size_legend(fig, methods, method_colors)
    return fig


# The plots in their order in the combined figure, with their kind and style (see 'fig2.save_figure').
PLOTS = {
    "automatic_2d": ("automatic", "quantitative"),
    "interactive_2d": ("interactive", "quantitative"),
    "automatic_3d": ("automatic", "quantitative"),
    "interactive_3d": ("interactive", "quantitative"),
}


def make_plot(name, region=None, compact=False):
    """Make one plot, as its own figure or in a region of the combined figure (see 'fig2.plot_figure')."""
    kind, dimension = name.split("_")
    plot = plot_automatic if kind == "automatic" else plot_interactive
    return plot(dimension, region=region, compact=compact)


def set_size_modes(names=None, pending=None):
    """Let the bar plots of Figure 2 show each mode and size of micro-sam2 as a sub-bar, tinted by its size.

    'names' are the modes with results (default: MICROSAM2_MODES), 'pending' the ones without (see PENDING). With more
    than one mode, the name of a sub-bar also has its mode, such as 'AIS T'.
    """
    modes = {mode: SIZES for mode in (MICROSAM2_MODES if names is None else names)}
    modes.update({mode: sizes for mode, (sizes, _) in (pending or {}).items()})
    several = len(modes) > 1
    fig2.MODES = [f"{mode}_{size}" for mode, sizes in modes.items() for size in sizes]
    fig2.MODE_NAMES = {
        f"{mode}_{size}": f"{fig2_mode_names[mode]} {SIZE_NAMES[size]}" if several else SIZE_NAMES[size]
        for mode, sizes in modes.items() for size in sizes
    }
    fig2.MODE_TINTS = {f"{mode}_{size}": SIZE_TINTS[size] for mode, sizes in modes.items() for size in sizes}
    fig2.MODE_TAG_WIDTH = MODE_TAG_WIDTH if several else fig2_mode_tag_width


fig2_mode_names, fig2_mode_tag_width = dict(fig2.MODE_NAMES), fig2.MODE_TAG_WIDTH


def main():
    names = list(PLOTS) + [COMBINED_NAME]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=names, default=names, help="Make only these plots.")
    args = parser.parse_args()
    set_style()
    fig2.check_style()
    set_size_modes()
    fig2.OUTPUT_DIR = OUTPUT_DIR
    for name, (kind, style) in PLOTS.items():
        if name in args.only:
            fig2.save_figure(make_plot(name), name, kind, style)
    if COMBINED_NAME in args.only:
        fig2.save_combined(*fig2.plot_figure(PLOTS, make_plot), name=COMBINED_NAME, dpi=fig3.COMBINED_DPI)


if __name__ == "__main__":
    main()
