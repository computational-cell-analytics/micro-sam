"""Plots for Figure 6 of the micro-sam2 paper.

The figure compares 3d automatic and interactive segmentation of EM mitochondria and nuclei with micro-sam2
(the 'hvit_s_em_mito' and 'hvit_s_em_nuclei' models) and the baselines. It uses the layout and the style of Figure 3
(see plots_for_figure3.py). The script writes these plots to 'figures/figure6/<automatic|interactive>/quantitative':
- 'automatic_3d': the score of each method per organelle, for the in-domain and the out-of-domain datasets.
- 'automatic_3d_qualitative': per organelle, a large region of one test volume in 3d with its planes, and the 3d
  objects of the reference, of the specialist model and of micro-sam2 (in 'automatic/qualitative').
- 'interactive_3d': the score over the correction iterations, with a point or a box as the first prompt.
- 'interactive_3d_qualitative': two mitochondria volumes (in and out of domain) and one nucleus volume (in domain),
  two objects each in 3d, segmented by nnInteractive and micro-sam2 from the first point and the first box, in the
  layout of panel d of Figure 3. The room of the fourth volume holds panel e: the cells and nuclei that micro-sam2
  segments automatically in a FIB-SEM spheroid of the Beghin lab, with a zoom ('spheroid_zoom', see below).

The combined figure 'figure_6' puts the four plots together as panels a-e, as Figure 3, in 'figures/final'.

'spheroid_zoom' (in 'automatic/qualitative') is panel e, also saved on its own: one slice of the FIB-SEM spheroid of
the Beghin lab (the export in SPHEROID_SEGMENTATION), its raw and below it its cells with the outlines of the nuclei;
next to each its zoom into the same region; on the right the cells of this region in 3d in the studio, translucent
with their solid nuclei, seen from the side of the slices so that they lie as in the zoom. The cells are smoothed and
moved apart a little. Render it on a GPU node with '--render spheroid_zoom' first.

'spheroid_exploded' (in 'automatic/qualitative') is panel f of Extended Data Figure 6: the cells and the nuclei of
the whole FIB-SEM spheroid of the Beghin lab. On the left one slice of the raw and below it the same slice with its
cells and the outlines of its nuclei; on the right the exploded view in the studio, the cells translucent and each
nucleus solid inside its cell, with the rectangle of the slice around them. Render it on a GPU node with '--render
spheroid_exploded' first.

Usage:

    python plots_for_figure6.py
    python plots_for_figure6.py --only automatic_3d
    python plots_for_figure6.py --only figure_6
    python plots_for_figure6.py --render spheroid_zoom  # on a GPU node, then --only spheroid_zoom figure_6

The inputs are the final EM organelle tables in 'hiera_u', see 'hiera_u/collect_figure6_results.py', and the regions,
predictions and renders of 'predict_region.py' and 'render_regions.py' in QUALITATIVE.
"""

import os
import argparse
import functools

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import plots_for_figure2 as fig2
import plots_for_figure3 as fig3
from plot_style import set_style


ROOT = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(ROOT, "figures")
OUTPUT_DIR = os.path.join(FIGURES, "figure6")
# The final tables, collected by 'hiera_u/collect_figure6_results.py'.
RESULTS = os.path.join(ROOT, "hiera_u")
QUALITATIVE = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments/qualitative_em"

# The (results table, interactive table, structure, title) of each organelle. Both plots show the datasets of
# PANEL_DATASETS.
PANELS = {
    "em_mito": (
        "em_mito_automatic_segmentation_3d_results.csv", "em_mito_interactive_segmentation_3d_results.csv",
        "mitochondrion", "Electron microscopy (mitochondrion)",
    ),
    "em_nuclei": (
        "em_nuc_automatic_segmentation_3d_results.csv", "em_nuc_interactive_segmentation_3d_results.csv",
        "nucleus", "Electron microscopy (nucleus)",
    ),
}
SCORE_LABEL = "Mean segmentation accuracy ↑"

# The 'method', 'model' and 'mode' values of each automatic method in the 3d results. micro-sam and micro-sam2 (the
# Hiera-U decoders) run in AIS mode.
METHODS = {
    "MitoNet": ("mitonet", ("MitoNet_v1",), None),
    "NucleoNet": ("nucleonet", ("NucleoNet_base_v2",), None),
    "micro-sam": ("micro-sam", ("vit_l_em_organelles",), "ais"),
    "micro-sam2": ("micro-sam2", ("hvit_s",), "ais"),
}
PANEL_METHODS = {
    "em_mito": ["MitoNet", "micro-sam", "micro-sam2"],
    "em_nuclei": ["NucleoNet", "micro-sam", "micro-sam2"],
}
# micro-sam2 runs a different model per organelle ('hvit_s_em_mito', 'hvit_s_em_nuclei'), so it gets a star, in all
# plots (user, 2026-11-01). micro-sam has no star in the interactive plot (user, 2026-11-05). MitoNet and NucleoNet get
# a cross: their inference scale is tuned per dataset on its tuning crops (Constantin Pape, 2026-11-06).
STARRED_METHODS = {"micro-sam2": "*", "MitoNet": "$^{\u2020}$", "NucleoNet": "$^{\u2020}$"}
INTERACTIVE_STARRED_METHODS = {"micro-sam2"}

# The largest model of each method, as in Figure 3. SAM and micro-sam correct with clicks only, as the others do.
INTERACTIVE_METHODS = {
    "SAM": ("sam", ("vit_l",), "points"),
    "SAM2": ("sam2", ("hvit_l",), ""),
    "SAM3": ("sam3", ("default",), ""),
    "nnInteractive": ("nninteractive", ("default",), ""),
    "micro-sam": ("micro-sam", ("vit_l_em_organelles",), "points"),
    "micro-sam2": ("micro-sam2", ("hvit_s",), ""),
}

AUTOMATIC_ROWS = [["em_mito", "em_nuclei"]]
# The font size of the small legend of the interactive plot, in points.
INTERACTIVE_LEGEND_FONT_SIZE = 7
# The height of a bar row of the automatic plot in the combined figure, in inches. With one bar per method the panels
# have four rows, and the rows of Figure 3 (fig2.FIGURE_ROW_HEIGHT) would make them lower than their domain names.
COMBINED_ROW_HEIGHT = 0.15


# The six in-domain and six out-of-domain datasets of each organelle (user, 2026-11-05 and 2026-11-06). They set the
# domain of each dataset: parlakgul_liver_eval is in domain, as it comes from the study of the trained Parlakgul
# fasting-liver volume. kasthuri is left out: it comes from the Kasthuri et al. 2015 data of the trained SNEMI Mito.
# mito_anf replaces it out of domain; only its mitochondria of traced nerve fibers are labelled (user, 2026-11-06).
# The nucleus sets of 2026-11-05 are in the tables by 'collect_em_organelle_results.py'.
# etchacell_nucleus, placenta_nucleus and mito_anf score only the predictions on labelled objects (common.py).
PANEL_DATASETS = {
    "em_mito": {
        "ID": ["mitoemv2", "mitoem", "lucchi", "asem_mito", "snemi_mito", "parlakgul_liver_eval"],
        "OOD": ["mitolab", "mito_anf", "human_liver_em", "cerebellum_fibsem_mito", "macrophage_a431_mito", "cmito"],
    },
    "em_nuclei": {
        "ID": [
            "cellmap_nucleus", "fafb_nuclei", "microns_nuclei", "platynereis_nuclei", "dauer_larva_nucleus",
            "human_organoids_nucleus",
        ],
        "OOD": [
            "human_liver_em_nucleus", "etchacell_nucleus", "aive_nucleus", "malecns_nuclei", "placenta_nucleus",
            "zheng_ca3_nuclei",
        ],
    },
}
# The sub-volumes of one dataset are pooled into one dataset, with the score of each weighted by its number of scored
# crops (user, 2026-11-05). Separate datasets are never pooled. mitolab_tem is 2d, so it is not in MitoLab.
POOLED = {
    "mitoemv2": [
        "mitoemv2_beta", "mitoemv2_jurkat", "mitoemv2_macro", "mitoemv2_podo", "mitoemv2_sperm", "mitoemv2_stem",
        "mitoemv2_mossy",
    ],
    "mitoem": ["mitoem_human", "mitoem_rat"],
    "mitolab": [
        "mitolab_c_elegans", "mitolab_fly_brain", "mitolab_glycolytic_muscle", "mitolab_hela_cell",
        "mitolab_salivary_gland",
    ],
    "cmito": ["cmito_l1", "cmito_l2", "cmito_l3", "cmito_adult", "cmito_dauer"],
}


def panel_datasets(name):
    """Return the in-domain and out-of-domain datasets of an organelle."""
    return PANEL_DATASETS[name]


def crop_counts(name):
    """Return the number of scored crops of each dataset of an organelle, from its automatic table."""
    table = pd.read_csv(os.path.join(RESULTS, PANELS[name][0])).drop_duplicates("dataset")
    return dict(zip(table["dataset"], table["n_samples"]))


def object_counts(name):
    """Return the number of scored objects of each dataset of an organelle, from its interactive table.

    The interactive runs are scored per object, so the objects weight the sub-volumes of a pooled dataset.
    """
    table = pd.read_csv(os.path.join(RESULTS, PANELS[name][1])).drop_duplicates("dataset")
    return dict(zip(table["dataset"], table["n_objects"]))


def pool(results, counts):
    """Pool the sub-volumes of POOLED into one dataset, with the crop-weighted mean of their scores.

    A pooled score is left out unless every sub-volume has a score for that method and setting.
    """
    members = {member: group for group, names in POOLED.items() for member in names}
    pooled = results[results["dataset"].isin(members)].copy()
    keys = [column for column in pooled.columns if column not in ("dataset", "domain", "score")]
    pooled["group"] = pooled["dataset"].map(members)
    pooled["weight"] = pooled["dataset"].map(counts)
    rows = []
    for values, part in pooled.groupby(["group"] + keys, dropna=False):
        part = part.dropna(subset=["score"])
        if set(part["dataset"]) != set(POOLED[values[0]]):
            continue
        rows.append({
            "dataset": values[0], **dict(zip(keys, values[1:])),
            "score": float(np.average(part["score"], weights=part["weight"])),
        })
    return pd.concat([results[~results["dataset"].isin(members)], pd.DataFrame(rows)], ignore_index=True)


def plot_automatic(region=None, compact=False):
    """Plot the automatic results of both organelles.

    With 'compact', the plot uses the sizes of the combined figure, as in plots_for_figure3.py.
    """
    results = {}
    for name, (table, _, structure, _) in PANELS.items():
        rows = pool(
            fig2.load_modes("EM", structure, path=os.path.join(RESULTS, table), methods=METHODS), crop_counts(name)
        )
        results[name] = fig2.one_mode(fig2.select_datasets(rows, panel_datasets(name)), fig2.FIGURE_MODES)
    panels = {name: (title, SCORE_LABEL, PANEL_METHODS[name]) for name, (_, _, _, title) in PANELS.items()}
    return fig2.plot_automatic(
        results, AUTOMATIC_ROWS, panels, STARRED_METHODS, domain_offset=0.27, ranks=True, region=region,
        row_height=COMBINED_ROW_HEIGHT if compact else fig2.BAR_ROW_HEIGHT,
        grid=fig3.COMBINED_GRID if compact else None, title_line=compact,
        group_gap=fig2.COMBINED_GROUP_GAP if compact else fig2.GROUP_GAP,
        row_gap=fig2.COMBINED_ROW_GAP if compact else None,
    )


def plot_interactive(region=None, compact=False):
    """Plot the interactive results of both organelles over the correction iterations.

    The interactive runs are scored per object, so both organelles show the mean IoU (fig2.INTERACTIVE_SCORE_LABEL).
    The legend stands small in the lower right corner of the in-domain nucleus panel, under the curves of its box
    half, where the panel is free (user, 2026-12-20). The value axes end at 1, the highest IoU.
    """
    results = {}
    for name, (_, table, structure, _) in PANELS.items():
        datasets = panel_datasets(name)
        members = [m for d in sum(datasets.values(), []) for m in POOLED.get(d, [d])]
        rows = fig2.load_interactive(
            "EM", structure, {"all": members}, path=os.path.join(RESULTS, table), methods=INTERACTIVE_METHODS,
        )
        rows = pool(rows, object_counts(name))
        results[name] = fig2.select_datasets(rows, datasets).dropna(subset=["score"])
    titles = {name: title for name, (_, _, _, title) in PANELS.items()}
    score_labels = {name: fig2.INTERACTIVE_SCORE_LABEL for name in PANELS}
    fig = fig2.plot_interactive_by_domain(
        results, list(PANELS), titles, INTERACTIVE_STARRED_METHODS, methods=INTERACTIVE_METHODS,
        score_labels=score_labels,
        shared_rows=True, prompts_on_top=compact, region=region,
        panel_height=fig2.COMBINED_PANEL_HEIGHT if compact else fig2.PANEL_HEIGHT,
        grid=fig3.COMBINED_GRID if compact else None, title_line=compact, show_titles=not compact,
        score_gap=0.32 if compact else None, row_gap=fig2.COMBINED_ROW_GAP if compact else None,
        x_label=fig2.ITERATION_LABEL,
    )
    for ax in fig.axes:
        low, high = ax.get_ylim()
        if high > 1:
            ticks = ax.get_yticks()
            ax.set_ylim(low, 1)
            ax.set_yticks(ticks[ticks <= 1 + 1e-6])
    # The in-domain nucleus panel is the upper right one.
    panel = max(fig.axes, key=lambda ax: (round(ax.get_position().y0, 3), ax.get_position().x0))
    legend = fig2.add_panel_legend(panel, list(INTERACTIVE_METHODS), INTERACTIVE_STARRED_METHODS)
    # The prompt names stand at the bottom of the panels of the plot on its own, so the legend stays above them.
    legend.set_bbox_to_anchor((0.995, 0.03 if compact else 0.09), transform=panel.transAxes)
    for text in legend.get_texts():
        text.set_fontsize(INTERACTIVE_LEGEND_FONT_SIZE)
    # The row of the legend gets a lower value axis where the legend would reach the curves of the box half.
    figure = fig.figure if getattr(fig, "figure", None) is not None else fig
    figure.canvas.draw()
    share = legend.get_window_extent().transformed(panel.transAxes.inverted()).y1 + 0.04
    rows = results["em_nuclei"]
    rows = rows[(rows["domain"] == "ID") & (rows["prompt"] == "box")]
    lowest = rows.groupby(["method", "iteration"])["score"].mean().min()
    low, high = panel.get_ylim()
    if low + share * (high - low) > lowest:
        low = np.floor((lowest - share * high) / (1 - share) / fig2.AXIS_PRECISION) * fig2.AXIS_PRECISION
        row = [ax for ax in fig.axes if abs(ax.get_position().y0 - panel.get_position().y0) < 1e-6]
        for ax in row:
            ticks = ax.get_yticks()
            step = ticks[1] - ticks[0]
            ax.set_ylim(low, high)
            ax.set_yticks(np.arange(np.ceil(low / step - 1e-6) * step, ticks[-1] + 1e-6, step))
    if compact:
        fig2.space_value_ticks(fig.axes, fig2.COMBINED_PANEL_HEIGHT)
    return fig


# The region of each organelle in the qualitative plot: (dataset, domain, the micro-sam2 prediction, the baseline).
# micro-sam2 tiles the mitochondria into 384x384 tiles with a halo of 64, which gives them the scale of the test
# crops, and does not tile the nuclei, which are large in a slice already (user, 2026-11-01). micro-sam is left out.
# The renders and their scores are the ones of the earlier micro-sam2 decoders in APG mode, not of the Hiera-U
# decoders of panel a.
AUTOMATIC_QUALITATIVE = {
    "em_mito": ("cmito_l2", "OOD", "microsam2_apg_t384h64", "MitoNet"),
    "em_nuclei": ("cellmap_nucleus", "ID", "microsam2_apg", "NucleoNet"),
}
QUALITATIVE_NAMES = {"cmito_l2": "CMito L2", "cellmap_nucleus": "CellMap Nucleus"}
# The (z, y, x) steps of the downsampling of the regions and their z/xy voxel ratio, as in 'render_regions.py'.
DOWNSAMPLE = {"cmito_l2": ((1, 1, 1), 30 / 8), "cellmap_nucleus": ((2, 2, 2), 1.0)}
# The regions whose panels are cut around the objects of all methods, not only around the reference, so that every
# fragment of NucleoNet shows (user, 2026-11-01). All panels of a region keep one scale.
FIT_ALL = {"cellmap_nucleus"}
# The room around the objects in these panels, as a share of the render size, so that no fragment touches the frame.
FIT_ALL_PAD = 0.03


@functools.lru_cache(maxsize=None)
def load_region_render(dataset, name):
    """Return a render of 'render_regions.py' as RGBA in [0, 1]."""
    path = os.path.join(QUALITATIVE, "renders", f"{dataset}_{name}.png")
    return np.asarray(Image.open(path).convert("RGBA")) / 255


def region_volume(dataset):
    """Return the image and the reference labels of a region, downsampled as for its renders, and their z/xy ratio.

    The image is the mean of each block of voxels, so that it does not alias; the labels keep every step-th voxel.
    """
    steps, z_ratio = DOWNSAMPLE[dataset]
    window = tuple(np.s_[::step] for step in steps)
    with h5py.File(os.path.join(QUALITATIVE, "predictions", dataset, "region.h5"), "r") as f:
        labels = f["labels"][window]
        raw = f["raw"]
        blocks = []
        # A block of slices at a time, so that the whole region is never in memory as float.
        for z in range(0, labels.shape[0] * steps[0], steps[0]):
            block = raw[z:z + steps[0]].astype("float32")
            ny, nx = block.shape[1] // steps[1], block.shape[2] // steps[2]
            block = block[:, :ny * steps[1], :nx * steps[2]].reshape(-1, ny, steps[1], nx, steps[2])
            blocks.append(block.mean(axis=(0, 2, 4)))
    return np.stack(blocks)[:, :labels.shape[1], :labels.shape[2]], labels, z_ratio * steps[0] / steps[1]


def region_planes(dataset):
    """Return the planes ('plots_for_figure3.object_planes') of a region. They are stored in the folder 'planes' of
    QUALITATIVE, as reading a whole region takes minutes; delete the file to compute them again."""
    path = os.path.join(QUALITATIVE, "planes", f"{dataset}.npz")
    if not os.path.exists(path):
        planes = fig3.object_planes(*region_volume(dataset))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arrays = {f"{name}{k}": value for k, plane in enumerate(planes) for name, value in zip("ila", plane)}
        np.savez_compressed(path, **arrays)
    with np.load(path) as f:
        return [(f[f"i{k}"], f[f"l{k}"], float(f[f"a{k}"])) for k in range(3)]


def region_score(dataset, prediction):
    """Return the mSA of a prediction on its whole region, as 'predict_region.py' stores it."""
    with h5py.File(os.path.join(QUALITATIVE, "predictions", dataset, f"{prediction}.h5"), "r") as f:
        return float(f.attrs["msa"])


def label_panel(ax, name):
    """Write a name in the upper left corner of a panel."""
    ax.text(
        0.04, 0.96, name, transform=ax.transAxes, ha="left", va="top", fontsize=fig2.MAX_FONT_SIZE,
        color=fig3.TEXT_COLOR,
        bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "alpha": 0.8, "linewidth": 0},
    )


def plot_automatic_qualitative(region=None):
    """Plot a column per organelle with the panels of its region in two rows, in the panel size of Figure 3.

    The upper row has the region as a block in the studio with its xy, xz and yz planes, and the reference objects;
    the lower row the objects of the baseline and of micro-sam2, at the scale of the reference.
    """
    starts, column_width = fig2.column_grid(fig3.COMBINED_IMAGE_GRID, len(AUTOMATIC_QUALITATIVE))
    gap = fig3.QUALITATIVE_GAP
    width = (column_width - gap) / 2
    size = fig3.QUALITATIVE_ASPECT * width
    height = fig3.QUALITATIVE_HEADER + 2 * size + gap
    fig = fig2.new_figure(height, region)
    upper, lower = size + gap, 0.0
    for start, (dataset, domain, prediction, baseline) in zip(starts, AUTOMATIC_QUALITATIVE.values()):
        # The region as a block in the studio, as the volumes of Figure 3 ('hiera_u/render_figure6_volumes.py').
        volume = load_region_render(dataset, "volume_studio")
        volume_width = fig3.PLANE_SPLIT * width
        fig3.render_axes(fig, start, upper, volume_width, size, volume)
        fig3.plot_planes(
            fig, start + volume_width + gap, upper, width - volume_width - gap, size, dataset, None,
            planes=region_planes(dataset),
        )
        in_domain = domain == "ID"
        fig.text(
            (start + column_width / 2) / fig2.FIGURE_WIDTH, (upper + size + 0.04) / height, QUALITATIVE_NAMES[dataset],
            ha="center", va="baseline", fontsize=fig2.MAX_FONT_SIZE, color=fig3.TEXT_COLOR,
            style="italic" if in_domain else "normal",
            fontweight="normal" if in_domain else "bold",
        )

        reference = load_region_render(dataset, "reference")
        renders = [load_region_render(dataset, name) for name in ("empanada", prediction)]
        if dataset in FIT_ALL:
            reference, *images = fig3.trim([reference] + renders, FIT_ALL_PAD)
        else:
            reference = fig3.trim([reference], fig3.QUALITATIVE_PAD)[0]
            images = fig3.centered_windows(renders, reference.shape[:2])
        label_panel(fig3.render_axes(fig, start + width + gap, upper, width, size, reference), fig2.REFERENCE_NAME)
        for k, (method, image) in enumerate(zip([baseline, "micro-sam2"], images)):
            ours = method == "micro-sam2"
            ax = fig3.render_axes(fig, start + k * (width + gap), lower, width, size, image)
            label_panel(ax, fig2.names_of([method], STARRED_METHODS)[0])
            score = region_score(dataset, prediction if ours else "empanada")
            fig2.draw_score(ax, score)
    return fig


# The (dataset, sample, ids of the objects, domain) of each volume of the interactive qualitative plot, from the
# candidates of 'interactive_pairs.py' (user, 2026-11-01). The out-of-domain mitochondria are from MitoANF, one of
# the datasets of the panels (user, 2026-11-06). The out-of-domain nucleus crops hold one nucleus each, so
# that block shows one object.
INTERACTIVE_QUALITATIVE = {
    "em_mito": [("mitoemv2_stem", 2, (94, 105), "ID"), ("mito_anf", 3, (5, 6), "OOD")],
    "em_nuclei": [("fafb_nuclei", 19, (10, 15), "ID")],
}
# The out-of-domain nucleus block of the interactive qualitative plot gives its room to panel e (user, 2026-11-10):
# the cells and nuclei that micro-sam2 segments automatically in a FIB-SEM spheroid of the Beghin lab, which has no
# reference, with the zoom of 'draw_spheroid_zoom'.
# The distance of the panel letter left of the images, in inches.
SPHEROID_LETTER_OFFSET = 0.1
INTERACTIVE_PAIRS = os.path.join(QUALITATIVE, "interactive")
TRACING_METHODS = ["nnInteractive", "micro-sam2"]
# The room for the prompt names, in inches, wider than in Figure 3: the volumes reach their full column width.
TRACING_PROMPT_WIDTH = 0.13
# The volumes whose renders are cut around the objects of all methods, so that the objects of nnInteractive, which
# reach far beyond the reference, show whole (user, 2026-11-01).
TRACING_FIT_ALL = {"mitoemv2_stem", "mito_anf"}
TRACING_NAMES = {
    "mitoemv2_stem": "MitoEM v2 Stem", "mito_anf": "Mito ANF", "fafb_nuclei": "FAFB Nuclei",
    "etchacell_nucleus": "EtchACell",
}


def pair_score(dataset, sample, objects, method, prompt):
    """Return the mean IoU of the objects after the first prompt, as 'interactive_pairs.py' stores it."""
    table = pd.read_csv(os.path.join(INTERACTIVE_PAIRS, "pair_candidates.csv"))
    row = table[(table["dataset"] == dataset) & (table["sample"] == sample)].iloc[0]
    return float(np.mean([row[f"iou{n}_{method}_{prompt}"] for n in range(1, len(objects) + 1)]))


def plot_interactive_qualitative(region=None, compact=False):
    """Plot the interactive qualitative plot with the code of Figure 3 and the volumes of INTERACTIVE_QUALITATIVE.

    The Figure 3 functions read their volumes, renders and scores from settings of their module, so these settings
    point to the ones of this figure while the plot is drawn, and are restored after.
    """
    settings = {
        "INTERACTIVE_QUALITATIVE": INTERACTIVE_QUALITATIVE, "RENDERS": INTERACTIVE_PAIRS,
        "TRACING_METHODS": {name: TRACING_METHODS for name in INTERACTIVE_QUALITATIVE},
        "PANELS": {name: (None, None, title) for name, (_, _, _, title) in PANELS.items()},
        "DATASET_NAMES": TRACING_NAMES, "OBJECT_GAPS": {}, "FIT_ALL": TRACING_FIT_ALL, "tracing_score": pair_score,
        "TRACING_PROMPT_WIDTH": TRACING_PROMPT_WIDTH,
    }
    saved = {name: getattr(fig3, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(fig3, name, value)
        fig = fig3.plot_interactive_qualitative(
            region, grid=fig3.COMBINED_TRACING_GRID if compact else None, show_titles=not compact,
            starred=STARRED_METHODS,
        )
    finally:
        for name, value in saved.items():
            setattr(fig3, name, value)
    plot_spheroid(fig, compact)
    return fig


def tracing_layout(compact):
    """Return the left edge of the nucleus column, its width and the height of a block row of the interactive
    qualitative plot, in inches, as 'plots_for_figure3.plot_interactive_qualitative' computes them."""
    gap = fig3.TRACING_GAP
    grid = fig3.COMBINED_TRACING_GRID if compact else (0, gap, fig2.ZOOM_BLOCK_GAP + gap)
    starts, column_width = fig2.column_grid(grid, len(INTERACTIVE_QUALITATIVE))
    n_methods = len(TRACING_METHODS)
    size = (column_width - fig3.TRACING_LABEL_WIDTH - TRACING_PROMPT_WIDTH - n_methods * gap) / (n_methods + 1)
    return starts[-1], column_width, 2 * fig3.TRACING_ASPECT * size + gap


def plot_spheroid(fig, compact):
    """Plot panel e in the room of the second block of the nucleus column: the spheroid of the Beghin lab with a zoom
    into its cells and nuclei (see 'draw_spheroid_zoom'; user, 2026-12-22)."""
    height = fig2.height_of(fig)
    header = fig2.ZOOM_HEADER_NO_TITLES if compact else fig2.ZOOM_HEADER
    left, column_width, row_height = tracing_layout(compact)
    top = height - header - fig2.ZOOM_CAPTION - row_height - fig2.ZOOM_DOMAIN_GAP
    bottom = top - row_height
    x = left + fig3.TRACING_LABEL_WIDTH
    # The drawing also takes most of the gap above the block.
    drawn_height = row_height + fig2.ZOOM_DOMAIN_GAP - 0.02
    x += (1 - ZOOM_SHARE) * (left + column_width - x)
    drawn_height *= ZOOM_SHARE
    draw_spheroid_zoom(fig, x, bottom, left + column_width - x, drawn_height)
    # The letter of panel e stands next to the spheroid, without a dataset name or a caption (user, 2026-11-10).
    if compact:
        fig.text(
            (x - SPHEROID_LETTER_OFFSET) / fig2.FIGURE_WIDTH, (bottom + drawn_height) / height, "e", ha="left",
            va="top", fontsize=fig2.PANEL_LABEL_SIZE, fontweight="bold", color=fig3.TEXT_COLOR,
        )


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def crop_white(image, margin=8):
    """Crop an image on white to its content plus a margin, and return the offset (column, row) of the crop."""
    rows, columns = np.nonzero((image < 245).any(-1))
    r0, c0 = max(rows.min() - margin, 0), max(columns.min() - margin, 0)
    return image[r0:rows.max() + margin, c0:columns.max() + margin], np.array([c0, r0])


# The cells and nuclei of the whole FIB-SEM spheroid (Beghin lab): one slice of the raw and the same slice with its
# cells and nuclei, and the exploded view of all cells in the studio. The 3d objects are at s3 of the export.
SPHEROID_SEGMENTATION = (
    "/mnt/vast-nhr/projects/cidas/cca/data/beghin_data/PF_Dish_C_pin3new_Spheroid3_segmentation.ome.zarr"
)
SPHEROID_EXPLODED_RENDERS = os.path.join(OUTPUT_DIR, "spheroid_exploded")
SPHEROID_LEVEL = "s3"
# The z spacing over the xy spacing at s3 (400 / 265.6 nm).
SPHEROID_Z_SCALE = 400 / 265.6
# The slice that is shown, as its index in the full resolution (s0 and s1 have every slice, s3 every fourth).
SPHEROID_SLICE = 392
# Each cell moves away from the centre of the spheroid by this share of its distance to it.
SPHEROID_SPREAD = 0.8
SPHEROID_CELL_OPACITY = 0.8
SPHEROID_NUCLEUS_RGB = np.array([0.95, 0.95, 0.97])
# The nuclei on the slice are outlines in one colour, this many pixels of s1 wide to each side.
SPHEROID_NUCLEUS_OUTLINE, SPHEROID_OUTLINE_WIDTH = (1.0, 1.0, 1.0), 7
SPHEROID_RENDER_SIZE = (1800, 2100)
# The exploded cells float this far above the floor of the studio, and the rectangle of the slice is this much
# larger than them to each side, in voxels of s3.
SPHEROID_FLOAT, SPHEROID_FRAME_MARGIN = 70.0, 14.0
# The camera of the studio as (elevation, azimuth): it looks from -x and -y, so that the studio opens to the left,
# towards the slices.
SPHEROID_VIEW = (32, -125)
# The width of the studio and the gaps of the plot, in inches; a slice has this share of the height of the studio.
SPHEROID_STUDIO_WIDTH, SPHEROID_SLICE_GAP, SPHEROID_STACK_GAP, SPHEROID_SLICE_SHARE = 3.0, 0.28, 0.1, 0.465
# The shares of the studio render that are cut at its top and at its bottom: empty wall and floor.
SPHEROID_STUDIO_TRIM = (0.06, 0.05)
SPHEROID_LINE_COLOR = "#1a1a1a"

# Panel e: the region of the zoom on the slice, as (y0, y1, x0, x1) in pixels of s1, and the size of these in um.
ZOOM_RENDERS = os.path.join(OUTPUT_DIR, "spheroid_zoom")
ZOOM_REGION, ZOOM_PIXEL = (570, 1110, 420, 960), 0.0664
# The share of the colour of a cell in its fill, on the slice and in the zoom, and the outlines of the nuclei, in
# pixels to each side.
ZOOM_FILLS, ZOOM_OUTLINES = (0.5, 0.42), (5, 2)
# The 3d view shows the cells with their centre in the region and at least this many pixels on the slice. It is made
# from s2, with these voxels around the region, so that the cells are whole.
ZOOM_MIN_PIXELS, ZOOM_PAD, ZOOM_Z_SCALE = 6000, 60, 200 / 132.8
ZOOM_CELL_OPACITY, ZOOM_SPREAD = 0.45, 0.25
# The smoothing of the masks (sigma in z, y, x) and of the surfaces (iterations), of the cells and of the nuclei.
ZOOM_SMOOTH = {"cells": ((1.5, 3, 3), 80), "nuclei": ((1, 1.5, 1.5), 50)}
# The camera as (elevation, azimuth), close to the view onto the slice (azimuth -90), and its zoom.
ZOOM_VIEW, ZOOM_CAMERA, ZOOM_RENDER_SIZE = (52, -110), 1.4, (1330, 1606)
# The empty studio is darkened by this factor, as its floor is white from this steep camera.
ZOOM_STUDIO_TONE = 0.93
# The gaps between the slices and the zooms and between all other images, in inches, and the scale bar in um.
ZOOM_WEDGE_GAP, ZOOM_IMAGE_GAP, ZOOM_SCALE_BAR = 0.16, 0.06, 10
# The size of panel e as a share of its room; it keeps to the right and to the bottom of the room.
ZOOM_SHARE = 0.95


def spheroid_labels():
    """The cells and the nuclei of the spheroid without the objects that the export excludes: both for the nucleus
    fragments and artifacts, only the nucleus for the cells whose nucleus is only a seed. Also returns the group of
    the export and the excluded ids of the cells and of the nuclei."""
    import zarr
    root = zarr.open_group(SPHEROID_SEGMENTATION, mode="r")
    cells, nuclei = root[f"cells/{SPHEROID_LEVEL}"][:], root[f"nuclei/{SPHEROID_LEVEL}"][:]
    both = [e["id"] for e in root.attrs["excluded"] if e["exclude"] == "nucleus and cell"]
    nucleus_only = [e["id"] for e in root.attrs["excluded"] if e["exclude"] == "nucleus"]
    cells[np.isin(cells, both)] = 0
    nuclei[np.isin(nuclei, both + nucleus_only)] = 0
    return cells, nuclei, root, both, both + nucleus_only


def spheroid_meshes(labels, colors):
    """One surface per object, as a dict from the id to the mesh."""
    from plots_for_figure1 import d_colored_mesh
    mesh = d_colored_mesh(labels, colors, SPHEROID_Z_SCALE)
    ids = np.asarray(mesh.cell_data["label"])
    return {
        int(i): mesh.extract_cells(np.flatnonzero(ids == i)).extract_surface(algorithm="dataset_surface")
        for i in np.unique(ids)
    }


def render_spheroid_slices(root, colors, excluded_cells, excluded_nuclei):
    """Save the slice of the raw (s1) and the same slice with its cells, filled in their colours, and the outlines
    of its nuclei."""
    import zarr
    from scipy import ndimage
    from skimage.segmentation import find_boundaries
    raw = zarr.open_group(root.attrs["raw"], mode="r")
    low, high = np.percentile(raw["s3"][:], [1, 99.5])
    gray = np.clip((raw["s1"][SPHEROID_SLICE].astype("float32") - low) / (high - low), 0, 1)
    cells, nuclei = root["cells/s1"][SPHEROID_SLICE], root["nuclei/s1"][SPHEROID_SLICE]
    cells = np.where(np.isin(cells, excluded_cells), 0, cells)
    nuclei = np.where(np.isin(nuclei, excluded_nuclei), 0, nuclei)
    rgb = np.stack([gray] * 3, axis=-1)
    overlay = rgb.copy()
    inside = cells > 0
    overlay[inside] = 0.5 * overlay[inside] + 0.5 * colors[cells[inside]]
    edge = find_boundaries(cells, mode="inner") & inside
    overlay[edge] = colors[cells[edge]] * 0.55
    outline = find_boundaries(nuclei, mode="inner") & (nuclei > 0)
    overlay[ndimage.binary_dilation(outline, iterations=SPHEROID_OUTLINE_WIDTH)] = SPHEROID_NUCLEUS_OUTLINE
    Image.fromarray((rgb * 255).astype("uint8")).save(os.path.join(SPHEROID_EXPLODED_RENDERS, "slice_raw.png"))
    Image.fromarray((overlay * 255).astype("uint8")).save(os.path.join(SPHEROID_EXPLODED_RENDERS, "slice_cells.png"))
    return int(len(np.unique(cells)) - 1)


def render_spheroid_exploded():
    """Render the spheroid (GPU node): the slices (see 'render_spheroid_slices'), and the exploded view in the
    studio as two renders with one camera, the empty studio and the cells on a transparent background. The cells
    are translucent in colours that differ between neighbours and the nuclei solid; a nucleus moves with its cell
    (it has the id of its cell). 'layout.json' has the rectangle of the slice around the cells in the renders."""
    import json
    import pyvista as pv
    from plots_for_figure1 import (
        d_backdrop, d_distinct_colors, d_near_pairs, d_project, d_rectangle, d_screenshot, d_separate, d_studio, d_view
    )
    os.makedirs(SPHEROID_EXPLODED_RENDERS, exist_ok=True)
    cells, nuclei, root, excluded_cells, excluded_nuclei = spheroid_labels()
    # z points up in the scene: slice 0 of the volume is at the top.
    cells, nuclei = cells[::-1].copy(), nuclei[::-1].copy()
    colors = d_distinct_colors(int(cells.max()), d_near_pairs(cells[::2, ::2, ::2]))
    layout = {"slice": SPHEROID_SLICE, "cells": int(len(np.unique(cells)) - 1)}
    layout["slice_cells"] = render_spheroid_slices(root, colors, excluded_cells, excluded_nuclei)

    cell_meshes = spheroid_meshes(d_separate(cells)[0], colors * 0.72 + 0.28)
    nucleus_meshes = spheroid_meshes(nuclei, np.tile(SPHEROID_NUCLEUS_RGB, (int(nuclei.max()) + 1, 1)))
    centre = np.mean([mesh.center for mesh in cell_meshes.values()], axis=0)
    shifts = {i: (np.asarray(mesh.center) - centre) * SPHEROID_SPREAD for i, mesh in cell_meshes.items()}
    parts = [(mesh.translate(shifts[i], inplace=False), SPHEROID_CELL_OPACITY) for i, mesh in cell_meshes.items()]
    parts += [(mesh.translate(shifts[i], inplace=False), 1.0) for i, mesh in nucleus_meshes.items() if i in shifts]
    # The cells float above the floor, centred over the origin.
    b = pv.merge([mesh for mesh, _ in parts]).bounds
    move = np.array([-(b[0] + b[1]) / 2, -(b[2] + b[3]) / 2, SPHEROID_FLOAT - b[4]])
    parts = [(mesh.translate(move, inplace=False), opacity) for mesh, opacity in parts]
    bounds = (b[0] + move[0], b[1] + move[0], b[2] + move[1], b[3] + move[1], 0, b[5] + move[2])
    # The slice in the exploded cells: its height moves away from the centre as the cells do.
    z_plane = (cells.shape[0] - 1 - SPHEROID_SLICE // 4) * SPHEROID_Z_SCALE
    z_frame = centre[2] + (z_plane - centre[2]) * (1 + SPHEROID_SPREAD) + move[2]
    m = SPHEROID_FRAME_MARGIN
    frame = d_rectangle((bounds[0] - m, bounds[1] + m, bounds[2] - m, bounds[3] + m, z_frame, z_frame))

    width, height = SPHEROID_RENDER_SIZE
    view = d_view(*SPHEROID_VIEW)[0]
    plotter = d_studio(SPHEROID_RENDER_SIZE, bounds, view, 700, 1.18)
    # Nothing casts a shadow in the empty studio, and shadow maps can draw dark bands along the edges of the walls.
    plotter.disable_shadows()
    d_backdrop(plotter, bounds, view, 150, 1400, 140)
    Image.fromarray(d_screenshot(plotter, SPHEROID_RENDER_SIZE)).save(
        os.path.join(SPHEROID_EXPLODED_RENDERS, "studio.png")
    )
    layout["frame"] = d_project(plotter, frame)
    camera = plotter.camera
    state = (camera.position, camera.focal_point, camera.up, camera.view_angle)
    plotter.close()
    # The cells are translucent and the studio has shadow maps, so the cells are a render of their own.
    plotter = pv.Plotter(off_screen=True, window_size=(2 * width, 2 * height), lighting="light kit")
    plotter.set_background("white")
    for mesh, opacity in parts:
        plotter.add_mesh(
            mesh, scalars="rgb", rgb=True, smooth_shading=True, specular=0.25 if opacity < 1 else 0.4,
            specular_power=25, ambient=0.3, diffuse=0.8, show_scalar_bar=False, opacity=opacity
        )
    plotter.camera.position, plotter.camera.focal_point, plotter.camera.up, plotter.camera.view_angle = state
    plotter.reset_camera_clipping_range()
    Image.fromarray(d_screenshot(plotter, SPHEROID_RENDER_SIZE, True)).save(
        os.path.join(SPHEROID_EXPLODED_RENDERS, "cells.png")
    )
    plotter.close()
    with open(os.path.join(SPHEROID_EXPLODED_RENDERS, "layout.json"), "w") as f:
        json.dump(layout, f, indent=1)


def load_spheroid_exploded():
    """Return the images of the exploded spheroid from its renders: the scene in the studio, the mask of its cells,
    the rectangle of the slice in the scene, the raw slice, the segmented slice and the index of the slice."""
    import json
    with open(os.path.join(SPHEROID_EXPLODED_RENDERS, "layout.json")) as f:
        layout = json.load(f)
    studio = load_rgb(os.path.join(SPHEROID_EXPLODED_RENDERS, "studio.png")).astype(float)
    cells = np.asarray(Image.open(os.path.join(SPHEROID_EXPLODED_RENDERS, "cells.png")).convert("RGBA")).astype(float)
    alpha = cells[..., 3:] / 255
    scene = (cells[..., :3] * alpha + studio * (1 - alpha)).astype("uint8")
    # The studio from the top of its walls to the lower edge of the render (the floor is light), cut a little.
    rows, columns = np.nonzero((scene < 250).any(-1))
    r0, r1, c0, c1 = rows.min(), scene.shape[0], columns.min(), columns.max() + 1
    r0, r1 = r0 + round(SPHEROID_STUDIO_TRIM[0] * (r1 - r0)), r1 - round(SPHEROID_STUDIO_TRIM[1] * (r1 - r0))
    scene, covered = scene[r0:r1, c0:c1], alpha[r0:r1, c0:c1, 0] > 0.15
    frame = np.array(layout["frame"]) - np.array([c0, r0])
    # The slices are turned by half a turn: their right edge is then the edge of the volume towards them (x = 0),
    # with the same corner on top as in the studio.
    raw = load_rgb(os.path.join(SPHEROID_EXPLODED_RENDERS, "slice_raw.png"))[::-1, ::-1]
    segmented = load_rgb(os.path.join(SPHEROID_EXPLODED_RENDERS, "slice_cells.png"))[::-1, ::-1]
    return scene, covered, frame, raw, segmented, layout["slice"]


def spheroid_exploded_size(scene, raw, scale=1.0):
    """Return the width and the height of the exploded spheroid drawing in inches, and the size of its slices."""
    studio_height = scale * SPHEROID_STUDIO_WIDTH * scene.shape[0] / scene.shape[1]
    slice_height = SPHEROID_SLICE_SHARE * studio_height
    slice_width = slice_height * raw.shape[1] / raw.shape[0]
    total = slice_width + scale * (SPHEROID_SLICE_GAP + SPHEROID_STUDIO_WIDTH)
    return total, studio_height, slice_width, slice_height


def draw_spheroid_exploded(fig, left, bottom, scale=1.0):
    """Draw the exploded spheroid into 'fig' with its lower left corner at ('left', 'bottom') in inches: on the left
    the raw slice with its index and below it the same slice with its cells and the outlines of its nuclei; on the
    right the exploded cells with their nuclei in the studio, with the rectangle of the slice around them and a wedge
    from it to the segmented slice. 'scale' shrinks the drawing and its lines."""
    from matplotlib.patches import ConnectionPatch, Rectangle
    scene, covered, frame, raw, segmented, slice_index = load_spheroid_exploded()
    total, studio_height, slice_width, slice_height = spheroid_exploded_size(scene, raw, scale)
    studio_width, slice_gap, stack_gap = (
        scale * SPHEROID_STUDIO_WIDTH, scale * SPHEROID_SLICE_GAP, scale * SPHEROID_STACK_GAP
    )
    figure_height = fig2.height_of(fig)
    stack = bottom + (studio_height - 2 * slice_height - stack_gap) / 2

    def add_image(x, y, width, height, image, zorder):
        ax = fig.add_axes(
            [x / fig2.FIGURE_WIDTH, y / figure_height, width / fig2.FIGURE_WIDTH, height / figure_height],
            zorder=zorder
        )
        ax.imshow(image)
        ax.set_xlim(0, image.shape[1])
        ax.set_ylim(image.shape[0], 0)
        ax.axis("off")
        return ax

    ax_studio = add_image(left + slice_width + slice_gap, bottom, studio_width, studio_height, scene, 0)
    ax_segmented = add_image(left, stack, slice_width, slice_height, segmented, 2)
    ax_raw = add_image(left, stack + slice_height + stack_gap, slice_width, slice_height, raw, 2)
    height, width = raw.shape[:2]
    for ax in (ax_segmented, ax_raw):
        ax.add_patch(Rectangle(
            (0, 0), width, height, fill=False, edgecolor=SPHEROID_LINE_COLOR, lw=0.9 * scale, clip_on=False
        ))
    ax_raw.text(
        0.97, 0.965, f"z = {slice_index}", transform=ax_raw.transAxes, ha="right", va="top",
        fontsize=7, fontstyle="italic", color="white"
    )
    # The rectangle of the slice around the cells, as a bold line: its two edges towards the camera in full, the two
    # behind the cells only where no cell covers them. The corner (x0, y0) of the rectangle is in front.
    for a, b in ((1, 2), (2, 3)):
        points = frame[a] + np.linspace(0, 1, 3000)[:, None] * (frame[b] - frame[a])
        columns, rows = np.round(points).astype(int).T
        inside = (rows >= 0) & (rows < covered.shape[0]) & (columns >= 0) & (columns < covered.shape[1])
        hidden = np.zeros(len(points), bool)
        hidden[inside] = covered[rows[inside], columns[inside]]
        points[hidden] = np.nan
        ax_studio.plot(*points.T, color=SPHEROID_LINE_COLOR, lw=1.4 * scale, solid_capstyle="butt", zorder=3)
    for a, b in ((3, 0), (0, 1)):
        ax_studio.plot(
            *zip(frame[a], frame[b]), color=SPHEROID_LINE_COLOR, lw=1.4 * scale, solid_capstyle="round", zorder=3
        )
    # The wedge: the two corners of the rectangle towards the slices, to the right corners of the segmented slice.
    for k, corner in ((3, (width, 0)), (0, (width, height))):
        fig.add_artist(ConnectionPatch(
            tuple(frame[k]), corner, "data", "data", axesA=ax_studio, axesB=ax_segmented, color=SPHEROID_LINE_COLOR,
            lw=0.6 * scale, zorder=1
        ))


def plot_spheroid_exploded(region=None):
    """The exploded spheroid alone, see 'draw_spheroid_exploded'."""
    scene, _, _, raw, _, _ = load_spheroid_exploded()
    total, studio_height, _, _ = spheroid_exploded_size(scene, raw)
    fig = fig2.new_figure(studio_height, region)
    draw_spheroid_exploded(fig, (fig2.FIGURE_WIDTH - total) / 2, 0)
    return fig


def zoom_mesh(labels, label, color, sigma, iterations):
    """The smooth surface of the largest piece of one object, or None if it is not in 'labels' (z, y, x). x and z are
    turned around, so that the object lies as on the slice in the figure, which is turned by half a turn."""
    from scipy import ndimage
    from plots_for_figure1 import d_colored_mesh
    boxes = ndimage.find_objects((labels == label).astype("uint8"))
    if not boxes:
        return None
    box = tuple(slice(max(b.start - 8, 0), b.stop + 8) for b in boxes[0])
    mask = ndimage.gaussian_filter(np.pad((labels[box] == label).astype("float32"), 4), sigma) > 0.5
    pieces, n_pieces = ndimage.label(mask)
    if n_pieces == 0:
        return None
    largest = (pieces == 1 + np.argmax(np.bincount(pieces.ravel())[1:])).astype("uint16")
    mesh = d_colored_mesh(largest, np.stack([color, color]), ZOOM_Z_SCALE)
    mesh = mesh.smooth_taubin(n_iter=iterations, pass_band=0.04)
    z, y, x = (b.start - 4 for b in box)
    mesh.points = (mesh.points + np.array([x, y, z * ZOOM_Z_SCALE])) * np.array([-1, 1, -1])
    return mesh


def render_spheroid_zoom():
    """Render panel e (GPU node) into ZOOM_RENDERS: the slice and its zoom, both as raw and with the cells and the
    outlines of the nuclei, and the cells of the zoom with their nuclei in the studio."""
    import pyvista as pv
    import zarr
    from scipy import ndimage
    from skimage.segmentation import find_boundaries
    from plots_for_figure1 import d_backdrop, d_distinct_colors, d_near_pairs, d_screenshot, d_studio, d_view
    os.makedirs(ZOOM_RENDERS, exist_ok=True)
    coarse, _, root, excluded_cells, excluded_nuclei = spheroid_labels()
    # The colours of the cells are the ones of 'render_spheroid_exploded'.
    colors = d_distinct_colors(int(coarse.max()), d_near_pairs(coarse[::-1][::2, ::2, ::2]))
    raw = zarr.open_group(root.attrs["raw"], mode="r")
    low, high = np.percentile(raw["s3"][:], [1, 99.5])
    gray = np.clip((raw["s1"][SPHEROID_SLICE].astype("float32") - low) / (high - low), 0, 1)
    rgb = np.stack([gray] * 3, axis=-1)
    cells, nuclei = root["cells/s1"][SPHEROID_SLICE], root["nuclei/s1"][SPHEROID_SLICE]
    cells = np.where(np.isin(cells, excluded_cells), 0, cells)
    nuclei = np.where(np.isin(nuclei, excluded_nuclei), 0, nuclei)
    y0, y1, x0, x1 = ZOOM_REGION
    region = np.s_[y0:y1, x0:x1]
    inside = cells > 0
    edge = ndimage.binary_dilation(find_boundaries(cells, mode="inner") & inside) & inside
    outline = find_boundaries(nuclei, mode="inner") & (nuclei > 0)
    for name, part, fill, width in zip(("slice", "zoom"), (np.s_[:], region), ZOOM_FILLS, ZOOM_OUTLINES):
        overlay = rgb.copy()
        overlay[inside] = (1 - fill) * overlay[inside] + fill * colors[cells[inside]]
        overlay[edge] = colors[cells[edge]] * 0.5
        overlay[ndimage.binary_dilation(outline, iterations=width)] = SPHEROID_NUCLEUS_OUTLINE
        for kind, image in (("raw", rgb), ("cells", overlay)):
            image = Image.fromarray((image[part] * 255).astype("uint8"))
            image.save(os.path.join(ZOOM_RENDERS, f"{name}_{kind}.png"))

    ids = []
    for i in np.unique(cells[region])[1:]:
        y, x = ndimage.center_of_mass(cells == i)
        if (cells == i).sum() >= ZOOM_MIN_PIXELS and y0 < y < y1 and x0 < x < x1:
            ids.append(int(i))
    around = np.s_[
        :, max(y0 // 2 - ZOOM_PAD, 0):y1 // 2 + ZOOM_PAD, max(x0 // 2 - ZOOM_PAD, 0):x1 // 2 + ZOOM_PAD
    ]
    cells, nuclei = root["cells/s2"][around], root["nuclei/s2"][around]
    nuclei[np.isin(nuclei, excluded_nuclei)] = 0
    cell_meshes = {i: zoom_mesh(cells, i, colors[i] * 0.72 + 0.28, *ZOOM_SMOOTH["cells"]) for i in ids}
    nucleus_meshes = {i: zoom_mesh(nuclei, i, colors[i] * 0.85, *ZOOM_SMOOTH["nuclei"]) for i in ids}
    centre = np.mean([mesh.center for mesh in cell_meshes.values()], axis=0)
    shifts = {i: (np.asarray(mesh.center) - centre) * ZOOM_SPREAD for i, mesh in cell_meshes.items()}
    # The solid nuclei first, then the translucent cells.
    parts = [(nucleus_meshes[i].translate(shifts[i], inplace=False), 1.0) for i in ids if nucleus_meshes[i] is not None]
    print(f"{len(ids)} cells and {len(parts)} nuclei in the zoom")
    parts += [(cell_meshes[i].translate(shifts[i], inplace=False), ZOOM_CELL_OPACITY) for i in ids]
    b = pv.merge([mesh for mesh, _ in parts]).bounds
    unit = max(b[1] - b[0], b[3] - b[2]) / 450
    move = np.array([-(b[0] + b[1]) / 2, -(b[2] + b[3]) / 2, 70 * unit - b[4]])
    bounds = (b[0] + move[0], b[1] + move[0], b[2] + move[1], b[3] + move[1], 0, b[5] + move[2])
    view = d_view(*ZOOM_VIEW)[0]
    plotter = d_studio(ZOOM_RENDER_SIZE, bounds, view, 700 * unit, ZOOM_CAMERA)
    plotter.disable_shadows()
    d_backdrop(plotter, bounds, view, 100 * unit, 1400 * unit, 600 * unit)
    studio = ZOOM_STUDIO_TONE * d_screenshot(plotter, ZOOM_RENDER_SIZE)[..., :3].astype(float)
    camera = plotter.camera
    state = (camera.position, camera.focal_point, camera.up, camera.view_angle)
    plotter.close()
    width, height = ZOOM_RENDER_SIZE
    plotter = pv.Plotter(off_screen=True, window_size=(2 * width, 2 * height), lighting="light kit")
    plotter.set_background("white")
    # Depth peeling draws overlapping translucent cells in the right order.
    plotter.enable_depth_peeling(14)
    for mesh, opacity in parts:
        plotter.add_mesh(
            mesh.translate(move, inplace=False), scalars="rgb", rgb=True, smooth_shading=True, specular=0.1,
            ambient=0.35, diffuse=0.75, show_scalar_bar=False, opacity=opacity
        )
    plotter.camera.position, plotter.camera.focal_point, plotter.camera.up, plotter.camera.view_angle = state
    plotter.reset_camera_clipping_range()
    scene = d_screenshot(plotter, ZOOM_RENDER_SIZE, True).astype(float)
    plotter.close()
    alpha = scene[..., 3:] / 255
    scene = (scene[..., :3] * alpha + studio * (1 - alpha)).astype("uint8")
    Image.fromarray(scene).save(os.path.join(ZOOM_RENDERS, "studio.png"))


def draw_spheroid_zoom(fig, left, bottom, width, height):
    """Draw panel e into the given box of 'fig', in inches: the raw slice above the slice with its cells and nuclei,
    next to each its zoom, and on the right the cells of the zoom in the studio, which takes the rest of the width."""
    from matplotlib.patches import ConnectionPatch, Rectangle
    figure_height = fig2.height_of(fig)
    # The slices and the zooms are turned by half a turn, as in 'load_spheroid_exploded'.
    images = {
        name: load_rgb(os.path.join(ZOOM_RENDERS, f"{name}.png"))[::-1, ::-1]
        for name in ("slice_raw", "slice_cells", "zoom_raw", "zoom_cells")
    }
    studio = load_rgb(os.path.join(ZOOM_RENDERS, "studio.png"))
    rows, columns = images["slice_raw"].shape[:2]
    size = (height - ZOOM_IMAGE_GAP) / 2
    slice_width = size * columns / rows
    zoom_left = left + slice_width + ZOOM_WEDGE_GAP
    studio_left = zoom_left + size + ZOOM_IMAGE_GAP
    studio_width = left + width - studio_left

    def add_image(x, y, w, h, image, color, linewidth):
        ax = fig.add_axes(
            [x / fig2.FIGURE_WIDTH, y / figure_height, w / fig2.FIGURE_WIDTH, h / figure_height], zorder=2
        )
        ax.imshow(image)
        ax.set_xlim(0, image.shape[1])
        ax.set_ylim(image.shape[0], 0)
        ax.axis("off")
        ax.add_patch(Rectangle(
            (0, 0), image.shape[1], image.shape[0], fill=False, edgecolor=color, lw=linewidth, clip_on=False
        ))
        return ax

    # The black lines of the zoom have a thin white rim, so that they show on the dark slices.
    line_rim = [fig2.patheffects.withStroke(linewidth=1.7, foreground="white")]
    y0, y1, x0, x1 = ZOOM_REGION
    box = (columns - x1, rows - y1, x1 - x0, y1 - y0)
    for kind, y in (("raw", bottom + size + ZOOM_IMAGE_GAP), ("cells", bottom)):
        ax_slice = add_image(left, y, slice_width, size, images[f"slice_{kind}"], SPHEROID_LINE_COLOR, 0.7)
        ax_zoom = add_image(zoom_left, y, size, size, images[f"zoom_{kind}"], SPHEROID_LINE_COLOR, 0.7)
        ax_slice.add_patch(Rectangle(
            box[:2], *box[2:], fill=False, edgecolor=SPHEROID_LINE_COLOR, lw=0.9, path_effects=line_rim
        ))
        for corner, target in (((box[0] + box[2], box[1]), (0, 0)), ((box[0] + box[2], box[1] + box[3]), (0, box[3]))):
            fig.add_artist(ConnectionPatch(
                corner, target, "data", "data", axesA=ax_slice, axesB=ax_zoom, color=SPHEROID_LINE_COLOR,
                lw=0.6, zorder=5, path_effects=[fig2.patheffects.withStroke(linewidth=1.3, foreground="white")]
            ))
        if kind == "raw":
            ax_slice.text(
                0.97, 0.965, f"z = {SPHEROID_SLICE}", transform=ax_slice.transAxes, ha="right", va="top", fontsize=7,
                fontstyle="italic", color="white"
            )
            # The scale bar with a black rim, as the raw is noisy.
            start, length = 0.05 * box[2], ZOOM_SCALE_BAR / ZOOM_PIXEL
            rim = [fig2.patheffects.withStroke(linewidth=2.8, foreground="black")]
            ax_zoom.plot(
                [start, start + length], [0.94 * box[3]] * 2, color="white", lw=1.6, solid_capstyle="butt",
                path_effects=rim
            )
            ax_zoom.text(
                start, 0.915 * box[3], f"{ZOOM_SCALE_BAR} µm", ha="left", va="bottom", fontsize=7,
                color="white", path_effects=[fig2.patheffects.withStroke(linewidth=1.5, foreground="black")]
            )
    # The studio, cut to the shape of its box.
    h, w = studio.shape[:2]
    keep_h, keep_w = min(h, round(w * height / studio_width)), min(w, round(h * studio_width / height))
    top, side = (h - keep_h) // 2, (w - keep_w) // 2
    add_image(
        studio_left, bottom, studio_width, height, studio[top:top + keep_h, side:side + keep_w],
        SPHEROID_LINE_COLOR, 0.7
    )


def plot_spheroid_zoom(region=None):
    """Panel e alone, see 'draw_spheroid_zoom'."""
    left, column_width, row_height = tracing_layout(True)
    width, height = column_width - fig3.TRACING_LABEL_WIDTH, row_height + fig2.ZOOM_DOMAIN_GAP - 0.02
    fig = fig2.new_figure(height + 0.04, region)
    draw_spheroid_zoom(fig, (fig2.FIGURE_WIDTH - width) / 2, 0.02, width, height)
    return fig


# The plots in their order in the combined figure, with their kind and style.
PLOTS = {
    "automatic_3d": ("automatic", "quantitative", plot_automatic),
    "automatic_3d_qualitative": ("automatic", "qualitative", plot_automatic_qualitative),
    "interactive_3d": ("interactive", "quantitative", plot_interactive),
    "interactive_3d_qualitative": ("interactive", "qualitative", plot_interactive_qualitative),
}
COMBINED_NAME = "figure_6"
# The plots that are also saved on their own, and the renders behind them.
STANDALONE_PLOTS = {
    "spheroid_zoom": ("automatic", "qualitative", plot_spheroid_zoom),
    "spheroid_exploded": ("automatic", "qualitative", plot_spheroid_exploded),
}
RENDERS = {"spheroid_zoom": render_spheroid_zoom, "spheroid_exploded": render_spheroid_exploded}


def make_plot(name, region=None, compact=False):
    """Make one plot, as its own figure or, with 'compact', in a region of the combined figure."""
    plot = PLOTS[name][2]
    return plot(region=region) if plot is plot_automatic_qualitative else plot(region=region, compact=compact)


def main():
    names = list(PLOTS) + list(STANDALONE_PLOTS) + [COMBINED_NAME]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=names, default=names, help="Make only these plots.")
    parser.add_argument("--render", nargs="+", choices=list(RENDERS), help="Make these renders (on a GPU node).")
    args = parser.parse_args()
    if args.render:
        for name in args.render:
            RENDERS[name]()
        return
    set_style()
    # The superscript daggers in the font of the other text.
    font = plt.rcParams["font.sans-serif"][0]
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.default": "rm"})
    fig2.check_style()
    fig2.OUTPUT_DIR = OUTPUT_DIR
    for name, (kind, style, _) in PLOTS.items():
        if name in args.only:
            fig2.save_figure(make_plot(name), name, kind, style)
    for name, (kind, style, plot) in STANDALONE_PLOTS.items():
        if name in args.only and os.path.exists(os.path.join(OUTPUT_DIR, name)):
            fig2.save_figure(plot(), name, kind, style)
    if COMBINED_NAME in args.only:
        fig2.save_combined(*fig2.plot_figure(PLOTS, make_plot), name=COMBINED_NAME, dpi=fig3.COMBINED_DPI)


if __name__ == "__main__":
    main()
