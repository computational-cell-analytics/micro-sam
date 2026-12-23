"""Plots for Extended Data Figure 2 of the micro-sam2 paper: the runtimes of micro-sam2.

The numbers come from 'finetuning/v2/evaluation/runtime_benchmarking_script.py' (run 'collect' there first): one
timed run per sample of LIVECell (2d LM) and GoNuclear (3d LM). The script writes these plots to
'figures/extendeddata2/<automatic|interactive>/quantitative':
- 'automatic_runtimes' (panel a): the mean time per image (2d) or per volume (3d) of micro-sam2 (AIS and APG
  with the Hiera-U decoders, which exist for the sizes T, S and L), of micro-sam (AIS and APG with ViT-L, the
  model of Figures 2 and 3) and of CellposeSAM. A total that is not timed yet is estimated from the other
  device and marked as an estimate. The bars are split into the encoder, the decoder and the
  postprocessing (for APG also the prompting), for CellposeSAM into its network and its postprocessing
  (all of the time outside of the network). The
  error bars are the standard deviation of the total over the samples.
- 'interactive_runtimes' (panel b): the mean time of one object from its first prompt (a point or a box), per
  object in 2d and per object and volume in 3d, stacked on the time of the encoder per image or volume (in 3d with
  the set-up of the video predictor), for the sizes T, S and L. The error bars are the standard deviation.
- 'extended_data_2' (in 'figures/final'): both plots in one figure.

All time axes are linear and start at zero, so all bars are to scale.
In 3d, all methods are timed on the same three volumes (see 'VOLUMES_3D' in
'runtime_benchmarking_script.py'). The figure shows the devices in DEVICES: the CPU (16 cores) and the 40 GB slice
of an A100, whose job had 12 CPU cores. The H100 (without the APG of micro-sam2) and the Apple M2 are timed, but not
shown.

Usage:

    python plot_extended_data2.py
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.ticker as ticker
from matplotlib.text import Annotation
import matplotlib.transforms as transforms

import plots_for_figure2 as fig2
import plots_for_figure3 as fig3
from plot_style import METHOD_COLORS, TEXT_COLOR, set_style

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "figures", "extendeddata2")
COMBINED_NAME = "extended_data_2"
BENCHMARK_ROOT = os.environ.get(
    "RUNTIME_BENCHMARK_ROOT",
    "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments/runtime_benchmark_hiera_u"
)
SAMPLE_CSV = os.path.join(BENCHMARK_ROOT, "runtimes_per_sample.csv")
OBJECT_CSV = os.path.join(BENCHMARK_ROOT, "runtimes_per_object.csv")
# The tables of the devices timed off the cluster (the Mac) are in one folder per device tag, next to the main
# tables. They are separate, because 'runtime_benchmarking_script.py collect' rewrites the main tables.
DEVICE_CSV_ROOT = BENCHMARK_ROOT

# The devices of the figure, as one row of panels each. The GPU is the 40 GB slice of an A100 ('3g.40gb'), on which
# all methods are timed, the APG of micro-sam2 included; on the H100 ('"h100": "GPU (H100)"') it is not timed yet.
# '"m2": "Apple M2"' shows the Mac.
DEVICES = {"cpu": "CPU (16 cores)", "a100_40gb": "GPU (A100, 40 GB)"}
DATASETS = {"livecell": "LIVECell (2d, LM)", "gonuclear": "GoNuclear (3d, LM)"}
# The groups of bars in the automatic panels, top to bottom, with one (label, method, model, color name) per bar.
AUTOMATIC_GROUPS = [
    [("CPSAM", "cellposesam", "default", "CellposeSAM")],
    [("μSAM AIS", "microsam_ais", "vit_l_lm", "micro-sam"), ("μSAM APG", "microsam_apg", "vit_l_lm", "micro-sam")],
    [(f"μSAM2 AIS {size[-1].upper()}", "ais", size, "micro-sam2") for size in ("hvit_t", "hvit_s", "hvit_l")],
    [(f"μSAM2 APG {size[-1].upper()}", "apg", size, "micro-sam2") for size in ("hvit_t", "hvit_s", "hvit_l")],
]
# The (dataset, method) without a bar: the APG of micro-sam2 is shown in 2d only (user, 2026-12-23), so its rows are
# empty in the 3d panels. It is timed in 3d as well.
HIDDEN_BARS = {("gonuclear", "apg")}
# The parts of the bars of each method (by its color name).
METHOD_PARTS = {
    "CellposeSAM": ["network", "postprocessing"],
    "micro-sam": ["encoder", "decoder", "postprocessing"],
    "micro-sam2": ["encoder", "decoder", "postprocessing"],
}
# The legend card of the automatic panels: the title and the parts.
AUTOMATIC_CARDS = [(None, ["network", "encoder", "decoder", "postprocessing"])]
# The sizes of the interactive panels: B is timed too, but not shown, because it has no automatic decoder.
SIZES = ["hvit_t", "hvit_s", "hvit_l"]
SIZE_NAMES = {"hvit_t": "T", "hvit_s": "S", "hvit_l": "L"}
PROMPTS = {"interactive_point": "Point", "interactive_box": "Box"}
# The number of slices of the 3d samples (all evaluation crops are 32 x 512 x 512), for the time per slice.
N_SLICES = {"gonuclear": 32, "cremi": 32}
# The gap between the stacked parts, as a fraction of the axis width.
PART_GAP = 0.006
# The space between the end of a bar (or its error bar) and its number, in points.
LABEL_PAD = 2
# The share of the axis width taken by the longest bar; the rest is for its number.
BAR_SHARE_2D, BAR_SHARE_3D = 0.8, 0.66
# The largest share of a block that its number may fill.
TEXT_FILL = 0.98
# The color of the time per slice next to the totals (contrast 5.3 on white).
SLICE_COLOR = "#6b6b6b"
# The panels (device, dataset) whose totals carry the unit.
SECONDS_PANELS = {
    (device, dataset) for device in ("cpu", "h100", "a100", "a100_40gb", "m2")
    for dataset in ("livecell", "gonuclear", "cremi")
}
# The panels (device, dataset) that write times over MINUTES_FROM seconds in minutes.
MINUTES_PANELS = {("cpu", "gonuclear"), ("cpu", "cremi"), ("m2", "gonuclear"), ("a100_40gb", "gonuclear")}
MINUTES_FROM = 200

# The colors show the part, not the method (CP, 2026-12-23): all methods share the colors of the encoder, the decoder
# and the postprocessing (the color of micro-sam2: full for the encoder, lighter for the later parts). The network of
# CellposeSAM, which is not split into an encoder and a decoder, has its own color.
PART_TINTS = {"encoder": 1.0, "network": 1.0, "decoder": 0.6, "mask_decoder": 0.6, "postprocessing": 0.3}
PART_NAMES = {
    "encoder": "Encoder", "decoder": "Decoder", "mask_decoder": "Prompt encoder & mask decoder",
    "network": "Network (CPSAM)",
    "postprocessing": "Postprocessing",
}

# The rows are as low as the 7 pt text allows, so that three devices fit the page height of 247 mm.
BAR_HEIGHT = 0.82
ROW_HEIGHT = 0.126
# The gap between the groups of bars, in bar rows, and between the legend cards, in inches. CARD_BOTTOM is the space
# below the cards, in inches, so that they keep clear of the axis title for any number of devices.
GROUP_GAP = 0.3
CARD_GAP = 0.12
CARD_BOTTOM = 0.06
PANEL_GRID = (0.75, 0.24, 0.25)


def tinted(color, tint):
    return colors.to_hex([1 - tint * (1 - c) for c in colors.to_rgb(color)])


def part_color(part):
    if part == "network":
        return METHOD_COLORS["CellposeSAM"]
    return tinted(METHOD_COLORS["micro-sam2"], PART_TINTS[part])


def load():
    samples = pd.read_csv(SAMPLE_CSV) if os.path.exists(SAMPLE_CSV) else pd.DataFrame(
        columns=["device_tag", "dataset", "method", "model", "sample", "part", "seconds"]
    )
    objects = pd.read_csv(OBJECT_CSV) if os.path.exists(OBJECT_CSV) else pd.DataFrame(
        columns=["device_tag", "dataset", "method", "model", "seconds_per_slice", "n_slices"]
    )
    # The tables of a device folder replace the rows of this device in the main tables.
    for folder in sorted(glob.glob(os.path.join(DEVICE_CSV_ROOT, "runtimes_*", ""))):
        device_tag = os.path.basename(os.path.dirname(folder))[len("runtimes_"):]
        for name, table in (("samples", "runtimes_per_sample.csv"), ("objects", "runtimes_per_object.csv")):
            path = os.path.join(folder, table)
            if not os.path.exists(path):
                continue
            current = samples if name == "samples" else objects
            current = pd.concat([current[current["device_tag"] != device_tag], pd.read_csv(path)], ignore_index=True)
            if name == "samples":
                samples = current
            else:
                objects = current
    # Only the selected samples: all images in 2d, the volumes of VOLUMES_3D per dataset in 3d (one on the M2).
    if "selected" in samples:
        samples = samples[samples["selected"].astype(bool)]
        objects = objects[objects["selected"].astype(bool)]
    return samples, objects


def row_positions(group_sizes):
    """The y positions of the bars, top to bottom, with GROUP_GAP between the groups."""
    group = np.repeat(np.arange(len(group_sizes)), group_sizes)
    return -np.arange(len(group)) - GROUP_GAP * group


def draw_pending(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.5, 0.5, "Results pending", ha="center", va="center", style="italic", color=fig2.GROUP_COLOR,
        transform=ax.transAxes, fontsize=fig2.MAX_FONT_SIZE
    )


def style_axes(ax):
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=fig2.MAX_FONT_SIZE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def grid_axes(fig, n_rows, n_columns, panel_height, top, row_gap=0.25):
    """Axes in a grid of devices (rows) and datasets (columns), with sizes in inches from the top of the figure."""
    lefts, width = fig2.column_grid(PANEL_GRID, n_columns)
    height = fig2.height_of(fig)
    axes = np.empty((n_rows, n_columns), dtype=object)
    for i in range(n_rows):
        bottom = height - top - (i + 1) * panel_height - i * row_gap
        for j, left in enumerate(lefts):
            axes[i, j] = fig.add_axes([
                left / fig2.FIGURE_WIDTH, bottom / height, width / fig2.FIGURE_WIDTH, panel_height / height,
            ])
    return axes


def label_grid(fig, axes):
    for j, title in enumerate(DATASETS.values()):
        axes[0, j].set_title(title, fontsize=fig2.MAX_FONT_SIZE, fontweight="bold", color=TEXT_COLOR, pad=4)
    for i, device in enumerate(DEVICES.values()):
        box = axes[i, -1].get_position()
        fig.text(
            box.x1 + 0.08 / fig2.FIGURE_WIDTH, (box.y0 + box.y1) / 2, device, rotation=270, ha="left", va="center",
            fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR, fontweight="bold"
        )


def format_minutes(value):
    """A time in minutes with three significant digits."""
    return f"{format_seconds(value / 60)} min"


def format_tick(value, _):
    """Time axis ticks in seconds."""
    return f"{value:,.0f} s" if value >= 10 else f"{value:g} s"


def format_seconds(value):
    """A time with three significant digits, so that close times can be told apart."""
    decimals = 2 - int(np.floor(np.log10(float(f"{value:.2e}"))))
    return f"{value:.{max(decimals, 0)}f}"


def contrast(first, second):
    """The WCAG contrast ratio of two colors."""
    def luminance(color):
        rgb = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in colors.to_rgb(color)]
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    high, low = sorted([luminance(first), luminance(second)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def text_color_on(color):
    """White text on dark colors, dark text on light colors; black where neither reaches a contrast of 4.5."""
    red, green, blue = colors.to_rgb(color)
    preferred = "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5 else TEXT_COLOR
    if contrast(preferred, color) >= 4.5:
        return preferred
    return max(["white", TEXT_COLOR, "black"], key=lambda text: contrast(text, color))


def draw_segments(ax, segments, minutes=False, seconds=False):
    """Draw the stacked parts to scale, with a small gap between them, so that each part shows as a block."""
    gap = PART_GAP * ax.get_xlim()[1]
    for yi, values, parts, whisker in segments:
        keep = [(part, value) for part, value in zip(parts, values) if value > 0]
        bounds = np.concatenate([[0.0], np.cumsum([value for _, value in keep])])
        for k, (part, _) in enumerate(keep):
            low, high = bounds[k], bounds[k + 1]
            # A part that is hardly wider than the gap is drawn without it.
            if k < len(keep) - 1 and high - low > 2 * gap:
                high -= gap
            color = part_color(part)
            ax.barh(yi, high - low, left=low, height=BAR_HEIGHT, linewidth=0, zorder=2, color=color)
            # The time of the part is written in its block, if it fits; in the last block, left of the error bar.
            right = min(high, whisker) if k == len(keep) - 1 and whisker > 0 else high
            value = keep[k][1]
            if minutes and value > MINUTES_FROM:
                label = format_minutes(value)
            else:
                label = format_seconds(value) + (" s" if seconds else "")
            text = ax.text(
                (low + right) / 2, yi, label, ha="center", va="center",
                fontsize=fig2.SMALL_FONT_SIZE, color=text_color_on(color), zorder=4
            )
            renderer = ax.figure.canvas.get_renderer()
            block = ax.transData.transform([(low, yi), (right, yi)])
            if text.get_window_extent(renderer).width > TEXT_FILL * (block[1, 0] - block[0, 0]):
                text.remove()


def write_pending(ax, x, y, note):
    """Write a gray note in place of a bar whose results are not there yet."""
    ax.text(
        x, y, f" {note}", va="center", ha="left", fontsize=fig2.SMALL_FONT_SIZE, color=SLICE_COLOR, style="italic",
        transform=transforms.offset_copy(ax.transData, fig=ax.figure, x=LABEL_PAD, units="points")
    )


def estimated_time(means, device, dataset, method, model, part):
    """Estimate a time that is not measured yet from the same method and model on another device of the figure.

    It is the time on the other device times the mean ratio of the two devices over the other models of the method.
    """
    for other in DEVICES:
        if other == device or (other, dataset, method, model, part) not in means.index:
            continue
        ratios = [
            means[(device, dataset, method, m, part)] / means[(other, dataset, method, m, part)]
            for m in means.loc[(other, dataset, method)].index.get_level_values(0).unique()
            if (device, dataset, method, m, part) in means.index
        ]
        if ratios:
            return float(np.mean(ratios)) * means[(other, dataset, method, model, part)]
    return None


def write_total(
    ax, x, y, seconds, device, dataset, per_slice=None, estimate=False
):
    """Write a total right of 'x', followed by the time per slice in gray italics (3d).

    An estimated total is marked as such.
    """
    if (device, dataset) in MINUTES_PANELS and seconds > MINUTES_FROM:
        note = f" {format_minutes(seconds)}"
    else:
        note = f" {format_seconds(seconds)}"
        if (device, dataset) in SECONDS_PANELS:
            note += " s"
    if estimate:
        note = f" ≈{note}"
    text = ax.text(
        x, y, note, va="center", ha="left", fontsize=fig2.SMALL_FONT_SIZE, color=TEXT_COLOR,
        transform=transforms.offset_copy(ax.transData, fig=ax.figure, x=LABEL_PAD, units="points")
    )
    notes = []
    if per_slice is not None:
        # Milliseconds keep the labels short.
        if per_slice >= 1:
            notes.append(f"{format_seconds(per_slice)} s/slice")
        else:
            notes.append(f"{format_seconds(1000 * per_slice)} ms/slice")
    if estimate:
        notes.append("estimate")
    if notes:
        ax.annotate(
            f" ({', '.join(notes)})", xy=(1, 0.5), xycoords=text, va="center", ha="left",
            fontsize=fig2.SMALL_FONT_SIZE, color=SLICE_COLOR, fontstyle="italic"
        )


def set_time_axis(ax, end, share):
    """A linear time axis from zero, on which the longest bar takes 'share' of the width."""
    ax.set_xlim(0, end / share)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_tick))


def title_on_edge(fig, legend, title):
    """Write the title of a legend card on the top left of its frame, over the frame line."""
    if title is None:
        return
    fig.add_artist(Annotation(
        title, xy=(0, 1), xycoords=legend, xytext=(6, 0), textcoords="offset points",
        ha="left", va="center", fontsize=fig2.MAX_FONT_SIZE, color=TEXT_COLOR,
        zorder=legend.get_zorder() + 1, bbox=dict(facecolor="white", edgecolor="none", pad=1.5)
    ))


def add_cards(fig, cards):
    """Draw the legend cards (title, parts) side by side, centered under the panels."""
    renderer = fig.canvas.get_renderer()
    legends = []
    for title, parts in cards:
        handles = [plt.Rectangle((0, 0), 1, 1, color=part_color(part)) for part in parts]
        legend = fig.legend(
            handles, [PART_NAMES[part] for part in parts], ncol=len(parts), loc="lower left", bbox_to_anchor=(0, 0),
            borderaxespad=0, fontsize=fig2.MAX_FONT_SIZE, frameon=True, edgecolor=fig2.LEGEND_BORDER_COLOR,
            handlelength=1.1, handletextpad=0.4, columnspacing=0.8, borderpad=0.7
        )
        legend.get_frame().set_linewidth(0.6)
        legends.append(legend)
    widths = [legend.get_window_extent(renderer).width / fig.dpi for legend in legends]
    left = (fig2.FIGURE_WIDTH - sum(widths) - CARD_GAP * (len(cards) - 1)) / 2
    for legend, width, (title, _) in zip(legends, widths, cards):
        legend.set_bbox_to_anchor((left / fig2.FIGURE_WIDTH, CARD_BOTTOM / fig2.height_of(fig)))
        title_on_edge(fig, legend, title)
        left += width + CARD_GAP


def plot_automatic(region=None, compact=False):
    samples, _ = load()
    all_means = samples.groupby(["device_tag", "dataset", "method", "model", "part"])["seconds"].mean()
    rows = [row for group in AUTOMATIC_GROUPS for row in group]
    y = row_positions([len(group) for group in AUTOMATIC_GROUPS])
    panel_height = (y.max() - y.min() + 1.2) * ROW_HEIGHT
    height = 0.3 + len(DEVICES) * (panel_height + 0.25) + 0.42
    fig = fig2.new_figure(height, region)
    axes = grid_axes(fig, len(DEVICES), len(DATASETS), panel_height, top=0.3)
    for i, device in enumerate(DEVICES):
        for j, dataset in enumerate(DATASETS):
            ax = axes[i, j]
            data = samples[(samples["device_tag"] == device) & (samples["dataset"] == dataset)]
            if data.empty:
                draw_pending(ax)
            else:
                means = data.groupby(["method", "model", "part"])["seconds"].mean()
                totals = data[data["part"] == "total"].groupby(["method", "model"])["seconds"].agg(["mean", "std"])
                end, segments = 0.0, []
                for yi, (_, method, model, color_name) in zip(y, rows):
                    if (dataset, method) in HIDDEN_BARS:
                        continue
                    if (method, model) not in totals.index:
                        # A method that is still being timed: an estimate from the other device, if there is one.
                        parts = METHOD_PARTS[color_name]
                        estimate = estimated_time(all_means, device, dataset, method, model, "total")
                        values = [
                            estimated_time(all_means, device, dataset, method, model, part) for part in parts[:-1]
                        ]
                        if estimate is None or None in values:
                            write_pending(ax, 0, yi, "pending")
                        else:
                            # The last part is the rest of the total, as it is for the timed bars.
                            values.append(estimate - sum(values))
                            segments.append((yi, values, parts, estimate))
                            write_total(
                                ax, estimate, yi, estimate, device, dataset,
                                estimate / N_SLICES[dataset] if dataset in N_SLICES else None, estimate=True
                            )
                            end = max(end, estimate)
                        continue
                    parts = METHOD_PARTS[color_name]
                    mean, std = totals.loc[(method, model)]
                    # A single sample (the M2 in 3d) has no standard deviation, and gets no error bar.
                    has_std = not np.isnan(std)
                    std = std if has_std else 0.0
                    # The lower error bar stops at zero.
                    lower = min(std, mean)
                    values = [means[(method, model, part)] for part in parts]
                    if method == "cellposesam":
                        # The time outside of the two timed steps counts as postprocessing.
                        values[-1] = mean - sum(values[:-1])
                    segments.append((yi, values, parts, mean - lower))
                    if has_std:
                        ax.errorbar(
                            mean, yi, xerr=[[lower], [std]], color=fig2.GROUP_COLOR, linewidth=0.6, capsize=1.2,
                            zorder=3
                        )
                    write_total(
                        ax, mean + std, yi, mean, device, dataset,
                        mean / N_SLICES[dataset] if dataset in N_SLICES else None
                    )
                    end = max(end, mean + std)
                set_time_axis(ax, end, BAR_SHARE_3D if dataset in N_SLICES else BAR_SHARE_2D)
                draw_segments(
                    ax, segments, minutes=(device, dataset) in MINUTES_PANELS,
                    seconds=(device, dataset) in SECONDS_PANELS
                )
                style_axes(ax)
            ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
            ax.set_yticks(y)
            ax.set_yticklabels([row[0] for row in rows] if j == 0 else [], fontsize=fig2.SMALL_FONT_SIZE)
    label_grid(fig, axes)
    fig.text(
        0.5, axes[-1, 0].get_position().y0 - 0.22 / height, "Time per image (2d) or volume (3d) [s] ↓",
        ha="center", va="top", fontsize=fig2.MAX_FONT_SIZE, fontweight="bold", color=TEXT_COLOR
    )
    add_cards(fig, AUTOMATIC_CARDS)
    return fig


def plot_interactive(region=None, compact=False):
    samples, objects = load()
    rows = [(f"{PROMPTS[method]} {SIZE_NAMES[size]}", method, size) for method in PROMPTS for size in SIZES]
    y = row_positions([len(SIZES)] * len(PROMPTS))
    panel_height = (y.max() - y.min() + 1.2) * ROW_HEIGHT
    height = 0.3 + len(DEVICES) * (panel_height + 0.25) + 0.42
    fig = fig2.new_figure(height, region)
    axes = grid_axes(fig, len(DEVICES), len(DATASETS), panel_height, top=0.3)
    # Each row is one stacked bar on a linear time axis, as in panel a: the image encoder, once per image (2d) or
    # volume (3d), then the prompt encoder with the mask decoder for one object after its first prompt, in 3d through
    # all slices. The gray italic number is the decoder time per slice.
    for i, device in enumerate(DEVICES):
        for j, dataset in enumerate(DATASETS):
            ax = axes[i, j]
            obj = objects[(objects["device_tag"] == device) & (objects["dataset"] == dataset)]
            enc = samples[
                (samples["device_tag"] == device) & (samples["dataset"] == dataset)
                & samples["part"].isin(["encoder", "other"])
            ]
            if obj.empty:
                draw_pending(ax)
            else:
                encoder = enc.groupby(["method", "model", "sample"])["seconds"].sum() \
                    .groupby(["method", "model"]).agg(["mean", "std"])
                decoder = obj.groupby(["method", "model"])["seconds"].agg(["mean", "std"])
                per_slice = obj.groupby(["method", "model"])["seconds_per_slice"].mean()
                segments, end = [], 0.0
                for yi, (label, method, model) in zip(y, rows):
                    if (method, model) not in encoder.index or (method, model) not in decoder.index:
                        continue
                    enc_mean, enc_std = encoder.loc[(method, model)]
                    dec_mean, dec_std = decoder.loc[(method, model)]
                    mean = enc_mean + dec_mean
                    std = float(np.hypot(np.nan_to_num(enc_std), np.nan_to_num(dec_std)))
                    lower = min(std, mean)
                    ax.errorbar(
                        mean, yi, xerr=[[lower], [std]], color=fig2.GROUP_COLOR, linewidth=0.6, capsize=1.2, zorder=3
                    )
                    segments.append((
                        yi, [enc_mean, dec_mean], ["encoder", "mask_decoder"], mean - lower
                    ))
                    write_total(
                        ax, mean + std, yi, mean, device, dataset,
                        per_slice.loc[(method, model)] if dataset in N_SLICES else None
                    )
                    end = max(end, mean + std)
                set_time_axis(ax, end, BAR_SHARE_3D if dataset in N_SLICES else BAR_SHARE_2D)
                draw_segments(
                    ax, segments, minutes=(device, dataset) in MINUTES_PANELS,
                    seconds=(device, dataset) in SECONDS_PANELS
                )
                style_axes(ax)
            ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
            ax.set_yticks(y)
            ax.set_yticklabels([row[0] for row in rows] if j == 0 else [], fontsize=fig2.SMALL_FONT_SIZE)
    label_grid(fig, axes)
    fig.text(
        0.5, axes[-1, 0].get_position().y0 - 0.22 / height, "Time per object [s] ↓", ha="center", va="top",
        fontsize=fig2.MAX_FONT_SIZE, fontweight="bold", color=TEXT_COLOR
    )
    add_cards(fig, [("μSAM2", ["encoder", "mask_decoder"])])
    return fig


PLOTS = {
    "automatic_runtimes": ("automatic", "quantitative"),
    "interactive_runtimes": ("interactive", "quantitative"),
}


def make_plot(name, region=None, compact=False):
    return (plot_automatic if name == "automatic_runtimes" else plot_interactive)(region=region, compact=compact)


def main():
    names = list(PLOTS) + [COMBINED_NAME]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=names, default=names, help="Make only these plots.")
    args = parser.parse_args()
    set_style()
    fig2.check_style()
    fig2.OUTPUT_DIR = OUTPUT_DIR
    for name, (kind, style) in PLOTS.items():
        if name in args.only:
            fig2.save_figure(make_plot(name), name, kind, style)
    if COMBINED_NAME in args.only:
        fig2.save_combined(*fig2.plot_figure(PLOTS, make_plot), name=COMBINED_NAME, dpi=fig3.COMBINED_DPI)


if __name__ == "__main__":
    main()
