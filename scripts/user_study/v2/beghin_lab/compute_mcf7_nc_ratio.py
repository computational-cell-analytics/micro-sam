"""The nucleus-to-cytoplasm (N/C) ratio of the cells of the MCF7 spheroids of the Beghin lab.

Cytoplasm volume = cell volume - nucleus volume, N/C ratio = nucleus volume / cytoplasm volume (see nc_ratio.py in
the parent folder). The cells and nuclei are those of 'segment_mcf7_spheroids.py'. A nucleus belongs to the cell
that holds most of it (at least half); a cell can hold several nuclei or nucleus fragments (e.g. during or after a
division), its nucleus volume is the sum over them. The volumes are in um^3.

A cell is not used for the plots and the summary if, in this order (column 'excluded' of the table):
- 'small': its label has less than MIN_CELL_SIZE voxels. These are fragments, smaller than a regular nucleus.
- 'no nucleus': no nucleus belongs to it.
- 'border': it touches the border of the volume (the spheroids s21 and s23 are cut by the first z-slice), so its
  volume is incomplete.

Outputs:
- nc_ratio.csv in --result_dir (by default NC_RATIO_DIR): one row per cell of the three stacks, with the columns of
  compute_nc_ratio, 'stack', 'cell_label_voxels' and 'excluded'.
- In --plot_dir (by default the folder 'plots' in --result_dir):
  - nc_ratio_histogram.png: the histogram of the N/C ratio of the used cells, per stack.
  - nuclei_per_cell.png: the number of nuclei per used cell, per stack.

Example:
    python compute_mcf7_nc_ratio.py  # the table and the plots
    python compute_mcf7_nc_ratio.py --plot  # only the plots, from the saved table
    python compute_mcf7_nc_ratio.py --plot --result_dir ../results/spheroids-lm  # the plots of a copy of the table
"""
import os
import sys
import argparse

import tifffile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from segment_mcf7_spheroids import CELLS_RUN, NUCLEI_RUN, OUTPUT_DIR, STACKS, VOXEL_SIZE, output_path

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from nc_ratio import compute_nc_ratio  # noqa: E402

NC_RATIO_DIR = os.path.join(OUTPUT_DIR, "nc_ratio")
TABLE_NAME, HISTOGRAM_NAME, NUCLEI_NAME = "nc_ratio.csv", "nc_ratio_histogram.png", "nuclei_per_cell.png"
VOLUME_COLUMNS = ("cell_volume", "nucleus_volume", "cytoplasm_volume")
# Cells with fewer voxels are fragments: a regular nucleus has more (25th percentile of the nuclei: 3200 - 4300).
MIN_CELL_SIZE = 3000
BIN_WIDTH = 0.1
# One color per stack, in both plots.
STACK_COLORS = {21: "#257de0", 23: "#f47230", 33: "#00b894"}
TEXT, AXIS, GRID = "#191919", "#666666", "#d9d9d9"


def compute_table():
    """Compute the N/C ratio of all cells of the three stacks and mark the cells that are not used."""
    tables = []
    for stack in STACKS:
        cells = tifffile.imread(output_path(stack, run=CELLS_RUN))
        nuclei = tifffile.imread(output_path(stack, run=NUCLEI_RUN))
        table = compute_nc_ratio(cells, nuclei, voxel_size=VOXEL_SIZE, unit="um")
        assert table.attrs["volume_unit"] == "um^3"
        table = table.rename(columns={name: f"{name}_um3" for name in VOLUME_COLUMNS})
        table.insert(0, "stack", f"s{stack}")
        table["cell_label_voxels"] = np.bincount(cells.ravel())[table["cell_id"].to_numpy()]
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)

    table["excluded"] = ""
    for reason, mask in (
        ("small", table["cell_label_voxels"] < MIN_CELL_SIZE), ("no nucleus", table["n_nuclei"] == 0),
        ("border", table["cell_on_border"]),
    ):
        table.loc[mask & (table["excluded"] == ""), "excluded"] = reason
    return table


def style_axis(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=AXIS, length=3)
    ax.tick_params(axis="y", length=0)


def plot_histogram(table, plot_path):
    """Plot the histogram of the N/C ratio of the used cells, one panel per stack with the same bins."""
    used = table[table["excluded"] == ""]
    bins = np.arange(0, np.ceil(used["nc_ratio"].max() / BIN_WIDTH) * BIN_WIDTH + BIN_WIDTH / 2, BIN_WIDTH)
    fig, axes = plt.subplots(len(STACKS), 1, figsize=(7, 2.3 * len(STACKS) + 0.6), dpi=200, sharex=True, sharey=True)
    for ax, stack in zip(axes, STACKS):
        ratio = used[used["stack"] == f"s{stack}"]["nc_ratio"].to_numpy()
        median, (q25, q75) = np.median(ratio), np.percentile(ratio, [25, 75])
        ax.hist(ratio, bins=bins, color=STACK_COLORS[stack], edgecolor="white", linewidth=1.0)
        ax.axvline(median, color=TEXT, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.annotate(
            f"median {median:.2f}\n(quartiles {q25:.2f} - {q75:.2f})", xy=(median, 1),
            xycoords=("data", "axes fraction"), xytext=(6, -4), textcoords="offset points", va="top", ha="left",
            fontsize=9, color=TEXT,
        )
        ax.set_title(f"Spheroid s{stack} (n = {len(ratio)} cells)", loc="left", fontsize=10, color=TEXT)
        ax.set_ylabel("Number of cells", color=TEXT)
        style_axis(ax)
    axes[-1].set_xlabel("N/C ratio (nucleus volume / cytoplasm volume)", color=TEXT)
    axes[-1].set_xlim(0, bins[-1])
    # Room for the annotation of the median above the bars.
    highest = max(np.histogram(ratio, bins=bins)[0].max() for _, ratio in used.groupby("stack")["nc_ratio"])
    axes[-1].set_ylim(0, 1.4 * highest)
    fig.suptitle("N/C ratio of the cells of the MCF7 spheroids", x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Histogram of {len(used)} cells: {plot_path}")


def plot_nuclei_per_cell(table, plot_path):
    """Plot the share of the used cells with 1, 2, ... nuclei, one bar per stack."""
    used = table[table["excluded"] == ""]
    numbers = np.arange(1, used["n_nuclei"].max() + 1)
    width = 0.8 / len(STACKS)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for i, stack in enumerate(STACKS):
        n_nuclei = used[used["stack"] == f"s{stack}"]["n_nuclei"]
        counts = np.array([(n_nuclei == number).sum() for number in numbers])
        shares = 100 * counts / len(n_nuclei)
        positions = numbers + (i - (len(STACKS) - 1) / 2) * width
        ax.bar(positions, shares, width=width, color=STACK_COLORS[stack], edgecolor="white", linewidth=1.5,
               label=f"s{stack} (n = {len(n_nuclei)} cells)")
        for position, share, count in zip(positions, shares, counts):
            ax.annotate(str(count), xy=(position, share), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(numbers)
    ax.set_xlabel("Number of nuclei in the cell", color=TEXT)
    ax.set_ylabel("Share of the cells of the spheroid (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_title("Nuclei per cell in the MCF7 spheroids (number of cells on the bars)", loc="left", fontsize=11,
                 color=TEXT)
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Nuclei per cell of {len(used)} cells: {plot_path}")


def print_summary(table):
    reasons = pd.crosstab(table["stack"], table["excluded"].replace("", "used"))
    reasons.insert(0, "cells", reasons.sum(axis=1))
    print(reasons.to_string())
    used = table[table["excluded"] == ""]
    print("Nuclei per used cell:")
    print(pd.crosstab(used["stack"], used["n_nuclei"]).to_string())
    for column in ("nc_ratio", "cell_volume_um3", "nucleus_volume_um3"):
        print(f"{column} of the used cells (25th percentile, median, 75th percentile):")
        print(used.groupby("stack")[column].quantile([0.25, 0.5, 0.75]).unstack().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="Only plot, from the saved table.")
    parser.add_argument("--result_dir", default=NC_RATIO_DIR, help="The folder of the table.")
    parser.add_argument("--plot_dir", help="The folder for the plots, by default 'plots' in --result_dir.")
    args = parser.parse_args()

    plot_dir = args.plot_dir or os.path.join(args.result_dir, "plots")
    os.makedirs(args.result_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    table_path = os.path.join(args.result_dir, TABLE_NAME)
    if args.plot:
        table = pd.read_csv(table_path)
        table["excluded"] = table["excluded"].fillna("")
    else:
        table = compute_table()
        table.to_csv(table_path, index=False)
        print(f"Table: {table_path}")
    print_summary(table)
    plot_histogram(table, os.path.join(plot_dir, HISTOGRAM_NAME))
    plot_nuclei_per_cell(table, os.path.join(plot_dir, NUCLEI_NAME))


if __name__ == "__main__":
    main()
