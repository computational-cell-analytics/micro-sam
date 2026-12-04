"""The nucleus-to-cytoplasm (N/C) ratio over the Platynereis time-lapse with 2.5 min interval (huisken_data/
classic_lsm/timelapse_2.5min), from the accepted nuclei, cells and tracks (see README.md).

Cytoplasm volume = cell volume - nucleus volume, N/C ratio = nucleus volume / cytoplasm volume ('nc_ratio.py' in the
parent folder). The volumes are in voxels, the tifs have no voxel size; the ratio does not depend on it. This
replaces the cell / nucleus volume ratio R of the 3-6 hpf time-lapse ('analyze_huisken_volume_ratio.py'):
N/C = 1 / (R - 1).

The measurement ('measure_timepoint'), per time point:
- The nuclei are the tracked nuclei, so the nucleus id is the track id. Two pieces of one nucleus that the fix of
  the lineage has merged into one track count as one nucleus.
- At the time points of SEED_SHIFTS the nucleus channel is offset from the membrane channel. The nuclei are shifted
  as they were for the seeds of the cells, so that each nucleus lies in its cell.
- A nucleus that the post-processing of the nuclei has changed is the chromatin of a dividing cell ('chromatin').

The cells that are left out of the ratio ('find_outliers', the column 'outlier' of the cell table). Their numbers
are printed and the reasons are, from the last to the first that applies:
- several_nuclei / no_nucleus: the cell does not have exactly one nucleus. These are the two daughter nuclei of a
  division before the new membrane is found, and cells that the cell segmentation has joined.
- nucleus_outside: less than MIN_NUCLEUS_IN_CELL of the nucleus is in the cell (a track in two cells).
- mitosis: the nucleus is chromatin without a nuclear volume. These are the last MITOSIS_BEFORE time points of a
  track that divides and the first MITOSIS_AFTER time points of a daughter (the nucleus volume drops to about half
  two time points before the division and is at its minimum one time point after it), and the 'chromatin' nuclei.
  The divisions are not synchronous here, so the time points of mitosis are taken from the lineage, per track.
- nucleus_drop: the nucleus is below MIN_NUCLEUS_FRACTION of its largest volume in the PREVIOUS_TIMEPOINTS before,
  the rule of the 3-6 hpf time-lapse. It finds condensed chromatin where the lineage has no division.
- volume_jump: the cell volume differs by more than MAX_VOLUME_FACTOR from the median of its track. A cell does not
  grow during the cleavages, and a track is one cell cycle, so the volume of a cell is constant over its track
  (within 0.83 to 1.29 of the median for 80 % of the cells). The jumps are small cells that take over a large
  inner cell at some time points, where the membrane between them is parallel to the imaging plane, and the
  inner cells that lose this volume.
- small_cytoplasm: the N/C ratio is above MAX_NC_RATIO, the cell is little more than its nucleus (the MIN_RATIO of
  1.5 of the 3-6 hpf time-lapse). These are flat cells in the bright surface of the embryo.

The plot shows the median and the quartiles of the N/C ratio of the kept cells at each time point, and the number
of cells: the tracked nuclei, the segmented cells and the cells that are kept for the ratio.

All results are in OUTPUT_DIR/nc_ratio: 'nc_ratio_cells.tsv' (one row per cell and time point), 'nuclei.tsv' (one
row per object of the nucleus segmentation), 'nc_ratio_summary.tsv', 'cell_counts.tsv' and 'nc_ratio.png'.

Usage:
    python analyze_huisken_nc_ratio_2p5min.py  # the tables and the plot (measured time points are cached)
    python analyze_huisken_nc_ratio_2p5min.py --plot  # the filters and the plot, from the saved cell table
"""

import os
import sys
import json
import time
import argparse

import h5py
import tifffile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import segment_huisken_timelapse_2p5min as base
from track_huisken_timelapse_2p5min import TRACKING_DIR

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from nc_ratio import compute_nc_ratio, count_overlaps  # noqa: E402

RESULT_DIR = os.path.join(base.OUTPUT_DIR, "nc_ratio")
TRACKS_PATH = os.path.join(TRACKING_DIR, "nuclei_tracks_fixed.h5")
CELL_TABLE_PATH = os.path.join(RESULT_DIR, "nc_ratio_cells.tsv")
NUCLEUS_TABLE_PATH = os.path.join(RESULT_DIR, "nuclei.tsv")
LINEAGE_COLUMNS = ["track_id", "t_start", "t_end", "parent_id"]

MIN_NUCLEUS_OVERLAP = 0.5
MIN_NUCLEUS_IN_CELL = 0.9
MITOSIS_BEFORE, MITOSIS_AFTER = 2, 2
MIN_NUCLEUS_FRACTION, PREVIOUS_TIMEPOINTS = 0.5, 3
MAX_VOLUME_FACTOR = 2.0
MAX_NC_RATIO = 2.0
MIN_CELLS = 5

LINE_COLOR, CELL_COLOR, KEPT_COLOR, GUIDE_COLOR, TEXT_COLOR = "#2a78d6", "#a3a29c", "#eb6834", "#bdbcb6", "#52514e"


def measure_timepoint(index, t, tracks):
    """Measure the cells and the nuclei of one time point.

    Args:
        index: The index of the time point in the tracking result.
        t: The TL number of the time point.
        tracks: The 'segmentation' dataset of the tracking result.

    Returns:
        The table of the cells, see 'compute_nc_ratio', with the track id as 'nucleus_id'.
        The table of the nuclei: one row per object of the nucleus segmentation with its track and its cell.
    """
    cells = tifffile.imread(base.output_path(base.WATERSHED_RUN, t))
    nuclei = tifffile.imread(base.final_path(base.NUCLEI_RUN, t))
    model_nuclei = tifffile.imread(base.output_path(base.NUCLEI_RUN, t))
    tracked = tracks[index]
    assert np.array_equal(tracked > 0, nuclei > 0), f"TL{t}: the tracks are not from the current nuclei"

    # The objects that the post-processing has changed or added: other voxels than the object of the model.
    sizes, model_sizes = np.bincount(nuclei.ravel()), np.bincount(model_nuclei.ravel())
    same = np.bincount(nuclei[nuclei == model_nuclei], minlength=len(sizes))
    model_sizes = np.pad(model_sizes, (0, max(len(sizes) - len(model_sizes), 0)))[:len(sizes)]
    changed = (same != sizes) | (model_sizes != sizes)
    del model_nuclei

    shift = base.SEED_SHIFTS.get(t, (0, 0))
    if any(shift):  # The embryo is far from the border of the frame, so nothing wraps around.
        nuclei, tracked = np.roll(nuclei, shift, axis=(1, 2)), np.roll(tracked, shift, axis=(1, 2))

    mask = nuclei > 0
    pairs = np.unique(np.stack([nuclei[mask], tracked[mask]]), axis=1)
    assert len(np.unique(pairs[0])) == pairs.shape[1], f"TL{t}: a nucleus with two tracks"
    track_of = dict(zip(pairs[0].tolist(), pairs[1].tolist()))

    cell_table = compute_nc_ratio(cells, tracked, min_overlap=MIN_NUCLEUS_OVERLAP, slab_size=cells.shape[0])

    # The cell of each object of the nucleus segmentation.
    overlaps, _, border_ids = count_overlaps(cells, nuclei, slab_size=cells.shape[0])
    overlaps = overlaps[overlaps["nucleus_id"] != 0]
    in_cells = overlaps[overlaps["cell_id"] != 0].sort_values(["nucleus_id", "size"], ascending=[True, False])
    in_cells = in_cells.drop_duplicates("nucleus_id").set_index("nucleus_id")
    nucleus_table = pd.DataFrame({"nucleus_id": np.flatnonzero(sizes)[1:]})
    ids = nucleus_table["nucleus_id"]
    nucleus_table["track_id"] = ids.map(track_of)
    nucleus_table["nucleus_volume"] = sizes[ids]
    nucleus_table["chromatin"] = changed[ids]
    nucleus_table["on_border"] = ids.isin(border_ids)
    overlap = ids.map(in_cells["size"]).fillna(0)
    matched = overlap >= MIN_NUCLEUS_OVERLAP * nucleus_table["nucleus_volume"]
    nucleus_table["cell_id"] = ids.map(in_cells["cell_id"]).where(matched, 0).astype("int64")

    # All tracks of each cell and whether one of its nuclei is chromatin.
    in_cell = nucleus_table[nucleus_table["cell_id"] != 0].groupby("cell_id")
    cell_ids = cell_table["cell_id"]
    cell_table["n_nucleus_objects"] = cell_ids.map(in_cell.size()).fillna(0).astype("int64")
    track_ids = in_cell["track_id"].apply(lambda values: ";".join(str(v) for v in sorted(set(values))))
    cell_table["track_ids"] = cell_ids.map(track_ids).fillna("")
    cell_table["chromatin"] = cell_ids.map(in_cell["chromatin"].any()).fillna(False).astype(bool)
    return cell_table, nucleus_table


def measure(timepoints, force=False):
    """Measure all time points and save the tables. The tables of the time points are cached."""
    cache_dir = os.path.join(RESULT_DIR, "timepoints")
    os.makedirs(cache_dir, exist_ok=True)
    cell_tables, nucleus_tables = [], []
    with h5py.File(TRACKS_PATH, "r") as f:
        index_of = {int(t): index for index, t in enumerate(f["timepoints"][:])}
        for t in timepoints:
            paths = [os.path.join(cache_dir, f"TL{t}_{name}.tsv") for name in ("cells", "nuclei")]
            if force or not all(os.path.exists(path) for path in paths):
                start = time.time()
                tables = measure_timepoint(index_of[t], t, f["segmentation"])
                for table, path in zip(tables, paths):
                    table.insert(0, "timepoint", t)
                    table.insert(1, "t", index_of[t])
                    table.to_csv(path + ".tmp", sep="\t", index=False)
                    os.replace(path + ".tmp", path)
                print(f"TL{t}: {len(tables[0])} cells, {len(tables[1])} nuclei, {time.time() - start:.0f} s")
            cell_tables.append(pd.read_csv(paths[0], sep="\t", keep_default_na=False, na_values=[""],
                                           dtype={"track_ids": str}))
            nucleus_tables.append(pd.read_csv(paths[1], sep="\t"))
    cells, nuclei = pd.concat(cell_tables, ignore_index=True), pd.concat(nucleus_tables, ignore_index=True)
    cells = cells.rename(columns={"nucleus_id": "track_id"})
    cells["track_ids"] = cells["track_ids"].fillna("")
    for table in (cells, nuclei):
        table.insert(2, "minutes", table["t"] * base.INTERVAL_MIN)
    cells.to_csv(CELL_TABLE_PATH, sep="\t", index=False, na_rep="nan")
    nuclei.to_csv(NUCLEUS_TABLE_PATH, sep="\t", index=False)
    print(f"Saved {len(cells)} cells to {CELL_TABLE_PATH} and {len(nuclei)} nuclei to {NUCLEUS_TABLE_PATH}")
    with open(os.path.join(RESULT_DIR, "measure.json"), "w") as f:
        json.dump({"tracks": TRACKS_PATH, "cells": base.run_dir(base.WATERSHED_RUN),
                   "nuclei": os.path.dirname(base.final_path(base.NUCLEI_RUN, timepoints[0])),
                   "min_nucleus_overlap": MIN_NUCLEUS_OVERLAP,
                   "nuclei_shifts_yx": {str(t): list(shift) for t, shift in base.SEED_SHIFTS.items()}}, f, indent=2)
    return cells, nuclei


def load_cell_table():
    if not os.path.exists(CELL_TABLE_PATH):
        raise FileNotFoundError(f"{CELL_TABLE_PATH} does not exist, run 'python analyze_huisken_nc_ratio_2p5min.py'.")
    return pd.read_csv(CELL_TABLE_PATH, sep="\t", keep_default_na=False, na_values=["nan"], dtype={"track_ids": str})


def load_lineage():
    """The lineage of the tracks, with the track id as index and whether the track divides."""
    with h5py.File(TRACKS_PATH, "r") as f:
        lineage = pd.DataFrame(f["lineage"][:], columns=LINEAGE_COLUMNS).set_index("track_id")
    lineage["divides"] = lineage.index.isin(lineage["parent_id"])
    return lineage


def find_outliers(table, lineage):
    """Name the reason that leaves each cell out of the ratio, or leave it empty for the cells that are kept.

    Args:
        table: The table of the cells of all time points.
        lineage: The lineage of the tracks, see 'load_lineage'.

    Returns:
        The reason for each row of the table.
    """
    table = table.sort_values(["track_id", "t"])
    single = table[table["n_nuclei"] == 1]
    track = lineage.reindex(single["track_id"]).set_index(single.index)
    before_division = track["divides"] & (track["t_end"] - single["t"] < MITOSIS_BEFORE)
    after_division = (track["parent_id"] > 0) & (single["t"] - track["t_start"] < MITOSIS_AFTER)
    mitosis = before_division | after_division | single["chromatin"]

    volumes = single.groupby("track_id")
    previous_max = volumes["nucleus_volume"].transform(
        lambda volume: volume.shift(1).rolling(PREVIOUS_TIMEPOINTS, min_periods=1).max()
    )
    nucleus_drop = single["nucleus_volume"] < MIN_NUCLEUS_FRACTION * previous_max
    volume_factor = single["cell_volume"] / volumes["cell_volume"].transform("median")
    volume_jump = (volume_factor > MAX_VOLUME_FACTOR) | (volume_factor < 1 / MAX_VOLUME_FACTOR)

    outlier = pd.Series("", index=table.index)
    outlier[single.index[single["nc_ratio"] > MAX_NC_RATIO]] = "small_cytoplasm"
    outlier[single.index[volume_jump]] = "volume_jump"
    outlier[single.index[nucleus_drop]] = "nucleus_drop"
    outlier[single.index[mitosis]] = "mitosis"
    outlier[single.index[single["nucleus_fraction_in_cell"] < MIN_NUCLEUS_IN_CELL]] = "nucleus_outside"
    outlier[table["n_nuclei"] > 1] = "several_nuclei"
    outlier[table["n_nuclei"] == 0] = "no_nucleus"
    return outlier.sort_index()


def summarize(table):
    """The N/C ratio of the kept cells of each time point: median, quartiles and mean."""
    kept = table[table["outlier"] == ""]
    ratio = kept.groupby(["t", "timepoint", "minutes"])["nc_ratio"]
    summary = ratio.agg(n_cells="size", median_nc_ratio="median", mean_nc_ratio="mean")
    summary.insert(2, "q25_nc_ratio", ratio.quantile(0.25))
    summary.insert(3, "q75_nc_ratio", ratio.quantile(0.75))
    summary["n_outliers"] = (table["outlier"] != "").groupby([table[name] for name in summary.index.names]).sum()
    return summary.reset_index()


def count_cells(table):
    """The number of tracked nuclei, of cells and of the cells kept for the ratio at each time point."""
    nuclei = pd.read_csv(NUCLEUS_TABLE_PATH, sep="\t")
    counts = nuclei.groupby(["t", "timepoint", "minutes"])["track_id"].nunique().rename("n_nuclei").reset_index()
    counts["n_cells"] = counts["t"].map(table.groupby("t").size()).fillna(0).astype("int64")
    counts["n_kept"] = counts["t"].map((table["outlier"] == "").groupby(table["t"]).sum()).fillna(0).astype("int64")
    return counts


def draw_ratio(ax, summary):
    # The time points with too few cells are gaps in the line.
    reliable = summary.where(summary["n_cells"] >= MIN_CELLS)
    ax.fill_between(
        summary["minutes"], reliable["q25_nc_ratio"], reliable["q75_nc_ratio"], color=LINE_COLOR, alpha=0.2,
        linewidth=0, label="quartiles"
    )
    ax.plot(summary["minutes"], reliable["median_nc_ratio"], color=LINE_COLOR, linewidth=2, label="median")
    ax.plot(summary["minutes"], reliable["mean_nc_ratio"], color=LINE_COLOR, linewidth=1, linestyle="--", label="mean")
    ax.set_ylabel("N/C ratio (nucleus / cytoplasm volume)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)


def draw_counts(ax, counts):
    series = [
        ("n_nuclei", "tracked nuclei", LINE_COLOR), ("n_cells", "cells", CELL_COLOR),
        ("n_kept", "cells in the ratio", KEPT_COLOR),
    ]
    for column, label, color in series:
        ax.plot(counts["minutes"], counts[column], color=color, linewidth=2, label=label)
    ax.axhline(MIN_CELLS, color=GUIDE_COLOR, linewidth=1, linestyle=":")
    ax.set_xlabel(f"Time (min after TL{base.TIMEPOINTS[0]})")
    ax.set_ylabel("Number of cells")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)


def add_timepoint_axis(ax):
    """A second x axis with the TL number of the time points."""
    step = base.TIMEPOINTS[1] - base.TIMEPOINTS[0]
    to_timepoint = (lambda minutes: base.TIMEPOINTS[0] + minutes / base.INTERVAL_MIN * step)
    to_minutes = (lambda timepoint: (timepoint - base.TIMEPOINTS[0]) / step * base.INTERVAL_MIN)
    top = ax.secondary_xaxis("top", functions=(to_timepoint, to_minutes))
    top.set_xlabel("Time point (TL)", fontsize=8, color=TEXT_COLOR)
    top.tick_params(labelsize=8, colors=TEXT_COLOR)
    return top


def plot_ratio(summary, counts, path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    draw_ratio(axes[0], summary)
    add_timepoint_axis(axes[0])
    draw_counts(axes[1], counts)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved the plot to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="Only the filters and the plot, from the saved table.")
    parser.add_argument("--force", action="store_true", help="Measure again the time points that are cached.")
    args = parser.parse_args()
    if not args.plot:
        measure(list(base.TIMEPOINTS), args.force)
    table = load_cell_table().drop(columns="outlier", errors="ignore")
    table["outlier"] = find_outliers(table, load_lineage())
    table.to_csv(CELL_TABLE_PATH, sep="\t", index=False, na_rep="nan")
    print(f"Saved the table of the cells to {CELL_TABLE_PATH}")
    reasons = table["outlier"].replace("", "kept").value_counts()
    print("Cells:", ", ".join(f"{reason}: {count}" for reason, count in reasons.items()))

    summary = summarize(table)
    summary_path = os.path.join(RESULT_DIR, "nc_ratio_summary.tsv")
    summary.to_csv(summary_path, sep="\t", index=False, float_format="%.4f")
    print(f"Saved the summary to {summary_path}")
    counts = count_cells(table)
    counts_path = os.path.join(RESULT_DIR, "cell_counts.tsv")
    counts.to_csv(counts_path, sep="\t", index=False)
    print(f"Saved the cell numbers to {counts_path}")
    plot_ratio(summary, counts, os.path.join(RESULT_DIR, "nc_ratio.png"))


if __name__ == "__main__":
    main()
