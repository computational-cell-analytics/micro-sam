"""Correct the tracks of the Platynereis time-lapse with 2.5 min interval, and measure the N/C ratio again.

In the tracks of 'track_huisken_timelapse_2p5min.py', nine divisions are false. They were found among the daughters
that vanish within five time points, and checked in the raw nucleus channel:
- FALSE_SPLITS: the segmentation cuts one intact nucleus in two pieces for a few time points. The pieces become one
  track again.
- SWAPS: next to track 276 a third nucleus moves in and takes over its id, so that the tracks 276 and 281 seem to
  divide. The third nucleus is a track of its own (378) from the first time point at which it is there.
Other wrong divisions, with daughters that live longer, may be left.

The results are written to --output_dir, the original tracks are only read:
- 'nuclei_tracks_fixed.h5': the tracked nuclei with the new ids, 'lineage' and 'tracks', as in the original.
- 'track_ids.csv': the new id of each original track at each time point.
- 'nc_ratio': the tables of 'analyze_huisken_nc_ratio_2p5min.py', measured with its functions.

Usage:
    python correct_huisken_tracks_2p5min.py --output_dir <DIR>
    python correct_huisken_tracks_2p5min.py --output_dir <DIR> --check 0 41  # the original tracks, to test the code
"""

import os
import argparse
from multiprocessing import get_context

import h5py
import numpy as np
import pandas as pd

import analyze_huisken_nc_ratio_2p5min as analysis

# Track -> its false daughters.
FALSE_SPLITS = {
    35: (40, 41), 38: (44, 45), 47: (159, 160), 100: (112, 113), 139: (165, 166), 210: (233, 234), 334: (403, 404)
}
# (Original track, first and last time point) -> new track.
SWAPS = {
    (375, 74, 74): 276, (378, 75, 76): 276, (375, 77, 78): 276, (415, 80, 85): 276, (412, 79, 85): 281,
    (378, 77, 78): 378, (375, 79, 85): 378
}
NEW_ROOTS = (378,)


def get_new_id(track, t):
    """The corrected id of an original track at a time point."""
    for (old, first, last), new in SWAPS.items():
        if track == old and first <= t <= last:
            return new
    for parent, daughters in FALSE_SPLITS.items():
        if track in daughters:
            return parent
    return track


def correct_lineage(lineage, track_ids):
    """The lineage table with the new ids, from the original one and the table of the new ids."""
    spans = track_ids.groupby("new_id")["t"].agg(t_start="min", t_end="max")
    parents = []
    for track, t_start in spans["t_start"].items():
        parent = 0 if track in NEW_ROOTS else int(lineage.at[track, "parent_id"])
        parents.append(get_new_id(parent, t_start - 1) if parent else 0)
    return spans.assign(parent_id=parents).rename_axis("track_id").reset_index()


def write_tracks(output_dir):
    """Write the corrected tracks and the table of the new ids."""
    path = os.path.join(output_dir, "nuclei_tracks_fixed.h5")
    rows, centers = [], []
    with h5py.File(analysis.TRACKS_PATH, "r") as f, h5py.File(path, "w") as out:
        lineage = pd.DataFrame(f["lineage"][:], columns=analysis.LINEAGE_COLUMNS).set_index("track_id")
        source = f["segmentation"]
        target = out.create_dataset(
            "segmentation", shape=source.shape, dtype=source.dtype, chunks=source.chunks, compression="gzip"
        )
        target.attrs.update(source.attrs)
        for t in range(len(source)):
            labels = source[t]
            nonzero = np.nonzero(labels)
            values = labels[nonzero]
            lookup = np.arange(values.max() + 1, dtype=labels.dtype)
            for track in np.unique(values):
                lookup[track] = get_new_id(int(track), t)
                rows.append((int(track), t, int(lookup[track])))
            values = lookup[values]
            labels[nonzero] = values
            target[t] = labels
            sizes = np.bincount(values)
            means = [np.bincount(values, weights=axis) / np.maximum(sizes, 1) for axis in nonzero]
            centers.extend((i, t, *(mean[i] for mean in means)) for i in np.flatnonzero(sizes))
        track_ids = pd.DataFrame(rows, columns=["track_id", "t", "new_id"])
        corrected = correct_lineage(lineage, track_ids)
        out["timepoints"] = f["timepoints"][:]
        out["lineage"] = corrected[analysis.LINEAGE_COLUMNS].to_numpy("int64")
        out["lineage"].attrs["columns"] = analysis.LINEAGE_COLUMNS
        out["tracks"] = np.array(sorted(centers), "float32")
        out["tracks"].attrs["columns"] = ["track_id", "t", "z", "y", "x"]
    track_ids.to_csv(os.path.join(output_dir, "track_ids.csv"), index=False)
    before, after = (table.loc[table["parent_id"] > 0, "parent_id"].nunique() for table in (lineage, corrected))
    print(f"{len(lineage)} tracks -> {len(corrected)}, {before} divisions -> {after}")


def set_paths(output_dir, tracks_path):
    """Let the functions of the analysis read these tracks and write to 'output_dir'."""
    analysis.TRACKS_PATH = tracks_path
    analysis.RESULT_DIR = os.path.join(output_dir, "nc_ratio")
    analysis.CELL_TABLE_PATH = os.path.join(analysis.RESULT_DIR, "nc_ratio_cells.tsv")
    analysis.NUCLEUS_TABLE_PATH = os.path.join(analysis.RESULT_DIR, "nuclei.tsv")
    os.makedirs(os.path.join(analysis.RESULT_DIR, "timepoints"), exist_ok=True)


def measure_one(args):
    output_dir, tracks_path, t = args
    set_paths(output_dir, tracks_path)
    cache = os.path.join(analysis.RESULT_DIR, "timepoints")
    with h5py.File(tracks_path, "r") as f:
        index = int(np.flatnonzero(f["timepoints"][:] == t)[0])
        tables = analysis.measure_timepoint(index, t, f["segmentation"])
    for table, name in zip(tables, ("cells", "nuclei")):
        table.insert(0, "timepoint", t)
        table.insert(1, "t", index)
        table.to_csv(os.path.join(cache, f"TL{t}_{name}.tsv"), sep="\t", index=False)


def measure(output_dir, tracks_path, timepoints, n_workers):
    """Measure the time points in parallel, and write the tables with the outliers, the summary and the counts."""
    with get_context("spawn").Pool(n_workers) as pool:
        pool.map(measure_one, [(output_dir, tracks_path, t) for t in timepoints], chunksize=1)
    set_paths(output_dir, tracks_path)
    analysis.measure(timepoints)  # joins the tables of the time points
    table = analysis.load_cell_table(analysis.CELL_TABLE_PATH)
    table["outlier"] = analysis.find_outliers(table, analysis.load_lineage(tracks_path))
    table.to_csv(analysis.CELL_TABLE_PATH, sep="\t", index=False, na_rep="nan")
    summary = analysis.summarize(table)
    summary.to_csv(
        os.path.join(analysis.RESULT_DIR, "nc_ratio_summary.tsv"), sep="\t", index=False, float_format="%.4f"
    )
    analysis.count_cells(table).to_csv(os.path.join(analysis.RESULT_DIR, "cell_counts.tsv"), sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True, help="The folder for the corrected tracks and the tables.")
    parser.add_argument("--check", type=int, nargs="+", help="Measure the original tracks at these time point indices.")
    parser.add_argument("--n_workers", type=int, default=4)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    timepoints = list(analysis.base.TIMEPOINTS)
    if args.check:
        measure(args.output_dir, analysis.TRACKS_PATH, [timepoints[i] for i in args.check], args.n_workers)
        return
    write_tracks(args.output_dir)
    measure(args.output_dir, os.path.join(args.output_dir, "nuclei_tracks_fixed.h5"), timepoints, args.n_workers)


if __name__ == "__main__":
    main()
