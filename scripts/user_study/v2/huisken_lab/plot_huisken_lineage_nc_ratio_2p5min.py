"""The N/C ratio of the Platynereis time-lapse with 2.5 min interval on the level of the lineage.

The N/C ratio of each cell comes from the cell table of 'analyze_huisken_nc_ratio_2p5min.py', only the cells that it
keeps are used. The plots are the ones of the 3-6 hpf time-lapse ('plot_huisken_lineage_ratio.py'):

- The lineage tree (default): one tree per root track over time. Each track is colored by the N/C ratio of its cell
  at each time point, gray where there is no ratio (the cells that are left out, e.g. around each division).
- The cell cycles (--cycles): the N/C ratio over the cell cycle of each track that is born and divides, normalized
  to 0 at the birth and 1 at the division. One panel per generation (the depth in the lineage tree, 0 for the
  nuclei of the first time point). The last panel shows the median ratio in the middle of each cycle per
  generation, with the sisters connected. Cycles shorter than --min_cycle_length time points are left out,
  because they are mostly false divisions.

The plots are saved next to the cell table (OUTPUT_DIR/nc_ratio).

Usage:
    python plot_huisken_lineage_nc_ratio_2p5min.py  # the lineage tree
    python plot_huisken_lineage_nc_ratio_2p5min.py --cycles  # the cell cycles
"""

import os
import argparse

import analyze_huisken_nc_ratio_2p5min as analysis
from plot_huisken_lineage_ratio import add_generations, plot_tree, plot_cycles

RATIO_LABEL = "N/C ratio (nucleus / cytoplasm volume)"
FIRST_TIMEPOINT, INTERVAL_MIN = analysis.base.TIMEPOINTS[0], analysis.base.INTERVAL_MIN


def to_minutes(t):
    return t * INTERVAL_MIN


def load_data():
    """Load the kept cells of the cell table, with the column names of the 3-6 hpf plots, and the lineage."""
    table = analysis.load_cell_table()
    if "outlier" not in table.columns:
        raise ValueError(f"{analysis.CELL_TABLE_PATH} has no outlier column, run the analysis again.")
    lineage = add_generations(analysis.load_lineage().drop(columns="divides"))
    table = table[table["outlier"] == ""].rename(columns={"track_id": "nucleus_id", "nc_ratio": "ratio"})
    unknown = set(table["nucleus_id"]) - set(lineage.index)
    if unknown:
        raise ValueError(f"{len(unknown)} tracks of the cell table are not in the lineage, run the analysis again.")
    return table, lineage


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cycles", action="store_true", help="Plot the cell cycles instead of the lineage tree.")
    parser.add_argument(
        "--min_cycle_length", type=int, default=10,
        help="The minimal number of time points of a cell cycle (for --cycles)."
    )
    args = parser.parse_args()
    table, lineage = load_data()
    if args.cycles:
        plot_cycles(
            table, lineage, None, args.min_cycle_length, os.path.join(analysis.RESULT_DIR, "lineage_cycles.png"),
            ratio_label=RATIO_LABEL, title="N/C ratio over the cell cycle (2.5 min time-lapse)",
        )
    else:
        plot_tree(
            table, lineage, None, os.path.join(analysis.RESULT_DIR, "lineage_tree.png"),
            to_time=to_minutes, step=INTERVAL_MIN, shaded_timepoints=(),
            time_label=f"Time (min after TL{FIRST_TIMEPOINT})", ratio_label=RATIO_LABEL,
            title="N/C ratio on the lineage (2.5 min time-lapse); gray: no ratio",
        )


if __name__ == "__main__":
    main()
