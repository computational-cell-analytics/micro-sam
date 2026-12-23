"""Collect the final results of Figure 5 (automatic and interactive tracking) into the tables that
'plots_for_figure5.py' reads, in the layout of the earlier tables (now in '../unisam2/').

Automatic ('cells_automatic_tracking_results.csv'): the central table of 'evaluate_automatic_tracking.py --collect'
(Trackastra links the segmentation of each frame; Fluo-N3DL-TRIC sequence 02 is left out for all methods, see
EXCLUDED_SEQUENCES there). micro-sam2 is the Hiera-U decoder of hvit_l_cells in AIS mode ('--method hiera_u'); the
rows of the registry micro-sam2 model (AIS and APG) are dropped, and the Hiera-U rows are named 'hvit_l' like the
micro-sam2 rows of the other figure tables, so that the plot script reads them as micro-sam2.

Interactive ('cells_interactive_tracking_results.csv'): copied unchanged from '../figures', since interactive tracking
does not use the decoder.

    python collect_figure5_results.py [output folder]    # default: this folder
"""

import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
EVALUATION = os.path.join(REPO, "finetuning", "v2", "evaluation")


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else HERE
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            [sys.executable, "evaluate_automatic_tracking.py", "--collect", "--figure_folder", folder],
            cwd=EVALUATION, check=True, stdout=subprocess.DEVNULL,
        )
        table = pd.read_csv(os.path.join(folder, "cells_automatic_tracking_results.csv"))
    registry = (table["method"] == "micro-sam2") & (table["model"] != "hvit_l_hiera_u")
    table = table[~registry].copy()
    table.loc[table["model"] == "hvit_l_hiera_u", "model"] = "hvit_l"
    path = os.path.join(output, "cells_automatic_tracking_results.csv")
    table.to_csv(path, index=False)
    print(f"automatic tracking: {len(table)} rows, dropped {int(registry.sum())} registry micro-sam2 rows -> {path}")
    for (method, model, mode, tracking_model), group in table.groupby(
        ["method", "model", "mode", "tracking_model"], dropna=False
    ):
        print(f"  {method} {model} {mode} {tracking_model}: {len(group)} datasets")
    shutil.copy(os.path.join(HERE, "..", "figures", "cells_interactive_tracking_results.csv"), output)


if __name__ == "__main__":
    main()
