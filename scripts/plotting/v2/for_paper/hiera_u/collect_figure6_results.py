"""Collect the final results of Figure 6 (EM mitochondria and nuclei, 3d automatic and interactive segmentation) into
the tables that 'plots_for_figure6.py' reads, in the layout of the earlier tables (now in '../unisam2/'), like
collect_figure3_results.py does for Figure 3.

Automatic ('em_mito_automatic_segmentation_3d_results.csv', 'em_nuc_automatic_segmentation_3d_results.csv'):
- micro-sam2: the Hiera-U decoders of hvit_s_em_mito and hvit_s_em_nuclei in AIS mode, with the parameters of their
  search with the border seed fix and the inference scale per dataset ('3d_seedfix'), from
  'final_evaluation/manuscript/automatic/hiera_u/test'. The model column is 'hvit_s', as in the earlier tables.
- micro-sam2 in APG mode (mode 'apg'): the tests with the parameters of the 2026-12 APG search, see APG_DECODERS.
  Figure 6 plots the AIS rows.
- the baselines, rerun with the final protocol on 2026-12-18: MitoNet / NucleoNet (their downsampling tuned on the
  tuning crops like the scale of micro-sam2) and micro-sam AIS (vit_l_em_organelles), from
  'final_evaluation/manuscript/automatic/baselines_3d/results'.

Interactive ('em_mito_interactive_segmentation_3d_results.csv', 'em_nuc_interactive_segmentation_3d_results.csv'): the
final runs of 2026-12-18 on up to 25 objects per crop, scored per object, from 'interactive_3d_obj25'. As for Figure 3,
the tables hold the per-object metrics and an empty 'msa'.

The volumes and their domain come from PANEL_DATASETS and POOLED of plots_for_figure6.py. A run without a result is
left out; the summary printed at the end names what is missing.

    python collect_figure6_results.py [output folder]    # default: this folder
"""

import ast
import glob
import os
import re
import sys

import pandas as pd

from collect_figure2_results import (
    AUTOMATIC_COLUMNS, FINAL, HERE, HIERA_U, INTERACTIVE_COLUMNS, INTERACTIVE_KEYS, INTERACTIVE_METRICS, c,
    read_automatic,
)
from collect_figure3_results import INTERACTIVE_RUNS

BASELINES = f"{FINAL}/automatic/baselines_3d/results"
INTERACTIVE = f"{FINAL}/interactive_3d_obj25"
DECODERS = {
    "em_mito": "hiera_u_hvit_s_em_mito_epoch89_69f4fa77/p2_98",
    "em_nuclei": "hiera_u_hvit_s_em_nuclei_epoch61_8e7afe6b/p0_98",
}
TABLES = {"em_mito": ("em_mito", "mitochondrion"), "em_nuclei": ("em_nuc", "nucleus")}
BASELINE_RUNS = {
    "em_mito": [
        (r"mitonet()", "mitonet", "MitoNet_v1", ""), (r"microsam_ais_(vit_l_em_organelles)", "micro-sam", None, "ais"),
    ],
    "em_nuclei": [
        (r"nucleonet()", "nucleonet", "NucleoNet_base_v2", ""),
        (r"microsam_ais_(vit_l_em_organelles)", "micro-sam", None, "ais"),
    ],
}
DECODER_PATTERN = re.compile(r"(.+)_micro_sam2_hvit_t_ais_tuned_ckpt-([0-9a-f]+)\.csv$")
# The APG tests of the decoders with the parameters of the 2026-12 APG search (the library defaults): the folder of
# each test and the pattern of its result files. Their rows have the mode 'apg'; Figure 6 plots the mode 'ais'.
APG_DECODERS = {
    "em_mito": "hiera_u_hvit_s_em_mito_epoch89_69f4fa77/p2_98_apg3d_winners_20261226",
    "em_nuclei": "hiera_u_hvit_s_em_nuclei_epoch61_8e7afe6b/p0_98_apg3d_winners_20261223",
}
APG_PATTERN = re.compile(r"(.+)_micro_sam2_hvit_t_apg_default_ckpt-([0-9a-f]+)\.csv$")


def plot_setting(name):
    tree = ast.parse(open(os.path.join(HERE, "..", "plots_for_figure6.py")).read())
    return ast.literal_eval(next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name
    ))


PANEL_DATASETS, POOLED = plot_setting("PANEL_DATASETS"), plot_setting("POOLED")


def panel_volumes(panel):
    """The volumes of a panel, with their domain."""
    return {
        volume: domain for domain, names in PANEL_DATASETS[panel].items()
        for name in names for volume in POOLED.get(name, [name])
    }


def base_row(dataset, panel, domain):
    return {
        "dataset": dataset, "category": "EM", "structure": TABLES[panel][1], "domain": domain, "ndim": 3,
        "n_samples": c.n_samples(dataset, c.DATA_ROOT), "primary_metric": "msa", "lower_is_better": False,
    }


def automatic_table(panel):
    volumes = panel_volumes(panel)
    rows, missing = [], []
    found_apg = set()
    found = set()
    runs = [(DECODERS[panel], DECODER_PATTERN, "ais", "sparse"), (APG_DECODERS[panel], APG_PATTERN, "apg", "")]
    for folder, pattern, mode, postprocessing in runs:
        for path in glob.glob(f"{HIERA_U}/{folder}/results/*.csv"):
            match = pattern.match(os.path.basename(path))
            if match is None or match.group(1) not in volumes:
                continue
            dataset, checkpoint = match.groups()
            values, parameters, scale = read_automatic(path)
            rows.append({
                **base_row(dataset, panel, volumes[dataset]), "method": "micro-sam2", "model": "hvit_s",
                "mode": mode, "ais_postprocessing": postprocessing, "backbone": "hvit_s", **values,
                "checkpoint_id": checkpoint, "parameters": parameters, "inference_scale": scale,
            })
            if mode == "ais":
                found.add(("micro-sam2", dataset))
            else:
                found_apg.add(dataset)
    for dataset, domain in volumes.items():
        for pattern, method, model, mode in BASELINE_RUNS[panel]:
            for path in glob.glob(f"{BASELINES}/{dataset}_*.csv"):
                match = re.fullmatch(pattern, os.path.basename(path)[len(dataset) + 1:-4])
                if match is None:
                    continue
                values, parameters, scale = read_automatic(path)
                rows.append({
                    **base_row(dataset, panel, domain), "method": method, "model": model or match.group(1),
                    "mode": mode, "backbone": match.group(1) if method == "micro-sam" else "", "ais_postprocessing": "",
                    **values, "checkpoint_id": "", "parameters": parameters, "inference_scale": scale,
                })
                found.add((method, dataset))
    for method in ["micro-sam2"] + [run[1] for run in BASELINE_RUNS[panel]]:
        missing += [f"{method}:{d}" for d in volumes if (method, d) not in found]
    missing += [f"micro-sam2 apg:{d}" for d in volumes if d not in found_apg]
    table = pd.DataFrame(rows).reindex(columns=AUTOMATIC_COLUMNS)
    return table.sort_values(["domain", "dataset", "method", "model", "mode"]), missing


def interactive_table(panel):
    volumes = panel_volumes(panel)
    datasets = sorted(volumes, key=len, reverse=True)
    rows = []
    for folder, pattern, method in INTERACTIVE_RUNS:
        for path in glob.glob(f"{INTERACTIVE}/{folder}/results/*_iter*.csv"):
            name = os.path.basename(path)[:-4]
            dataset = next((d for d in datasets if name.startswith(d + "_")), None)
            if dataset is None:
                continue
            match = re.fullmatch(pattern + r"_iter(?P<iteration>\d+)", name[len(dataset) + 1:])
            if match is None:
                continue
            groups = match.groupdict()
            scores = pd.read_csv(path).iloc[0]
            row = {
                **{k: v for k, v in base_row(dataset, panel, volumes[dataset]).items() if k != "n_samples"},
                "method": method, "model": groups.get("model") or "default", "mode": groups.get("mode") or "",
                "prompt": groups["prompt"], "iteration": int(groups["iteration"]), "checkpoint_id": groups.get("ckpt"),
                "parameters": groups.get("parameters"), "primary_metric": "miou",
            }
            row.update({INTERACTIVE_METRICS[k]: scores[k] for k in scores.index if k in INTERACTIVE_METRICS})
            rows.append(row)
    table = pd.DataFrame(rows).reindex(columns=INTERACTIVE_COLUMNS)
    if len(table):
        table = table.sort_values(INTERACTIVE_KEYS).reset_index(drop=True)
    return table


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else HERE
    for panel, (prefix, _) in TABLES.items():
        table, missing = automatic_table(panel)
        path = os.path.join(output, f"{prefix}_automatic_segmentation_3d_results.csv")
        table.to_csv(path, index=False)
        print(f"{panel} automatic: {len(table)} rows, {table.dataset.nunique()} volumes -> {path}")
        if missing:
            print(f"  missing ({len(missing)}): {', '.join(missing)}")
        interactive = interactive_table(panel)
        path = os.path.join(output, f"{prefix}_interactive_segmentation_3d_results.csv")
        interactive.to_csv(path, index=False)
        runs = interactive.groupby(INTERACTIVE_KEYS[:-1], dropna=False).ngroups if len(interactive) else 0
        print(f"{panel} interactive: {len(interactive)} rows, {runs} runs -> {path}")


if __name__ == "__main__":
    main()
