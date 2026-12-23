"""Collect the final results of Figure 2 (2d automatic and interactive segmentation) into the tables that
'plots_for_figure2.py' reads, in the layout of the earlier tables (now in '../unisam2/', made by
'collect_automatic_results.py' and 'collect_interactive_results.py' of the evaluation pool from the experiments of
October and November).

Automatic ('cells_automatic_segmentation_2d_results.csv'):
- micro-sam2: the Hiera-U decoders (hvit_t, hvit_s, hvit_l cells) in AIS mode, with the parameters of their search
  with the border seed fix ('<data>_seedfix'), from 'final_evaluation/manuscript/automatic/hiera_u/test'. The model
  column is the backbone of the decoder.
- the baselines: the reruns with the final protocol of 2026-12-10 to 12, from
  'final_evaluation/manuscript/automatic/baselines_2d/results'.

Interactive ('cells_interactive_segmentation_2d_results.csv'): the final runs of 2026-12-10 to 12 from
'final_evaluation/manuscript/interactive/<method>/results'. They are scored per object (issue #1460): every
predicted mask against its own ground-truth object, so the table has the per-object metrics ('miou', 'dice',
'iou50' to 'iou95', 'iou_over_thresholds', 'noc85', 'failure85', 'noc90', 'failure90', 'n_objects') and 'msa' is empty.

Only the 2d datasets of the panels of Figure 2 and the other 2d datasets of the same groups are collected.

    python collect_figure2_results.py [output folder]    # default: this folder

APG of the Hiera-U decoders ('cells_automatic_segmentation_2d_apg_results.csv', for Extended Data Figure 1): the
test of 2026-12-23 with the parameters of the APG search, from '<decoder>_apg2d_winners_20261223'. It is a table of
its own, so that the tables of Figure 2 stay as they are:

    python collect_figure2_results.py --apg
"""

import ast
import glob
import os
import re
import sys
from functools import lru_cache

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "finetuning", "v2", "evaluation"))
import common as c  # noqa: E402

FINAL = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/final_evaluation/manuscript"
BASELINES = f"{FINAL}/automatic/baselines_2d/results"
HIERA_U = f"{FINAL}/automatic/hiera_u/test"
INTERACTIVE = f"{FINAL}/interactive"
# The Hiera-U decoder of each backbone: its folder below HIERA_U.
DECODERS = {
    "hvit_t": "hiera_u_hvit_t_cells_epoch57_d922e2b3/p1_99.5",
    "hvit_s": "hiera_u_hvit_s_cells_epoch70_10f25e42/p1_99.5",
    "hvit_l": "hiera_u_hvit_l_cells_epoch76_03d1a9ce/p1_99.5",
}
DECODER_PATTERN = re.compile(r"(.+)_micro_sam2_hvit_t_ais_tuned_ckpt-([0-9a-f]+)\.csv$")
# The APG test of the decoders: the suffix of its folder and the pattern of its result files.
APG_SUFFIX = "_apg2d_winners_20261223"
APG_PATTERN = re.compile(r"(.+)_micro_sam2_hvit_t_apg_default_ckpt-([0-9a-f]+)\.csv$")

# (category, structure, domain) per 2d dataset group of `common`.
GROUPS = [
    (c.DATASETS_2D_LM_CELL_ID, "fluorescence", "cell", "ID"),
    (c.DATASETS_2D_LM_CELL_OOD, "fluorescence", "cell", "OOD"),
    (c.DATASETS_2D_LM_CELL_SUPPLEMENTARY, "fluorescence", "cell", "supplementary"),
    (c.DATASETS_2D_LM_NUCLEUS_ID, "fluorescence", "nucleus", "ID"),
    (c.DATASETS_2D_LM_NUCLEUS_OOD, "fluorescence", "nucleus", "OOD"),
    (c.DATASETS_2D_LM_NUCLEUS_SUPPLEMENTARY + c.DATASETS_2D_LM_NUCLEUS_HELD_OUT_PLATFORM, "fluorescence", "nucleus",
     "supplementary"),
    (c.DATASETS_2D_LM_LABEL_FREE_ID, "label-free", "cell", "ID"),
    (c.DATASETS_2D_LM_LABEL_FREE_OOD, "label-free", "cell", "OOD"),
    (c.DATASETS_2D_LM_LABEL_FREE_SUPPLEMENTARY + c.DATASETS_2D_LM_LABEL_FREE_RESERVE, "label-free", "cell",
     "supplementary"),
    (c.DATASETS_2D_HP_ID, "histopathology", "nucleus", "ID"),
    (c.DATASETS_2D_HP_OOD, "histopathology", "nucleus", "OOD"),
    (c.DATASETS_2D_HP_SUPPLEMENTARY + c.DATASETS_2D_HP_RESERVE, "histopathology", "nucleus", "supplementary"),
    (["astih"], "EM", "neurite", "ID"),
    (["tumor_spheroid"], "EM", "cell", "ID"),
]
METADATA = {name: group[1:] for group in GROUPS for name in group[0] if name not in c.DATASETS_3D}
# The datasets of the panels of Figure 2 (PANEL_DATASETS of plots_for_figure2.py), for the report of missing results.
PANEL = sorted({
    name for domains in ast.literal_eval(next(
        node.value for node in ast.parse(open(os.path.join(HERE, "..", "plots_for_figure2.py")).read()).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PANEL_DATASETS"
    )).values() for names in domains.values() for name in names
})
# The longest name first, since dataset names share prefixes.
DATASETS = sorted(METADATA, key=len, reverse=True)

AUTOMATIC_METRICS = {
    "mSA": "msa", "SA50": "sa50", "SA75": "sa75", "SBD": "sbd", "Precision": "precision", "Recall": "recall",
    "F1 Score": "f1", "cremi": "cremi", "vi_split": "vi_split", "vi_merge": "vi_merge",
    "adapted_rand": "adapted_rand", "unmatched": "unmatched_objects", "genuine_misses": "genuine_misses",
}
AUTOMATIC_COLUMNS = [
    "dataset", "category", "structure", "domain", "ndim", "method", "model", "mode", "ais_postprocessing", "backbone",
    "n_samples", "primary_metric", "lower_is_better", "msa", "sa50", "sa75", "sbd", "precision", "recall", "f1",
    "cremi", "voi", "vi_split", "vi_merge", "adapted_rand", "unmatched_objects", "genuine_misses", "checkpoint_id",
    "parameters", "inference_scale",
]
BASELINE_RUNS = [
    (r"cellpose_(.+)", "cellpose", ""),
    (r"cellsam()", "cellsam", ""),
    (r"cellvit_(.+)", "cellvit", ""),
    (r"cellvitpp_(.+)", "cellvitpp", ""),
    (r"instanseg_(.+)", "instanseg", ""),
    (r"microsam_ais_(.+)", "micro-sam", "ais"),
    (r"microsam_apg_(.+)", "micro-sam", "apg"),
    (r"sam2_amg_(.+)", "sam2_amg", ""),
    (r"sam_amg_(.+)", "sam_amg", ""),
    (r"sam3_(.+)", "sam3", ""),
    (r"stardist()", "stardist", ""),
    (r"stardist_(.+)", "stardist", ""),
]

INTERACTIVE_METRICS = {
    "mIoU": "miou", "Dice": "dice", "Precision": "precision", "Recall": "recall",
    **{f"IoU{t}": f"iou{t}" for t in range(50, 100, 5)},
    "IoU_over_thresholds": "iou_over_thresholds", "n_objects": "n_objects",
    "NoC85": "noc85", "Failure85": "failure85", "NoC90": "noc90", "Failure90": "failure90",
}
INTERACTIVE_COLUMNS = [
    "dataset", "category", "structure", "domain", "ndim", "method", "model", "mode", "prompt", "iteration",
    "primary_metric", "lower_is_better", "msa", "sa50", "sa75", "sbd", "precision", "recall", "f1", "cremi",
    "vi_split", "vi_merge", "adapted_rand", "checkpoint_id", "parameters", *[
        name for name in INTERACTIVE_METRICS.values() if name not in ("precision", "recall")
    ],
]
CKPT = r"ckpt-(?P<ckpt>[0-9a-f]+)_(?P<model>hvit_.)"
INTERACTIVE_RUNS = [
    ("microsam2", rf"micro_sam2_{CKPT}_(?P<prompt>box|point)_with_masks_center", "micro-sam2"),
    ("sam2", rf"sam2_{CKPT}_(?P<prompt>box|point)_with_masks_center", "sam2"),
    ("sam3", r"sam3_(?P<prompt>box|point)", "sam3"),
    ("microsam_v1", r"micro-sam_(?P<model>vit_._\w+?)_(?P<prompt>box|point)_without_masks_center", "micro-sam"),
    ("microsam_v1", r"micro-sam_(?P<model>vit_._\w+?)_(?P<prompt>box|point)_(?P<mode>with_masks)_center", "micro-sam"),
    ("sam", r"sam_(?P<model>vit_.)_(?P<prompt>box|point)_without_masks_center", "sam"),
    ("sam", r"sam_(?P<model>vit_.)_(?P<prompt>box|point)_(?P<mode>with_masks)_center", "sam"),
]
INTERACTIVE_KEYS = ["dataset", "method", "model", "mode", "prompt", "iteration"]


@lru_cache(maxsize=None)
def n_samples(dataset):
    return c.n_samples(dataset, c.DATA_ROOT)


def base_row(dataset):
    category, structure, domain = METADATA[dataset]
    return {
        "dataset": dataset, "category": category, "structure": structure, "domain": domain, "ndim": 2,
        "n_samples": n_samples(dataset), "primary_metric": "msa", "lower_is_better": False,
    }


def read_automatic(path):
    row = pd.read_csv(path).iloc[0]
    values = {name: row[column] for column, name in AUTOMATIC_METRICS.items() if column in row}
    if "vi_split" in values:
        values["voi"] = values["vi_split"] + values["vi_merge"]
    return values, row.get("parameters", "default"), row.get("inference_scale")


def split_name(name):
    """The dataset and the rest of a result name, or (None, None) for a dataset that is not collected."""
    dataset = next((d for d in DATASETS if name.startswith(d + "_")), None)
    return (dataset, name[len(dataset) + 1:]) if dataset else (None, None)


def decoder_rows(mode="ais"):
    """The rows of the Hiera-U decoders in AIS mode, or in APG mode (see APG_SUFFIX)."""
    rows, missing = [], {}
    pattern, suffix = (DECODER_PATTERN, "") if mode == "ais" else (APG_PATTERN, APG_SUFFIX)
    for backbone, folder in DECODERS.items():
        found = set()
        for path in glob.glob(f"{HIERA_U}/{folder}{suffix}/results/*.csv"):
            match = pattern.match(os.path.basename(path))
            if match is None or match.group(1) not in METADATA:
                continue
            dataset, checkpoint = match.groups()
            values, parameters, scale = read_automatic(path)
            rows.append({
                **base_row(dataset), "method": "micro-sam2", "model": backbone, "mode": mode,
                "ais_postprocessing": "sparse" if mode == "ais" else "", "backbone": backbone, **values,
                "checkpoint_id": checkpoint, "parameters": parameters, "inference_scale": scale,
            })
            found.add(dataset)
        missing[backbone] = sorted(set(PANEL) - found)
    return rows, missing


def baseline_rows():
    rows, unknown = [], []
    for path in sorted(glob.glob(f"{BASELINES}/*.csv")):
        dataset, run = split_name(os.path.basename(path)[:-4])
        if dataset is None:
            continue
        match = next(
            ((m, method, mode) for pattern, method, mode in BASELINE_RUNS if (m := re.fullmatch(pattern, run))), None,
        )
        if match is None:
            unknown.append(os.path.basename(path))
            continue
        m, method, mode = match
        model = m.group(1) or "default"
        values, parameters, _ = read_automatic(path)
        rows.append({
            **base_row(dataset), "method": method, "model": model, "mode": mode,
            "backbone": model if method == "micro-sam" else "", "ais_postprocessing": "", **values,
            "checkpoint_id": "", "parameters": parameters,
        })
    return rows, unknown


def interactive_table():
    rows = []
    for folder, pattern, method in INTERACTIVE_RUNS:
        for path in glob.glob(f"{INTERACTIVE}/{folder}/results/*_iter*.csv"):
            dataset, run = split_name(os.path.basename(path)[:-4])
            match = None if dataset is None else re.fullmatch(pattern + r"_iter(?P<iteration>\d+)", run)
            if match is None:
                continue
            groups = match.groupdict()
            scores = pd.read_csv(path).iloc[0]
            row = {
                **{k: v for k, v in base_row(dataset).items() if k != "n_samples"},
                "method": method, "model": groups.get("model") or "default", "mode": groups.get("mode") or "",
                "prompt": groups["prompt"], "iteration": int(groups["iteration"]), "checkpoint_id": groups.get("ckpt"),
                "parameters": None, "primary_metric": "miou",
            }
            row.update({INTERACTIVE_METRICS[key]: scores[key] for key in scores.index if key in INTERACTIVE_METRICS})
            rows.append(row)
    table = pd.DataFrame(rows).reindex(columns=INTERACTIVE_COLUMNS)
    duplicates = table[table.duplicated(INTERACTIVE_KEYS, keep=False)]
    if len(duplicates):
        raise RuntimeError(f"Interactive runs with more than one checkpoint:\n"
                           f"{duplicates[INTERACTIVE_KEYS + ['checkpoint_id']].drop_duplicates().head(20)}")
    return table.sort_values(INTERACTIVE_KEYS).reset_index(drop=True)


def collect_apg(output):
    """Write the table of the APG test of the decoders."""
    rows, missing = decoder_rows("apg")
    table = pd.DataFrame(rows).reindex(columns=AUTOMATIC_COLUMNS)
    table = table.sort_values(["category", "structure", "domain", "dataset", "method", "mode", "model"])
    path = os.path.join(output, "cells_automatic_segmentation_2d_apg_results.csv")
    table.to_csv(path, index=False)
    print(f"automatic 2d, APG: {len(table)} rows, {table.dataset.nunique()} datasets -> {path}")
    for backbone, names in missing.items():
        print(f"  micro-sam2 {backbone}: {len(PANEL) - len(names)} of {len(PANEL)} panel datasets"
              + (f", missing: {', '.join(names)}" if names else ""))


def main():
    arguments = [argument for argument in sys.argv[1:] if argument != "--apg"]
    output = arguments[0] if arguments else HERE
    if "--apg" in sys.argv:
        collect_apg(output)
        return
    ours, missing = decoder_rows()
    baselines, unknown = baseline_rows()
    table = pd.DataFrame(ours + baselines).reindex(columns=AUTOMATIC_COLUMNS)
    duplicates = table[table.duplicated(["dataset", "method", "model", "mode"], keep=False)]
    if len(duplicates):
        raise RuntimeError(f"Duplicate runs:\n{duplicates[['dataset', 'method', 'model', 'mode']]}")
    table = table.sort_values(["category", "structure", "domain", "dataset", "method", "mode", "model"])
    path = os.path.join(output, "cells_automatic_segmentation_2d_results.csv")
    table.to_csv(path, index=False)
    print(f"automatic 2d: {len(table)} rows ({(table.method == 'micro-sam2').sum()} micro-sam2 Hiera-U AIS), "
          f"{table.dataset.nunique()} datasets -> {path}")
    for backbone, names in missing.items():
        print(f"  micro-sam2 {backbone}: {len(PANEL) - len(names)} of {len(PANEL)} panel datasets"
              + (f", missing: {', '.join(names)}" if names else ""))
    if unknown:
        print(f"  not collected, no method matched ({len(unknown)}): {unknown[:10]}")
    interactive = interactive_table()
    path = os.path.join(output, "cells_interactive_segmentation_2d_results.csv")
    interactive.to_csv(path, index=False)
    runs = interactive.groupby(INTERACTIVE_KEYS[:-1]).ngroups
    print(f"interactive 2d: {len(interactive)} rows, {runs} runs, {interactive.dataset.nunique()} datasets -> {path}")


if __name__ == "__main__":
    main()
