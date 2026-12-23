"""Collect the final results of Figure 3 (3d automatic and interactive segmentation) into the tables that
'plots_for_figure3.py' reads, in the layout of the earlier tables (now in '../unisam2/'), like
collect_figure2_results.py does for Figure 2.

Automatic ('cells_automatic_segmentation_3d_results.csv'):
- micro-sam2: the Hiera-U decoders (hvit_t, hvit_s, hvit_l cells) in AIS mode, from
  'final_evaluation/manuscript/automatic/hiera_u/test': the sparse volumes with the parameters of the search with the
  border seed fix ('3d_seedfix'), the dense volumes (EM neurites, platynereis_cells, synapsenet_compartments) with
  the multicut parameters of the dense search; the EM neurites with the multicut parameters selected on the neurite
  tuning volumes only, and the serial-section TEM volumes among them with the ones selected on the serial-section
  TEM tuning volumes (NEURITE_FOLDERS). The model column is the backbone of the decoder.
- the baselines: the reruns with the final protocol, from 'final_evaluation/manuscript/automatic/baselines_3d/results'
  (FOCUS-3D on blocks of 64 slices, 'focus3d_<model>_z64').

Interactive ('cells_interactive_segmentation_3d_results.csv'): the final runs, scored per object (issue #1460) on up
to 25 objects per crop: the light microscopy volumes from 'interactive_3d_obj25' (random objects; bbbc033,
embedseg_organoid and plantseg_root never have more than 25 objects per crop and come from 'interactive'), the EM
neurite
volumes from 'interactive_3d_em_largest25' (the 25 largest objects, `common.LARGEST_OBJECTS_DATASETS`). The table has
the per-object metrics of collect_figure2_results.py and an empty 'msa' and 'cremi'.

    python collect_figure3_results.py [output folder]    # default: this folder
"""

import ast
import glob
import os
import re
import sys
from functools import lru_cache

import pandas as pd

from collect_figure2_results import (
    AUTOMATIC_COLUMNS, DECODER_PATTERN, DECODERS, FINAL, HERE, HIERA_U, INTERACTIVE_COLUMNS, INTERACTIVE_KEYS,
    INTERACTIVE_METRICS, c, read_automatic,
)

BASELINES = f"{FINAL}/automatic/baselines_3d/results"
# The APG test of the decoders ('python collect_figure3_results.py --apg'): the suffix of its folder and the pattern
# of its result files.
APG_SUFFIX = "_apg3d_winners_20261223"
APG_PATTERN = re.compile(r"(.+)_micro_sam2_hvit_t_apg_default_ckpt-([0-9a-f]+)\.csv$")
# The test folders, below HIERA_U, with the EM neurite results of a decoder for multicut parameters that were selected
# on the neurite tuning volumes only ('control/reselect_dense_neurites.py' of the evaluation, user 2026-12-19). The
# parameters of the dense search are selected on eight volumes, two of which are no neurites. A later folder
# replaces the results of an earlier one. The second folder holds the serial-section TEM volumes (TEM) with the
# parameters selected on the serial-section TEM tuning volumes (cremi, fafb): two multicut settings by imaging
# modality. Each entry is a folder and the volumes to take from it (None: all neurite volumes).
TEM = ["cremi", "fafb", "isbi2012", "synapseweb", "microns_basil"]
NEURITE_FOLDERS = {
    backbone: [(f"{decoder}/p1_99.5_neurite_params", None), (f"{decoder}/p1_99.5_neurite_tem", TEM)]
    for backbone, decoder in (
        ("hvit_t", "hiera_u_hvit_t_cells_epoch57_d922e2b3"), ("hvit_s", "hiera_u_hvit_s_cells_epoch70_10f25e42"),
        ("hvit_l", "hiera_u_hvit_l_cells_epoch76_03d1a9ce"),
    )
}
INTERACTIVE_LM = f"{FINAL}/interactive_3d_obj25"
INTERACTIVE_EM = f"{FINAL}/interactive_3d_em_largest25"
# These volumes never have more than 25 objects per crop, so they were not run again with the limit: their runs on
# all objects in 'interactive/<method>' are the final ones (FROZEN_NOTE.md of 'interactive/code_20261211_obj25').
INTERACTIVE_ALL_OBJECTS = f"{FINAL}/interactive"
ALL_OBJECTS_DATASETS = {"bbbc033", "embedseg_organoid", "plantseg_root"}

# (category, structure, domain) per 3d dataset group of `common`.
GROUPS = [
    (c.DATASETS_3D_LM_CELL_ID, "fluorescence", "cell", "ID"),
    (c.DATASETS_3D_LM_CELL_OOD, "fluorescence", "cell", "OOD"),
    (c.DATASETS_3D_LM_NUCLEUS_ID, "fluorescence", "nucleus", "ID"),
    (c.DATASETS_3D_LM_NUCLEUS_OOD, "fluorescence", "nucleus", "OOD"),
    (c.DATASETS_3D_LM_NUCLEUS_SUPPLEMENTARY, "fluorescence", "nucleus", "supplementary"),
    (c.DATASETS_3D_EM_NEURITE_ID, "EM", "neurite", "ID"),
    (c.DATASETS_3D_EM_NEURITE_OOD, "EM", "neurite", "OOD"),
    (c.DATASETS_3D_EM_NEURITE_SUPPLEMENTARY, "EM", "neurite", "supplementary"),
    (c.DATASETS_3D_EM_CELL_ID, "EM", "cell", "ID"),
]
METADATA = {name: group[1:] for group in GROUPS for name in group[0]}
NEURITES = {name for group in GROUPS if group[2] == "neurite" for name in group[0]}
PANEL = sorted({
    name for domains in ast.literal_eval(next(
        node.value for node in ast.parse(open(os.path.join(HERE, "..", "plots_for_figure3.py")).read()).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PANEL_DATASETS"
    )).values() for names in domains.values() for name in names
})
DATASETS = sorted(METADATA, key=len, reverse=True)

BASELINE_RUNS = [
    (r"cellpose_(.+)", "cellpose", ""),
    (r"microsam_ais_(.+)", "micro-sam", "ais"),
    (r"microsam_apg_(.+)", "micro-sam", "apg"),
    (r"stardist()", "stardist", ""),
    # StarDist 2d on the z-slices of a volume, stitched: the model is named after the 2d model and the mode.
    (r"stardist_(.+)", "stardist", ""),
    (r"focus3d_(.+)_z64", "focus3d", ""),
    (r"segneuron()", "segneuron", ""),
]
CKPT = r"ckpt-(?P<ckpt>[0-9a-f]+)_(?P<model>hvit_.)"
VOLUME_ANNOTATOR = (
    r"_3d_(?P<prompt>box|point)_center_(?P<mode>(?:box_and_points|points)(?:_with_masks)?)_(?P<parameters>mask_.+)"
)
INTERACTIVE_RUNS = [
    ("microsam2", rf"micro_sam2_{CKPT}_3d_(?P<prompt>box|point)_center", "micro-sam2"),
    ("sam2", rf"sam2_{CKPT}_3d_(?P<prompt>box|point)_center", "sam2"),
    ("sam3", r"sam3_3d_(?P<prompt>box|point)", "sam3"),
    ("nninteractive", r"nninteractive_(?P<prompt>box|point)", "nninteractive"),
    # SAM and micro-sam in the volumetric annotator of micro-sam.
    ("sam", rf"microsam_vol_(?P<model>vit_.){VOLUME_ANNOTATOR}", "sam"),
    ("microsam_v1", rf"microsam_vol_(?P<model>vit_._\w+?){VOLUME_ANNOTATOR}", "micro-sam"),
]


@lru_cache(maxsize=None)
def n_samples(dataset):
    return c.n_samples(dataset, c.DATA_ROOT)


def base_row(dataset):
    category, structure, domain = METADATA[dataset]
    is_dense = dataset in c.DATASETS_DENSE
    return {
        "dataset": dataset, "category": category, "structure": structure, "domain": domain, "ndim": 3,
        "n_samples": n_samples(dataset), "primary_metric": "cremi" if is_dense else "msa", "lower_is_better": is_dense,
    }


def split_name(name):
    dataset = next((d for d in DATASETS if name.startswith(d + "_")), None)
    return (dataset, name[len(dataset) + 1:]) if dataset else (None, None)


def decoder_rows():
    rows, missing = [], {}
    for backbone, folder in DECODERS.items():
        found = {}
        # The folders of NEURITE_FOLDERS come last, so that their neurite results replace the ones of the test.
        folders = [(folder, None)] + [(f, only or NEURITES) for f, only in NEURITE_FOLDERS.get(backbone, [])]
        for results, only in folders:
            for path in glob.glob(f"{HIERA_U}/{results}/results/*.csv"):
                match = DECODER_PATTERN.match(os.path.basename(path))
                if match is None or match.group(1) not in METADATA or (only and match.group(1) not in only):
                    continue
                dataset, checkpoint = match.groups()
                values, parameters, scale = read_automatic(path)
                found[dataset] = {
                    **base_row(dataset), "method": "micro-sam2", "model": backbone, "mode": "ais",
                    "ais_postprocessing": "dense" if dataset in c.DATASETS_DENSE else "sparse", "backbone": backbone,
                    **values, "checkpoint_id": checkpoint, "parameters": parameters, "inference_scale": scale,
                }
        rows += found.values()
        missing[backbone] = sorted(set(PANEL) - set(found))
    return rows, missing


def apg_rows():
    """The rows of the APG test of the Hiera-U decoders (2026-12-23, with the parameters of the APG search)."""
    rows, missing = [], {}
    for backbone, folder in DECODERS.items():
        found = set()
        for path in glob.glob(f"{HIERA_U}/{folder}{APG_SUFFIX}/results/*.csv"):
            match = APG_PATTERN.match(os.path.basename(path))
            if match is None or match.group(1) not in METADATA:
                continue
            dataset, checkpoint = match.groups()
            values, parameters, scale = read_automatic(path)
            rows.append({
                **base_row(dataset), "method": "micro-sam2", "model": backbone, "mode": "apg",
                "ais_postprocessing": "", "backbone": backbone, **values, "checkpoint_id": checkpoint,
                "parameters": parameters, "inference_scale": scale,
            })
            found.add(dataset)
        missing[backbone] = sorted(set(PANEL) - NEURITES - found)
    return rows, missing


def collect_apg(output):
    """Write the table of the APG test of the decoders: 'cells_automatic_segmentation_3d_apg_results.csv'.

    It is a table of its own (for Extended Data Figure 1), so that the tables of Figure 3 stay as they are. The
    neurites have no APG.
    """
    rows, missing = apg_rows()
    table = pd.DataFrame(rows).reindex(columns=AUTOMATIC_COLUMNS)
    table = table.sort_values(["category", "structure", "domain", "dataset", "method", "mode", "model"])
    path = os.path.join(output, "cells_automatic_segmentation_3d_apg_results.csv")
    table.to_csv(path, index=False)
    print(f"automatic 3d, APG: {len(table)} rows, {table.dataset.nunique()} datasets -> {path}")
    for backbone, names in missing.items():
        print(f"  micro-sam2 {backbone}: missing {len(names)} panel datasets"
              + (f": {', '.join(names)}" if names else ""))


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
    neurites = set(c.DATASETS_3D_EM_NEURITE_ID + c.DATASETS_3D_EM_NEURITE_OOD + c.DATASETS_3D_EM_NEURITE_SUPPLEMENTARY)
    for root in (INTERACTIVE_LM, INTERACTIVE_EM, INTERACTIVE_ALL_OBJECTS):
        for folder, pattern, method in INTERACTIVE_RUNS:
            for path in glob.glob(f"{root}/{folder}/results/*_iter*.csv"):
                dataset, run = split_name(os.path.basename(path)[:-4])
                # The neurites come from the run on their largest objects, all other volumes from the other run.
                if dataset is None:
                    continue
                if root == INTERACTIVE_ALL_OBJECTS:
                    if dataset not in ALL_OBJECTS_DATASETS:
                        continue
                elif (dataset in neurites) != (root == INTERACTIVE_EM):
                    continue
                match = re.fullmatch(pattern + r"_iter(?P<iteration>\d+)", run)
                if match is None:
                    continue
                groups = match.groupdict()
                scores = pd.read_csv(path).iloc[0]
                row = {
                    **{k: v for k, v in base_row(dataset).items() if k != "n_samples"},
                    "method": method, "model": groups.get("model") or "default", "mode": groups.get("mode") or "",
                    "prompt": groups["prompt"], "iteration": int(groups["iteration"]),
                    "checkpoint_id": groups.get("ckpt"), "parameters": groups.get("parameters"),
                    "primary_metric": "miou", "lower_is_better": False,
                }
                row.update({INTERACTIVE_METRICS[k]: scores[k] for k in scores.index if k in INTERACTIVE_METRICS})
                rows.append(row)
    table = pd.DataFrame(rows).reindex(columns=INTERACTIVE_COLUMNS)
    # A run of ALL_OBJECTS_DATASETS that was made again with the limit is kept from there: it comes first.
    table = table[~(
        table.duplicated(INTERACTIVE_KEYS + ["parameters", "checkpoint_id"], keep="first")
        & table["dataset"].isin(ALL_OBJECTS_DATASETS)
    )]
    duplicates = table[table.duplicated(INTERACTIVE_KEYS + ["parameters"], keep=False)]
    if len(duplicates):
        raise RuntimeError(f"Interactive runs with more than one checkpoint:\n"
                           f"{duplicates[INTERACTIVE_KEYS + ['checkpoint_id']].drop_duplicates().head(20)}")
    return table.sort_values(INTERACTIVE_KEYS).reset_index(drop=True)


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
    path = os.path.join(output, "cells_automatic_segmentation_3d_results.csv")
    table.to_csv(path, index=False)
    print(f"automatic 3d: {len(table)} rows ({(table.method == 'micro-sam2').sum()} micro-sam2 Hiera-U AIS), "
          f"{table.dataset.nunique()} datasets -> {path}")
    for backbone, names in missing.items():
        print(f"  micro-sam2 {backbone}: {len(PANEL) - len(names)} of {len(PANEL)} panel datasets"
              + (f", missing: {', '.join(names)}" if names else ""))
    if unknown:
        print(f"  not collected, no method matched ({len(unknown)}): {unknown[:10]}")
    interactive = interactive_table()
    path = os.path.join(output, "cells_interactive_segmentation_3d_results.csv")
    interactive.to_csv(path, index=False)
    runs = interactive.groupby(INTERACTIVE_KEYS[:-1] + ["parameters"], dropna=False).ngroups
    print(f"interactive 3d: {len(interactive)} rows, {runs} runs, {interactive.dataset.nunique()} datasets -> {path}")


if __name__ == "__main__":
    main()
