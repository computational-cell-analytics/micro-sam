"""Search the percentiles of the input normalization for a decoder trained on a frozen uSAM2 encoder.

micro-sam2 normalizes its input with two percentiles: the lower one is mapped to 0 and the upper one to 1, and the
values outside are clipped. The training uses the 2nd and the 98th percentile. This script scores other pairs
(a variant is one pair) on the tuning data of the parameter search (TUNING_DATA.md), never on test data.

A variant replaces the percentiles everywhere in the micro-sam2 pipeline: when the data is loaded and at the input
of the model (the variable EVAL_NORM_PERCENTILES of 'finetuning/v2/evaluation/evaluate_automatic_segmentation.py').
How the percentiles are computed does not change (per channel, over the whole image or crop).

The best post-processing depends on the predictions, so a variant is not scored with one fixed set of
parameters. Each dataset is predicted once per variant and scored with a small grid of post-processing parameters
(GRIDS), built around the results of earlier searches for this decoder and the library defaults. The variants are
then ranked per setting (2d, 3d, dense) like in the parameter search: the score of a dataset is taken relative to
its best score over all variants and parameters, and a variant gets the best mean relative score that one set of
parameters reaches over all datasets.

The search has two passes. The coarse pass takes the percentiles in steps of 1 (lower 0 to 5, upper 95 to 100).
The fine pass takes the steps of 0.5 around the best variant of the coarse pass. The full parameter search
(tune_decoder.py) then runs on the best variant.

    # One task: one variant on one or more datasets of a setting (GPU). The predictions are not stored.
    python normalization_grid_search.py sweep --checkpoint <staged checkpoint> -e <folder> --data 3d \\
        -d gonuclear nis3d --lower 1 --upper 99
    # The tasks of a pass, one per line as '<tag> <tab> - <tab> <command>', from a frozen copy of the code.
    python normalization_grid_search.py tasks --checkpoint <staged checkpoint> -e <folder> --pass coarse
    python normalization_grid_search.py tasks --checkpoint <staged checkpoint> -e <folder> --pass fine
    # The ranking of the variants that are scored on every dataset of a setting.
    python normalization_grid_search.py summarize -e <folder>

The results of a variant are in '<folder>/<setting>/p<lower>_<upper>/ais/<model>/<checksum>/<dataset>.csv'. A
finished task is kept, so a task that is started again does nothing.
"""

import argparse
import inspect
import itertools
import json
import os
import shlex
import sys
import time

import evaluate_decoder
import tune_decoder

# The percentiles of the two passes: all values of the fine pass, and every second one for the coarse pass.
LOWER = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
UPPER = [95.0, 95.5, 96.0, 96.5, 97.0, 97.5, 98.0, 98.5, 99.0, 99.5, 100.0]
COARSE_STEP = 2
# The percentiles of the training.
TRAINING_PERCENTILES = (2.0, 98.0)
# The most samples of a 2d dataset. The volumes of the 3d and dense settings are all scored.
MAX_SAMPLES_2D = 50
# The post-processing parameters that every variant is scored with, 36 combinations per setting and model family
# (`tune_decoder.checkpoint_family`). For the cells they cover the results of the earlier searches for this decoder
# (epochs 25 and 29) and the library defaults of 'hvit_t_cells'. For the EM organelles they lie around the library
# defaults of 'hvit_s_em_mito' and 'hvit_s_em_nuclei' (micro_sam._model_settings), which have no dense setting.
GRIDS = {
    "cells": {
        "2d": {
            "foreground_threshold": [0.4, 0.5, 0.6], "density_threshold": [20.0, 30.0, 50.0],
            "foreground_weight": [0.65, 0.9], ("sigma", "dt"): [(0.5, 1.0), (0.25, 2.0)],
            "n_iter": [50], "min_size": [50],
        },
        "3d": {
            "foreground_threshold": [0.4, 0.5, 0.6], "density_threshold": [30.0, 50.0, 80.0],
            "foreground_weight": [0.75, 0.9], "dt": [1.0, 2.0], "sigma": [0.5], "n_iter": [50], "min_size": [500],
        },
        "dense": {
            "beta": [0.3, 0.4, 0.5], "density_threshold": [2.0, 3.0], "sigma": [0.25, 0.5, 1.0],
            "n_iter": [25, 100], "dt": [0.5],
        },
    },
    "em_mito": {
        "2d": {
            "foreground_threshold": [0.2, 0.3, 0.4], "density_threshold": [40.0, 60.0, 80.0],
            "foreground_weight": [0.5, 0.9], ("sigma", "dt"): [(1.0, 2.0), (0.5, 1.0)],
            "n_iter": [100], "min_size": [500],
        },
        "3d": {
            "foreground_threshold": [0.2, 0.3, 0.4], "density_threshold": [50.0, 80.0, 120.0],
            "foreground_weight": [0.0, 0.5], "dt": [0.5, 1.0], "sigma": [0.09], "n_iter": [50], "min_size": [1000],
        },
    },
    "em_nuclei": {
        "2d": {
            "foreground_threshold": [0.3, 0.4, 0.5], "density_threshold": [10.0, 20.0, 40.0],
            "foreground_weight": [0.65, 1.0], ("sigma", "dt"): [(1.0, 1.0), (0.5, 2.0)],
            "n_iter": [50], "min_size": [200],
        },
        "3d": {
            "foreground_threshold": [0.2, 0.3, 0.4], "density_threshold": [50.0, 80.0, 120.0],
            "foreground_weight": [0.65, 1.0], "dt": [1.0, 2.0], "sigma": [0.5], "n_iter": [50], "min_size": [2000],
        },
    },
}
# The file in the search folder that holds the model family, for the commands without a checkpoint ('summarize').
FAMILY_FILE = "family.json"
# The tasks of a variant per setting: its datasets are shared over this many tasks, since the start of a task takes
# longer than a small dataset. None gives one task per dataset, for the settings with long datasets.
TASK_CHUNKS = {"2d": 2, "3d": 2, "dense": None}
VARIABLE = "EVAL_NORM_PERCENTILES"


def variant_name(lower, upper):
    return f"p{lower:g}_{upper:g}"


def grid_combos(data, family="cells"):
    """The parameter combinations of a setting. A tuple of keys names parameters that change together."""
    grid = GRIDS[family][data]
    combos = []
    for values in itertools.product(*grid.values()):
        combo = {}
        for key, value in zip(grid, values):
            combo.update(dict(zip(key, value)) if isinstance(key, tuple) else {key: value})
        combos.append(combo)
    return combos


def write_json(path, content):
    """Write a JSON file and replace the file in one step, so that tasks that start together do not read half of it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(content, f, indent=1)
    os.replace(tmp_path, path)


def params_file(experiment_folder, data, family="cells"):
    """The file with the parameter combinations of a setting. It is written again if the grid has changed."""
    path = os.path.join(experiment_folder, data, "params.json")
    combos = grid_combos(data, family)
    stored = None
    if os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)
    if stored != combos:
        write_json(path, combos)
    return path


def search_family(experiment_folder, staged=None):
    """The model family of a search: of the checkpoint, which is then stored in the folder, or the stored one.

    A folder without the file is a search of the cells decoder, which was made before the file existed.
    """
    path = os.path.join(experiment_folder, FAMILY_FILE)
    if staged is None:
        if not os.path.exists(path):
            return "cells"
        with open(path) as f:
            return json.load(f)["family"]
    family = tune_decoder.checkpoint_family(staged)
    if os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)["family"]
        if stored != family:
            raise SystemExit(f"{experiment_folder} is a search of the family '{stored}', the checkpoint is '{family}'.")
    else:
        write_json(path, {"family": family})
    return family


def variant_root(experiment_folder, data, lower, upper):
    return os.path.join(experiment_folder, data, variant_name(lower, upper), "ais")


def set_percentiles(lower, upper):
    """Set the percentiles of the normalization for this process and return the evaluation modules.

    The evaluation code reads the percentiles when it is imported, so this function has to run before any other
    import of it.
    """
    from micro_sam.v2 import normalization

    os.environ[VARIABLE] = f"{lower:g},{upper:g}"
    search, search_common = tune_decoder.import_search()
    evaluation, _ = evaluate_decoder.import_evaluation()
    for function in (normalization.normalize_raw, normalization.compute_percentile_bounds):
        defaults = inspect.signature(function).parameters
        found = (defaults["lower_percentile"].default, defaults["upper_percentile"].default)
        if found != (lower, upper):
            raise RuntimeError(f"The percentiles of '{function.__name__}' are {found}, not {(lower, upper)}.")
    return search, search_common, evaluation


def sweep_command(args):
    """Predict the tuning samples of the datasets with one variant and score them with the grid of the setting."""
    import torch

    search, search_common, evaluation = set_percentiles(args.lower, args.upper)
    staged, checksum = tune_decoder.resolve_checkpoint(args.checkpoint)
    family = search_family(os.path.abspath(args.experiment_folder), staged)
    datasets = search.search_datasets(None, [args.data], family)[args.data]
    unknown = [dataset for dataset in args.datasets if dataset not in datasets]
    if unknown:
        raise SystemExit(f"{unknown} are no tuning datasets of the setting '{args.data}': {datasets}.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name() if device == "cuda" else "CPU")
    print(f"Checkpoint {staged} ({checksum}), percentiles {args.lower:g} and {args.upper:g}.", flush=True)
    model = evaluate_decoder.load_decoder_model(torch.load(staged, map_location="cpu", weights_only=True), device)
    root = variant_root(args.experiment_folder, args.data, args.lower, args.upper)
    for dataset in args.datasets:
        subsample = search.MAX_SAMPLES.get(dataset)
        if args.data == "2d":
            subsample = search.cap_samples(subsample, MAX_SAMPLES_2D)
        search_common.check_data_download(dataset, search_common.DATA_ROOT, download=False, split="val")
        t0 = time.time()
        search.tune_parameters(
            model, "ais", dataset, search_common.DATA_ROOT, tune_decoder.MODEL, root, device,
            n_threads=args.n_threads, crop_shape=None if args.data == "2d" else tuple(search.PIPELINE_CROP_3D),
            checkpoint_id=checksum, grid_preset="broad", subsample=subsample,
            params_file=params_file(args.experiment_folder, args.data, family),
            # The tiling of volumes and the padding of small images of the test evaluation (evaluate_decoder.py).
            predict_kwargs=evaluate_decoder.VOLUME_TILING,
            min_shape=evaluation.TRAINING_SCALE_MIN_SHAPE_2D.get(dataset),
        )
        print(f"{dataset}, {variant_name(args.lower, args.upper)}: {time.time() - t0:.0f} s", flush=True)
    missing = [
        dataset for dataset in args.datasets
        if not os.path.exists(os.path.join(root, tune_decoder.MODEL, checksum, f"{dataset}.csv"))
    ]
    if missing:
        raise SystemExit(f"No result was written for {missing}.")


def read_ranking(experiment_folder, data):
    """The ranking of the variants of a setting, see `rank_variants`, or None if no variant is scored."""
    path = os.path.join(experiment_folder, data, "ranking.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def pass_variants(experiment_folder, data, which):
    """The (lower, upper) pairs of a pass: the coarse grid, or the fine steps around the best coarse variant."""
    if which == "coarse":
        variants = list(itertools.product(LOWER[::COARSE_STEP], UPPER[::COARSE_STEP]))
        # The percentiles of the training are scored in every case, as the reference.
        return variants if TRAINING_PERCENTILES in variants else [*variants, TRAINING_PERCENTILES]
    ranking = read_ranking(experiment_folder, data)
    if ranking is None or not ranking["complete"]:
        raise SystemExit(f"The coarse pass of '{data}' is not ranked yet. Run 'summarize' when its tasks are done.")
    best_lower, best_upper = ranking["variants"][0]["lower"], ranking["variants"][0]["upper"]
    step = LOWER[1] - LOWER[0]
    lowers = [value for value in LOWER if abs(value - best_lower) <= step]
    uppers = [value for value in UPPER if abs(value - best_upper) <= step]
    return list(itertools.product(lowers, uppers))


def tasks_command(args):
    """Print the tasks of a pass that have no result yet, from a frozen copy of the code."""
    search, _ = tune_decoder.import_search()
    staged, checksum = tune_decoder.resolve_checkpoint(args.checkpoint)
    experiment_folder = os.path.abspath(args.experiment_folder)
    family = search_family(experiment_folder, staged)
    tasks = []
    for data in args.data:
        datasets = search.search_datasets(None, [data], family)[data]
        if not datasets:
            continue
        for lower, upper in pass_variants(experiment_folder, data, args.which):
            root = os.path.join(variant_root(experiment_folder, data, lower, upper), tune_decoder.MODEL, checksum)
            n_chunks = TASK_CHUNKS[data] or len(datasets)
            for index in range(n_chunks):
                chunk = [
                    dataset for dataset in datasets[index::n_chunks]
                    if not os.path.exists(os.path.join(root, f"{dataset}.csv"))
                ]
                if chunk:
                    name = chunk[0] if TASK_CHUNKS[data] is None else f"{data}part{index}of{n_chunks}"
                    tasks.append((data, name, chunk, lower, upper))
    if not tasks:
        print("No task is open.", file=sys.stderr)
        return
    # The tasks run from a copy of the code, so that changes of the working tree do not reach a running search.
    code = evaluate_decoder.freeze_code(experiment_folder)
    lines = []
    for data, name, chunk, lower, upper in tasks:
        command = [
            "python", "normalization_grid_search.py", "sweep", "--checkpoint", staged, "-e", experiment_folder,
            "--data", data, "-d", *chunk, "--lower", f"{lower:g}", "--upper", f"{upper:g}",
            "--n_threads", str(args.n_threads),
        ]
        tag = f"{name}__normsweep__{variant_name(lower, upper)}__{data}__{checksum[:8]}"
        lines.append(f"{tag}\t-\tcd {code} && PYTHONPATH={code}${{PYTHONPATH:+:$PYTHONPATH}} {shlex.join(command)}")
    output = sys.stdout if args.output is None else open(args.output, "w")
    output.write("\n".join(lines) + "\n")
    print(f"{len(lines)} tasks, code {code}", file=sys.stderr)


def read_scores(experiment_folder, data, datasets, checksum, search, family="cells"):
    """The scores of a setting as {(lower, upper): {dataset: {combination: score}}}, for the complete variants."""
    import pandas as pd

    combos = grid_combos(data, family)
    keys = sorted(combos[0])
    scores, incomplete = {}, {}
    for lower, upper in itertools.product(LOWER, UPPER):
        root = os.path.join(variant_root(experiment_folder, data, lower, upper), tune_decoder.MODEL, checksum)
        paths = {dataset: os.path.join(root, f"{dataset}.csv") for dataset in datasets}
        found = [dataset for dataset, path in paths.items() if os.path.exists(path)]
        if not found:
            continue
        if len(found) < len(datasets):
            incomplete[(lower, upper)] = len(found)
            continue
        per_dataset = {}
        for dataset, path in paths.items():
            table = pd.read_csv(path)
            column = f"{search.default_criterion(dataset)}_mean"
            per_dataset[dataset] = {
                tuple(row[key] for key in keys): row[column] for row in table.to_dict("records")
            }
        scores[(lower, upper)] = per_dataset
    return scores, incomplete, [tuple(combo[key] for key in keys) for combo in combos], keys


def rank_variants(scores, datasets, combos, search):
    """Rank the variants of a setting by the best mean relative score of one parameter combination.

    The relative score of a dataset is its score over its best score in all variants and combinations, or the
    inverse for a criterion where a lower score is better. It is 1 for the best and smaller for the others.
    """
    ascending = {dataset: search.CRITERION_ASCENDING[search.default_criterion(dataset)] for dataset in datasets}
    best = {}
    for dataset in datasets:
        values = [score for per_dataset in scores.values() for score in per_dataset[dataset].values()]
        best[dataset] = min(values) if ascending[dataset] else max(values)

    def relative(dataset, score):
        if ascending[dataset]:
            return best[dataset] / score if score > 0 else 1.0
        return score / best[dataset] if best[dataset] > 0 else 1.0

    ranking = []
    for (lower, upper), per_dataset in scores.items():
        means = {
            combo: sum(relative(dataset, per_dataset[dataset][combo]) for dataset in datasets) / len(datasets)
            for combo in combos if all(combo in per_dataset[dataset] for dataset in datasets)
        }
        combo = max(means, key=means.get)
        ranking.append({
            "lower": lower, "upper": upper, "score": means[combo], "combination": list(combo),
            "scores": {dataset: per_dataset[dataset][combo] for dataset in datasets},
        })
    return sorted(ranking, key=lambda entry: (-entry["score"], entry["lower"], entry["upper"]))


def summarize_command(args):
    """Rank the variants of each setting and write the ranking to '<folder>/<setting>/ranking.json'."""
    search, _ = tune_decoder.import_search()
    experiment_folder = os.path.abspath(args.experiment_folder)
    family = search_family(experiment_folder)
    for data in args.data:
        datasets = search.search_datasets(None, [data], family)[data]
        if not datasets:
            continue
        checksums = sorted({
            name for variant in os.listdir(os.path.join(experiment_folder, data))
            if os.path.isdir(os.path.join(experiment_folder, data, variant, "ais", tune_decoder.MODEL))
            for name in os.listdir(os.path.join(experiment_folder, data, variant, "ais", tune_decoder.MODEL))
        }) if os.path.isdir(os.path.join(experiment_folder, data)) else []
        if len(checksums) != 1:
            print(f"{data}: no results, or results of several checkpoints ({checksums}).")
            continue
        scores, incomplete, combos, keys = read_scores(experiment_folder, data, datasets, checksums[0], search, family)
        if not scores:
            print(f"{data}: no variant is scored on all {len(datasets)} datasets yet ({len(incomplete)} started).")
            continue
        ranking = rank_variants(scores, datasets, combos, search)
        coarse = set(pass_variants(experiment_folder, data, "coarse"))
        write_json(os.path.join(experiment_folder, data, "ranking.json"), {
            "data": data, "checksum": checksums[0], "datasets": datasets, "parameters": keys,
            "complete": coarse <= set(scores), "incomplete": {variant_name(*key): n for key, n in incomplete.items()},
            "variants": ranking,
        })
        reference = next((entry for entry in ranking if (entry["lower"], entry["upper"]) == TRAINING_PERCENTILES), None)
        print(f"\n{data}: {len(ranking)} variants on {len(datasets)} datasets, {len(incomplete)} not complete.")
        print("  rank  lower  upper  mean relative score  " + ", ".join(keys))
        for rank, entry in enumerate(ranking[:args.top], start=1):
            print(
                f"  {rank:4d}  {entry['lower']:5g}  {entry['upper']:5g}  {entry['score']:19.4f}  "
                + ", ".join(f"{value:g}" for value in entry["combination"])
            )
        if reference is not None:
            print(
                f"  training percentiles {TRAINING_PERCENTILES}: rank {ranking.index(reference) + 1}, "
                f"score {reference['score']:.4f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("sweep", help="Score one variant on datasets of one setting (GPU).")
    sub.add_argument("--checkpoint", required=True, help="The staged copy of the training checkpoint.")
    sub.add_argument("-e", "--experiment_folder", required=True, help="The folder of the search.")
    sub.add_argument("--data", required=True, choices=tune_decoder.SETTINGS, help="The setting of the dataset.")
    sub.add_argument("-d", "--datasets", nargs="+", required=True, help="Datasets of the setting.")
    sub.add_argument("--lower", type=float, required=True, help="The lower percentile.")
    sub.add_argument("--upper", type=float, required=True, help="The upper percentile.")
    sub.add_argument("--n_threads", type=int, default=4, help="The CPU threads of the post-processing.")

    sub = commands.add_parser("tasks", help="Print the open tasks of a pass.")
    sub.add_argument("--checkpoint", required=True, help="The staged copy of the training checkpoint.")
    sub.add_argument("-e", "--experiment_folder", required=True, help="The folder of the search.")
    sub.add_argument("--data", nargs="+", default=list(tune_decoder.SETTINGS), choices=tune_decoder.SETTINGS)
    sub.add_argument("--pass", dest="which", required=True, choices=("coarse", "fine"))
    sub.add_argument("--n_threads", type=int, default=4, help="The CPU threads of a task.")
    sub.add_argument("-o", "--output", default=None, help="The file for the tasks. Default: the standard output.")

    sub = commands.add_parser("summarize", help="Rank the variants of each setting.")
    sub.add_argument("-e", "--experiment_folder", required=True, help="The folder of the search.")
    sub.add_argument("--data", nargs="+", default=list(tune_decoder.SETTINGS), choices=tune_decoder.SETTINGS)
    sub.add_argument("--top", type=int, default=10, help="The number of variants to print.")

    args = parser.parse_args()
    {"sweep": sweep_command, "tasks": tasks_command, "summarize": summarize_command}[args.command](args)


if __name__ == "__main__":
    main()
