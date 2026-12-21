"""Search the AIS postprocessing parameters for the round 2 crops, from the predictions of evaluate_gruen_lab.py.

The parameters are tuned on the training crops and then scored on the validation crop. The objective is the mean
mSA ('--objective msa') or the mean of mSA and the small cell score ('--objective small'). The small cell score is
the mean IoU of every small cell (fewer than '--small_volume' voxels in 3d) with its best matching object, per slice
in 2d. The small cells lie between the cardiomyocytes and are the most important objects of this data. The search is a
coordinate search: starting from the defaults of 'hvit_t_cells', it sweeps one parameter at a time over its grid,
keeps the best value and repeats until no parameter changes. The best parameters on the validation crop itself
are reported too, as an upper bound, but they are not used.

The result, '<output_root>/tuned_parameters.json', maps every model to the parameters of each method
('ais_sparse_2d', ...), which 'evaluate_gruen_lab.py --params' reads.
"""

import os
import json
import argparse
from functools import partial
from multiprocessing import Pool

import h5py
import numpy as np

from micro_sam._model_settings import DEFAULT_POSTPROCESSING

import evaluate_gruen_lab
from train_gruen_lab import CHANNEL_SETS
from evaluate_gruen_lab import MODEL_NAMES, AUTOMATIC_METHODS, load_crops, segment, score, score_slices, default_dirs


GRIDS = {
    "sparse": {
        "foreground_threshold": [0.3, 0.4, 0.5, 0.6, 0.7],
        "density_threshold": {2: [2, 5, 10, 20, 30, 50, 80, 120], 3: [10, 20, 40, 80, 150, 300, 600]},
        "min_size": {2: [25, 50, 200, 500, 1000, 2000], 3: [250, 500, 2000, 5000, 10000, 20000]},
        "sigma": [0.25, 0.5, 1.0, 2.0, 4.0],
        "n_iter": [25, 50, 100, 200, 400],
        "dt": [0.5, 1.0, 2.0],
        "foreground_weight": [0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
    },
    # The flow postprocessing with the predicted boundaries: a ridge in the watershed and a mask of boundary pixels.
    "sparse_boundary": {
        "boundary_weight": [None, 0.5, 1.0, 2.0, 4.0],
        "boundary_mask_threshold": [None, 0.3, 0.5, 0.7],
    },
    "dense": {
        "beta": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        "density_threshold": [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0],
        "sigma": [0.25, 0.5, 1.0, 2.0],
        "n_iter": [25, 50, 100, 200],
        "dt": [0.25, 0.5, 1.0],
    },
}


def default_params(mode, ndim):
    defaults = DEFAULT_POSTPROCESSING["cells"][evaluate_gruen_lab.BACKBONE][mode]
    return dict(defaults[f"{ndim}d"] if mode == "sparse" else defaults)


def search_grids(mode, with_boundary):
    grids = dict(GRIDS[mode])
    if mode == "sparse" and with_boundary:
        grids.update(GRIDS["sparse_boundary"])
    return grids


def grid(grids, name, ndim):
    values = grids[name]
    return values[ndim] if isinstance(values, dict) else values


def small_cell_score(segmentation, labels, small_ids, ndim):
    """Mean IoU of the small cells with their best matching object, per slice in 2d."""
    pairs = [(segmentation, labels)] if ndim == 3 else list(zip(segmentation, labels))
    ious = []
    for seg, gt in pairs:
        mask = np.isin(gt, small_ids)
        if not mask.any():
            continue
        seg_sizes = np.bincount(seg.ravel())
        gt_sizes = np.bincount(gt.ravel())
        keys, overlaps = np.unique(gt[mask].astype("int64") * (int(seg.max()) + 1) + seg[mask], return_counts=True)
        gt_ids, seg_ids = keys // (int(seg.max()) + 1), keys % (int(seg.max()) + 1)
        best = {}
        for g, sid, overlap in zip(gt_ids, seg_ids, overlaps):
            iou = 0.0 if sid == 0 else overlap / (gt_sizes[g] + seg_sizes[sid] - overlap)
            best[g] = max(best.get(g, 0.0), iou)
        ious.extend(best.values())
    return float(np.mean(ious)) if ious else 0.0


# The (prediction, labels) items per split of the model and method that is tuned. They are set before the worker
# processes are started, which inherit them.
ITEMS = {}


def evaluate_item(task, ndim, mode):
    """mSA and small cell score of one item with one parameter combination. A task is (params, split, item index)."""
    params, split, index = task
    prediction, labels, small_ids = ITEMS[split][index]
    segmentation = segment(prediction, ndim, mode, params)
    msa = (score_slices if ndim == 2 else score)(segmentation, labels)[0]
    return msa, small_cell_score(segmentation, labels, small_ids, ndim)


def evaluate(candidates, split, ndim, mode, pool, objective="msa", return_all=False):
    """The objective, averaged over the items of a split, for every parameter combination.

    With 'return_all', a (objective, mSA, small cell score) tuple per combination.
    """
    n_items = len(ITEMS[split])
    tasks = [(params, split, index) for params in candidates for index in range(n_items)]
    scores = pool.map(partial(evaluate_item, ndim=ndim, mode=mode), tasks, chunksize=1)
    results = []
    for i in range(len(candidates)):
        msa, small = (float(np.mean(values)) for values in zip(*scores[i * n_items:(i + 1) * n_items]))
        value = msa if objective == "msa" else (msa + small) / 2
        results.append((value, msa, small) if return_all else value)
    return results


def coordinate_search(split, ndim, mode, pool, max_rounds=4, objective="msa", with_boundary=False):
    """Return the best parameters on a split and their score."""
    best = default_params(mode, ndim)
    grids = search_grids(mode, with_boundary)
    cache = {}

    def run(candidates):
        keys = [json.dumps(c, sort_keys=True) for c in candidates]
        todo = [c for c, k in zip(candidates, keys) if k not in cache]
        for c, value in zip(todo, evaluate(todo, split, ndim, mode, pool, objective) if todo else []):
            cache[json.dumps(c, sort_keys=True)] = value
        return [cache[k] for k in keys]

    best_score = run([best])[0]
    print(f"  {split} defaults: {best_score:.4f}", flush=True)
    for round_index in range(max_rounds):
        changed = False
        for name in grids:
            candidates = [{**best, name: value} for value in grid(grids, name, ndim)]
            scores = run(candidates)
            index = int(np.argmax(scores))
            if scores[index] > best_score + 1e-4:
                best, best_score, changed = candidates[index], scores[index], True
                print(f"  {split} round {round_index}: {name}={best[name]} -> {best_score:.4f}", flush=True)
        if not changed:
            break
    return best, best_score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_type", default="hvit_t_cells", choices=["hvit_t_cells", "hvit_s_cells"])
    parser.add_argument("--channels", default="all", choices=CHANNEL_SETS)
    parser.add_argument("--data_dir", default=None, help="Default: see evaluate_gruen_lab.default_dirs.")
    parser.add_argument("--output_root", default=None, help="Default: see evaluate_gruen_lab.default_dirs.")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--methods", nargs="+", default=["ais_sparse_2d", "ais_sparse_3d", "ais_dense_2d",
                                                         "ais_dense_3d"])
    parser.add_argument("--inference", default="tiled", help="The decoder inference mode of the predictions.")
    parser.add_argument("--objective", default="msa", choices=["msa", "small"])
    parser.add_argument("--small_volume", type=int, default=20000, help="Cells with fewer voxels count as small.")
    parser.add_argument("--with_boundary", action="store_true", help="Search the boundary parameters too (sparse).")
    parser.add_argument("--suffix", default="", help="Suffix of the result files, for searches that run in parallel.")
    parser.add_argument("--n_workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    evaluate_gruen_lab.configure(args.model_type, args.channels)
    data_dir, output_root = default_dirs(args.model_type, args.channels)
    args.data_dir = args.data_dir or data_dir
    args.output_root = args.output_root or output_root
    crops = load_crops(args.data_dir, args.channels)
    tag = "" if args.inference == "tiled" else f"_{args.inference}"
    prediction_dir = os.path.join(args.output_root, "predictions" + tag)
    tag += args.suffix
    out_path = os.path.join(args.output_root, f"tuned_parameters{tag}.json")
    tuned = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            tuned = json.load(f)
    report_path = os.path.join(args.output_root, f"tuning_report{tag}.json")
    report = {}
    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)

    for model in args.models:
        for method_ndim in args.methods:
            method, ndim = method_ndim.rsplit("_", 1)
            ndim, mode = int(ndim[0]), AUTOMATIC_METHODS[method]
            ITEMS.clear()
            ITEMS.update({"train": [], "val": []})
            for name, split, _, labels in crops:
                path = os.path.join(prediction_dir, model, f"{name}_{ndim}d.h5")
                ids, volumes = np.unique(labels, return_counts=True)
                small_ids = ids[(ids != 0) & (volumes < args.small_volume)]
                with h5py.File(path, "r") as f:
                    ITEMS[split].append((f["prediction"][:].astype("float32"), labels, small_ids))
            print(f"{model} {method_ndim}: tuning on {len(ITEMS['train'])} training crops", flush=True)
            search = partial(
                coordinate_search, ndim=ndim, mode=mode, objective=args.objective, with_boundary=args.with_boundary,
            )
            with Pool(args.n_workers) as pool:
                params, train_score = search("train", pool=pool)
                oracle_params, _ = search("val", pool=pool)
                val_default, val_tuned, val_oracle = evaluate(
                    [default_params(mode, ndim), params, oracle_params], "val", ndim, mode, pool, args.objective,
                    return_all=True,
                )
            print(f"{model} {method_ndim}: train {train_score:.4f}, val (objective, mSA, small) default "
                  f"{val_default}, tuned {val_tuned}, oracle {val_oracle}", flush=True)
            tuned.setdefault(model, {})[method_ndim] = params
            report.setdefault(model, {})[method_ndim] = {
                "objective": args.objective, "params": params, "train_tuned": train_score,
                "val_default": val_default[0], "val_tuned": val_tuned[0], "val_oracle": val_oracle[0],
                "val_msa": {"default": val_default[1], "tuned": val_tuned[1], "oracle": val_oracle[1]},
                "val_small": {"default": val_default[2], "tuned": val_tuned[2], "oracle": val_oracle[2]},
                "oracle_params": oracle_params,
            }
            with open(out_path, "w") as f:
                json.dump(tuned, f, indent=2)
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
