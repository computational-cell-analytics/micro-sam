"""Select the multicut settings on the validation blocks and score them on the test blocks of LICONN and MICrONS.

'select' averages the CREMI score of 'grid_search.py' over the validation blocks of a dataset, for the settings that
are scored on all of them, and writes the best one and the library defaults to '<prediction_root>/test/settings.json'.
Run it before any test block is scored: it refuses to overwrite the settings of a dataset.
'run' segments one test block with each setting of its dataset and writes the segmentations, scores and a figure to
'<prediction_root>/test/<block>*'. It reuses the settings that are scored already.
'summarize' prints the table over all test blocks.

Usage:
    python evaluate_test.py select liconn
    python evaluate_test.py run liconn_y697_x396_test
    python evaluate_test.py summarize
"""

import os
import json
import time
import argparse
from glob import glob

import h5py
import numpy as np
import pandas as pd

from grid_search import N_ITER, DT, size_filter
from prepare_test_data import OUTPUT_ROOT as TEST_DATA_ROOT, liconn_names, microns_names
from predict_decoder import BLOCKS as MICRONS_VALIDATION, OUTPUT_ROOT
from segment_and_score import MODEL_TYPE, plt, random_colors, score

PARAMS = ["boundary_weight", "density_threshold", "sigma", "beta", "min_size"]
VALIDATION = {"liconn": liconn_names("validation"), "microns": MICRONS_VALIDATION}
TEST = {"liconn": liconn_names("test"), "microns": microns_names()}
ASPECT = {"liconn": 24 / 18, "microns": 5}


def load_validation(dataset, prediction_root):
    """The mean and the per-block scores of the settings that are scored on every validation block."""
    tables = []
    for block in VALIDATION[dataset]:
        paths = glob(os.path.join(prediction_root, "grid_search", f"{block}_bw*.csv"))
        assert paths, f"There is no grid search for {block}."
        tables.append(pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(PARAMS).assign(block=block))
    table = pd.concat(tables)
    scores = table.pivot_table(index=PARAMS, columns="block", values="cremi").dropna()
    return scores.assign(mean=scores.mean(axis=1)).sort_values("mean")


def select(dataset, prediction_root):
    path = os.path.join(prediction_root, "test", "settings.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    settings = json.load(open(path)) if os.path.exists(path) else {}
    assert dataset not in settings, f"The settings of {dataset} are fixed already, see {path}."

    from micro_sam.v2.postprocessing import default_postprocessing
    scores = load_validation(dataset, prediction_root)
    print(scores.head(10).round(4).to_string())
    defaults = default_postprocessing(MODEL_TYPE, mode="dense")
    settings[dataset] = {
        "defaults": dict({k: defaults[k] for k in PARAMS[:-1]}, min_size=0),
        "tuned": dict(zip(PARAMS, (float(v) for v in scores.index[0]))),
    }
    with open(path, "w") as f:
        json.dump(settings, f, indent=1)
    print(json.dumps(settings[dataset], indent=1))


def segment(prediction, params, num_workers):
    from micro_sam.v2.postprocessing import multicut_boundary_map, multicut_segmentation

    params = dict(params)
    min_size = int(params.pop("min_size"))
    segmentation = multicut_segmentation(
        prediction, model_type=MODEL_TYPE, num_workers=num_workers, verbose=False, n_iter=N_ITER, dt=DT, min_size=0,
        **params
    )
    if min_size:
        foreground, weight = prediction[0], params["boundary_weight"]
        boundary_map = multicut_boundary_map(
            foreground, prediction[4] if weight else None, weight, (foreground.min(), foreground.max())
        ).astype("float32")
        segmentation = size_filter(segmentation, boundary_map, min_size)
    return segmentation


def plot(raw, labels, segmentations, results, name, aspect, path):
    z, y = raw.shape[0] // 2, raw.shape[1] // 2
    titles = ["ground truth"] + [
        f"{setting}: CREMI {r['cremi']:.3f}\nVI split {r['vi_split']:.2f}, VI merge {r['vi_merge']:.2f}, "
        f"{r['n_objects_segmentation']} objects" for setting, r in results.items()
    ]
    images = [labels] + segmentations
    heights = (raw.shape[1], aspect * raw.shape[0])
    n_cols = len(images) + 1
    fig, axes = plt.subplots(
        2, n_cols, figsize=(8 * n_cols, 8 * sum(heights) / raw.shape[2] + 2), height_ratios=heights,
        layout="constrained",
    )
    for row, index, ratio in ((axes[0], np.s_[z], 1), (axes[1], np.s_[:, y], aspect)):
        for ax in row:
            ax.imshow(raw[index], cmap="gray", aspect=ratio)
            ax.set_axis_off()
        for ax, image in zip(row[1:], images):
            ax.imshow(random_colors(image[index]), aspect=ratio, interpolation="nearest")
    for ax, title in zip(axes[0], [f"raw, xy z={z} (top), xz y={y} (bottom)"] + titles):
        ax.set_title(title, fontsize=16)
    fig.suptitle(name, fontsize=20)
    fig.savefig(path, dpi=60)
    plt.close(fig)


def run(block, data_root, prediction_root, num_workers):
    dataset = block.split("_")[0]
    output_root = os.path.join(prediction_root, "test")
    settings = json.load(open(os.path.join(output_root, "settings.json")))[dataset]
    with h5py.File(os.path.join(prediction_root, f"{block}.h5"), "r") as f:
        prediction = f["prediction"][:]
    with h5py.File(os.path.join(data_root, f"{block}.h5"), "r") as f:
        raw, labels = f["raw"][:], f["labels/neurons"][:]

    result_path = os.path.join(output_root, f"{block}.json")
    previous = json.load(open(result_path)) if os.path.exists(result_path) else {}
    segmentations, results = [], {}
    for setting, params in settings.items():
        segmentation_path = os.path.join(output_root, f"{block}_{setting}.h5")
        if setting in previous and previous[setting]["params"] == params:
            results[setting] = previous[setting]
            with h5py.File(segmentation_path, "r") as f:
                segmentations.append(f["segmentation"][:])
            continue
        start = time.time()
        segmentation = segment(prediction, params, num_workers)
        runtime = (time.time() - start) / 60
        results[setting] = dict(score(segmentation, labels), params=params, runtime_min=runtime)
        segmentations.append(segmentation)
        print(f"{block}, {setting}: {results[setting]}", flush=True)
        with h5py.File(segmentation_path, "w") as f:
            f.create_dataset("segmentation", data=segmentation, compression="gzip", chunks=(32, 256, 256))
            f.attrs["params"] = json.dumps(params)
    with open(result_path, "w") as f:
        json.dump(results, f, indent=1)
    plot(raw, labels, segmentations, results, block, ASPECT[dataset], os.path.join(output_root, f"{block}.png"))


def summarize(prediction_root):
    rows = []
    for dataset, blocks in TEST.items():
        for block in blocks:
            path = os.path.join(prediction_root, "test", f"{block}.json")
            if not os.path.exists(path):
                print(f"Missing: {block}")
                continue
            for setting, result in json.load(open(path)).items():
                rows.append({"dataset": dataset, "block": block, "setting": setting, **result})
    table = pd.DataFrame(rows).drop(columns="params")
    table.to_csv(os.path.join(prediction_root, "test", "results.csv"), index=False)
    print(table.round(3).to_string(index=False))
    metrics = ["cremi", "vi_split", "vi_merge", "adapted_rand", "n_objects_segmentation", "n_objects_labels"]
    print(table.groupby(["dataset", "setting"])[metrics].mean().round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("select", "run", "summarize"))
    parser.add_argument("name", nargs="?", help="The dataset for 'select', the test block for 'run'.")
    parser.add_argument("--data_root", default=TEST_DATA_ROOT, help="The folder with the test blocks.")
    parser.add_argument("--prediction_root", default=OUTPUT_ROOT, help="The folder with the predictions.")
    parser.add_argument("--num_workers", type=int, default=8, help="The number of threads.")
    args = parser.parse_args()
    if args.step == "select":
        select(args.name, args.prediction_root)
    elif args.step == "run":
        run(args.name, args.data_root, args.prediction_root, args.num_workers)
    else:
        summarize(args.prediction_root)


if __name__ == "__main__":
    main()
