"""Segment the MICrONS blocks from the Hiera-U decoder prediction and score them against the MICrONS neurons.

The segmentation runs the multicut of the library ('micro_sam.v2.postprocessing.multicut_segmentation') with the
default 'dense' parameters of the model, or of a preset. The options '--boundary_weight' and '--beta' override
the parameters, and '--min_size' adds the size filter of 'grid_search.py'. The CREMI score leaves out the voxels
with the ground-truth label 0 (unlabeled), like the evaluation of the manuscript ('cremi_metrics' of
'finetuning/v2/evaluation/common.py').
The prediction comes from 'predict_decoder.py'.

For each block it writes '<prediction_root>/<setting>/<block>.h5' with the segmentation in 'segmentation', the scores
in '<block>.json' and a figure of the raw data, the ground truth and the segmentation in '<block>.png'.

Usage:
    python segment_and_score.py
    python segment_and_score.py --preset tem
    python segment_and_score.py --boundary_weight 0.0 --beta 0.4 --min_size 3000
"""

import os
import json
import time
import argparse

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from predict_decoder import BLOCKS, DATA_ROOT, OUTPUT_ROOT  # noqa: E402

MODEL_TYPE = "hvit_l_cells"


def score(segmentation, labels):
    """The CREMI score and its components without the voxels of the ground-truth label 0."""
    from elf.evaluation import cremi_score

    vi_split, vi_merge, adapted_rand, cremi = cremi_score(segmentation, labels, ignore_gt=[0])
    return {
        "cremi": float(cremi), "vi_split": float(vi_split), "vi_merge": float(vi_merge),
        "adapted_rand": float(adapted_rand), "ignored_fraction": float(np.mean(labels == 0)),
        "n_objects_segmentation": int(len(np.unique(segmentation)) - int(0 in segmentation)),
        "n_objects_labels": int(len(np.unique(labels)) - int(0 in labels)),
    }


def random_colors(labels, seed=0):
    """Map the ids of a label image to random colors, with the id 0 transparent."""
    ids, inverse = np.unique(labels, return_inverse=True)
    colors = np.random.default_rng(seed).uniform(0.15, 1.0, size=(len(ids), 4))
    colors[:, 3] = 0.55
    colors[ids == 0] = 0
    return colors[inverse].reshape(labels.shape + (4,))


def plot(raw, labels, segmentation, title, path, z=None, y=None):
    """Plot the raw data, the ground truth and the segmentation of the center xy and xz sections."""
    z = raw.shape[0] // 2 if z is None else z
    y = raw.shape[1] // 2 if y is None else y
    sections = (
        (raw[z], labels[z], segmentation[z], 1, f"xy z={z}"),
        (raw[:, y], labels[:, y], segmentation[:, y], 5, f"xz y={y} (z x5)"),
    )
    heights = (raw.shape[1], 5 * raw.shape[0] * 0.6)
    fig, axes = plt.subplots(2, 3, figsize=(24, 8 * sum(heights) / raw.shape[2]), height_ratios=heights)
    for row, (r, gt, seg, aspect, name) in zip(axes, sections):
        row[0].imshow(r, cmap="gray", aspect=aspect)
        row[0].set_title(f"raw, {name}")
        for ax, label_image, label_name in ((row[1], gt, "ground truth (MICrONS)"), (row[2], seg, "segmentation")):
            ax.imshow(r, cmap="gray", aspect=aspect)
            ax.imshow(random_colors(label_image), aspect=aspect, interpolation="nearest")
            ax.set_title(f"{label_name}, {name}")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", nargs="+", default=BLOCKS, help="The blocks to segment.")
    parser.add_argument("--data_root", default=DATA_ROOT, help="The folder with the exported blocks.")
    parser.add_argument("--prediction_root", default=OUTPUT_ROOT, help="The folder with the predictions.")
    parser.add_argument("--preset", default=None, help="A preset of the dense defaults, e.g. 'tem'.")
    parser.add_argument("--boundary_weight", type=float, default=None, help="Overrides the boundary weight.")
    parser.add_argument("--beta", type=float, default=None, help="Overrides the multicut bias.")
    parser.add_argument("--min_size", type=int, default=0, help="Removes the objects below this size in voxels.")
    parser.add_argument("--num_workers", type=int, default=16, help="The number of threads of the multicut.")
    args = parser.parse_args()

    from micro_sam.v2.postprocessing import default_postprocessing, multicut_boundary_map, multicut_segmentation
    from grid_search import size_filter

    params = default_postprocessing(MODEL_TYPE, mode="dense", preset=args.preset)
    # The size filter of 'grid_search.py' replaces the one of the library.
    params = {k: v for k, v in params.items() if k != "min_size"}
    setting = "library_defaults_dense" + ("" if args.preset is None else f"_{args.preset}")
    overrides = {k: getattr(args, k) for k in ("boundary_weight", "beta") if getattr(args, k) is not None}
    if overrides or args.min_size:
        params = dict(params, **overrides, min_size=args.min_size)
        setting = "tuned_dense" + "".join(f"_{k}{v}" for k, v in params.items() if k in (*overrides, "min_size"))
    output_root = os.path.join(args.prediction_root, setting)
    os.makedirs(output_root, exist_ok=True)
    print(f"Parameters ({setting}): {params}", flush=True)

    results = {}
    for name in args.blocks:
        with h5py.File(os.path.join(args.prediction_root, f"{name}.h5"), "r") as f:
            prediction = f["prediction"][:]
        start = time.time()
        segmentation = multicut_segmentation(
            prediction, model_type=MODEL_TYPE, preset=args.preset, num_workers=args.num_workers, min_size=0, **overrides
        )
        if args.min_size:
            foreground = prediction[0]
            bw = params["boundary_weight"]
            boundary_map = multicut_boundary_map(
                foreground, prediction[4] if bw else None, bw, (foreground.min(), foreground.max())
            ).astype("float32")
            segmentation = size_filter(segmentation, boundary_map, args.min_size)
            del boundary_map
        runtime = time.time() - start
        del prediction
        with h5py.File(os.path.join(output_root, f"{name}.h5"), "w") as f:
            f.create_dataset("segmentation", data=segmentation, compression="gzip", chunks=(32, 256, 256))
            f.attrs["model_type"], f.attrs["params"] = MODEL_TYPE, json.dumps(params)

        with h5py.File(os.path.join(args.data_root, f"{name}.h5"), "r") as f:
            raw, labels = f["raw"][:], f["labels/neurons"][:]
        result = score(segmentation, labels)
        result.update({"block": name, "setting": setting, "params": params, "runtime_min": runtime / 60})
        results[name] = result
        with open(os.path.join(output_root, f"{name}.json"), "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result), flush=True)

        title = (
            f"MICrONS {name}, Hiera-U hvit_l_cells, {setting}: CREMI {result['cremi']:.3f} "
            f"(VI split {result['vi_split']:.3f}, VI merge {result['vi_merge']:.3f}, "
            f"ARAND {result['adapted_rand']:.3f})"
        )
        plot(raw, labels, segmentation, title, os.path.join(output_root, f"{name}.png"))

    for name, result in results.items():
        print(f"{name}: CREMI {result['cremi']:.4f}, VI split {result['vi_split']:.4f}, "
              f"VI merge {result['vi_merge']:.4f}, ARAND {result['adapted_rand']:.4f}")


if __name__ == "__main__":
    main()
