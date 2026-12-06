"""Compare point-prompted segmentation of objects that cross tile borders: untiled, tiled, and tiled with hand-off.

Each object gets one positive point, at its deepest pixel on the prompt slice. The script reports the IoU of
each result with the ground truth.
"""
import os
import time
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
from skimage.measure import label as connected_components

from micro_sam.util import _get_sam_model
from micro_sam.v2.util import precompute_image_embeddings, set_precomputed
from micro_sam.v2.prompt_based_segmentation import (
    PromptableSegmentation3D,
    TiledPromptableSegmentation3D,
    promptable_segmentation_2d,
    tiled_promptable_segmentation_2d,
)


# The tiled modes and their 'extend_over_tiles' value.
TILED_MODES = {"tiled": None, "hand-off: points": "points", "hand-off: points & mask": "points & mask"}


def load_data(path, raw_key, label_key, label_components, z_range):
    bb = slice(None) if z_range is None else slice(*z_range)
    with h5py.File(path, "r") as f:
        raw, labels = f[raw_key][bb], f[label_key][bb]
    if label_components:
        labels = connected_components(labels)
    raw = raw.astype("float32")
    raw = (255 * (raw - raw.min()) / (raw.max() - raw.min())).astype("uint8")
    return raw, labels


def choose_objects(labels, tile_shape, n_objects, min_size, seed):
    """Choose objects that cross a tile border, with one point each at their deepest pixel."""
    rows = np.arange(labels.shape[0])[:, None] // tile_shape[0]
    tile_ids = rows * 1000 + np.arange(labels.shape[1])[None, :] // tile_shape[1]
    candidates = []
    for object_id in np.unique(labels[labels != 0]):
        mask = labels == object_id
        if mask.sum() >= min_size and len(np.unique(tile_ids[mask])) > 1:
            candidates.append(object_id)

    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=min(n_objects, len(candidates)), replace=False)
    points = []
    for object_id in chosen:
        distances = distance_transform_edt(labels == object_id)
        points.append(np.array(np.unravel_index(np.argmax(distances), distances.shape)))
    return chosen, points


def choose_objects_3d(labels, tile_shape, n_objects, min_size, seed):
    """Choose 3d objects that cross a tile border, prompted at their deepest pixel on their largest slice."""
    rows = np.arange(labels.shape[1])[:, None] // tile_shape[0]
    tile_ids = rows * 1000 + np.arange(labels.shape[2])[None, :] // tile_shape[1]
    candidates = []
    for object_id in np.unique(labels[labels != 0]):
        mask = labels == object_id
        if mask.sum() >= min_size and len(np.unique(tile_ids[mask.any(axis=0)])) > 1:
            candidates.append(object_id)

    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=min(n_objects, len(candidates)), replace=False)
    points = []
    for object_id in chosen:
        mask = labels == object_id
        z = int(np.argmax(mask.sum(axis=(1, 2))))
        distances = distance_transform_edt(mask[z])
        points.append(np.array((z, *np.unravel_index(np.argmax(distances), distances.shape))))
    return chosen, points


def iou(prediction, target):
    union = np.logical_or(prediction, target).sum()
    return np.logical_and(prediction, target).sum() / union if union else 0.0


def get_embeddings(predictor, data, embedding_dir, name, ndim, tile_shape, halo):
    save_path = os.path.join(embedding_dir, f"{name}.zarr")
    if tile_shape is not None and ndim == 3:
        tile_shape, halo = (data.shape[0], *tile_shape), (0, *halo)
    return precompute_image_embeddings(
        predictor, data, save_path=save_path, ndim=ndim, tile_shape=tile_shape, halo=halo, lazy_loading=True,
    )


def run_2d(args, raw, labels):
    image, target = raw[args.slice], labels[args.slice]
    predictor, _ = _get_sam_model(args.model_type, 2, None, None, None, False)
    embeddings = get_embeddings(predictor, image, args.embedding_dir, "2d_untiled", 2, None, None)
    tiled_embeddings = get_embeddings(predictor, image, args.embedding_dir, "2d_tiled", 2, args.tile_shape, args.halo)

    object_ids, points = choose_objects(target, args.tile_shape, args.n_objects, args.min_size, args.seed)
    tiled_modes = {name: mode for name, mode in TILED_MODES.items() if name in args.modes}
    if args.batched:
        return run_2d_batched(predictor, embeddings, tiled_embeddings, target, object_ids, points, tiled_modes)

    scores = {name: [] for name in ["untiled", *tiled_modes]}
    times = {name: 0.0 for name in scores}
    examples = []
    for object_id, point in zip(object_ids, points):
        examples.append((np.array([0, *point]), (target == object_id)[None], {}))
        point, label = point[None].astype("float32"), np.array([1])
        set_precomputed(predictor, embeddings)
        start = time.time()
        results = {"untiled": promptable_segmentation_2d(predictor, points=point, labels=label)}
        times["untiled"] += time.time() - start
        for name, extend in tiled_modes.items():
            start = time.time()
            results[name] = tiled_promptable_segmentation_2d(
                predictor, tiled_embeddings, points=point, labels=label, extend_over_tiles=extend,
            )
            times[name] += time.time() - start
        for name, result in results.items():
            scores[name].append(iou(result > 0, target == object_id))
            examples[-1][2][name] = (result > 0)[None]
    if args.plot_path is not None:
        plot_results(image[None], examples, args)
    return scores, times


def run_2d_batched(predictor, embeddings, tiled_embeddings, target, object_ids, points, tiled_modes):
    """Prompt all objects at once. Object i gets id i + 1, in the order of the points."""
    points, labels = np.array(points, dtype="float32"), np.ones(len(points), dtype=int)
    set_precomputed(predictor, embeddings)
    start = time.time()
    results = {"untiled": promptable_segmentation_2d(predictor, points=points, labels=labels, batched=True)}
    times = {"untiled": time.time() - start}
    for name, extend in tiled_modes.items():
        start = time.time()
        results[name] = tiled_promptable_segmentation_2d(
            predictor, tiled_embeddings, points=points, labels=labels, batched=True, extend_over_tiles=extend,
        )
        times[name] = time.time() - start
    scores = {
        name: [iou(result == index, target == object_id) for index, object_id in enumerate(object_ids, start=1)]
        for name, result in results.items()
    }
    return scores, times


def run_3d(args, raw, labels):
    predictor, _ = _get_sam_model(args.model_type, 3, None, None, None, False)
    embeddings = get_embeddings(predictor, raw, args.embedding_dir, "3d_untiled", 3, None, None)
    tiled_embeddings = get_embeddings(predictor, raw, args.embedding_dir, "3d_tiled", 3, args.tile_shape, args.halo)

    object_ids, points = choose_objects_3d(labels, args.tile_shape, args.n_objects, args.min_size, args.seed)
    segmenters = {"untiled": PromptableSegmentation3D(predictor, raw, embeddings)}
    for name, mode in TILED_MODES.items():
        segmenters[name] = TiledPromptableSegmentation3D(predictor, raw, tiled_embeddings, extend_over_tiles=mode)
    segmenters["hand-off: points & mask (decoder)"] = TiledPromptableSegmentation3D(
        predictor, raw, tiled_embeddings, propagate_hand_offs=False,
    )
    segmenters = {name: segmenter for name, segmenter in segmenters.items() if name in args.modes}
    if args.batched:
        return run_3d_batched(args, raw, labels, segmenters, object_ids, points)

    scores = {name: [] for name in segmenters}
    times = {name: 0.0 for name in segmenters}
    examples = []
    for object_id, point in zip(object_ids, points):
        target = labels == object_id
        results = {}
        for name, segmenter in segmenters.items():
            segmenter.reset_predictor()
            start = time.time()
            segmenter.add_point_prompts(frame_ids=point[0], points=point[None, 1:], point_labels=np.array([1]))
            result = segmenter.predict(early_stop_patience=2)
            times[name] += time.time() - start
            scores[name].append(iou(result > 0, target))
            results[name] = result > 0
        examples.append((point, target, results))
    if args.plot_path is not None:
        plot_results(raw, examples, args)
    return scores, times


def run_3d_batched(args, raw, labels, segmenters, object_ids, points):
    """Prompt all objects at once. Object i gets id i + 1, each on the slice of its point."""
    points = np.array(points)
    ids = list(range(1, len(points) + 1))
    results, times = {}, {}
    for name, segmenter in segmenters.items():
        start = time.time()
        segmenter.add_point_prompts(
            frame_ids=points[:, 0].tolist(), points=points[:, 1:], point_labels=np.ones(len(points), dtype=int),
            object_id=ids,
        )
        results[name] = segmenter.predict(early_stop_patience=2)
        times[name] = time.time() - start
        segmenter.reset_predictor()

    scores = {
        name: [iou(result == index, labels == object_id) for index, object_id in zip(ids, object_ids)]
        for name, result in results.items()
    }
    if args.plot_path is not None:
        examples = [
            (point, labels == object_id, {name: result == index for name, result in results.items()})
            for point, index, object_id in zip(points, ids, object_ids)
        ]
        plot_results(raw, examples, args)
    return scores, times


def plot_results(raw, examples, args):
    """Plot one row per object: the prompt slice and the slice where the hand-off changes the result most.

    The data is 3d, (Z, Y, X). Pass a 2d image with a single slice.
    """
    names = list(examples[0][2])
    n_columns = 2 + len(names)
    fig, axes = plt.subplots(len(examples), n_columns, figsize=(4 * n_columns, 4 * len(examples)), squeeze=False)
    for row, (point, target, results) in zip(axes, examples):
        reference = results["tiled"] if "tiled" in results else target
        z = int(np.argmax(np.sum([results[name] ^ reference for name in names], axis=0).sum(axis=(1, 2))))
        union = target[z] | target[point[0]] | np.any([results[name][z] for name in names], axis=0)
        ys, xs = np.nonzero(union)
        y0, y1 = max(ys.min() - 40, 0), min(ys.max() + 40, raw.shape[1])
        x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, raw.shape[2])

        panels = [("prompt", point[0], None), ("ground truth", z, target)]
        panels += [(name, z, results[name]) for name in names]
        for ax, (title, panel_z, mask) in zip(row, panels):
            ax.imshow(raw[panel_z, y0:y1, x0:x1], cmap="gray")
            if mask is not None:
                ax.imshow(np.ma.masked_equal(mask[panel_z, y0:y1, x0:x1], 0), cmap="autumn", alpha=0.5)
                ax.contour(target[panel_z, y0:y1, x0:x1], levels=[0.5], colors="cyan", linewidths=1)
            else:
                ax.plot(point[2] - x0, point[1] - y0, "r*", markersize=18)
            for border in range(args.tile_shape[0], raw.shape[1], args.tile_shape[0]):
                if y0 < border < y1:
                    ax.axhline(border - y0, color="yellow", linestyle="--")
            for border in range(args.tile_shape[1], raw.shape[2], args.tile_shape[1]):
                if x0 < border < x1:
                    ax.axvline(border - x0, color="yellow", linestyle="--")
            ax.set_title(f"{title} (z={panel_z})")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.plot_path, dpi=100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input_path", required=True, help="The h5 file with the raw data and labels.")
    parser.add_argument("--raw_key", default="raw")
    parser.add_argument("--label_key", default="labels")
    parser.add_argument("--label_components", action="store_true", help="Run connected components on the labels.")
    parser.add_argument("-e", "--embedding_dir", required=True, help="Where to cache the embeddings.")
    parser.add_argument("-m", "--model_type", default="hvit_t")
    parser.add_argument("--ndim", type=int, default=2, choices=(2, 3))
    parser.add_argument("--slice", type=int, default=0, help="The slice to prompt on in 2d, within the z-range.")
    parser.add_argument("--z_range", type=int, nargs=2, default=None, help="Only load the slices [start, stop).")
    parser.add_argument("--tile_shape", type=int, nargs=2, default=(256, 256))
    parser.add_argument("--halo", type=int, nargs=2, default=(32, 32))
    parser.add_argument("--n_objects", type=int, default=10)
    parser.add_argument("--min_size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot_path", default=None, help="Where to save a png of the results.")
    parser.add_argument("--batched", action="store_true", help="Prompt all objects at once, one id per object.")
    parser.add_argument("--modes", nargs="+", default=["untiled", *TILED_MODES], help="The modes to run.")
    args = parser.parse_args()

    raw, labels = load_data(args.input_path, args.raw_key, args.label_key, args.label_components, args.z_range)
    scores, times = run_2d(args, raw, labels) if args.ndim == 2 else run_3d(args, raw, labels)

    print(f"{len(next(iter(scores.values())))} objects that cross a tile border")
    for name, values in scores.items():
        print(f"{name}: mean IoU {np.mean(values):.3f}, time {times[name]:.1f} s")
        print(" ".join(f"{value:.2f}" for value in values))


if __name__ == "__main__":
    main()
