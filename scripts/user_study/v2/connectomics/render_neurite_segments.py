"""Render single neurites of a test block, colored by the segments of the library defaults.

Each neurite has the shape of the ground truth. Each segment has its own color: the longest one is blue, the others
have further colors, and the segments that count as a merge in 'evaluate_erl.py' are black. A connected piece of a
segment with less than MIN_SHOWN_VOXELS voxels in the neurite is not shown on its own: it gets the color of the closest
larger piece, so that the many tiny segments at the surface do not hide the larger ones.

The neurites are chosen by a fixed rule from the N_LONGEST neurites with the longest skeletons (see
'render_neurons.py'), ordered by their normalized run length: the best one, and as a typical one the neurite of the
middle third with the largest extent (the diagonal of the box around its skeleton). Neurites in several pieces are
left out: the largest piece has at least MIN_PIECE_SHARE of the skeleton length. The longest axis of a neurite is
horizontal.

Usage:
    python render_neurite_segments.py microns_column_l23_a_test
"""

import os
import json
import argparse
import colorsys

import cc3d

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

from evaluate_erl import TOLERANCE_NM, get_data_path, load_neurons, separate_same_neuron, separate_small_overlaps  # noqa: E402,E501
from render_neurons import ROOT, make_mesh, select_neurites  # noqa: E402

N_CANDIDATES, N_LONGEST, MIN_PIECE_SHARE = 200, 30, 0.8
LONGEST_COLOR, MERGE_COLOR = "#3FA7E0", "#1A1A1A"
MIN_SHOWN_VOXELS = 3000  # at the full resolution
WINDOW = (3000, 1800)


def score_neurites(block, labels, segmentation, neurites, voxel_size):
    """Score the neurites, in the given order.

    Returns:
        For each neurite its normalized run length, the share of its largest piece, its longest correct segment
        and its segments that count as a merge.
    """
    with h5py.File(os.path.join(ROOT, "erl", f"{block}_skeletons.h5"), "r") as f:
        nodes, edges, ids = f["nodes_zyx"][:], f["edges"][:], f["skeleton_ids"][:]
    lengths = np.linalg.norm((nodes[edges[:, 0]] - nodes[edges[:, 1]]) * voxel_size, axis=1)
    original = segmentation[tuple(nodes.T)].astype("int64")
    neurons = load_neurons(get_data_path(block), nodes, ids)
    segments = separate_small_overlaps(original, ids, edges, lengths, TOLERANCE_NM)
    segments = np.unique(separate_same_neuron(segments, ids, neurons), return_inverse=True)[1].ravel()
    pairs = np.unique(np.stack([segments, ids], axis=1), axis=0)
    merged = (np.bincount(pairs[:, 0]) > 1)[segments] & (original != 0)

    node_labels, results = labels[tuple(nodes.T)], []
    for name in neurites:
        inside = neurons == np.bincount(neurons[node_labels == name]).argmax()
        own = inside[edges[:, 0]]
        u, v, length = edges[own, 0], edges[own, 1], lengths[own]
        correct = (segments[u] == segments[v]) & ~merged[u] & (original[u] != 0)
        _, runs = np.unique(np.stack([ids[u], segments[u]], axis=1)[correct], axis=0, return_inverse=True)
        runs = np.bincount(runs.ravel(), weights=length[correct])
        pieces = np.bincount(ids[u], weights=length)
        found, index = np.unique(original[u][correct], return_inverse=True)
        found_lengths = np.bincount(index.ravel(), weights=length[correct], minlength=len(found))
        results.append({
            "nerl": float(np.sum(runs ** 2) / np.sum(pieces ** 2)), "piece_share": float(pieces.max() / pieces.sum()),
            "length_um": float(pieces.sum() / 1000),
            "extent_um": float(np.linalg.norm(np.ptp(nodes[inside] * voxel_size, axis=0)) / 1000),
            "longest": found[np.argsort(-found_lengths)[:1]], "merges": np.unique(original[inside & merged]),
        })
    return results


def other_color(i):
    """The color of the segment with rank i among the other segments, without the hues close to blue."""
    position = (i * 0.618) % 1 * 0.71
    hue = 0.14 + position if position < 0.34 else (0.32 + position) % 1
    return colorsys.hsv_to_rgb(hue, 0.6 + 0.2 * (i % 2), 0.92 - 0.12 * (i % 3))


def segment_colors(segments, sizes, longest, merges):
    """A color per segment. The other segments are colored in the order of their size."""
    colors = np.zeros((len(segments), 3))
    for i, k in enumerate(np.argsort(-sizes, kind="stable")):
        colors[k] = other_color(i)
    colors[np.isin(segments, merges)] = to_rgb(MERGE_COLOR)
    colors[np.isin(segments, longest)] = to_rgb(LONGEST_COLOR)
    return colors


def fill_small_pieces(mask, segmentation, spacing, min_size):
    """Give the pieces of a segment in the neurite below 'min_size' voxels the segment of the closest larger piece."""
    pieces = cc3d.connected_components(np.where(mask, segmentation, 0), connectivity=6)
    large = (np.bincount(pieces.ravel()) >= min_size)[pieces] & mask
    if not large.any():
        return segmentation
    nearest = distance_transform_edt(~large, sampling=spacing, return_distances=False, return_indices=True)
    return np.where(mask, segmentation[tuple(nearest)], segmentation)


def make_neurite(mask, segmentation, start, spacing, longest, merges, min_size):
    """The surface of a neurite, with the color of the closest segment inside of the neurite for each face.

    Returns the surface, the number of segments in the neurite and the number of segments that are shown.
    """
    mesh = make_mesh(mask, start, spacing)
    n_segments = len(np.unique(segmentation[mask]))
    segmentation = fill_small_pieces(mask, segmentation, spacing, min_size)
    padded = np.pad(mask, 3)
    nearest = distance_transform_edt(~padded, sampling=spacing, return_distances=False, return_indices=True)
    centers = mesh.cell_centers().points[:, ::-1] / spacing - np.array(start) + 3
    centers = np.clip(np.round(centers).astype(int), 0, np.array(padded.shape) - 1)
    face_segments = np.pad(segmentation, 3)[tuple(nearest[(slice(None),) + tuple(centers.T)])]
    segments, sizes = np.unique(segmentation[mask], return_counts=True)
    colors = segment_colors(segments, sizes, longest, merges)
    mesh.cell_data["color"] = (255 * colors[np.searchsorted(segments, face_segments)]).astype("uint8")
    return mesh, n_segments, len(segments)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("block")
    args = parser.parse_args()
    step = (1, 2, 2) if args.block.startswith("microns") else (1, 1, 1)
    crop = tuple(slice(None, None, s) for s in step)
    with h5py.File(get_data_path(args.block), "r") as f:
        labels = f["labels/neurons"][:]
    with h5py.File(os.path.join(ROOT, "test", f"{args.block}_defaults.h5"), "r") as f:
        segmentation = f["segmentation"][:]
    neurites, voxel_size = select_neurites(args.block, labels, N_CANDIDATES)
    results = score_neurites(args.block, labels, segmentation, neurites, voxel_size)
    kept = [k for k, result in enumerate(results) if result["piece_share"] >= MIN_PIECE_SHARE][:N_LONGEST]
    scores = np.array([results[k]["nerl"] for k in kept])
    order = np.array(kept)[np.argsort(-scores, kind="stable")]
    print(f"{args.block}: normalized run lengths {np.sort(scores.round(2))[::-1].tolist()}, "
          f"{kept[-1] + 1 - len(kept)} neurites in pieces left out", flush=True)

    labels, segmentation, spacing = labels[crop], segmentation[crop], np.array(voxel_size) * step / 1000
    meshes, info = [], []
    typical = max(order[len(order) // 3:2 * len(order) // 3], key=lambda k: results[k]["extent_um"])
    print("extent in um, by rank:", [round(results[k]["extent_um"], 1) for k in order], flush=True)
    for name, k in (("best", order[0]), ("typical", typical)):
        result = results[k]
        mask = labels == neurites[k]
        box = tuple(
            slice(int(p.min()), int(p.max()) + 1)
            for p in (np.flatnonzero(mask.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
        )
        mesh, n_segments, n_shown = make_neurite(
            mask[box], segmentation[box], [b.start for b in box], spacing, result["longest"], result["merges"],
            MIN_SHOWN_VOXELS / np.prod(step),
        )
        # The principal axes of the neurite: the longest one is horizontal, the shortest one is the view direction.
        points = mesh.points - mesh.points.mean(axis=0)
        axes = np.linalg.svd(points[::max(1, len(points) // 20000)], full_matrices=False)[2]
        meshes.append((mesh, axes, points @ axes.T))
        info.append({
            "name": name, "nerl": result["nerl"], "extent_um": result["extent_um"], "n_segments": n_segments,
            "n_shown": n_shown, "rank": int(np.flatnonzero(order == k)[0]) + 1,
            "n_merges": len(result["merges"]),
        })

    # The same scale for all neurites, so that the largest one fits into the window.
    half = max(max(np.ptp(p[:, 0]) * WINDOW[1] / WINDOW[0], np.ptp(p[:, 1])) for _, _, p in meshes) / 2 * 1.03
    output_root = os.path.join(ROOT, "figures", "neurite_segments")
    os.makedirs(output_root, exist_ok=True)
    for i, (mesh, axes, projected) in enumerate(meshes):
        middle = mesh.points.mean(axis=0) + (projected.min(axis=0) + projected.max(axis=0)) / 2 @ axes
        direction = np.cross(axes[0], axes[1])
        plotter = pv.Plotter(off_screen=True, window_size=WINDOW, lighting="three lights")
        plotter.set_background("white")
        plotter.add_mesh(mesh, scalars="color", rgb=True, smooth_shading=False, specular=0.2, ambient=0.2)
        plotter.camera_position = [tuple(middle + 50 * direction), tuple(middle), tuple(axes[1])]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = half
        plotter.reset_camera_clipping_range()
        plotter.enable_anti_aliasing("ssaa")
        plt.imsave(os.path.join(output_root, f"{args.block}_{i}.png"), plotter.screenshot(return_img=True))
        plotter.close()
    with open(os.path.join(output_root, f"{args.block}.json"), "w") as f:
        json.dump({"um_per_pixel": float(2 * half / WINDOW[1]), "neurites": info}, f, indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
