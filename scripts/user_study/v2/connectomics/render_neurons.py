"""Render neurites of a test block in 3d: the ground truth, the library defaults and the tuned segmentation.

It shows the longest neurites of the ground truth, without the cell bodies and the astrocyte-like objects (see
'evaluate_erl.py'). For a segmentation it shows the segment with the largest overlap for each of them, as a full object
and in the color of the neurite. A split is visible as a missing part, a merge as additional parts.

Usage:
    python render_neurons.py microns_column_l23_b_test
    python render_neurons.py liconn_y2745_x396_test
"""

import os
import argparse
import colorsys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from scipy.ndimage import find_objects, gaussian_filter  # noqa: E402

DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/connectomics_user_study_test"
ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/connectomics_user_study/hiera_u_hvit_l_cells"
TUNED = {"microns": "tuned", "liconn": "microns_tuned"}  # beta 0.4 for both
MAX_LENGTH_NM = 300000


def select_neurites(block, labels, n_neurites):
    """The ids of the neurites with the longest skeletons, in the order of their length."""
    with h5py.File(os.path.join(ROOT, "erl", f"{block}_skeletons.h5"), "r") as f:
        nodes, edges, ids, somata = (f[k][:] for k in ("nodes_zyx", "edges", "skeleton_ids", "somata"))
        voxel_size = f.attrs["voxel_size_nm_zyx"]
    lengths = np.linalg.norm((nodes[edges[:, 0]] - nodes[edges[:, 1]]) * voxel_size, axis=1)
    lengths = np.bincount(ids[edges[:, 0]], weights=lengths)
    excluded = np.union1d(somata, np.flatnonzero(lengths > MAX_LENGTH_NM))
    neuron = {s: labels[tuple(nodes[i])] for s, i in zip(*np.unique(ids, return_index=True))}
    excluded_neurons = {neuron[s] for s in excluded if s in neuron}
    neurites = []
    for skeleton in np.argsort(-lengths):
        name = neuron.get(skeleton, 0)
        if name != 0 and name not in excluded_neurons and name not in neurites:
            neurites.append(name)
        if len(neurites) == n_neurites:
            break
    return neurites, voxel_size


def make_mesh(mask, start, spacing):
    """The smoothed surface of a mask, in um and as (x, y, z)."""
    volume = np.pad(gaussian_filter(np.pad(mask, 2).astype("float32"), 0.8), 1)
    grid = pv.ImageData(dimensions=volume.shape[::-1], spacing=spacing[::-1],
                        origin=tuple((np.array(start) - 3)[::-1] * spacing[::-1]))
    grid["values"] = volume.ravel()
    mesh = grid.contour([0.5], scalars="values")
    if mesh.n_points == 0:
        return None
    return mesh.smooth_taubin(n_iter=30, pass_band=0.05).compute_normals(split_vertices=False)


def render(volume, ids, colors, spacing, size):
    plotter = pv.Plotter(off_screen=True, window_size=(size, size), lighting="three lights")
    plotter.set_background("white")
    lookup = np.zeros(int(volume.max()) + 1, dtype="int32")
    for i, name in enumerate(ids, 1):
        lookup[name] = i  # If two neurites share a segment, the later one gives the color.
    index = lookup[volume]
    for i, box in enumerate(find_objects(index), 1):
        if box is None:
            continue
        mesh = make_mesh(index[box] == i, [b.start for b in box], spacing)
        if mesh is not None:
            plotter.add_mesh(mesh, color=colors[i - 1], smooth_shading=True, specular=0.25, specular_power=15,
                             ambient=0.15)
    extent = np.array(volume.shape)[::-1] * spacing[::-1]
    plotter.add_mesh(pv.Box(bounds=(0, extent[0], 0, extent[1], 0, extent[2])), style="wireframe", color="#9a9a9a",
                     line_width=2 * size / 1400)  # the same share of the image for every size
    center = extent / 2
    direction = np.array([0.75, -1.0, 0.6]) if extent[2] > 5 else np.array([0.35, 0.8, -1.5])
    plotter.camera_position = [tuple(center + 3 * extent.max() * direction), tuple(center),
                               (0, 0, 1) if extent[2] > 5 else (0, -1, 0)]
    plotter.enable_parallel_projection()
    plotter.reset_camera()
    plotter.camera.zoom(1.0 if extent[2] > 5 else 1.25)
    plotter.enable_ssao(radius=0.6, bias=0.02, kernel_size=64)
    plotter.enable_anti_aliasing("ssaa")
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("block")
    parser.add_argument("--n_neurites", type=int, default=30, help="The number of neurites to show.")
    parser.add_argument("--size", type=int, default=1400, help="The size of each panel in pixels.")
    args = parser.parse_args()
    dataset = args.block.split("_")[0]
    step = (1, 2, 2) if dataset == "microns" else (1, 1, 1)
    crop = tuple(slice(None, None, s) for s in step)

    with h5py.File(os.path.join(DATA_ROOT, f"{args.block}.h5"), "r") as f:
        labels = f["labels/neurons"][:]
    neurites, voxel_size = select_neurites(args.block, labels, args.n_neurites)
    labels = labels[crop]
    lookup = {name: i for i, name in enumerate(neurites, 1)}
    names, inverse = np.unique(labels, return_inverse=True)
    labels = np.array([lookup.get(n, 0) for n in names], dtype="int32")[inverse.ravel()].reshape(labels.shape)
    spacing = np.array(voxel_size) * step / 1000
    hues = (np.arange(len(neurites)) * 0.618) % 1
    colors = [colorsys.hsv_to_rgb(h, 0.55 + 0.25 * (i % 2), 0.92 - 0.14 * (i % 3)) for i, h in enumerate(hues)]

    panels = [("Ground truth", render(labels, range(1, len(neurites) + 1), colors, spacing, args.size))]
    for title, setting in (("Library defaults", "defaults"), ("Tuned (β = 0.4)", TUNED[dataset])):
        with h5py.File(os.path.join(ROOT, "test", f"{args.block}_{setting}.h5"), "r") as f:
            segmentation = f["segmentation"][:][crop]
        best = [int(np.argmax(np.bincount(segmentation[labels == i]))) for i in range(1, len(neurites) + 1)]
        overlaps = [np.mean(segmentation[labels == i] == b) for i, b in enumerate(best, 1)]
        print(f"{args.block}, {setting}: {len(set(best))} segments for {len(best)} neurites, "
              f"median share of a neurite in its segment {np.median(overlaps):.2f}", flush=True)
        panels.append((title, render(segmentation, best, colors, spacing, args.size)))

    output_root = os.path.join(ROOT, "figures")
    os.makedirs(output_root, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(24, 8.6), layout="constrained")
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=20)
        ax.set_axis_off()
        plt.imsave(os.path.join(output_root, f"render_{args.block}_{title.split()[0].lower()}.png"), image)
    path = os.path.join(output_root, f"render_{args.block}.png")
    fig.savefig(path, dpi=120)
    print(path)


if __name__ == "__main__":
    main()
