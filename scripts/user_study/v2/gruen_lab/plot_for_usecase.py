"""Make the plots of the Gruen lab heart tissue for the use-case figure: the render of the large tissue and the plot
of the cardiomyocyte volume fraction.

The input is the transfer of 2026-12-20: the cleaned instance segmentation ('CleanedMasks'), the object
classification ('Predictions') with the cardiomyocytes (class 1, the large cells) and the non-cardiomyocytes
(class 2), and the image of the part of the large tissue that they cover ('Subsetting_14611').

The render ('render') shows the large tissue (sample 14611) as four layers over each other and, next to each layer,
the enlarged block of a crop of it. The layers lie face up in the studio of the 3d figures (the light floor and two
walls of 'plots_for_figure1.d_studio' and 'd_backdrop'), from the floor up:
- the image, as a solid block with its three channels as the red, green and blue of its faces,
- the instance segmentation, the cells as surfaces ('render_pv.surfaces') in the colors of the other figures,
- the object classification, the cardiomyocytes and the non-cardiomyocytes,
- the cardiomyocytes in the color of their length, the other cells in gray.
The block of the crop CROP stands upright next to each layer and faces the camera. A pyramid joins the outline of the
crop in the tissue with the face of its block. The voxel size of the data is not known. So the slices are Z_STEP
pixels apart, which is a choice for the looks and not to scale, and the lengths are in pixels. A cardiomyocyte is
measured in the slice in which it is largest: its length is the largest distance between two of its pixels (the
maximum Feret diameter). A cell that touches the border of the volume is measured as far as it is in the volume
(user, 2026-12-21: the volume is the tissue that we see).

The plot ('composition') shows, for each of the four volumes, the share of the tissue volume and of the volume of
the segmented cells that the cells of each class fill, with the range of the literature for the cardiomyocytes. The
tissue is the outline of all cells of a volume with its holes filled, so the share of the tissue is approximate.

The render is written as '14611_pyramid.png' and '14611_pyramid_labeled.png', which names the layers, to
'EXPERIMENT_ROOT/figures/render_prototypes', and the plot as 'volume_fraction.png', '.svg' and '.pdf' to
'EXPERIMENT_ROOT/quantification'. The surfaces, the lengths and the volumes of the cells are kept next to them, so
only the first run computes them. The render runs headless and needs a GPU node with a whole GPU (it fails on a
slice of one), the plot runs anywhere:

    python plot_for_usecase.py              # both
    python plot_for_usecase.py render
    python plot_for_usecase.py composition
    python plot_for_usecase.py render --tall  # with more room between the layers, for Extended Data Figure 5

The tall render is written as '14611_pyramid_tall.png', without the names of its layers. Their positions, the numbers
of cells and the range of the lengths are in '14611_pyramid_tall.json'.
"""
import argparse
import colorsys
import json
import os
import pickle
import sys
from glob import glob

import matplotlib
import numpy as np
import pandas as pd
import pyvista as pv
import tifffile
import vtk
from matplotlib import colormaps, colors, font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.measure import regionprops

from train_gruen_lab import DATA_ROOT, EXPERIMENT_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FOR_PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "plotting", "v2", "for_paper")
RENDERS = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments/qualitative_3d/render_tryouts"
TRANSFER = os.path.join(os.path.dirname(os.path.dirname(DATA_ROOT)), "transfer_201226", "Transfer20126")
RENDER_OUT = os.path.join(EXPERIMENT_ROOT, "figures", "render_prototypes")
PLOT_OUT = os.path.join(EXPERIMENT_ROOT, "quantification")

# 'render_pv' reads its folder from the arguments, so the arguments of this script are kept first.
ARGUMENTS = sys.argv[1:]
sys.argv = [sys.argv[0], RENDERS]
sys.path[:0] = [RENDERS, os.path.abspath(FOR_PAPER)]
import plot_style  # noqa: E402
import render_pv  # noqa: E402
from plots_for_figure1 import d_backdrop, d_studio  # noqa: E402

# The colors of the classes, the cardiomyocytes (1) and the non-cardiomyocytes (2), and their names.
CLASS_COLORS = {1: "#ff8f6b", 2: "#4d96ff"}
CLASS_NAMES = {1: "cardiomyocytes", 2: "non-cardiomyocytes"}

# The settings of the render.
SAMPLE = "14611"
# The tissue is downsampled by this factor in xy. The crop is rendered at the full resolution.
STEP = 2
# The crop as (y0, x0, side) of the full resolution: the square of 768 pixels with the most non-cardiomyocytes that
# is filled with tissue, with 256 pixels more on each side and moved down by 256 pixels.
CROP = (2752, 2432, 1280)
# The distance of two slices, in pixels of the full resolution (not to scale, see above).
Z_STEP = 24
# The exponent on the normalized image, which lifts its dark channels.
GAMMA = 0.75
# The height of the render is twice this many pixels, and its width ASPECT times its height. The scene is moved to the
# left by LEFT of the width, which leaves the room for the names of the layers. The names are TEXT of the height high.
SIZE, ASPECT, LEFT, TEXT = 1100, 1.2, 0.08, 0.021
# The direction to the camera: to the right of the front edge of the tissue and above the floor, in degrees.
AZIMUTH, ELEVATION = 32, 24
# The gap between two layers, as a share of the shorter side of the tissue.
GAP = 0.6
# The block of the crop: how much larger than in the tissue it is drawn, its distance to the tissue as a share of the
# width of the tissue, and by how many degrees it is turned away from the camera, so that its right side shows its
# depth.
BLOCK_ZOOM, BLOCK_GAP, BLOCK_TURN = 1.8, 0.85, 20
# The colors of the length of the cardiomyocytes, from the 1st to the 99th percentile of the tissue. The other cells
# are gray.
LENGTH_COLORS = colormaps["viridis"]
# The settings that are different in the tall render: larger gaps and blocks, and no room for the names.
TALL = dict(SIZE=1800, ASPECT=0.8, LEFT=0.0, GAP=0.92, BLOCK_ZOOM=2.6, BLOCK_GAP=0.95)
PALE = "#dcdcdc"


def load():
    """The image as (Z, Y, X, 3) in 0 to 1, the instances and the classes of the tissue, at the full resolution."""
    raw = tifffile.imread(glob(f"{TRANSFER}/Subsetting_14611/RGB_*_{SAMPLE}_*")[0])
    low, high = np.percentile(raw[:, ::8, ::8], (1, 99.8), axis=(0, 1, 2))
    raw = (np.clip((raw.astype("float32") - low) / np.maximum(high - low, 1e-6), 0, 1) ** GAMMA).astype("float32")
    labels = tifffile.imread(glob(f"{TRANSFER}/CleanedMasks/*_{SAMPLE}_*")[0]).astype(np.int64)
    classes = tifffile.imread(glob(f"{TRANSFER}/Predictions/*_{SAMPLE}_*")[0])
    return raw, labels, classes


def downsample(raw, step):
    """The mean of the pixels of each downsampled pixel, so that the faces are not noisier than the image."""
    nz, ny, nx = raw.shape[0], raw.shape[1] // step * step, raw.shape[2] // step * step
    return raw[:, :ny, :nx].reshape(nz, ny // step, step, nx // step, step, 3).mean(axis=(2, 4))


def lengths_of(labels, classes):
    """The length of every cardiomyocyte in pixels, by its id."""
    path = os.path.join(RENDER_OUT, "cache", f"cardiomyocyte_length_{SAMPLE}.csv")
    if not os.path.exists(path):
        best = {}
        for z, plane in enumerate(labels):
            for region in regionprops(plane):
                if region.label not in best or region.area > best[region.label][1].area:
                    best[region.label] = (z, region)
        rows = [dict(label=label, slice=z, length=region.feret_diameter_max, area=region.area)
                for label, (z, region) in best.items() if classes[z][tuple(region.coords[0])] == 1]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    table = pd.read_csv(path)
    return dict(zip(table["label"], table["length"]))


def surfaces(name, labels, z_scale):
    """The surfaces of the cells ('render_pv.surfaces'), from the cache when they are there."""
    path = os.path.join(RENDER_OUT, "cache", f"{name}_{labels.shape[2]}_{z_scale:g}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return [(i, pv.PolyData(points, faces)) for i, points, faces in pickle.load(f)]
    meshes = render_pv.surfaces(labels, z_scale)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump([(i, np.asarray(mesh.points), np.asarray(mesh.faces)) for i, mesh in meshes], f)
    return meshes


def flat(points, height, shift=0.0):
    """Move points in (x, y, depth) of the image to the scene of a volume that lies face up: the depth up, x to the
    right and y towards the camera, 'shift' over the floor."""
    return np.stack([points[:, 0], height - points[:, 1], points[:, 2] + shift], axis=1)


def face(image, points):
    """A face of a block: the pixels of 'image' (H, W, 3) at the 'points' (H, W, 3) of the scene."""
    grid = pv.StructuredGrid()
    grid.points = points.reshape(-1, 3).astype("float32")
    grid.dimensions = (image.shape[1], image.shape[0], 1)
    grid.point_data["rgb"] = (image.reshape(-1, 3) * 255).astype(np.uint8)
    return grid


def add_block(plotter, raw, z_scale, place, shift=0.0):
    """The image as a solid block: its last slice as the front face, and the two sides towards the camera, which
    are the voxels of these edges stretched over the depth. They are the last column and, for a block that lies face
    up ('place=flat'), the last row, else the first row."""
    nz, ny, nx = raw.shape[:3]
    z, y, x = np.arange(nz) * z_scale, np.arange(ny), np.arange(nx)
    depth, height = z[-1], ny - 1
    row = ny - 1 if place is flat else 0
    front = np.stack(np.broadcast_arrays(x[None, :], y[:, None], depth), axis=-1)
    top = np.stack(np.broadcast_arrays(x[None, :], row, z[:, None]), axis=-1)
    side = np.stack(np.broadcast_arrays(nx - 1, y[None, :], z[:, None]), axis=-1)
    for image, points in [(raw[-1], front), (raw[:, row], top), (raw[:, :, -1], side)]:
        points = place(points.reshape(-1, 3).astype("float32"), height, shift)
        plotter.add_mesh(face(image, points.reshape(*image.shape[:2], 3)), scalars="rgb", rgb=True, lighting=False)
    # The twelve edges of the block.
    corners = np.array([[x, y, z] for x in (0, nx - 1) for y in (0, height) for z in (0, depth)], dtype="float32")
    placed = place(corners, height, shift)
    for i in range(8):
        for j in range(i + 1, 8):
            if (corners[i] != corners[j]).sum() == 1:
                plotter.add_mesh(pv.Line(placed[i], placed[j]), color="#a8a8a8", line_width=3.0, lighting=False)


def add_cells(plotter, meshes, height, color_of, place, shift=0.0):
    """The cells as one mesh, with the color of each cell on its points."""
    cells = []
    for object_id, mesh in meshes:
        mesh = mesh.copy()
        mesh.points = place(np.asarray(mesh.points), height, shift)
        # The move mirrors the mesh, so its faces are turned back for the lights.
        mesh = mesh.flip_faces().compute_normals(auto_orient_normals=False, cell_normals=False)
        color = (np.array(colors.to_rgb(color_of(object_id))) * 255).astype(np.uint8)
        mesh.point_data["rgb"] = np.tile(color, (mesh.n_points, 1))
        cells.append(mesh)
    plotter.add_mesh(pv.merge(cells, merge_points=False), scalars="rgb", rgb=True, smooth_shading=True, specular=0.2,
                     specular_power=20, ambient=0.3, diffuse=0.75)


def shade(color, object_id):
    """The color a little lighter or darker by the id of the object, so that neighbors of one class can be told
    apart."""
    h, s, v = colorsys.rgb_to_hsv(*colors.to_rgb(color))
    s, v = s * (0.8 + 0.2 * ((object_id * 7) % 5) / 4), v * (0.82 + 0.18 * ((object_id * 3) % 4) / 3)
    return colorsys.hsv_to_rgb(h, s, min(1.0, v))


def studio(bounds):
    """The studio around the bounds of the scene, seen without perspective, so that the layers have the same size."""
    azimuth, elevation = np.radians(AZIMUTH), np.radians(ELEVATION)
    view = np.array([np.cos(elevation) * np.sin(azimuth), -np.cos(elevation) * np.cos(azimuth), np.sin(elevation)])
    size = float(max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]))
    plotter = d_studio((round(ASPECT * SIZE), SIZE), bounds, view, 6 * size, 1.0)
    # The layers would shade each other.
    plotter.disable_shadows()
    d_backdrop(plotter, bounds, view, 0.004 * size, 4 * size, 1.5 * size)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_depth_peeling()
    plotter.enable_parallel_projection()
    plotter.reset_camera(bounds=bounds)
    camera = plotter.camera
    camera.zoom(1.12)
    ahead = np.array(camera.focal_point) - np.array(camera.position)
    right = np.cross(ahead, camera.up)
    right *= LEFT * ASPECT * 2 * camera.parallel_scale / np.linalg.norm(right)
    camera.position = np.array(camera.position) + right
    camera.focal_point = np.array(camera.focal_point) + right
    return plotter


def pixel_of(plotter, point):
    """The pixel of the render at a point of the scene."""
    coordinate = vtk.vtkCoordinate()
    coordinate.SetCoordinateSystemToWorld()
    coordinate.SetValue(*[float(v) for v in point])
    x, y = coordinate.GetComputedDisplayValue(plotter.renderer)
    return x, plotter.window_size[1] - y


def write_names(image, entries):
    """Write the name of each layer next to it: 'entries' are (pixel, name, [(color, line), ...]). The color of a
    line is a color, a color map (drawn as a bar) or None."""
    draw = ImageDraw.Draw(image)
    size = round(TEXT * image.height)
    # Arial as in the figures of the paper ('plot_style.FONT_DIRS'), or the sans serif font of matplotlib without it.
    fonts = {name: os.path.join(plot_style.FONT_DIRS[0], f"{name}.ttf") for name in ("arial", "arialbd")}
    if not all(os.path.exists(path) for path in fonts.values()):
        fonts = {"arial": font_manager.findfont("sans-serif"),
                 "arialbd": font_manager.findfont(font_manager.FontProperties(weight="bold"))}
    bold = ImageFont.truetype(fonts["arialbd"], size)
    plain = ImageFont.truetype(fonts["arial"], round(0.85 * size))
    for (x, y), name, lines in entries:
        x, y = x + 1.2 * size, y - 0.6 * size * (1 + 1.4 * len(lines))
        draw.text((x, y), name, font=bold, fill="#262626")
        for k, (color, line) in enumerate(lines, start=1):
            top = y + 1.4 * size * k
            indent = 0
            if callable(color):
                indent, bar = 6.4 * size, round(6 * size)
                for i in range(bar):
                    draw.line([x + i, top + 0.12 * size, x + i, top + 0.87 * size], fill=colors.to_hex(color(i / bar)))
            elif color is not None:
                indent = 1.1 * size
                box = [x, top + 0.12 * size, x + 0.75 * size, top + 0.87 * size]
                draw.rounded_rectangle(box, radius=0.15 * size, fill=colors.to_hex(color))
            draw.text((x + indent, top), line, font=plain, fill="#262626")
    return image


def render(tall=False):
    """Render the large tissue and write the render without and with the names of its layers.

    Args:
        tall: Whether to make the render with the settings TALL. It is written without the names, but with a json file
            for them.
    """
    if tall:
        globals().update(TALL)
    os.makedirs(RENDER_OUT, exist_ok=True)
    render_pv.MESH_STEP = 1
    raw, labels, classes = load()
    ids, first = np.unique(labels, return_index=True)
    class_of = dict(zip(ids.tolist(), classes.ravel()[first].tolist()))
    n_cells = {c: sum(v == c for i, v in class_of.items() if i > 0) for c in CLASS_COLORS}
    length_of = lengths_of(labels, classes)
    shortest, longest = np.percentile(list(length_of.values()), (1, 99))

    # The tissue, downsampled, and the crop. The unit of the scene is the pixel of the downsampled tissue.
    cy, cx, crop_side = CROP
    crop_raw = raw[:, cy:cy + crop_side, cx:cx + crop_side]
    crop_labels = labels[:, cy:cy + crop_side, cx:cx + crop_side]
    raw = downsample(raw, STEP)
    labels = labels[:, :raw.shape[1] * STEP:STEP, :raw.shape[2] * STEP:STEP]
    z_scale = Z_STEP / STEP
    meshes = surfaces(f"{SAMPLE}_full_0_0", labels, z_scale)
    crop_meshes = surfaces(f"{SAMPLE}_pyramid_crop_{cy}_{cx}", crop_labels, Z_STEP)
    print(len(meshes), "cells of the tissue and", len(crop_meshes), "of the crop", flush=True)

    nz, ny, nx = labels.shape
    depth, height = (nz - 1) * z_scale, ny - 1
    lift = depth + GAP * min(nx, ny)
    # The block of the crop stands upright on the level of its layer, to the right of the tissue at the height of the
    # crop in y: the x of the crop along 'across', its y down and its depth along 'front', which points to the camera
    # but for BLOCK_TURN.
    y0, x0, side = (v / STEP for v in CROP)
    crop_height = crop_side - 1
    scale = BLOCK_ZOOM / STEP
    width = side * BLOCK_ZOOM
    angle = np.radians(AZIMUTH - BLOCK_TURN)
    across, front = np.array([np.cos(angle), np.sin(angle), 0.0]), np.array([np.sin(angle), -np.cos(angle), 0.0])
    origin = np.array([nx + BLOCK_GAP * nx, height - (y0 + side / 2), 0.0]) - width / 2 * across

    def block_at(level):
        def block(points, _height, shift=0.0):
            x, y, z = points[:, :1] * scale, (crop_height - points[:, 1:2]) * scale, points[:, 2:] * scale + shift
            return origin + [0, 0, level] + x * across + y * np.array([0, 0, 1.0]) + z * front
        return block

    def by_instance(i):
        return render_pv.PALETTE[i % len(render_pv.PALETTE)]

    def by_class(i):
        return shade(CLASS_COLORS[class_of[i]], i)

    def by_length(i):
        if i not in length_of:
            return PALE
        return LENGTH_COLORS(float(np.clip((length_of[i] - shortest) / (longest - shortest), 0, 1)))[:3]

    reach = origin + width * across + depth * BLOCK_ZOOM * front
    bounds = (0, max(reach[0], origin[0]), min(0, reach[1]), height, 0, 3 * lift + width)
    plotter = studio(bounds)
    # Thin lines at the two left corners of the tissue join the layers.
    for x, y in [(0, 0), (0, height)]:
        plotter.add_mesh(pv.Line((x, y, depth), (x, y, 3 * lift)), color="#8c8c8c", line_width=2.0, lighting=False)

    add_block(plotter, raw, z_scale, flat)
    add_block(plotter, crop_raw, Z_STEP, block_at(0))
    for k, color_of in enumerate([by_instance, by_class, by_length], start=1):
        add_cells(plotter, meshes, height, color_of, flat, k * lift)
        add_cells(plotter, crop_meshes, crop_height, color_of, block_at(k * lift))

    # The pyramid of each layer: the outline of the crop on the tissue, the outline of the face of its block, the
    # four lines between their corners and the translucent faces between these lines. The outlines are white on the
    # image, which is dark, and dark on the cells.
    for k in range(4):
        outline = dict(color="#ffffff" if k == 0 else "#1a1a1a", lighting=False)
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        small = np.array([[x0 + cx * side, height - y0 - cy * side, k * lift + 1.02 * depth] for cx, cy in corners])
        large = np.array([origin + [0, 0, k * lift] + cx * width * across + [0, 0, (1 - cy) * width]
                          + depth * BLOCK_ZOOM * front for cx, cy in corners])
        for a, b in zip(small, np.roll(small, -1, axis=0)):
            plotter.add_mesh(pv.Line(a, b), line_width=7.0, **outline)
        for a, b in zip(large, np.roll(large, -1, axis=0)):
            plotter.add_mesh(pv.Line(a, b), line_width=5.0, **outline)
        for a, b in zip(small, large):
            plotter.add_mesh(pv.Line(a, b), line_width=4.0, color="#1a1a1a", lighting=False)
        for i in range(4):
            j = (i + 1) % 4
            side_face = pv.Quadrilateral([small[i], small[j], large[j], large[i]])
            plotter.add_mesh(side_face, color="#ffffff", opacity=0.22, lighting=False)

    plotter.camera.reset_clipping_range()
    image = Image.fromarray(plotter.screenshot(return_img=True))
    # The names stand to the right of the block of each layer, at half its height.
    places = [pixel_of(plotter, origin + width * across + [0, 0, k * lift + width / 2]) for k in range(4)]
    plotter.close()
    if tall:
        path = os.path.join(RENDER_OUT, f"{SAMPLE}_pyramid_tall")
        image.save(f"{path}.png")
        info = {
            "size": image.size, "layers": [[float(v) for v in place] for place in places], "n_cells": n_cells,
            "lengths": [float(shortest), float(longest)],
        }
        with open(f"{path}.json", "w") as f:
            json.dump(info, f, indent=1)
        print(f"{path}.png", flush=True)
        return
    image.save(os.path.join(RENDER_OUT, f"{SAMPLE}_pyramid.png"))
    entries = [
        (places[0], "Image", []),
        (places[1], "Instance segmentation", [(None, f"{sum(n_cells.values())} cells")]),
        (places[2], "Classification", [(CLASS_COLORS[c], f"{n_cells[c]} {CLASS_NAMES[c]}") for c in (2, 1)]),
        (places[3], "Cardiomyocyte length", [(LENGTH_COLORS, f"{shortest:.0f} to {longest:.0f} pixels")]),
    ]
    write_names(image, entries).save(os.path.join(RENDER_OUT, f"{SAMPLE}_pyramid_labeled.png"))
    print(os.path.join(RENDER_OUT, f"{SAMPLE}_pyramid_labeled.png"), flush=True)


# The settings of the plot of the composition: the volumes, and the parts of a row, the two classes and the tissue
# that is not in a segmented cell.
SAMPLES = ["14604", "14606", "14607", "14611"]
PART_COLORS = [CLASS_COLORS[1], CLASS_COLORS[2], "#dddcd8"]
PART_NAMES = [CLASS_NAMES[1].capitalize(), CLASS_NAMES[2].capitalize(), "Not segmented"]
# The look of the bar plots of the paper ('plots_for_figure2.py'): the sizes are in inches.
GROUP_COLOR, LEGEND_BORDER_COLOR = "#6b6b6b", "#cfcdc6"
SMALL_FONT_SIZE = plot_style.MAX_FONT_SIZE - 0.5
FIGURE_WIDTH, ROW_HEIGHT, BAR_HEIGHT = 5.4, 0.2, 0.72
# The cardiomyocyte share of the heart volume in mammals (Zhou & Pu 2016, Circ Res).
LITERATURE = (70, 85)
# The cardiomyocyte share of the cell volume. It is not published as such: it follows from the volume fractions
# of the same source, cardiomyocytes 70-80%, endothelial cells 3.2-5.3% and interstitial cells 1.4-1.9% of the
# heart volume: 70 / (70 + 5.3 + 1.9) = 91% and 80 / (80 + 3.2 + 1.4) = 95%. The caption must say so.
CELL_RANGE = (91, 95)


def measure_cells():
    """Measure the volume and class of each cell and the tissue region of each volume."""
    cell_path, tissue_path = os.path.join(PLOT_OUT, "cells.csv"), os.path.join(PLOT_OUT, "tissue.csv")
    if os.path.exists(cell_path) and os.path.exists(tissue_path):
        return pd.read_csv(cell_path, dtype={"sample": str}), pd.read_csv(tissue_path, dtype={"sample": str})
    os.makedirs(PLOT_OUT, exist_ok=True)
    rows, tissues = [], []
    for sample in SAMPLES:
        seg = tifffile.imread(glob(f"{TRANSFER}/CleanedMasks/*_{sample}_*")[0])
        cls = tifffile.imread(glob(f"{TRANSFER}/Predictions/*_{sample}_*")[0])
        ids, first, voxels = np.unique(seg, return_index=True, return_counts=True)
        classes = cls.ravel()[first]
        keep = ids > 0
        rows.append(pd.DataFrame({"sample": sample, "label": ids[keep], "cls": classes[keep], "voxels": voxels[keep]}))
        # The tissue region is the outline of all cells with its holes filled, so that the empty slide is left out.
        small = (seg > 0).any(axis=0)[::4, ::4]
        tissue = ndimage.binary_fill_holes(ndimage.binary_closing(small, iterations=10) | small)
        tissues.append({"sample": sample, "tissue_voxels": int(tissue.sum()) * 16 * seg.shape[0]})
    cell_table, tissue_table = pd.concat(rows), pd.DataFrame(tissues)
    cell_table.to_csv(cell_path, index=False)
    tissue_table.to_csv(tissue_path, index=False)
    return cell_table, tissue_table


def volume_shares():
    """Compute the shares of the tissue volume per class and the cardiomyocyte share of the cell volume.

    Returns:
        The shares of the tissue (cardiomyocytes, non-cardiomyocytes, rest) and the share of the cells per volume.
    """
    cell_table, tissue_table = measure_cells()
    of_tissue, of_cells = [], []
    for sample in SAMPLES:
        table = cell_table[cell_table["sample"] == sample]
        total = float(tissue_table.loc[tissue_table["sample"] == sample, "tissue_voxels"].iloc[0])
        v1, v2 = table.loc[table.cls == 1, "voxels"].sum(), table.loc[table.cls == 2, "voxels"].sum()
        of_tissue.append([100 * v1 / total, 100 * v2 / total, 100 * (1 - (v1 + v2) / total)])
        of_cells.append(100 * v1 / (v1 + v2))
    return of_tissue, of_cells


def plot_composition(of_tissue, of_cells):
    """Plot the shares of the tissue volume and of the cell volume per class as stacked rows.

    Args:
        of_tissue: The shares of the tissue volume (cardiomyocytes, non-cardiomyocytes, rest) per volume.
        of_cells: The cardiomyocyte share of the volume of the segmented cells per volume.
    """
    fig, axes = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH, 0.35 + ROW_HEIGHT * len(SAMPLES)), sharey=True, gridspec_kw={"wspace": 0.12},
    )
    rows = [of_tissue, [[value, 100 - value] for value in of_cells]]
    for ax, panel, label in zip(axes, rows, ("Share of tissue volume (%)", "Share of segmented cell volume (%)")):
        for k, parts in enumerate(panel):
            left = 0
            for part, color in zip(parts, PART_COLORS):
                ax.barh(k, part, BAR_HEIGHT, left=left, color=color, linewidth=0, zorder=2)
                left += part
            ax.text(2, k, f"{parts[0]:.0f}%", ha="left", va="center", fontsize=SMALL_FONT_SIZE,
                    color=plot_style.TEXT_COLOR)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel(label)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=plot_style.MAX_FONT_SIZE)
    # The ranges of the literature: a dark veil over the rows, a little taller than them.
    top = -0.5 - 0.12
    for ax, (low, high) in zip(axes, (LITERATURE, CELL_RANGE)):
        ax.add_patch(plt.Rectangle((low, top), high - low, 3.5 - top, facecolor=plot_style.TEXT_COLOR, alpha=0.16,
                                   linewidth=0, clip_on=False, zorder=3))
        ax.text(min((low + high) / 2, 86), top - 0.1, f"Reference range: {low}\u2013{high}%", ha="center",
                va="bottom", fontsize=SMALL_FONT_SIZE, color=GROUP_COLOR)
    axes[0].set_yticks(range(len(SAMPLES)), SAMPLES)
    axes[0].set_ylim(len(SAMPLES) - 0.5, -0.5)
    # The legend has the frame of the legends of the paper plots.
    legend = fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in PART_COLORS], PART_NAMES, loc="upper center",
        bbox_to_anchor=(0.5, -0.3), ncol=3, handlelength=0.9, handleheight=0.9, columnspacing=1.2,
        handletextpad=0.4, borderaxespad=0, borderpad=0.5,
        frameon=True, framealpha=1, facecolor="white", edgecolor=LEGEND_BORDER_COLOR,
    )
    legend.get_frame().set_linewidth(0.6)
    metadata = {"png": None, "svg": {"Date": None}, "pdf": {"CreationDate": None}}
    for extension, meta in metadata.items():
        path = os.path.join(PLOT_OUT, f"volume_fraction.{extension}")
        fig.savefig(path, bbox_inches="tight", metadata=meta)
        print(path)
    plt.close(fig)


def main():
    """Make the render, the plot of the composition or both."""
    parser = argparse.ArgumentParser(description="Make the plots of the Gruen lab tissue for the use-case figure.")
    parser.add_argument("plots", nargs="*", choices=["render", "composition"], help="The plots to make. Default: both.")
    parser.add_argument("--tall", action="store_true", help="Make the tall render, for Extended Data Figure 5.")
    args = parser.parse_args(ARGUMENTS)
    plots = args.plots or ["render", "composition"]
    if "composition" in plots:
        plot_style.set_style()
        plot_composition(*volume_shares())
    if "render" in plots:
        render(tall=args.tall)


if __name__ == "__main__":
    main()
