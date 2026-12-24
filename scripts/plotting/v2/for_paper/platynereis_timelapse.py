"""The cells and nuclei of the Platynereis time-lapse, for panel b of Extended Data Figure 6 of the micro-sam2 paper.

The plots show the cells and the nuclei that micro-sam2 segments in the Platynereis time-lapse of the Huisken lab
(2.5 min interval, see panel e of Figure 5 for the tracking), at four time points, in the style of the spheroid panels
('spheroid_exploded' of Figures 1 and 6). The script writes one plot per time point,
'timelapse_t<index>', to 'figures/extendeddata6/timelapse'; 'plot_extended_data6.py' puts them into its panel b:
- on the left one slice of the raw (membranes magenta, nuclei cyan) with its index, and below it the same slice with
  its cells and the outlines of its nuclei: the cells of the coloured lineages in the colours of the 3d view, all
  other cells in pale colours that differ between neighbours;
- on the right the cells of the embryo in the studio, moved apart a little, with the rectangle of the slice around
  them and the time since the first time point in the corner. The cells of the lineages that are coloured in the
  tracking panel have the colours of this panel, all other cells are grey and fainter. The cells are translucent,
  each with its solid nucleus. A wedge ties the rectangle to the segmented slice.
All time points have the same slice, the same crop and the same camera, so that they compare: the embryos are
shown at their true relative size.

The cells are changed in two ways for the figure. Neither changes the export of the segmentation:
- Some large inner cells are split into two labels with a frayed border; MERGES lists the labels that are drawn as
  one cell. Both nuclei stay.
- In the 3d view each cell is smoothed and drawn without its loose pieces, and each nucleus is cut to its cell and
  smoothed. A cell is drawn only with at least half of its nucleus inside it. The slices show the segmentation as
  it is, with the merges.

Usage:

    python platynereis_timelapse.py --render   # the renders, on a GPU node
    python platynereis_timelapse.py --slices   # only the slices of the renders, without a GPU
    python platynereis_timelapse.py            # the plots, from the renders
    python platynereis_timelapse.py --merges   # list the merges and what they do
"""

import os
import json
import argparse

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

import plots_for_figure5 as fig5
from plot_style import set_style

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "figures", "extendeddata6", "timelapse")
RENDERS = os.path.join(OUTPUT_DIR, "renders")
SEGMENTATION = os.path.join(fig5.BEKE_EXPORT, "platynereis_timelapse_2.5min_segmentation.ome.zarr")

# The time points of panel e of Figure 5: steps of 70 minutes.
TIMEPOINTS = fig5.BEKE_TIMEPOINTS
# The slice that is shown, the same for all time points. At slices near 50 the top cell of the first time point is
# cut off in the segmentation.
SLICE = 42
# The z spacing over the xy spacing: the estimate of the export.
Z_SCALE = 6.0
# The cells that are drawn as one, per time point: {kept cell: [cells merged into it]}.
MERGES = {
    # two labels of one large inner cell, with a frayed border between them
    56: {46: [178]},
    # the same large inner cell with a second label inside it, and two more large cells, each with a frayed border
    # to a label that lies in pieces along it
    84: {46: [323], 31: [351], 48: [408]},
}

# The share of the colour of a cell in its fill on the slice.
OVERLAY_ALPHA = 0.75
NUCLEUS_OUTLINE = (1.0, 1.0, 1.0)
# Each cell moves away from the centre of the embryo by this share of its distance to it.
SPREAD = 0.12
# The colours in 3d: the colours of the tracking panel, for the cells mixed with this share of white; the cells and the
# nuclei of all other lineages are grey.
WHITE_SHARE, GREY_RGB, GREY_NUCLEUS_RGB = 0.2, np.array([0.88, 0.88, 0.88]), np.array([0.8, 0.8, 0.8])
# The pale colours of all other cells on the slices, as (saturation, value), and the least difference (in Lab) of such a
# colour to the colours of the cells around it and of all coloured lineages on the slice.
PALE_TONES, PALE_GAP = ((0.30, 1.0), (0.42, 0.95), (0.16, 0.97), (0.34, 0.88)), 20
# The opacity of the cells of the coloured lineages and of all other cells. The nuclei are solid.
LINEAGE_OPACITY, GREY_OPACITY = 0.55, 0.08
# The smoothing of the cells for the 3d view: of their masks (sigma in z, y, x) and of their surfaces
# (iterations), and of the surfaces of the nuclei.
SMOOTH_SIGMA, SMOOTH_ITERATIONS, NUCLEUS_ITERATIONS = (1.2, 5.0, 5.0), 100, 40
# A cell is drawn in 3d only with at least this share of its nucleus inside it.
MIN_NUCLEUS_INSIDE = 0.5
# The scene is scaled from the one of the FIB-SEM spheroid of Figure 6, by the footprint of the embryo over this.
EM_SPAN = 250.0
# A wide render: seen from the corner, the rectangle around the cells is 1.4 times as wide as the cells, and it has to
# fit while the cells fill the height.
RENDER_SIZE, ZOOM = (2500, 1900), 1.42
# The camera of the studio as (elevation, azimuth): the studio opens to the left, towards the slices.
VIEW = (32, -125)

# The height of the studio and the gaps of the plot, in inches (as for the spheroids); a slice has this share of the
# height of the studio; the shares of the studio render that are cut at its top and at its bottom.
STUDIO_HEIGHT, SLICE_GAP, STACK_GAP, SLICE_SHARE = 3.12, 0.28, 0.1, 0.465
STUDIO_TRIM = (0.03, 0.03)
LINE_COLOR = "#1a1a1a"
# The margin of a single plot, in inches, and the size of the text.
PLOT_PAD, TEXT_SIZE = 0.05, 7
SAVE_DPI = 600


def merge_cells(cells, t):
    """Merge the cells of time point t that MERGES lists.

    Args:
        cells: The cell labels of the time point, of any shape.
        t: The index of the time point.

    Returns:
        The labels with the merged cells, as a new array.
        The kept cell of each merged cell, as a dict.
    """
    owner = {merged: kept for kept, group in MERGES.get(t, {}).items() for merged in group}
    if not owner:
        return cells, owner
    lookup = np.arange(int(cells.max()) + 1, dtype=cells.dtype)
    for merged, kept in owner.items():
        if merged < len(lookup):
            lookup[merged] = kept
    return lookup[cells], owner


def list_merges():
    """Print what each merge does to the cells of its time point."""
    import zarr
    from scipy import ndimage
    root = zarr.open_group(SEGMENTATION, mode="r")
    for t, groups in MERGES.items():
        cells = root["cells/s0"][t]
        merged, _ = merge_cells(cells, t)
        for kept, group in groups.items():
            for i in [kept] + group:
                print(f"t {t}: cell {i}: {int((cells == i).sum())} voxels, {ndimage.label(cells == i)[1]} pieces")
            print(
                f"t {t}: merged into {kept}: {int((merged == kept).sum())} voxels, "
                f"{ndimage.label(merged == kept)[1]} pieces"
            )
        print(f"t {t}: {len(np.unique(cells)) - 1} cells before, {len(np.unique(merged)) - 1} after")


def tidy_cells(cells, nuclei, owner):
    """The cells and nuclei for the 3d view: each cell smoothed and without its loose pieces, each nucleus cut to its
    cell. A cell is kept only with a nucleus inside it (at least MIN_NUCLEUS_INSIDE of the nucleus lies in the cell).

    Args:
        cells: The cell labels (z, y, x), with the merges.
        nuclei: The nucleus labels; a nucleus has the id of its cell.
        owner: The kept cell of each merged cell, see 'merge_cells'.

    Returns:
        The cell labels and the nucleus labels for the 3d view.
        The cells that are left out.
    """
    from scipy import ndimage
    smooth = np.zeros_like(cells)
    for i, box in enumerate(ndimage.find_objects(cells), start=1):
        if box is None:
            continue
        box = tuple(slice(max(b.start - 6, 0), b.stop + 6) for b in box)
        mask = ndimage.gaussian_filter((cells[box] == i).astype("float32"), SMOOTH_SIGMA) > 0.5
        pieces, n_pieces = ndimage.label(mask)
        if n_pieces == 0:
            continue
        if n_pieces > 1:
            mask = pieces == 1 + np.argmax(ndimage.sum(mask, pieces, range(1, n_pieces + 1)))
        # A cell does not take voxels that an earlier cell already has.
        smooth[box][mask & (smooth[box] == 0)] = i
    inside = np.zeros_like(nuclei)
    kept, left_out = [], []
    for i in np.unique(smooth)[1:]:
        own = [i] + [merged for merged, cell in owner.items() if cell == i]
        nucleus = np.isin(nuclei, own)
        within = nucleus & (smooth == i)
        if nucleus.sum() == 0 or within.sum() < MIN_NUCLEUS_INSIDE * nucleus.sum():
            left_out.append(int(i))
            continue
        kept.append(int(i))
        for j in own:
            inside[within & (nuclei == j)] = j
    smooth[~np.isin(smooth, kept)] = 0
    return smooth, inside, left_out


def lineage_colors(t, n_ids):
    """The colours for the 3d view: those of the tracking panel for its coloured lineages, grey otherwise.

    Args:
        t: The index of the time point.
        n_ids: The largest id. The ids of the cells and of their nuclei are the ids of their tracks in the export.

    Returns:
        One rgb colour per id for the cells.
        One rgb colour per id for the nuclei.
        Whether an id belongs to a coloured lineage, per id.
    """
    lineage, tracks = fig5.beke_load()
    track_colors, highlighted = fig5.beke_track_colors(lineage), fig5.beke_highlighted(lineage, tracks)
    cell_colors, nucleus_colors = np.tile(GREY_RGB, (n_ids + 1, 1)), np.tile(GREY_NUCLEUS_RGB, (n_ids + 1, 1))
    colored = np.zeros(n_ids + 1, bool)
    for i, new_id in enumerate(fig5.beke_new_ids(t)[:n_ids + 1]):
        if int(new_id) in highlighted:
            nucleus_colors[i] = track_colors[int(new_id)]
            cell_colors[i] = (1 - WHITE_SHARE) * nucleus_colors[i] + WHITE_SHARE
            colored[i] = True
    return cell_colors, nucleus_colors, colored


def slice_colors(cells, cell_colors, colored, seed=1):
    """The colours of the cells on a slice: the cells of the coloured lineages keep theirs, all others get pale ones.

    Args:
        cells: The cell labels of the slice (y, x).
        cell_colors: One rgb colour per id, see 'lineage_colors'.
        colored: Whether an id belongs to a coloured lineage, per id.
        seed: The seed for the choice among the pale colours.

    Returns:
        One rgb colour per id.
    """
    import colorsys
    from skimage.color import rgb2lab
    from plots_for_figure1 import d_near_pairs
    palette = np.array([colorsys.hsv_to_rgb(k / 24, *tone) for tone in PALE_TONES for k in range(24)])
    palette_lab, colors = rgb2lab(palette[None])[0], cell_colors.copy()
    ids = np.unique(cells[cells > 0])
    around = {i: set() for i in ids}
    for a, b in d_near_pairs(cells[None, ::2, ::2], radius=6):
        around[a].add(b)
        around[b].add(a)
    done = {i: rgb2lab(colors[i][None, None])[0, 0] for i in ids if colored[i]}
    lineages = list(done.values())
    rng = np.random.default_rng(seed)
    # The cells with the most cells around them first.
    for i in sorted((i for i in ids if not colored[i]), key=lambda i: (-len(around[i]), i)):
        others = lineages + [done[j] for j in around[i] if j in done]
        gap = np.min([np.linalg.norm(palette_lab - lab, axis=1) for lab in others], axis=0)
        clear = np.flatnonzero(gap >= PALE_GAP)
        k = int(rng.choice(clear)) if len(clear) else int(np.argmax(gap))
        colors[i], done[i] = palette[k], palette_lab[k]
    return colors


def render_slices(out, t, cells, nuclei, colors, crop):
    """Save the slice of the raw (membranes magenta, nuclei cyan) and the same slice with its cells and nuclei."""
    import tifffile
    from scipy import ndimage
    from skimage.segmentation import find_boundaries
    r0, r1, c0, c1 = crop
    tl = fig5.BEKE_FIRST_TL + fig5.BEKE_TL_STEP * t
    channels = [
        tifffile.imread(os.path.join(fig5.BEKE_RAW, f"img_TL{tl}_Ch{k}.tif"))[SLICE, r0:r1, c0:c1].astype("float32")
        for k in (1, 2)
    ]
    low_high = [np.percentile(channel, [2, 99.7]) for channel in channels]
    norm = [np.clip((channel - low) / (high - low), 0, 1) for channel, (low, high) in zip(channels, low_high)]
    rgb = np.clip(
        norm[0][..., None] * np.array([1.0, 0.25, 0.8]) + norm[1][..., None] * np.array([0.2, 0.75, 1.0]), 0, 1
    )
    cells, nuclei = cells[SLICE], nuclei[SLICE]
    overlay = rgb.copy()
    inside = cells > 0
    overlay[inside] = (1 - OVERLAY_ALPHA) * overlay[inside] + OVERLAY_ALPHA * colors[cells[inside]]
    edge = find_boundaries(cells, mode="inner") & inside
    overlay[edge] = colors[cells[edge]] * 0.55
    outline = find_boundaries(nuclei, mode="inner") & (nuclei > 0)
    overlay[ndimage.binary_dilation(outline, iterations=1)] = NUCLEUS_OUTLINE
    Image.fromarray((rgb * 255).astype("uint8")).save(os.path.join(out, "slice_raw.png"))
    Image.fromarray((overlay * 255).astype("uint8")).save(os.path.join(out, "slice_cells.png"))


def render(only_slices=False):
    """Render all time points (GPU node) into RENDERS: per time point the two slices, and the embryo as two
    renders with one camera, the empty studio and the cells on a transparent background. 'layout.json' has the
    rectangle of the slice around the cells in the renders. All
    time points have the camera and the rectangle of the bounds of all of them.

    Args:
        only_slices: Whether to render only the slices, which needs no GPU, and to keep the other renders.
    """
    import zarr
    import pyvista as pv
    from plots_for_figure1 import (
        d_backdrop, d_colored_mesh, d_log, d_project, d_rectangle, d_screenshot,
        d_separate, d_studio, d_view,
    )

    def object_meshes(labels, colors):
        """One surface per object, as a dict from the id to the mesh."""
        mesh = d_colored_mesh(labels, colors, Z_SCALE)
        ids = np.asarray(mesh.cell_data["label"])
        return {
            int(i): mesh.extract_cells(np.flatnonzero(ids == i)).extract_surface(algorithm="dataset_surface")
            for i in np.unique(ids)
        }

    root = zarr.open_group(SEGMENTATION, mode="r")
    # One crop in y and x for all time points: the embryo at any of them, with a margin.
    volumes = {t: root["cells/s0"][t] for t in TIMEPOINTS}
    rows, cols = np.nonzero(np.any([cells.any(0) for cells in volumes.values()], axis=0))
    pad = 20
    r0, r1, c0, c1 = rows.min() - pad, rows.max() + pad, cols.min() - pad, cols.max() + pad
    unit = max(r1 - r0, c1 - c0) / (EM_SPAN + 2 * pad)
    scenes = {}
    for t in TIMEPOINTS:
        out = os.path.join(RENDERS, f"t{t:03d}")
        os.makedirs(out, exist_ok=True)
        cells, owner = merge_cells(volumes[t][:, r0:r1, c0:c1], t)
        nuclei = root["nuclei/s0"][t][:, r0:r1, c0:c1]
        # A nucleus has the id of its cell; the few nuclei without a cell are left out.
        nuclei = np.where(np.isin(nuclei, np.r_[np.unique(cells), list(owner)]), nuclei, 0)
        n_ids = int(cells.max())
        cell_colors, nucleus_colors, colored = lineage_colors(t, n_ids)
        layout = {
            "slice": SLICE, "t": t, "minutes": float(fig5.beke_to_minutes(t)), "cells": int(len(np.unique(cells)) - 1),
            "slice_cells": int(len(np.unique(cells[SLICE])) - 1),
        }
        render_slices(
            out, t, cells, nuclei, slice_colors(cells[SLICE], cell_colors, colored), (r0, r1, c0, c1)
        )
        if only_slices:
            continue

        smooth, inside, left_out = tidy_cells(cells, nuclei, owner)
        layout["cells_of_lineages"] = int(colored[np.unique(smooth)[1:]].sum())
        layout["cells_3d"], layout["cells_left_out"] = int(len(np.unique(smooth)) - 1), left_out
        cell_meshes = {
            i: mesh.smooth_taubin(n_iter=SMOOTH_ITERATIONS, pass_band=0.03)
            for i, mesh in object_meshes(d_separate(smooth)[0], cell_colors).items()
        }
        nucleus_meshes = {
            i: mesh.smooth_taubin(n_iter=NUCLEUS_ITERATIONS, pass_band=0.05)
            for i, mesh in object_meshes(inside, nucleus_colors).items()
        }
        opacity = np.where(colored, LINEAGE_OPACITY, GREY_OPACITY)
        centre = np.mean([mesh.center for mesh in cell_meshes.values()], axis=0)
        shifts = {i: (np.asarray(mesh.center) - centre) * SPREAD for i, mesh in cell_meshes.items()}
        parts = [(mesh.translate(shifts[i], inplace=False), float(opacity[i])) for i, mesh in cell_meshes.items()]
        # A nucleus moves with its cell; the nucleus of a merged cell with the cell that it was merged into.
        parts += [
            (mesh.translate(shifts[owner.get(i, i)], inplace=False), 1.0) for i, mesh in nucleus_meshes.items()
            if owner.get(i, i) in shifts
        ]
        # The cells float above the floor, centred over the origin.
        b = pv.merge([mesh for mesh, _ in parts]).bounds
        move = np.array([-(b[0] + b[1]) / 2, -(b[2] + b[3]) / 2, 70.0 * unit - b[4]])
        parts = [(mesh.translate(move, inplace=False), o) for mesh, o in parts]
        bounds = (b[0] + move[0], b[1] + move[0], b[2] + move[1], b[3] + move[1], 0, b[5] + move[2])
        # The slice in the cells: its height moves away from the centre as the cells do.
        z_frame = centre[2] + ((SLICE + 0.5) * Z_SCALE - centre[2]) * (1 + SPREAD) + move[2]
        scenes[t] = (out, parts, bounds, z_frame, layout)
        d_log("meshes", t, len(cell_meshes), "left out", left_out)

    if only_slices:
        return

    every = np.array([scene[2] for scene in scenes.values()])
    bounds = (every[:, 0].min(), every[:, 1].max(), every[:, 2].min(), every[:, 3].max(), 0, every[:, 5].max())
    grow = 8.0 * unit
    view = d_view(*VIEW)[0]
    width, height = RENDER_SIZE
    for t, (out, parts, _, z_frame, layout) in scenes.items():
        frame = d_rectangle((bounds[0] - grow, bounds[1] + grow, bounds[2] - grow, bounds[3] + grow, z_frame, z_frame))
        plotter = d_studio(RENDER_SIZE, bounds, view, 700 * unit, ZOOM)
        # Nothing casts a shadow in the empty studio, and shadow maps can draw dark bands along the edges of the walls.
        plotter.disable_shadows()
        d_backdrop(plotter, bounds, view, 150 * unit, 1400, 300 * unit)
        Image.fromarray(d_screenshot(plotter, RENDER_SIZE)).save(os.path.join(out, "studio.png"))
        layout["frame"] = d_project(plotter, frame)
        camera = plotter.camera
        state = (camera.position, camera.focal_point, camera.up, camera.view_angle)
        plotter.close()
        plotter = pv.Plotter(off_screen=True, window_size=(2 * width, 2 * height), lighting="light kit")
        plotter.set_background("white")
        # Depth peeling draws overlapping translucent cells in the right order.
        plotter.enable_depth_peeling(12)
        for mesh, o in sorted(parts, key=lambda part: -part[1]):
            plotter.add_mesh(
                mesh, scalars="rgb", rgb=True, smooth_shading=True, specular=0.05, specular_power=25, ambient=0.38,
                diffuse=0.75, show_scalar_bar=False, opacity=o
            )
        plotter.camera.position, plotter.camera.focal_point, plotter.camera.up, plotter.camera.view_angle = state
        plotter.reset_camera_clipping_range()
        Image.fromarray(d_screenshot(plotter, RENDER_SIZE, True)).save(os.path.join(out, "cells.png"))
        plotter.close()
        with open(os.path.join(out, "layout.json"), "w") as f:
            json.dump(layout, f, indent=1)
        d_log("rendered", t)


def load(path, mode="RGB"):
    return np.asarray(Image.open(path).convert(mode))


def load_timepoint(t):
    """The images of one time point from its renders: the studio with the cells laid over it, where cells cover it,
    the rectangle of the slice in it, the two slices, and the layout."""
    folder = os.path.join(RENDERS, f"t{t:03d}")
    with open(os.path.join(folder, "layout.json")) as f:
        layout = json.load(f)
    studio = load(os.path.join(folder, "studio.png")).astype(float)
    cells = load(os.path.join(folder, "cells.png"), "RGBA").astype(float)
    alpha = cells[..., 3:] / 255
    scene = (cells[..., :3] * alpha + studio * (1 - alpha)).astype("uint8")
    # The studio from the top of its walls to the lower edge of the render (the floor is light), cut a little.
    rows, cols = np.nonzero((scene < 250).any(-1))
    r0, r1, c0, c1 = rows.min(), scene.shape[0], cols.min(), cols.max() + 1
    r0, r1 = r0 + round(STUDIO_TRIM[0] * (r1 - r0)), r1 - round(STUDIO_TRIM[1] * (r1 - r0))
    scene, covered = scene[r0:r1, c0:c1], alpha[r0:r1, c0:c1, 0] > 0.15
    frame = np.array(layout["frame"]) - np.array([c0, r0])
    # The slices are turned by half a turn: their right edge is then the edge of the volume towards them (x = 0),
    # with the same corner on top as in the studio.
    raw = load(os.path.join(folder, "slice_raw.png"))[::-1, ::-1]
    segmented = load(os.path.join(folder, "slice_cells.png"))[::-1, ::-1]
    return scene, covered, frame, raw, segmented, layout


def timepoint_size(images, scale=1.0):
    """The width and the height of the plot of one time point, in inches."""
    scene, _, _, raw = images[:4]
    studio_w = STUDIO_HEIGHT * scene.shape[1] / scene.shape[0]
    slice_w = SLICE_SHARE * STUDIO_HEIGHT * raw.shape[1] / raw.shape[0]
    return scale * (slice_w + SLICE_GAP + studio_w), scale * STUDIO_HEIGHT


def draw_timepoint(fig, images, left, bottom, scale=1.0):
    """Draw one time point with its lower left corner at (left, bottom) of 'fig', in inches: on the left the raw
    slice with its index and below it the same slice with its cells and the outlines of its nuclei; on the right the
    cells in the studio, with the rectangle of the slice around them, the time in the
    corner and a wedge to the segmented slice. 'scale' scales the plot and its lines, not its text."""
    scene, covered, frame, raw, segmented, layout = images
    fig_w, fig_h = fig.get_size_inches()
    studio_h = scale * STUDIO_HEIGHT
    studio_w = studio_h * scene.shape[1] / scene.shape[0]
    slice_h = SLICE_SHARE * studio_h
    slice_w = slice_h * raw.shape[1] / raw.shape[0]
    stack = bottom + (studio_h - 2 * slice_h - scale * STACK_GAP) / 2

    def add_image(x, y, w, h, image, zorder):
        ax = fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h], zorder=zorder)
        ax.imshow(image)
        ax.set_xlim(0, image.shape[1])
        ax.set_ylim(image.shape[0], 0)
        ax.axis("off")
        return ax

    ax_studio = add_image(left + slice_w + scale * SLICE_GAP, bottom, studio_w, studio_h, scene, 0)
    ax_segmented = add_image(left, stack, slice_w, slice_h, segmented, 2)
    ax_raw = add_image(left, stack + slice_h + scale * STACK_GAP, slice_w, slice_h, raw, 2)
    h, w = raw.shape[:2]
    for ax in (ax_segmented, ax_raw):
        ax.add_patch(Rectangle((0, 0), w, h, fill=False, edgecolor=LINE_COLOR, lw=0.9 * scale, clip_on=False))
    ax_raw.text(
        0.97, 0.965, f"z = {layout['slice']}", transform=ax_raw.transAxes, ha="right", va="top", fontsize=TEXT_SIZE,
        fontstyle="italic", color="white"
    )
    # The time since the first time point, written as in panel e of Figure 5.
    ax_studio.text(
        0.975, 0.972, f"{layout['minutes']:g} min", transform=ax_studio.transAxes, ha="right", va="top",
        fontsize=TEXT_SIZE, fontweight="bold", color=LINE_COLOR
    )
    # The rectangle of the slice around the cells, as a bold line: its two edges towards the camera in full, the two
    # behind the cells only where no cell covers them. The corner (x0, y0) of the rectangle is in front.
    for a, b in ((1, 2), (2, 3)):
        points = frame[a] + np.linspace(0, 1, 3000)[:, None] * (frame[b] - frame[a])
        cols, rows = np.round(points).astype(int).T
        inside = (rows >= 0) & (rows < covered.shape[0]) & (cols >= 0) & (cols < covered.shape[1])
        hidden = np.zeros(len(points), bool)
        hidden[inside] = covered[rows[inside], cols[inside]]
        points[hidden] = np.nan
        ax_studio.plot(*points.T, color=LINE_COLOR, lw=1.4 * scale, solid_capstyle="butt", zorder=3)
    for a, b in ((3, 0), (0, 1)):
        ax_studio.plot(*zip(frame[a], frame[b]), color=LINE_COLOR, lw=1.4 * scale, solid_capstyle="round", zorder=3)
    # The wedge: the two corners of the rectangle towards the slices, to the right corners of the segmented slice.
    for k, corner in ((3, (w, 0)), (0, (w, h))):
        fig.add_artist(ConnectionPatch(
            tuple(frame[k]), corner, "data", "data", axesA=ax_studio, axesB=ax_segmented, color=LINE_COLOR,
            lw=0.6 * scale, zorder=1
        ))


def plot_timepoint(t):
    """The plot of one time point alone."""
    images = load_timepoint(t)
    width, height = timepoint_size(images)
    fig = plt.figure(figsize=(width + 2 * PLOT_PAD, height + 2 * PLOT_PAD))
    draw_timepoint(fig, images, PLOT_PAD, PLOT_PAD)
    return fig


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    for extension in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{extension}"), dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    print(f"Saved '{name}' to '{folder}'.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--render", action="store_true", help="Make the renders (on a GPU node) instead of the plots.")
    parser.add_argument("--slices", action="store_true", help="Make only the slices of the renders (no GPU needed).")
    parser.add_argument("--merges", action="store_true", help="List the merges of MERGES and what they do.")
    args = parser.parse_args()
    if args.merges:
        list_merges()
        return
    if args.render or args.slices:
        render(only_slices=not args.render)
        return
    set_style()
    for t in TIMEPOINTS:
        save(plot_timepoint(t), OUTPUT_DIR, f"timelapse_t{t:03d}")


if __name__ == "__main__":
    main()
