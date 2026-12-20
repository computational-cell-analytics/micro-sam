"""Render the volumes of the automatic qualitative plot of Figure 3 as solid blocks in the studio of Figure 1 and
Extended Data Figure 3 (light floor and two walls behind the scene, 'plots_for_figure1.d_studio' and 'd_backdrop',
without shadows).

A block is seen with the camera of the renders of the objects of its volume (upright, 'render_planes3d.stand_upright'
of the render folder). Its front face is the xy slice with the most reference objects; its two visible sides are the
voxels of the volume at these edges, stretched over the depth of the block. The depth is FAT times the larger side of
the face for every volume, so it is not the depth of the volume. The render is cut to a square around the block and
goes to '<render folder>/methods/<dataset>_<sample>_volume_studio.png'. Run it headless on a GPU node:

    python render_figure3_volumes.py [<dataset>_<sample> ...]
"""
import os
import sys

import numpy as np
import pyvista as pv
import tifffile
from PIL import Image

FOR_PAPER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments"
RENDERS = f"{EXPERIMENTS}/qualitative_3d/render_tryouts"
names = sys.argv[1:]
sys.argv = [sys.argv[0], RENDERS]
sys.path[:0] = [RENDERS, FOR_PAPER]
import render_methods as methods  # noqa: E402
import render_planes3d as planes  # noqa: E402
from render_pv import RENDER_SCALE, WINDOW  # noqa: E402
from render_raw_styles import grid_of, textured  # noqa: E402
from plots_for_figure1 import d_backdrop, d_studio  # noqa: E402

# The depth of the blocks, as a share of the larger side of their face (user, 2026-12-19).
FAT = 0.35
# The studio shows this much more than the render of the block, so that the floor and the walls fit.
WIDER = 1.6
# The side of the square that the render is cut to, as a multiple of the larger side of the block in the render.
FRAME = 1.25
# The volumes that 'render_methods.py' does not know (see 'render_figure3_samples.py').
ADDED = ["hemibrain_0"]


def block_render(raw, reference, depth):
    """The block on a transparent background, and the camera and the bounds of its scene."""
    grid = grid_of(raw, 1.0)
    nz, ny, nx = raw.shape
    X, Y, Z = nx - 1, ny - 1, nz - 1
    sides = (*methods.CORNER, 1)
    fz = int(np.argmax((reference > 0).sum(axis=(1, 2))))
    fx, fy = (X if sides[0] > 0 else 0), (Y if sides[1] > 0 else 0)
    plotter = pv.Plotter(off_screen=True, window_size=WINDOW)
    plotter.enable_anti_aliasing("ssaa")
    front = grid.extract_subset((0, X, 0, Y, fz, fz)).extract_surface()
    front.points[:, 2] = depth
    textured(plotter, front)
    for voi in [(fx, fx, 0, Y, 0, Z), (0, X, fy, fy, 0, Z)]:
        side = grid.extract_subset(voi).extract_surface()
        side.points[:, 2] = side.points[:, 2] / max(Z, 1) * depth
        textured(plotter, side)
    box = pv.Box((0, X, 0, Y, 0, depth))
    plotter.add_mesh(box.extract_feature_edges(), color="#a8a8a8", line_width=3.0 * RENDER_SCALE)
    planes.stand_upright(plotter, sides)
    camera = plotter.camera
    state = dict(bounds=np.array(plotter.bounds), position=np.array(camera.position),
                 focal_point=np.array(camera.focal_point), up=camera.up, parallel_scale=camera.parallel_scale)
    image = Image.fromarray(plotter.screenshot(return_img=True, transparent_background=True)).convert("RGBA")
    plotter.close()
    return image, state


def studio_render(state):
    """The empty studio around the bounds of the block, seen with its camera, WIDER times as wide."""
    bounds = state["bounds"]
    size = float((bounds[1::2] - bounds[0::2]).max())
    view = state["position"] - state["focal_point"]
    view /= np.linalg.norm(view)
    plotter = d_studio((WINDOW[0] // 2, WINDOW[1] // 2), tuple(bounds), view, 6 * size, 1.0)
    # Nothing casts a shadow in the empty studio (as in the studios of the other figures).
    plotter.disable_shadows()
    d_backdrop(plotter, tuple(bounds), view, 0.004 * size, 4 * size, 1.5 * size)
    plotter.enable_parallel_projection()
    plotter.camera.position = tuple(state["position"])
    plotter.camera.focal_point = tuple(state["focal_point"])
    plotter.camera.up = state["up"]
    plotter.camera.parallel_scale = state["parallel_scale"] * WIDER
    plotter.camera.reset_clipping_range()
    plotter.render()
    image = Image.fromarray(plotter.screenshot(return_img=True)).convert("RGBA")
    plotter.close()
    return image


def studio_block(raw, reference):
    """The block of a volume in the studio, cut to the square around the block, as an RGB image."""
    block, state = block_render(raw, reference, FAT * max(raw.shape[1:]))
    studio = studio_render(state)
    small = block.resize((round(block.width / WIDER), round(block.height / WIDER)), Image.LANCZOS)
    studio.alpha_composite(small, ((studio.width - small.width) // 2, (studio.height - small.height) // 2))
    # The square around the block.
    ys, xs = np.nonzero(np.asarray(small)[..., 3] > 0)
    side = min(int(FRAME * max(np.ptp(xs), np.ptp(ys))), studio.height)
    cx = (studio.width - small.width) // 2 + (xs.min() + xs.max()) // 2
    cy = (studio.height - small.height) // 2 + (ys.min() + ys.max()) // 2
    x0, y0 = min(max(cx - side // 2, 0), studio.width - side), min(max(cy - side // 2, 0), studio.height - side)
    return studio.crop((x0, y0, x0 + side, y0 + side)).convert("RGB")


def main():
    for name in names or list(methods.METHODS) + ADDED:
        dataset, sample = name.rsplit("_", 1)
        raw = tifffile.imread(f"{methods.OUT}/{dataset}/image_{sample}.tif")
        reference = tifffile.imread(f"{methods.OUT}/{dataset}/labels_{sample}.tif").astype(np.int64)
        window = methods.crop_of(reference) if name in methods.CROPPED else np.s_[:]
        studio_block(raw[window], reference[window]).save(f"{RENDERS}/methods/{name}_volume_studio.png")
        print("rendered", name, flush=True)


if __name__ == "__main__":
    main()
