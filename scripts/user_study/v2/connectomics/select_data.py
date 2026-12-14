"""Select the volume for the connectomics user study from MICrONS minnie65, streamed from the public cloud storage.

The 'overview' step plots one section of the full volume with the candidate regions, and the boxes that the
generalist training and evaluation use. The 'candidates' step plots sections of each full candidate region.
The 'closeups' step plots one figure per candidate with blocks at 16 nm and 8 nm pixels.
The blocks are exported with 'export_blocks.py'.

Usage:
    python select_data.py overview
    python select_data.py candidates
    python select_data.py closeups
    python select_data.py closeups --candidates y500 y740
"""

import os
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from cloudvolume import CloudVolume

from torch_em.data.datasets.electron_microscopy.microns import (
    MINNIE65_BOUNDING_BOXES, MINNIE65_EM_URL
)


OUTPUT_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/connectomics_user_study"
PLOT_ROOT = os.path.join(OUTPUT_ROOT, "selection")

MICRONS_OVERVIEW_Z = 820000
MICRONS_OVERVIEW_MIP = 6
# The mip level of the candidate sections (64x64x40 nm) and the size of the full resolution detail in nm.
MICRONS_CANDIDATE_MIP = 3
MICRONS_DETAIL_NM = 8192
# The candidates in nm (x_min, x_max, y_min, y_max, z_min, z_max). The 'y' candidates are 64 um cubes (1600 x 8000 x
# 8000 voxels at the native 8x8x40 nm) in a column that is free of the generalist boxes. The y axis runs from the pia
# to the white matter, so they sample the cortical depth.
MICRONS_CANDIDATES = {
    f"y{y}": (648000, 712000, (y - 32) * 1000, (y + 32) * 1000, 848000, 912000)
    for y in (400, 500, 620, 740, 880, 1020)
}
# The test boxes of the vortex annotation project, given by two corners in voxels of 8x8x40 nm (x, y, z). See
# 'input_sheets/segmentation_bbox_column_test_8x8x40.csv' in computational-cell-analytics/vortex-annotation.
# The center 1024 x 1024 x 256 voxels of each have corrected mitochondria annotations.
VORTEX_BLOCKS = {
    "column_l23": ((87742, 62500, 20400), (92742, 67500, 22400)),
    "column_l56": ((89083, 97059, 20743), (94083, 102059, 22743)),
}
MICRONS_CANDIDATES.update({
    name: (8 * a[0], 8 * b[0], 8 * a[1], 8 * b[1], 40 * a[2], 40 * b[2]) for name, (a, b) in VORTEX_BLOCKS.items()
})

# The close-ups: blocks of this size at 16x16x40 nm (mip 1) and a detail of this size at the native 8x8x40 nm.
MICRONS_CLOSEUP_NM = 16000
MICRONS_CLOSEUP_DETAIL_NM = 5120
# The z positions of the xy close-ups, relative to the center of the candidate.
MICRONS_CLOSEUP_Z_OFFSETS = (-20000, 0, 20000)

SPLIT_COLORS = {"train": "tab:red", "val": "tab:orange", "test": "tab:purple"}


def read_cloud(url, mip, bounds_nm):
    """Read the region (x_min, x_max, y_min, y_max, z_min, z_max) in nm as a (z, y, x) array."""
    volume = CloudVolume(url, mip=mip, progress=False, cache=False, fill_missing=True, parallel=1)
    resolution = np.array(volume.resolution)
    x0, y0, z0 = (int(bounds_nm[i] // resolution[i // 2]) for i in (0, 2, 4))
    x1, y1, z1 = (int(-(-bounds_nm[i] // resolution[i // 2])) for i in (1, 3, 5))
    lower, upper = np.array(volume.bounds.minpt), np.array(volume.bounds.maxpt)
    x0, y0, z0 = np.maximum((x0, y0, z0), lower)
    x1, y1, z1 = np.minimum((x1, y1, z1), upper)

    # The read is split along x, so that the chunks are fetched in parallel.
    edges = np.linspace(x0, x1, min(16, max(1, (x1 - x0) // 64)) + 1).astype(int)

    def read(i):
        return np.asarray(volume[edges[i]:edges[i + 1], y0:y1, z0:z1])[..., 0]

    with ThreadPoolExecutor(16) as pool:
        blocks = list(pool.map(read, range(len(edges) - 1)))
    data = np.concatenate(blocks, axis=0).transpose(2, 1, 0)
    return data, (x0, y0, z0) * resolution


def cube_bounds(center_nm, edge_nm):
    half = edge_nm // 2
    return tuple(c + s * half for c in center_nm for s in (-1, 1))


def get_center(bounds_nm):
    return tuple((bounds_nm[i] + bounds_nm[i + 1]) // 2 for i in (0, 2, 4))


def plot_microns_overview():
    volume = CloudVolume(MINNIE65_EM_URL, mip=MICRONS_OVERVIEW_MIP, progress=False, cache=False)
    resolution = np.array(volume.resolution)
    lower, upper = np.array(volume.bounds.minpt) * resolution, np.array(volume.bounds.maxpt) * resolution
    bounds = (lower[0], upper[0], lower[1], upper[1], MICRONS_OVERVIEW_Z, MICRONS_OVERVIEW_Z + resolution[2])
    section, origin = read_cloud(MINNIE65_EM_URL, MICRONS_OVERVIEW_MIP, bounds)
    print(f"MICrONS EM bounds in nm: {lower} to {upper}")

    extent = [origin[0] / 1000, upper[0] / 1000, upper[1] / 1000, origin[1] / 1000]
    fig, ax = plt.subplots(figsize=(18, 15))
    ax.imshow(section[0], cmap="gray", extent=extent)
    for split, boxes in MINNIE65_BOUNDING_BOXES.items():
        for x0, x1, y0, y1, z0, z1 in boxes:
            ax.add_patch(Rectangle(
                (x0 / 1000, y0 / 1000), (x1 - x0) / 1000, (y1 - y0) / 1000, fill=False, color=SPLIT_COLORS[split], lw=2
            ))
        z_range = f"{min(b[4] for b in boxes) // 1000}-{max(b[5] for b in boxes) // 1000}"
        ax.plot([], [], color=SPLIT_COLORS[split], label=f"generalist {split} (z {z_range} um)")
    for name, (x0, x1, y0, y1, z0, z1) in MICRONS_CANDIDATES.items():
        color = "lime" if name in VORTEX_BLOCKS else "cyan"
        ax.add_patch(Rectangle(
            (x0 / 1000, y0 / 1000), (x1 - x0) / 1000, (y1 - y0) / 1000, fill=False, color=color, lw=2
        ))
        label = f"{name} (z {z0 // 1000}-{z1 // 1000} um)"
        ax.text(x1 / 1000 + 5, (y0 + y1) / 2000, label, color=color, fontsize=12, va="center")
    ax.plot([], [], color="cyan", label="candidates")
    ax.plot([], [], color="lime", label="vortex test boxes")
    ax.set_xlabel("x [um]")
    ax.set_ylabel("y [um]")
    ax.set_title(f"MICrONS minnie65, xy section at z = {MICRONS_OVERVIEW_Z // 1000} um")
    ax.legend(loc="lower right")
    save_figure(fig, "microns_overview.png")


def plot_microns_candidates():
    """Plot the center xy and xz sections of each candidate and a full resolution detail of its center."""
    n = len(MICRONS_CANDIDATES)
    fig, axes = plt.subplots(3, n, figsize=(7 * n, 21))
    for column, (name, bounds) in zip(axes.T, MICRONS_CANDIDATES.items()):
        x0, x1, y0, y1, z0, z1 = bounds
        center = get_center(bounds)
        xy, _ = read_cloud(MINNIE65_EM_URL, MICRONS_CANDIDATE_MIP, (x0, x1, y0, y1, center[2], center[2] + 40))
        xz, _ = read_cloud(MINNIE65_EM_URL, MICRONS_CANDIDATE_MIP, (x0, x1, center[1], center[1] + 64, z0, z1))
        d0, d1, e0, e1, _, _ = cube_bounds(center, MICRONS_DETAIL_NM)
        detail, _ = read_cloud(MINNIE65_EM_URL, 0, (d0, d1, e0, e1, center[2], center[2] + 40))
        print(f"MICrONS {name}: zero fraction xy {np.mean(xy == 0):.3f}, xz {np.mean(xz == 0):.3f}")

        column[0].imshow(xy[0], cmap="gray", extent=[x0 / 1000, x1 / 1000, y1 / 1000, y0 / 1000])
        column[0].set_title(f"{name}: xy at z = {center[2] // 1000} um")
        column[1].imshow(xz[:, 0], cmap="gray", extent=[x0 / 1000, x1 / 1000, z1 / 1000, z0 / 1000])
        column[1].set_title(f"{name}: xz at y = {center[1] // 1000} um")
        column[2].imshow(detail[0], cmap="gray", extent=[d0 / 1000, d1 / 1000, e1 / 1000, e0 / 1000])
        column[2].set_title(f"{name}: xy center at 8 nm")
    save_figure(fig, "microns_candidates.png")


def plot_microns_closeups(candidates):
    """Plot xy blocks at three depths, the xz and yz blocks and a full resolution detail for each candidate."""
    for name in candidates:
        cx, cy, cz = get_center(MICRONS_CANDIDATES[name])
        x0, x1, y0, y1, z0, z1 = cube_bounds((cx, cy, cz), MICRONS_CLOSEUP_NM)
        fig, axes = plt.subplots(2, 3, figsize=(30, 20))
        for ax, offset in zip(axes[0], MICRONS_CLOSEUP_Z_OFFSETS):
            z = cz + offset
            xy, _ = read_cloud(MINNIE65_EM_URL, 1, (x0, x1, y0, y1, z, z + 40))
            ax.imshow(xy[0], cmap="gray", extent=[x0 / 1000, x1 / 1000, y1 / 1000, y0 / 1000])
            ax.set_title(f"{name}: xy at z = {z / 1000:.0f} um, 16 nm pixels")
        xz, _ = read_cloud(MINNIE65_EM_URL, 1, (x0, x1, cy, cy + 16, z0, z1))
        axes[1, 0].imshow(xz[:, 0], cmap="gray", extent=[x0 / 1000, x1 / 1000, z1 / 1000, z0 / 1000])
        axes[1, 0].set_title(f"{name}: xz at y = {cy // 1000} um, 16 x 40 nm pixels")
        yz, _ = read_cloud(MINNIE65_EM_URL, 1, (cx, cx + 16, y0, y1, z0, z1))
        axes[1, 1].imshow(yz[:, :, 0], cmap="gray", extent=[y0 / 1000, y1 / 1000, z1 / 1000, z0 / 1000])
        axes[1, 1].set_title(f"{name}: yz at x = {cx // 1000} um, 16 x 40 nm pixels")
        d0, d1, e0, e1, _, _ = cube_bounds((cx, cy, cz), MICRONS_CLOSEUP_DETAIL_NM)
        detail, _ = read_cloud(MINNIE65_EM_URL, 0, (d0, d1, e0, e1, cz, cz + 40))
        axes[1, 2].imshow(detail[0], cmap="gray", extent=[d0 / 1000, d1 / 1000, e1 / 1000, e0 / 1000])
        axes[1, 2].set_title(f"{name}: xy at z = {cz // 1000} um, 8 nm pixels")
        save_figure(fig, f"microns_closeup_{name}.png")


def save_figure(fig, name, root=PLOT_ROOT):
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, name)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("overview", "candidates", "closeups"), help="The step to run.")
    parser.add_argument(
        "--candidates", nargs="+", choices=tuple(MICRONS_CANDIDATES), default=tuple(MICRONS_CANDIDATES),
        help="The candidates of the close-ups."
    )
    args = parser.parse_args()
    if args.step == "overview":
        plot_microns_overview()
    elif args.step == "candidates":
        plot_microns_candidates()
    else:
        plot_microns_closeups(args.candidates)


if __name__ == "__main__":
    main()
