"""Export the column blocks of the vortex annotation project from MICrONS minnie65 at the native 8x8x40 nm.

The blocks come from the input sheets of computational-cell-analytics/vortex-annotation: the 'validation' sheet has
two blocks of 1024 x 1024 x 256 voxels, the 'test' sheet has two blocks of 5000 x 5000 x 2000 voxels around them.
Each block is written to 'microns_<name>_<split>.h5' with the raw data in 'raw' and the MICrONS neuron segmentation
in 'labels/neurons'. The export runs tile by tile and continues an unfinished file.

Usage:
    python export_blocks.py validation
    python export_blocks.py test --blocks column_l56
"""

import os
import time
import argparse

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch_em.data.datasets.electron_microscopy.microns import MINNIE65_EM_URL, MINNIE65_SEG_URL

from select_data import OUTPUT_ROOT, read_cloud, save_figure


SHEET_ROOT = "/mnt/vast-kisski/home/archit/u28048/vortex-annotation/input_sheets"
SHEETS = {
    "validation": "segmentation_bbox_column_validation_8x8x40.csv",
    "test": "segmentation_bbox_column_test_8x8x40.csv",
}
VOXEL_NM = (8, 8, 40)
# The size of the tiles of the export (z, y, x) and the chunks of the h5 datasets.
TILE_SHAPE = (64, 1024, 1024)
CHUNKS = (32, 256, 256)


def parse_point(text):
    return tuple(int(value) for value in text.strip("[]").split())


def read_blocks(split, sheet_root):
    """Read the name and the two corners (x, y, z) in voxels of 8x8x40 nm of each block of the sheet."""
    table = pd.read_csv(os.path.join(sheet_root, SHEETS[split]))
    return {row.description: (parse_point(row.ptA), parse_point(row.ptB)) for row in table.itertuples()}


def create_file(path, a, b, shape):
    grid = tuple(-(-size // tile) for size, tile in zip(shape, TILE_SHAPE))
    with h5py.File(path, "w") as f:
        f.create_dataset("raw", shape=shape, dtype="uint8", compression="gzip", chunks=CHUNKS)
        f.create_dataset("labels/neurons", shape=shape, dtype="uint64", compression="gzip", chunks=CHUNKS)
        # The number of unlabeled voxels of each tile, -1 for the tiles that are not exported yet.
        f.create_dataset("export/unlabeled", data=np.full(grid, -1, dtype="int64"))
        # The maximum of the raw data of each section in each column of tiles, to find the blank sections.
        f.create_dataset("export/raw_max", shape=(shape[0],) + grid[1:], dtype="uint8")
        # The first and last voxel corner (x, y, z) in the 8x8x40 nm grid of minnie65, as in the vortex sheet.
        f.attrs["ptA"], f.attrs["ptB"] = a, b
        f.attrs["voxel_size_nm_zyx"] = VOXEL_NM[::-1]


def export_block(path, a, b):
    shape = tuple(b[i] - a[i] for i in (2, 1, 0))
    if not os.path.exists(path):
        create_file(path, a, b, shape)

    with h5py.File(path, "a") as f:
        assert f["raw"].shape == shape, (f["raw"].shape, shape)
        pending = np.argwhere(f["export/unlabeled"][:] < 0)
        start = time.time()
        for n, tile in enumerate(pending, 1):
            lower = tuple(int(i * size) for i, size in zip(tile, TILE_SHAPE))
            upper = tuple(min(lo + size, full) for lo, size, full in zip(lower, TILE_SHAPE, shape))
            (z0, y0, x0), (z1, y1, x1) = lower, upper
            corners = ((a[0] + x0, a[0] + x1), (a[1] + y0, a[1] + y1), (a[2] + z0, a[2] + z1))
            bounds = tuple(VOXEL_NM[i] * corner for i in range(3) for corner in corners[i])
            raw, _ = read_cloud(MINNIE65_EM_URL, 0, bounds)
            neurons, _ = read_cloud(MINNIE65_SEG_URL, 0, bounds)
            tile_shape = (z1 - z0, y1 - y0, x1 - x0)
            assert raw.shape == neurons.shape == tile_shape, (raw.shape, neurons.shape, tile_shape)

            f["raw"][z0:z1, y0:y1, x0:x1] = raw
            f["labels/neurons"][z0:z1, y0:y1, x0:x1] = neurons
            f["export/raw_max"][z0:z1, tile[1], tile[2]] = raw.reshape(len(raw), -1).max(axis=1)
            f["export/unlabeled"][tuple(tile)] = int(np.sum(neurons == 0))
            f.flush()
            print(f"Tile {n} / {len(pending)} in {(time.time() - start) / 60:.1f} min", flush=True)


def summarize_block(path, name):
    """Print the statistics of the block and plot its center xy and xz sections."""
    with h5py.File(path, "r") as f:
        shape = f["raw"].shape
        unlabeled = f["export/unlabeled"][:].sum() / np.prod(shape)
        n_blank = int(np.sum(f["export/raw_max"][:].max(axis=(1, 2)) == 0))
        z, y = shape[0] // 2, shape[1] // 2
        images = (f["raw"][z], f["raw"][:, y])
        labels = (f["labels/neurons"][z], f["labels/neurons"][:, y])
    print(f"{name}: shape {shape}, unlabeled fraction {unlabeled:.3f}, {n_blank} blank sections, saved at {path}")

    # The xz section is stretched by 5, the ratio of the section thickness to the pixel size.
    heights = (shape[1], 5 * shape[0])
    fig, axes = plt.subplots(2, 2, figsize=(24, 12 * sum(heights) / shape[2]), height_ratios=heights)
    for row, image, label, aspect in zip(axes, images, labels, (1, 5)):
        colors = np.ma.masked_where(label == 0, label % 20)
        row[0].imshow(image, cmap="gray", aspect=aspect)
        row[1].imshow(image, cmap="gray", aspect=aspect)
        row[1].imshow(colors, cmap="tab20", alpha=0.5, aspect=aspect, interpolation="nearest")
    axes[0, 0].set_title(f"{name}: raw, xy section {z}")
    axes[0, 1].set_title(f"{name}: neuron segmentation, xy section {z}")
    axes[1, 0].set_title(f"{name}: raw, xz section {y}")
    axes[1, 1].set_title(f"{name}: neuron segmentation, xz section {y}")
    save_figure(fig, f"{name}.png", root=os.path.dirname(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=tuple(SHEETS), help="The sheet with the blocks to export.")
    parser.add_argument("--blocks", nargs="+", help="The names of the blocks to export. By default all of the sheet.")
    parser.add_argument("--sheet_root", default=SHEET_ROOT, help="The 'input_sheets' folder of vortex-annotation.")
    parser.add_argument("--output_root", default=OUTPUT_ROOT, help="The folder for the exported blocks.")
    args = parser.parse_args()

    blocks = read_blocks(args.split, args.sheet_root)
    names = blocks if args.blocks is None else args.blocks
    os.makedirs(args.output_root, exist_ok=True)
    for name in names:
        a, b = blocks[name]
        full_name = f"microns_{name}_{args.split}"
        path = os.path.join(args.output_root, f"{full_name}.h5")
        print(f"Exporting {full_name}: ptA {a}, ptB {b}", flush=True)
        export_block(path, a, b)
        summarize_block(path, full_name)


if __name__ == "__main__":
    main()
