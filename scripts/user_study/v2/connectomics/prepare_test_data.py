"""Cache the LICONN blocks and the MICrONS test blocks of the connectomics user study.

LICONN comes from the proofread 'fig2' volume (18x18x24 nm). The generalist trains on z 64-512, validates on
z 512-576 and never sees z 576-640, so the 'validation' blocks are crops of the second and the 'test' blocks are crops
of the third slab. The labels end at z 627; the voxels without label are 0 and are not scored.

MICrONS comes from the two test boxes of the vortex annotation project (5000 x 5000 x 2000 voxels each). The boxes
contain the validation blocks in their center. 'microns_test' caches two blocks per box with the size of the
validation blocks, at fixed positions that do not overlap them. The full boxes are exported with 'export_blocks.py test'
and are cached in the same folder as 'microns_<box>_test.h5'.

Usage:
    python prepare_test_data.py liconn
    python prepare_test_data.py microns_test
"""

import os
import argparse

import h5py
import zarr
import numpy as np

from export_blocks import CHUNKS, export_block, summarize_block
from select_data import VORTEX_BLOCKS


LICONN_PATH = "/mnt/vast-nhr/projects/cidas/cca/data/liconn/liconn.zarr"
# 'connectomics_user_study' belongs to another account and is read-only for this one.
OUTPUT_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/connectomics_user_study_test"

LICONN_SLABS = {"validation": slice(512, 576), "test": slice(576, 640)}
LICONN_Y, LICONN_X, LICONN_SIZE = (697, 2745), (396, 2188), 1024

BLOCK_SHAPE = (1024, 1024, 256)  # x, y, z
# The offsets (x, y, z) of the test blocks in the vortex boxes. The validation blocks start at (1988, 1988, 872).
MICRONS_OFFSETS = {"a": (494, 494, 300), "b": (3482, 3482, 1444)}


def liconn_names(split):
    return tuple(f"liconn_y{y}_x{x}_{split}" for y in LICONN_Y for x in LICONN_X)


def microns_names():
    return tuple(f"microns_{box}_{block}_test" for box in VORTEX_BLOCKS for block in MICRONS_OFFSETS)


def cache_liconn(output_root, splits):
    volume = zarr.open_group(LICONN_PATH, mode="r")
    for split in splits:
        z = LICONN_SLABS[split]
        for y in LICONN_Y:
            for x in LICONN_X:
                name = f"liconn_y{y}_x{x}_{split}"
                path = os.path.join(output_root, f"{name}.h5")
                if os.path.exists(path):
                    print(f"{name}: exists, skipped")
                    continue
                roi = (z, slice(y, y + LICONN_SIZE), slice(x, x + LICONN_SIZE))
                raw, labels = volume["raw"][roi], volume["seg_proofread"][roi]
                with h5py.File(path + ".tmp", "w") as f:
                    f.create_dataset("raw", data=raw, compression="gzip", chunks=CHUNKS)
                    f.create_dataset("labels/neurons", data=labels, compression="gzip", chunks=CHUNKS)
                    f.attrs["roi_start_zyx"] = (z.start, y, x)
                    f.attrs["voxel_size_nm_zyx"] = (24, 18, 18)
                os.replace(path + ".tmp", path)
                print(f"{name}: shape {raw.shape}, unlabeled {np.mean(labels == 0):.3f}, "
                      f"{len(np.unique(labels)) - 1} objects", flush=True)


def cache_microns_test(output_root):
    for box, (a, _) in VORTEX_BLOCKS.items():
        for block, offset in MICRONS_OFFSETS.items():
            start = tuple(int(p + o) for p, o in zip(a, offset))
            stop = tuple(int(p + s) for p, s in zip(start, BLOCK_SHAPE))
            name = f"microns_{box}_{block}_test"
            path = os.path.join(output_root, f"{name}.h5")
            print(f"Exporting {name}: {start} to {stop}", flush=True)
            export_block(path, start, stop)
            summarize_block(path, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", choices=("liconn", "microns_test"), help="The data to cache.")
    parser.add_argument("--splits", nargs="+", choices=tuple(LICONN_SLABS), default=tuple(LICONN_SLABS))
    parser.add_argument("--output_root", default=OUTPUT_ROOT, help="The folder for the blocks.")
    args = parser.parse_args()
    os.makedirs(args.output_root, exist_ok=True)
    if args.data == "liconn":
        cache_liconn(args.output_root, args.splits)
    else:
        cache_microns_test(args.output_root)


if __name__ == "__main__":
    main()
