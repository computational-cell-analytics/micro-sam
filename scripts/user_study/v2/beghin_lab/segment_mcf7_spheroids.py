"""Nucleus segmentation of the MCF7 spheroids of the Beghin lab with the Hiera-U decoder (hvit_t).

The data: three stacks 'Composite_s<id>.tif' in DATA_DIR, (Z, C, Y, X) = (62, 3, 512, 512), uint16 with 12 bit,
voxel size 1.5 x 0.414 x 0.414 um, channels DAPI, E-cadherin, beta-tubulin. The predictions next to them are from
an earlier analysis and are not used.

Nuclei: AIS with 'hvit_t_cells' and the Hiera-U decoder on the DAPI channel. Model, checkpoint, z blocks
(14 slices) and post-processing parameters are those of the nuclei of the Platynereis time-lapse
('segment_huisken_timelapse_2p5min.py'). What differs:
- Every z-slice is normalized with its own 2nd / 99.9th percentile (NORM_PERCENTILES). The DAPI signal drops by a
  factor of 7 to 10 with the depth in the spheroid; with the percentiles of the whole volume the deep nuclei are
  missed and the empty slices below the spheroid are segmented as background objects.
- The full frame is a single in-plane tile: 512 px is the patch size of the decoder training.
- Objects that are not part of the spheroid are removed ('remove_detached'): the objects with a gap of at most
  MAX_GAP form clusters, the largest cluster is the spheroid.

The result: '<OUTPUT_DIR>/nuclei_hiera_u_hvit_t/Composite_s<id>.tif' (labels, (Z, Y, X)) and
'Composite_s<id>.json' (the settings and the removed objects).

The settings were chosen in a pilot on the three stacks (other normalizations, tiles, a crop to the spheroid,
z upsampling); its figures, table and code are in '<OUTPUT_DIR>/nuclei_pilot'.

Usage:
    python segment_mcf7_spheroids.py  # all stacks; existing results are skipped
    python segment_mcf7_spheroids.py --stacks 21 --force
"""

import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "huisken_lab"))

import segment_huisken_timelapse_2p5min as huisken  # noqa: E402

import tifffile  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402


DATA_DIR = "/mnt/vast-nhr/projects/cidas/cca/data/beghin_data/mcf7_spheroids/dapi_ecadh_btub"
OUTPUT_DIR = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/beghin_data/mcf7_spheroids"
NUCLEI_RUN = "nuclei_hiera_u_hvit_t"
STACKS = (21, 23, 33)
CHANNELS = ("DAPI", "E-cadherin", "beta-tubulin")
VOXEL_SIZE = (1.5, 0.414, 0.414)

NORM_PERCENTILES = (2, 99.9)
# The largest gap (um) between an object and the next object of the spheroid, about two nucleus diameters.
MAX_GAP = 20


def load_stack(stack):
    return tifffile.imread(os.path.join(DATA_DIR, f"Composite_s{stack}.tif"))


def output_path(stack, extension="tif"):
    return os.path.join(OUTPUT_DIR, NUCLEI_RUN, f"Composite_s{stack}.{extension}")


def normalize_slices(tile):
    """Normalize every z-slice of the tile, (C, Z, Y, X), with its own percentiles."""
    lower, upper = np.percentile(tile, NORM_PERCENTILES, axis=(-2, -1), keepdims=True).astype("float32")
    return np.clip((tile - lower) / (upper - lower + 1e-7), 0, 1).astype("float32")


def remove_detached(segmentation):
    """Remove the objects that are not part of the spheroid. Returns the size and the center of the removed ones."""
    ids, sizes = np.unique(segmentation, return_counts=True)
    ids, sizes = ids[1:], sizes[1:]
    if len(ids) == 0:
        return segmentation, []
    distances = ndimage.distance_transform_edt(segmentation == 0, sampling=VOXEL_SIZE)
    clusters, _ = ndimage.label(distances <= MAX_GAP / 2)
    cluster_of = ndimage.maximum(clusters, segmentation, ids).astype(int)
    spheroid = np.argmax(np.bincount(cluster_of, weights=sizes))
    detached = ids[cluster_of != spheroid]
    removed = [
        {"size": int(sizes[ids == i][0]), "center_zyx": np.round(center).astype(int).tolist()}
        for i, center in zip(detached, ndimage.center_of_mass(segmentation > 0, segmentation, detached))
    ]
    from skimage.segmentation import relabel_sequential
    segmentation = np.where(np.isin(segmentation, detached), 0, segmentation)
    return relabel_sequential(segmentation)[0].astype("uint32"), removed


def segment_nuclei(network, params, dapi):
    from micro_sam.v2.instance_segmentation import get_unisam2_segmentation_generator
    tile_shape, halo = (huisken.HIERA_U_Z_TILE, *dapi.shape[1:]), (huisken.HIERA_U_Z_HALO, 0, 0)
    segmenter = get_unisam2_segmentation_generator(network, is_tiled=True, device="cuda")
    segmenter.initialize(
        dapi, ndim=3, tile_shape=tile_shape, halo=halo, batch_size=None, normalization=normalize_slices,
    )
    segmentation = segmenter.generate(mode="sparse", **params).astype("uint32")
    segmentation, removed = remove_detached(segmentation)
    settings = {
        "checkpoint": huisken.HIERA_U_CHECKPOINT, "parameters": params, "tile_shape": tile_shape, "halo": halo,
        "normalization": f"{NORM_PERCENTILES} pct of every z-slice", "max_gap_um": MAX_GAP,
    }
    return segmentation, removed, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stacks", nargs="+", type=int, default=list(STACKS), choices=STACKS)
    parser.add_argument("--force", action="store_true", help="Segment again if the result exists.")
    args = parser.parse_args()

    stacks = [stack for stack in args.stacks if args.force or not os.path.exists(output_path(stack))]
    if not stacks:
        return
    os.makedirs(os.path.join(OUTPUT_DIR, NUCLEI_RUN), exist_ok=True)
    network, params = huisken.load_hiera_u("cuda"), huisken.load_hiera_u_params()
    for stack in stacks:
        start = time.time()
        segmentation, removed, settings = segment_nuclei(network, params, load_stack(stack)[:, 0])
        n_objects = len(np.unique(segmentation)) - 1
        out = output_path(stack)
        tifffile.imwrite(out + ".tmp", segmentation, compression="zlib")
        os.replace(out + ".tmp", out)
        with open(output_path(stack, "json"), "w") as f:
            json.dump({"n_objects": n_objects, "removed": removed, **settings}, f, indent=2)
        print(f"s{stack}: {n_objects} nuclei, removed {removed} in {time.time() - start:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
