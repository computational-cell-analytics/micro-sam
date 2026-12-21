"""Nucleus and cell segmentation of the MCF7 spheroids of the Beghin lab with the Hiera-U decoder (hvit_t).

The data: three stacks 'Composite_s<id>.tif' in DATA_DIR, (Z, C, Y, X) = (62, 3, 512, 512), uint16 with 12 bit,
voxel size 1.5 x 0.414 x 0.414 um, channels DAPI, E-cadherin, beta-tubulin. The predictions next to them are from
an earlier analysis and are not used.

Both are segmented with AIS: 'hvit_t_cells' and the Hiera-U decoder. Model, checkpoint, z blocks (14 slices) and
post-processing parameters are those of the nuclei of the Platynereis time-lapse
('segment_huisken_timelapse_2p5min.py'). The full frame is a single in-plane tile: 512 px is the patch size of the
decoder training.

Nuclei, on the DAPI channel:
- Every z-slice is normalized with its own 2nd / 99.9th percentile (NORM_PERCENTILES). The DAPI signal drops by a
  factor of 7 to 10 with the depth in the spheroid; with the percentiles of the whole volume the deep nuclei are
  missed and the empty slices below the spheroid are segmented as background objects.
- Objects that are not part of the spheroid are removed ('remove_detached'): the objects with a gap of at most
  MAX_GAP form clusters, the largest cluster is the spheroid.


Cells, on the input (E-cadherin, DAPI, zeros), the channel order of the decoder training (TissueNet):
- E-cadherin is normalized with the 2nd / 98th percentile of every z-slice (MEMBRANE_PERCENTILES): it has
  saturated spots, which set the 99.9th percentile and gave more small cells without a nucleus. DAPI is normalized
  as for the nuclei.
- With E-cadherin alone the decoder leaves cells out (33 to 41 of the 473 nuclei without a cell).
- The nuclei are not used as seeds: a cell can hold several nuclei, e.g. during or after a division.

The results, labels (Z, Y, X) as 'Composite_s<id>.tif' and the settings as 'Composite_s<id>.json':
- '<OUTPUT_DIR>/nuclei_hiera_u_hvit_t/' (the json also lists the removed objects)
- '<OUTPUT_DIR>/cells_hiera_u_hvit_t/'

The settings were chosen in pilots on the three stacks. Nuclei: other normalizations, tiles, a crop to the spheroid,
z upsampling. Cells: E-cadherin alone or with beta-tubulin added, the 99.9th percentile, and a watershed from the
nuclei.

The results in OUTPUT_DIR were computed with the library before the integration of the Hiera-U decoder (commit
c5b17ee4 on the branch 'beghin-LM-analysis'). The script now uses the interface of the library after it, with the
same decoder, normalization, single tile and z blocks.

Usage:
    python segment_mcf7_spheroids.py  # nuclei and cells of all stacks; existing results are skipped
    python segment_mcf7_spheroids.py --runs cells --stacks 21 --force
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
NUCLEI_RUN, CELLS_RUN = "nuclei_hiera_u_hvit_t", "cells_hiera_u_hvit_t"
RUNS = {"nuclei": NUCLEI_RUN, "cells": CELLS_RUN}
STACKS = (21, 23, 33)
CHANNELS = ("DAPI", "E-cadherin", "beta-tubulin")
VOXEL_SIZE = (1.5, 0.414, 0.414)

NORM_PERCENTILES = (2, 99.9)
MEMBRANE_PERCENTILES = (2, 98)
# The largest gap (um) between an object and the next object of the spheroid, about two nucleus diameters.
MAX_GAP = 20


def load_stack(stack):
    return tifffile.imread(os.path.join(DATA_DIR, f"Composite_s{stack}.tif"))


def output_path(stack, extension="tif", run=NUCLEI_RUN):
    return os.path.join(OUTPUT_DIR, run, f"Composite_s{stack}.{extension}")


def normalize_slices(volume, percentiles=NORM_PERCENTILES):
    """Normalize every z-slice of the volume, (..., Y, X), with its own percentiles."""
    volume = volume.astype("float32")
    lower, upper = np.percentile(volume, percentiles, axis=(-2, -1), keepdims=True).astype("float32")
    return np.clip((volume - lower) / (upper - lower + 1e-7), 0, 1).astype("float32")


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


def run_decoder(network, params, volume):
    """AIS of the normalized volume, (Z, Y, X) or (Z, Y, X, 3). Returns the segmentation and the settings."""
    tile_shape, halo = (huisken.HIERA_U_Z_TILE, *volume.shape[1:3]), (huisken.HIERA_U_Z_HALO, 0, 0)
    # The frame is a single in-plane tile. The volume is normalized already, so the bounds keep it as it is.
    network.initialize(
        volume, ndim=3, z_block=tile_shape[0], z_halo=halo[0], batch_size=None, norm_bounds=huisken.NORMALIZED,
    )
    segmentation = network.generate(mode="sparse", **params).astype("uint32")
    network.clear_state()
    settings = {"checkpoint": huisken.HIERA_U_CHECKPOINT, "parameters": params, "tile_shape": tile_shape, "halo": halo}
    return segmentation, settings


def segment_nuclei(network, params, raw):
    segmentation, settings = run_decoder(network, params, normalize_slices(raw[:, CHANNELS.index("DAPI")]))
    segmentation, removed = remove_detached(segmentation)
    settings.update({
        "input": "DAPI", "normalization": f"{NORM_PERCENTILES} pct of every z-slice", "max_gap_um": MAX_GAP,
        "removed": removed,
    })
    return segmentation, settings


def segment_cells(network, params, raw):
    membrane = normalize_slices(raw[:, CHANNELS.index("E-cadherin")], MEMBRANE_PERCENTILES)
    nuclei = normalize_slices(raw[:, CHANNELS.index("DAPI")])
    volume = np.stack([membrane, nuclei, np.zeros_like(membrane)], axis=-1)
    segmentation, settings = run_decoder(network, params, volume)
    settings.update({
        "input": "(E-cadherin, DAPI, zeros)",
        "normalization": f"{MEMBRANE_PERCENTILES} pct (E-cadherin), {NORM_PERCENTILES} pct (DAPI) of every z-slice",
    })
    return segmentation, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    parser.add_argument("--stacks", nargs="+", type=int, default=list(STACKS), choices=STACKS)
    parser.add_argument("--force", action="store_true", help="Segment again if the result exists.")
    args = parser.parse_args()

    todo = [(name, stack) for name in args.runs for stack in args.stacks
            if args.force or not os.path.exists(output_path(stack, run=RUNS[name]))]
    if not todo:
        return
    network, params = huisken.load_hiera_u("cuda"), huisken.load_hiera_u_params()
    segment = {"nuclei": segment_nuclei, "cells": segment_cells}
    for name, stack in todo:
        start = time.time()
        segmentation, settings = segment[name](network, params, load_stack(stack))
        n_objects = len(np.unique(segmentation)) - 1
        out = output_path(stack, run=RUNS[name])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tifffile.imwrite(out + ".tmp", segmentation, compression="zlib")
        os.replace(out + ".tmp", out)
        with open(output_path(stack, "json", RUNS[name]), "w") as f:
            json.dump({"n_objects": n_objects, **settings}, f, indent=2)
        print(f"s{stack}: {n_objects} {name} in {time.time() - start:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
