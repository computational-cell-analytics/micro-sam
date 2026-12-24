"""Export the nucleus and cell segmentation of the MCF7 spheroids, see 'segment_mcf7_spheroids.py'.

Writes to EXPORT_DIR:
- 'Composite_s<id>_segmentation.ome.zarr' per stack: the segmentations only, as OME-Zarr (zarr v3, OME-NGFF 0.5)
  with the two label images 'nuclei' and 'cells', (Z, Y, X) uint16 with the voxel size in micrometer. The raw data
  is not part of it.
- CONTOUR_ZIP with 'Composite_s<id>_contours.tif' per stack: an overlay for Fiji, an ImageJ hyperstack (Z, C, Y, X)
  uint16 at full resolution with the three channels of the raw data and the contours of the cells and of the nuclei
  (CONTOUR_CHANNELS; a contour voxel has the value CONTOUR_VALUE). It opens as a composite with the voxel size, one
  color per channel and the channel names as slice labels.
- 'README.md', which describes the files.

Usage:
    python export_mcf7_spheroids.py  # all stacks; existing files are written again
"""

import os
import json
import shutil
import zipfile
import argparse

import zarr
import tifffile
import numpy as np
from zarr.codecs import BloscCodec
from skimage.segmentation import find_boundaries

from segment_mcf7_spheroids import CELLS_RUN, CHANNELS, NUCLEI_RUN, OUTPUT_DIR, STACKS, VOXEL_SIZE
from segment_mcf7_spheroids import load_stack, output_path

EXPORT_DIR = os.path.join(OUTPUT_DIR, "export")
CONTOUR_ZIP = "Composite_contours_fiji.zip"
LABELS = {"nuclei": NUCLEI_RUN, "cells": CELLS_RUN}
CHUNKS = (32, 256, 256)
# The channels of the overlay with their colors: the raw channels, then the contours.
RAW_COLORS = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
CONTOUR_CHANNELS = {"cell contours": (255, 255, 255), "nucleus contours": (255, 255, 0)}
# The raw data has 12 bit.
CONTOUR_VALUE = 4095
# The display range of a raw channel in Fiji: these percentiles of the channel.
DISPLAY_PERCENTILES = (2, 99.9)

README = """# MCF7 spheroids (DAPI, E-cadherin, beta-tubulin): nucleus and cell segmentation

Segmentations of the three stacks `Composite_s21`, `Composite_s23` and `Composite_s33`, (Z, Y, X) = (62, 512, 512),
voxel size {voxel_size} um (z, y, x). Both were segmented with micro-sam2 (automatic instance segmentation,
`hvit_t` with the Hiera-U decoder): the nuclei on the DAPI channel, the cells on E-cadherin and DAPI. An id is one
object, 0 is background. The ids of the nuclei and of the cells are independent of each other, and a cell can hold
several nuclei (e.g. during or after a division).

Files:
- `Composite_s<id>_segmentation.ome.zarr`, one per stack: the segmentations only (no raw data), as OME-Zarr
  (zarr v3, OME-NGFF 0.5) with the label images `nuclei` and `cells` (uint16, level `s0`).
- `{contour_zip}` with `Composite_s<id>_contours.tif`, one per stack: an overlay to open in Fiji after
  unpacking (File > Open, or drag and drop). A hyperstack with the channels
  {channels}:
  the three channels of the raw data and the outlines of the cells and of the nuclei in each z-slice. Use
  Image > Color > Channels Tool to switch channels on and off.

{counts}

Written by `scripts/user_study/v2/beghin_lab/export_mcf7_spheroids.py` in micro-sam.
"""


def load_labels(stack, name):
    labels = tifffile.imread(output_path(stack, run=LABELS[name]))
    assert labels.max() < 2 ** 16, labels.max()
    return labels.astype("uint16")


def load_settings(stack, name):
    with open(output_path(stack, "json", LABELS[name])) as f:
        return json.load(f)


def export_segmentation(stack):
    """Write the label images of a stack as OME-Zarr."""
    path = os.path.join(EXPORT_DIR, f"Composite_s{stack}_segmentation.ome.zarr")
    if os.path.exists(path):
        shutil.rmtree(path)
    root = zarr.open_group(path, mode="w", zarr_format=3)
    # Labels compress best with byte shuffle, the ids are piecewise constant.
    compressor = BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")
    axes = [{"name": axis, "type": "space", "unit": "micrometer"} for axis in "zyx"]
    counts = {}
    for name in LABELS:
        labels = load_labels(stack, name)
        counts[name] = len(np.unique(labels)) - 1
        group = root.create_group(name)
        array = group.create_array(
            "s0", shape=labels.shape, dtype="uint16", chunks=CHUNKS, compressors=compressor, fill_value=0,
            dimension_names=["z", "y", "x"],
        )
        array[:] = labels
        transforms = [{"type": "scale", "scale": [float(size) for size in VOXEL_SIZE]}]
        multiscale = {"name": name, "axes": axes, "datasets": [{"path": "s0", "coordinateTransformations": transforms}]}
        group.attrs["ome"] = {"version": "0.5", "multiscales": [multiscale], "image-label": {"version": "0.5"}}
        group.attrs["segmentation"] = load_settings(stack, name)
    root.attrs.update({
        "raw": f"Composite_s{stack}.tif", "voxel_size_um": list(VOXEL_SIZE), "n_objects": counts,
        "description": (
            "Nuclei and cells of the spheroid, instance labels (0 is background), segmented with micro-sam2 (AIS, "
            "hvit_t with the Hiera-U decoder). The ids of the nuclei and of the cells are independent; a cell can "
            "hold several nuclei. Written by micro-sam/scripts/user_study/v2/beghin_lab/export_mcf7_spheroids.py."
        ),
    })
    print(f"Saved {path}: {counts}", flush=True)
    return counts


def get_contours(labels):
    """The contours of a label volume, per slice: the voxels of an object next to another label in its plane."""
    contours = np.zeros(labels.shape, dtype="uint16")
    for z, plane in enumerate(labels):
        contours[z] = CONTOUR_VALUE * find_boundaries(plane, mode="inner")
    return contours


def export_contours(stack):
    """Write the raw channels and the contours of the cells and nuclei of a stack as an ImageJ hyperstack."""
    path = os.path.join(EXPORT_DIR, f"Composite_s{stack}_contours.tif")
    raw = load_stack(stack)
    assert raw.dtype == np.uint16 and raw.max() <= CONTOUR_VALUE, (raw.dtype, raw.max())
    contours = [get_contours(load_labels(stack, name)) for name in ("cells", "nuclei")]
    data = np.concatenate([raw, np.stack(contours, axis=1)], axis=1)

    names = [*CHANNELS, *CONTOUR_CHANNELS]
    ramp = np.arange(256) / 255
    luts = [np.round(np.outer(color, ramp)).astype("uint8") for color in (*RAW_COLORS, *CONTOUR_CHANNELS.values())]
    ranges = [float(bound) for channel in range(raw.shape[1])
              for bound in np.percentile(raw[:, channel], DISPLAY_PERCENTILES)]
    ranges += [0.0, float(CONTOUR_VALUE)] * len(contours)
    tifffile.imwrite(
        path, data, imagej=True, resolution=(1 / VOXEL_SIZE[2], 1 / VOXEL_SIZE[1]),
        metadata={
            "axes": "ZCYX", "spacing": VOXEL_SIZE[0], "unit": "micron", "mode": "composite", "LUTs": luts,
            "Ranges": tuple(ranges), "Labels": names * data.shape[0],
        },
    )
    print(f"Saved {path}: {data.shape} (ZCYX) {data.dtype}, channels {names}, "
          f"{os.path.getsize(path) / 1e6:.0f} MB", flush=True)
    return path


def zip_contours(paths):
    """Pack the overlays into CONTOUR_ZIP and remove them once the archive is checked."""
    zip_path = os.path.join(EXPORT_DIR, CONTOUR_ZIP)
    with zipfile.ZipFile(zip_path + ".tmp", "w", compression=zipfile.ZIP_DEFLATED) as f:
        for path in paths:
            f.write(path, arcname=os.path.basename(path))
    with zipfile.ZipFile(zip_path + ".tmp") as f:
        assert f.testzip() is None, zip_path
        sizes = {info.filename: info.file_size for info in f.infolist()}
    assert sizes == {os.path.basename(path): os.path.getsize(path) for path in paths}, sizes
    os.replace(zip_path + ".tmp", zip_path)
    for path in paths:
        os.remove(path)
    print(f"Saved {zip_path}: {sorted(sizes)}, {os.path.getsize(zip_path) / 1e6:.0f} MB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    os.makedirs(EXPORT_DIR, exist_ok=True)
    counts, contour_paths = [], []
    for stack in STACKS:
        n_objects = export_segmentation(stack)
        contour_paths.append(export_contours(stack))
        counts.append(f"- `Composite_s{stack}`: {n_objects['nuclei']} nuclei, {n_objects['cells']} cells")
    zip_contours(contour_paths)
    channels = ", ".join(f"`{name}`" for name in (*CHANNELS, *CONTOUR_CHANNELS))
    voxel_size = " x ".join(str(size) for size in VOXEL_SIZE)
    with open(os.path.join(EXPORT_DIR, "README.md"), "w") as f:
        f.write(README.format(
            voxel_size=voxel_size, channels=channels, counts="\n".join(counts), contour_zip=CONTOUR_ZIP,
        ))


if __name__ == "__main__":
    main()
