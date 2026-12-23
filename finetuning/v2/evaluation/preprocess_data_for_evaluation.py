"""Prepare the data of the evaluation and of the parameter search: the instance labels of the semantic 3d labels,
the test crops (eval_crops.json), the tuning crops (tuning_crops.json), the mock 2d slices of the 3d nucleus sets and
the size bound of the slivers (sliver_sizes.json). All data preparation of the evaluation is in this script.

Shrunk copies ('--downscale'): the datasets in XY_DOWNSCALE have objects that are much larger in y and x than the
objects of the training data. The evaluation reads a copy of their data that is shrunk in y and x by the given factor
(`common.DOWNSCALED_DATASETS`), for every method, and scores it against the labels shrunk by the same factor. The raw
data is shrunk with linear interpolation, the labels with the nearest neighbor. The z axis stays as it is. The copy is
written once per volume to `common.DOWNSCALED_ROOT`. Write it first: the crops and the sliver sizes are computed on it.

Instance labels ('--instance_labels'): the 3d mitochondria datasets in `common.NECK_WATERSHED_DATASETS` have semantic
labels, where mitochondria that touch are one connected component. The neck watershed separates them
(`split_at_necks`):
1. Each connected component (26-connectivity) of the test region and of the tuning region of a volume is split on
   its own. A component below 2 x MIN_PIECE voxels stays whole.
2. A seeded watershed on the distance to the background splits the component into segments. The distance is in
   in-plane pixels and uses the voxel spacing of the dataset (`common.DATASET_SPACING`), so thick sections count
   with their real size. The seeds are the maxima of the smoothed distance that rise SEED_HEIGHT above their
   surroundings.
3. Two touching segments are merged again unless a neck lies between them: the largest distance on their shared
   boundary is at most NECK_RATIO times the smaller of their two distance peaks.
4. A piece below MIN_PIECE voxels is merged into the neighbor with the largest shared boundary.
The labels are written once per volume to `common.INSTANCE_LABELS_ROOT`, and `common.load_volume` reads them.
Write them first: the crops and the sliver sizes are computed on them.

3d test crops: the datasets are the 3d datasets of Figures 3 and 6, read from 'PANEL_DATASETS' and 'POOLED' of the
plotting scripts. The rule for one dataset (RULE):
1. The test region of a volume is the one of the evaluation (`common.em_roi`, `common.val_z_range`).
2. The crops tile the bounding box of the objects in the test region. The labels are the ones that the evaluation
   scores (`common.load_volume`). The neurite datasets are labelled only in a core of the volume, so their crops
   tile the largest box inside this core instead (`core_box`).
3. EM only: a raw section with one value (e.g. a black section) splits the z axis. Each run of sections between
   blank sections is tiled on its own. A run with fewer than MIN_RUN_DEPTH sections is left out.
4. The z axis of a run is split into round(depth / 64) equal tiles, at least one. Each in-plane axis is split into
   the fewest equal tiles of at most 512 pixels. The tiles do not overlap and cover the whole bounding box.
5. A tile without objects is left out. EM only: a tile with a blank section is left out. The evaluation scores
   the slices of a tile from its first to its last slice with objects. A tile where these are fewer than
   MIN_RUN_DEPTH slices is left out, unless the tile itself is thinner.
6. A tile with fewer objects than 20 % of the median object count of the tiles of its dataset is left out.
   The datasets in MIN_SCORED_OBJECTS have large objects and so few of them per tile. There a tile with fewer
   scored objects than the given number is left out too. Slivers are not scored (`common.find_slivers`).
   The datasets in SEAM_DATASETS have labels from an automatic segmentation that was made in blocks. At some block
   faces the id of an object changes, so the object is cut in two. A tile with such a seam is left out
   (`has_seam`). The datasets in MIN_CONTRAST_TO_NOISE have a part of very noisy acquisitions. There a tile whose
   objects stand out from the background by less than the given number of noise units is left out
   (`contrast_to_noise`). The measure uses the raw data and the labels only, never a prediction.
7. The EM panels keep a limited number of tiles, the ones with the most objects: 25 per neurite dataset, shared
   over its volumes in proportion to their tiles (at least one each), and 16 per volume for the organelles.

3d tuning crops ('--split val'): the datasets are the 3d and dense datasets that the parameter searches tune on
(`parameter_search.FAMILY_IN_DOMAIN`), and the datasets that only the inference scale is tuned on
(`scale_tuning_datasets`): the test datasets of the panels in SCALE_TUNING_PANELS with a tuning region that no
parameter search tunes on, i.e. the out-of-domain mitochondria volumes of Figure 6 and parlakgul_liver_eval, and
the nucleus volumes of Figure 6 outside the nucleus search. Their
inference scale is chosen on these crops (`common.INFERENCE_SCALES`), and no parameter is searched on them. Steps 1 to
6 are the ones of the test crops, in the tuning region of a
volume. Step 7 keeps up to MAX_TUNING_CROPS tiles per dataset, shared over its volumes in proportion to their tiles:
for the sparse volumes of the cells models the tiles at evenly spaced ranks of the object count, so that they hold
few to many objects like the test crops do, and for the other datasets the tiles with the most objects, like their
test crops. A crop never shares a voxel with a crop of the other split.

2d: the EM mitochondria sets in DATASETS_2D get 512 x 512 test crops (`place_test_crops_2d`). They are placed only
when they are named with '-d'.

The result is the same for every run on the same data. Each dataset is written when it is done. Place the test
crops first: the tuning crops are checked against them.

Mock 2d slices ('--mock_2d'): the EM nucleus, EM mitochondria and neurite data are volumes, so the 2d parameter
searches have little or no 2d data of them. 2d slices are cut from the 3d crops of the datasets in
`common.MOCK_2D_ROOTS`, which gives the dataset '<name>_2d'. Per split, the MOCK_SLICES slices with the most objects
are taken, at least MOCK_MIN_Z_DISTANCE slices apart inside one crop. A slice must be annotated everywhere
(`is_annotated`). The objects are the connected pieces of each id in the slice. The nucleus sets get tuning and
test slices, the mitochondria and neurite sets only tuning slices (`common.DATASETS_2D_TUNING_ONLY`). The slices
are written to the data root.

2d tuning crops ('--tuning_crops_2d'): the datasets in TUNING_CROP_DATASETS_2D get up to MAX_TUNING_CROPS_2D crops
of 512 x 512 pixels from their tuning images. The tiles do not overlap. The tiles with the most objects are kept,
with an equal share per image.

Sliver sizes ('--sliver_sizes'): see SLIVER_RULE. They are measured on the crops, so they have to be measured again
for a dataset whose test or tuning crops change.

The full data preparation, in this order. Each step reads the results of the steps before it:
    python preprocess_data_for_evaluation.py --downscale          # 0. shrunk copies of the datasets with large objects
    python preprocess_data_for_evaluation.py --instance_labels    # 1. instance labels of the semantic 3d labels
    python preprocess_data_for_evaluation.py                      # 2. 3d test crops (eval_crops.json)
    python preprocess_data_for_evaluation.py --split val          # 3. 3d tuning crops (tuning_crops.json), also the
                                                                  #    ones for the inference scale
    python preprocess_data_for_evaluation.py --mock_2d            # 4. mock 2d slices, from the 3d crops
    python preprocess_data_for_evaluation.py --tuning_crops_2d    # 5. 2d tuning crops (tuning_crops.json)
    python preprocess_data_for_evaluation.py --sliver_sizes       # 6. sliver sizes (sliver_sizes.json)
    python preprocess_data_for_evaluation.py -d mitolab_tem probtem tnbc_mito perez_mito cardiomyocyte_tem_mito
                                                                  # 7. 2d EM test crops (eval_crops.json)
The JSON files are part of the repository, so a rerun is needed only when the data or a rule changes. Steps 1 and 4
write to the data root and are needed once per data root, as is step 0.

Usage examples:
    python preprocess_data_for_evaluation.py --instance_labels
    python preprocess_data_for_evaluation.py --dry
    python preprocess_data_for_evaluation.py -d cremi snemi --n_workers 16
    python preprocess_data_for_evaluation.py --split val
    python preprocess_data_for_evaluation.py -d mitolab_tem probtem
    python preprocess_data_for_evaluation.py --output /path/to/check.json -d embedseg_organoid
"""

import os
import ast
import json
import math
import argparse
import itertools
from glob import glob
from pathlib import Path
from concurrent import futures

import h5py
import numpy as np
from scipy import ndimage
from skimage.measure import label
from skimage.morphology import convex_hull_image, h_maxima
from skimage.segmentation import watershed

from common import (
    DATA_ROOT, DATASET_SPACING, DATASETS_2D_EM_NUCLEUS_MOCK, DATASETS_2D_TUNING_ONLY, DATASETS_3D, DATASETS_3D_LM,
    DATASETS_DENSE, DOWNSCALED_DATASETS, MIN_OBJECT_SIZE_2D, MOCK_2D_ROOTS,
    EVAL_CROPS, GT_MIN_SIZE_2D, NECK_WATERSHED_DATASETS, SLIVER_DATASETS, SLIVER_FRACTION, SLIVER_SIZES, TUNING_CROPS,
    VAL_Z_RANGE, _read_crops, _read_window, cut_objects, downscaled_path, drop_severed_objects, em_roi, get_data_paths,
    has_val_split, instance_labels_path, load_data, load_evaluation_sample_2d, load_evaluation_sample_3d, load_image,
    load_volume, object_sizes, open_file, original_data_paths, read_2d, sorted_path_pairs, val_z_range,
)
from parameter_search import FAMILY_IN_DOMAIN, PIPELINE_CROP_3D, data_type, search_datasets

CROPS_PATHS = {
    "test": Path(__file__).resolve().parent / "eval_crops.json",
    "val": Path(__file__).resolve().parent / "tuning_crops.json",
}
PLOT_FOLDER = Path(__file__).resolve().parents[3] / "scripts" / "plotting" / "v2" / "for_paper"
FIGURES = ("figure3", "figure6")
CROP_SHAPE = (64, 512, 512)
MIN_RUN_DEPTH = 16
# The fewest scored objects of a tile, for datasets with few and large objects per tile.
MIN_SCORED_OBJECTS = {"plantseg_root": 5}
# The lowest contrast to noise of a tile, for datasets with a part of very noisy acquisitions. Most BlastoSPIM test
# volumes (series Blast and F) have a contrast to noise of 4.7 to 115; the series H and M and the volumes F2_012 and
# F9_071 have 1.4 to 3.7, so their nuclei can hardly be told from the background. See `contrast_to_noise`.
MIN_CONTRAST_TO_NOISE = {"blastospim": 4.0}
# The factor that shrinks y and x of a dataset whose objects are much larger than in the training data. The BBBC032
# nuclei are about 114 pixels wide in y and x, so micro-sam2 breaks them into pieces or misses them; shrunk by 3 they
# are about 38 pixels wide, as in the training data. See `write_downscaled`.
# synapseweb: serial-section TEM at about 2 x 2 x 50 nm, the training neurites have 4 to 9 nm pixels, so it is
# shrunk to 4 nm, the finest pixel size of the training data (user, 2026-12-16).
XY_DOWNSCALE = {"bbbc032": 3, "synapseweb": 2}
# The datasets where a tile with a label seam is left out. A seam is a y or x plane where the labelled voxel pairs
# across the plane with two different ids are more than SEAM_MIN_FRACTION of all labelled pairs, and more than
# SEAM_RATIO times the largest fraction of the SEAM_NEIGHBORS planes on each side plus SEAM_OFFSET. The z axis is
# not checked: there the ids change from section to section without a seam as well.
SEAM_DATASETS = ("zebrafinch_j0126",)
SEAM_MIN_FRACTION = 0.08
SEAM_RATIO = 3
SEAM_OFFSET = 0.02
SEAM_NEIGHBORS = 2
# The most test tiles of the EM panels, by the name of the panel in the plotting scripts.
MAX_CROPS_PER_DATASET = {"em_neurites": 25}
MAX_CROPS_PER_VOLUME = {"em_mito": 16, "em_nuclei": 16}
# The most tuning tiles per dataset, by the model family of the search.
MAX_TUNING_CROPS = {"cells": 10, "em_mito": 5, "em_nuclei": 5}
# The panels of the plotting scripts whose micro-sam2 model gets an inference scale per dataset, chosen on tuning
# crops (`common.INFERENCE_SCALES`; user, 2026-12-16), with the family of the model. See `scale_tuning_datasets`.
SCALE_TUNING_PANELS = {"em_mito": "em_mito", "em_nuclei": "em_nuclei"}
# Tuning volumes without crops: the validation folder of cartocell is another acquisition than its test split.
TUNING_VOLUMES_LEFT_OUT = {
    "cartocell": (
        "CYST 7d Filt 3well Pha,Bcat,DAPI 40x Z4 15.7.19 3a.tif",
        "cyst 4d fil 3well Pha,bcat,dapi 02.08.19 40x Z5 12a.tif",
    ),
}
# The dense (neurite) volumes are labelled only in a core. The core is searched on blocks of CORE_BLOCK pixels in
# slabs of CORE_SLAB sections. A block belongs to it if its labelled fraction is at least CORE_FRACTION of the
# typical one in all but CORE_SLAB_QUANTILE of the slabs, a section if its labelled fraction is at least
# CORE_SECTION_FRACTION of the typical one. Parts of the footprint below CORE_MIN_PART of its largest part are stray.
CORE_BLOCK = 16
CORE_SLAB = 8
CORE_SLAB_QUANTILE = 0.1
CORE_FRACTION = 0.5
CORE_SECTION_FRACTION = 0.8
CORE_MIN_PART = 0.01
# The 2d EM mitochondria test sets with crops, and the most crops per image.
DATASETS_2D = ["mitolab_tem", "probtem", "tnbc_mito", "perez_mito", "cardiomyocyte_tem_mito"]
MAX_CROPS_PER_IMAGE_2D = 16
# The tiles with fewer objects than this fraction of the median count of their dataset are left out.
TEST_CROP_MIN_COUNT_FRACTION = 0.2
# The 2d tuning crops: the datasets, the crop shape and the most crops per dataset.
TUNING_CROP_DATASETS_2D = [
    "probtem", "mitolab_tem", "cmito_dauer_manual", "tnbc_mito", "cardiomyocyte_tem_mito", "u2os_fibsem_nucleus",
    *DATASETS_2D_EM_NUCLEUS_MOCK,
]
TUNING_CROP_2D, MAX_TUNING_CROPS_2D = (512, 512), 10
# The mock 2d slices: the slices per split and the smallest z distance of two slices of one crop. A slice of a dense
# (neurite) volume needs labels on at least MOCK_MIN_LABELLED of its pixels.
MOCK_SLICES, MOCK_MIN_Z_DISTANCE = 10, 4
MOCK_MIN_LABELLED = 0.95
SLIVER_SIZES_PATH = Path(__file__).resolve().parent / "sliver_sizes.json"
SLIVER_RULE = (
    "The size bound of the slivers per dataset and split, measured by 'preprocess_data_for_evaluation.py "
    "--sliver_sizes': "
    "'min_size' is {fraction} of the median size of the ground-truth objects in all crops of the split (test: the "
    "test crops, val: the tuning crops of the parameter search). An object that touches a face of its crop and has "
    "fewer voxels is left out of the scoring, in the ground truth and in the segmentation (common.exclude_slivers); "
    "'n_slivers' counts these objects in the ground truth."
)
# The bounding box is searched in slabs of about this many voxels.
SLAB_VOXELS = 2 * 10 ** 8
# The neck watershed, see the module docstring. The distances are in in-plane pixels, MIN_PIECE is in voxels.
NECK_RATIO = 0.5
MIN_PIECE = 5000
SEED_HEIGHT = 1.0
SEED_SMOOTHING = 1.0
INSTANCE_LABEL_CHUNKS = (32, 256, 256)
RULE = (
    "3d datasets of the main figures, placed by preprocess_data_for_evaluation.py: the crops tile the bounding box "
    "of the objects in the test region, for the neurite datasets the largest box inside the labelled core of the "
    "volume. The z axis is split into round(depth / 64) equal tiles (at least one), each "
    "in-plane axis into the fewest equal tiles of at most 512 pixels, so every crop has its own shape (crop_shapes). "
    "EM: a blank raw section splits the z axis, a run of fewer than 16 sections between blank sections is left out, "
    "and a tile with a blank section is left out. A tile whose slices with objects span fewer than 16 slices is "
    "left out, unless the tile itself is thinner. Tiles with fewer than 20% of the median object count of the "
    "dataset are left out, "
    "and for plantseg_root also tiles with fewer than 5 objects that are no slivers. "
    "For zebrafinch_j0126 a tile with a label seam is left out: a y or x plane where the ids of many objects change. "
    "For blastospim a tile with a contrast to noise below 4 is left out: the median of the nuclei minus the median "
    "of the background, divided by 1.4826 times the median absolute deviation of the background. "
    "At most 25 tiles per neurite dataset and 16 per organelle volume are kept, the ones with "
    "the most objects. The note of a dataset gives its numbers."
)
TUNING_RULE = (
    "3d and dense datasets of the parameter searches, placed by 'preprocess_data_for_evaluation.py --split val': the "
    "tiles are placed in the tuning region like the test crops (see eval_crops.json). Per dataset at most 10 tiles "
    "stay for the cells models and 5 for the organelle models, shared over the volumes in proportion to their tiles: "
    "for the sparse volumes of the cells models the tiles at evenly spaced ranks of the object count, for the other "
    "datasets the tiles with the most objects. The note of a dataset gives its numbers. "
    "The out-of-domain mitochondria volumes of Figure 6, parlakgul_liver_eval and the nucleus volumes of Figure 6 "
    "outside the nucleus search have crops too, placed like the ones of the organelle models: only the inference "
    "scale of micro-sam2 is chosen on them, no parameter is searched."
)


def oversegment(mask, spacing):
    """Split a mask with a seeded watershed on its smoothed distance transform.

    Every connected component gets at least one seed.

    Args:
        mask: The mask of the objects.
        spacing: The voxel size per axis in in-plane pixels.

    Returns:
        The distance to the background and the segments.
    """
    components = label(mask)
    distance = ndimage.distance_transform_edt(mask, sampling=spacing).astype("float32")
    smooth = ndimage.gaussian_filter(distance, [SEED_SMOOTHING / size for size in spacing])
    markers = label(h_maxima(smooth, SEED_HEIGHT) & mask)
    missing = np.setdiff1d(np.arange(1, components.max() + 1), np.unique(components[markers > 0]))
    rescue = np.isin(components, missing)
    markers[rescue] = components[rescue] + markers.max()
    return distance, watershed(-smooth, markers, mask=mask)


def pair_saddles(segments, distance):
    """For each pair of touching segments: the two ids, the largest distance on their boundary and its size."""
    firsts, seconds, saddles = [], [], []
    for axis in range(segments.ndim):
        seg, dist = np.moveaxis(segments, axis, 0), np.moveaxis(distance, axis, 0)
        left, right = seg[:-1], seg[1:]
        touch = (left != right) & (left > 0) & (right > 0)
        first, second = left[touch].astype("int64"), right[touch].astype("int64")
        firsts.append(np.minimum(first, second))
        seconds.append(np.maximum(first, second))
        saddles.append(np.minimum(dist[:-1], dist[1:])[touch])
    first, second, saddle = np.concatenate(firsts), np.concatenate(seconds), np.concatenate(saddles)
    n_ids = int(segments.max()) + 1
    key = first * n_ids + second
    order = np.argsort(key)
    key, saddle = key[order], saddle[order]
    if len(key) == 0:
        return key, key, saddle, key
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    contacts = np.diff(np.r_[starts, len(key)])
    return key[starts] // n_ids, key[starts] % n_ids, np.maximum.reduceat(saddle, starts), contacts


def find_root(parent, index):
    """The root of an id in a union-find forest, with path halving."""
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def join(parent, first, second):
    """Join the groups of two ids. Return if they were different groups."""
    first, second = find_root(parent, first), find_root(parent, second)
    if first != second:
        parent[max(first, second)] = min(first, second)
    return first != second


def merge_without_neck(segments, distance):
    """Merge the segments that no neck separates, then merge the pieces below MIN_PIECE voxels into a neighbor."""
    n_ids = int(segments.max()) + 1
    peaks = ndimage.maximum(distance, segments, index=np.arange(n_ids))
    parent = np.arange(n_ids)
    firsts, seconds, saddles, contacts = pair_saddles(segments, distance)
    for first, second, saddle in zip(firsts, seconds, saddles):
        if saddle > NECK_RATIO * min(peaks[first], peaks[second]):
            join(parent, first, second)
    sizes = np.bincount(segments.ravel(), minlength=n_ids)
    changed = True
    while changed:
        changed = False
        roots = np.array([find_root(parent, index) for index in range(n_ids)])
        group_size = np.zeros(n_ids, dtype="int64")
        np.add.at(group_size, roots, sizes)
        # The neighbor with the largest shared boundary, for each group below MIN_PIECE.
        best = {}
        for first, second, contact in zip(firsts, seconds, contacts):
            first, second = roots[first], roots[second]
            if first == second:
                continue
            for small, neighbor in ((first, second), (second, first)):
                if group_size[small] < MIN_PIECE and contact > best.get(small, (None, 0))[1]:
                    best[small] = (neighbor, contact)
        for small, (neighbor, _) in best.items():
            changed |= join(parent, small, neighbor)
    roots = np.array([find_root(parent, index) for index in range(n_ids)])
    return np.unique(roots, return_inverse=True)[1][segments]


def split_component(mask, spacing):
    """The pieces of one connected component as a label array, or None if no neck splits it."""
    distance, segments = oversegment(mask, spacing)
    pieces = merge_without_neck(segments, distance)
    pieces[~mask] = 0
    return pieces if pieces.max() > 1 else None


def split_at_necks(mask, spacing, pool):
    """Turn a semantic mask into instances: the connected components, split at their necks.

    Args:
        mask: The mask of the objects.
        spacing: The voxel size per axis in in-plane pixels.
        pool: The process pool that splits the components.

    Returns:
        The instances, the number of connected components and the number of components that are split.
    """
    instances = label(mask).astype("uint32")
    n_components = int(instances.max())
    jobs = []
    for index, box in enumerate(ndimage.find_objects(instances), start=1):
        # One voxel of background around the component, so that the distance at its surface is right. A component
        # at a face of the region continues outside, so there the distance stays without a border.
        padded = tuple(slice(max(0, sl.start - 1), sl.stop + 1) for sl in box)
        component = instances[padded] == index
        if component.sum() >= 2 * MIN_PIECE:
            jobs.append((padded, component, pool.submit(split_component, component, spacing)))
    next_id, n_split = n_components + 1, 0
    for padded, component, job in jobs:
        pieces = job.result()
        if pieces is None:
            continue
        n_split += 1
        region = instances[padded]
        for piece in range(2, int(pieces.max()) + 1):
            region[pieces == piece] = next_id
            next_id += 1
    return instances, n_components, n_split


def write_downscaled(dataset_name, data_root):
    """Write the copy of the volumes of a dataset that is shrunk in y and x by its factor in XY_DOWNSCALE."""
    factor = XY_DOWNSCALE[dataset_name]
    zoom = (1, 1 / factor, 1 / factor)
    for raw_path, label_path in zip(*original_data_paths(dataset_name, data_root)):
        if raw_path.endswith(".h5"):  # synapseweb: raw and labels in one hdf5 file
            with h5py.File(raw_path, "r") as f:
                raw, labels = f["raw"][:], f["labels"][:]
        else:
            raw, labels = load_image(raw_path), load_image(label_path)
        raw = ndimage.zoom(np.asarray(raw).astype(raw.dtype.newbyteorder("=")), zoom, order=1)
        labels = ndimage.zoom(np.asarray(labels).astype(labels.dtype.newbyteorder("=")), zoom, order=0)
        path = downscaled_path(dataset_name, raw_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # The file gets its name when it is complete.
        with h5py.File(f"{path}.incomplete", "w") as f:
            for key, data in (("raw", raw), ("labels", labels)):
                f.create_dataset(key, data=data, compression="gzip", chunks=(1,) + data.shape[1:])
            f.attrs.update({"xy_factor": factor, "source_raw": raw_path, "source_labels": label_path})
        os.replace(f"{path}.incomplete", path)
        print(f"{dataset_name}: {os.path.basename(raw_path)} shrunk to {raw.shape}, {len(np.unique(labels)) - 1} ids.")


def write_instance_labels(dataset_name, data_root, pool):
    """Write the instance labels of the test and the tuning region of every volume of a dataset.

    A volume has one file with one array per split. The array has the shape of the stored labels and is zero
    outside the region of the split.
    """
    spacing = DATASET_SPACING.get(dataset_name, (1, 1, 1))
    for split in CROPS_PATHS:
        for name, (_, label_path, _, label_key, _), _, region in split_volumes(dataset_name, data_root, split):
            source = open_file(label_path, mode="r")[label_key]
            instances, n_components, n_split = split_at_necks(np.asarray(source[region]) != 0, spacing, pool)
            path = instance_labels_path(dataset_name, label_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with h5py.File(path, "a") as f:
                # The array gets its name when it is complete.
                for key in (split, f"{split}.incomplete"):
                    if key in f:
                        del f[key]
                labels = f.create_dataset(
                    f"{split}.incomplete", shape=source.shape, dtype="uint32", compression="gzip",
                    chunks=tuple(min(chunk, size) for chunk, size in zip(INSTANCE_LABEL_CHUNKS, source.shape)),
                )
                labels[region] = instances
                labels.attrs.update({
                    "neck_ratio": NECK_RATIO, "min_piece": MIN_PIECE, "seed_height": SEED_HEIGHT,
                    "seed_smoothing": SEED_SMOOTHING, "spacing": list(spacing), "source": label_path,
                    "source_key": label_key, "region": [[sl.start, sl.stop] for sl in region],
                })
                f.move(f"{split}.incomplete", split)
            print(
                f"{dataset_name} ({split}, {name}): {int(instances.max())} instances from {n_components} connected "
                f"components, {n_split} of them split."
            )


def read_plot_setting(figure, name):
    """Read a module-level literal of a plotting script."""
    with open(PLOT_FOLDER / f"plots_for_{figure}.py") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    return {}


def main_figure_datasets():
    """The 3d datasets of the main figures, as a dictionary from the dataset to its panel."""
    datasets = {}
    for figure in FIGURES:
        pooled = read_plot_setting(figure, "POOLED")
        for panel, domains in read_plot_setting(figure, "PANEL_DATASETS").items():
            for names in domains.values():
                for name in names:
                    datasets.update({dataset: panel for dataset in pooled.get(name, [name])})
    not_3d = sorted(set(datasets) - set(DATASETS_3D))
    if not_3d:
        raise RuntimeError(f"These datasets of {FIGURES} are not 3d: {not_3d}.")
    return datasets


def volume_region(dataset_name, raw_path, label_path, label_key, split):
    """The region of a volume that a split reads, as a tuple of slices in stored coordinates."""
    source = load_image(label_path) if label_key is None else open_file(label_path, mode="r")[label_key]
    z_range = val_z_range(dataset_name, raw_path, split)
    return z_range, _read_window(source.shape, em_roi(dataset_name, label_path, split), z_range, source.shape)


def scale_tuning_datasets(searched=()):
    """The test datasets that only the inference scale is tuned on, as a dictionary from the dataset to its family.

    They are the datasets of the panels in SCALE_TUNING_PANELS that hold data out from the test
    (`common.has_val_split`) and that no parameter search tunes on ('searched').
    """
    return {
        name: SCALE_TUNING_PANELS[panel] for name, panel in main_figure_datasets().items()
        if panel in SCALE_TUNING_PANELS and has_val_split(name) and name not in searched
    }


def tuning_datasets():
    """The 3d and dense datasets with tuning crops, as a dictionary from the dataset to its family: the ones that
    the parameter searches tune on, and the ones that only the inference scale is tuned on."""
    datasets = {}
    for family in FAMILY_IN_DOMAIN:
        for names in search_datasets(None, ["3d", "dense"], family).values():
            datasets.update({name: family for name in names})
    datasets.update(scale_tuning_datasets(searched=datasets))
    return datasets


def split_volumes(dataset_name, data_root, split):
    """The (volume name, loader arguments, z range, region) of every volume of a split, in loader order."""
    raw_paths, label_paths, raw_key, label_key = get_data_paths(dataset_name, data_root, split=split)
    volumes = []
    for raw_path, label_path in sorted_path_pairs(raw_paths, label_paths):
        z_range, region = volume_region(dataset_name, raw_path, label_path, label_key, split)
        paths = (raw_path, label_path, raw_key, label_key, dataset_name)
        volumes.append((os.path.basename(raw_path), paths, z_range, region))
    names = [name for name, *_ in volumes]
    if len(set(names)) != len(names):
        raise RuntimeError(f"The {split} volumes of '{dataset_name}' share file names, which name their crops.")
    return volumes


def block_mean(mask, block):
    """The mean of a stack of 2d masks over in-plane blocks. A block at the end of an axis can be smaller."""
    pad = [(0, 0)] + [(0, -size % block) for size in mask.shape[1:]]
    shape = (len(mask), (mask.shape[1] + pad[1][1]) // block, block, (mask.shape[2] + pad[2][1]) // block, block)
    counts = np.pad(mask, pad).reshape(shape).sum(axis=(2, 4))
    sizes = np.pad(np.ones(mask.shape[1:], dtype=bool), pad[1:]).reshape(shape[1:]).sum(axis=(1, 3))
    return (counts / sizes).astype("float32")


def largest_rectangle(mask):
    """The largest rectangle of a 2d mask that holds only True, as (y start, y stop, x start, x stop)."""
    heights, best, best_area = np.zeros(mask.shape[1], dtype=int), None, 0
    for y, row in enumerate(mask):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x, height in enumerate([*heights, 0]):
            start = x
            while stack and stack[-1][1] >= height:
                start, top = stack.pop()
                if top * (x - start) > best_area:
                    best, best_area = (y + 1 - top, y + 1, start, x), top * (x - start)
            stack.append((start, height))
    return best


def longest_run(mask):
    """The longest run of True in a 1d mask, as (start, stop)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    runs = list(zip(edges[::2], edges[1::2]))
    return max(runs, key=lambda run: (run[1] - run[0], -run[0]))


def core_box(fractions, region):
    """Find the largest box inside the labelled core of a volume.

    The sections of the core are the longest run of sections that are labelled like a typical section. The footprint
    of the core holds the blocks that are labelled like a typical block in almost every slab of these sections. Its
    connected parts, without the small ones, are filled to their convex hull, so that stray labels outside the core
    and regions without labels inside it do not change the core. The box is the largest rectangle inside the hull,
    one block smaller at each side that is not a side of the test region.

    Args:
        fractions: The labelled fraction of every block of the test region, of shape (z, y blocks, x blocks).
        region: The test region, a tuple of slices in stored coordinates.

    Returns:
        The box as a tuple of slices in stored coordinates.
    """
    per_section = fractions.mean(axis=(1, 2))
    z_start, z_stop = longest_run(per_section >= CORE_SECTION_FRACTION * np.median(per_section[per_section > 0]))
    slabs = [fractions[z:min(z + CORE_SLAB, z_stop)].mean(axis=0) for z in range(z_start, z_stop, CORE_SLAB)]
    footprint = np.quantile(slabs, CORE_SLAB_QUANTILE, axis=0)
    footprint = footprint >= CORE_FRACTION * np.median(footprint[footprint > 0])
    components = label(footprint)
    sizes = np.bincount(components.ravel())[1:]
    parts = np.isin(components, 1 + np.flatnonzero(sizes >= CORE_MIN_PART * sizes.max()))
    y_start, y_stop, x_start, x_stop = largest_rectangle(convex_hull_image(parts))
    y_start, x_start = y_start + (y_start > 0), x_start + (x_start > 0)
    y_stop, x_stop = y_stop - (y_stop < footprint.shape[0]), x_stop - (x_stop < footprint.shape[1])
    box = [slice(region[0].start + int(z_start), region[0].start + int(z_stop))]
    for sl, start, stop in zip(region[1:], (y_start, x_start), (y_stop, x_stop)):
        box.append(slice(sl.start + int(start) * CORE_BLOCK, min(sl.stop, sl.start + int(stop) * CORE_BLOCK)))
    return tuple(box)


def object_extent(paths, z_range, region, find_blank, find_core=False, split="test"):
    """Find the bounding box of the objects in the region of a split and the blank raw sections.

    Args:
        paths: The loader arguments of the volume.
        z_range: The z range of the region, see `common.val_z_range`.
        region: The region of the split, a tuple of slices in stored coordinates.
        find_blank: Whether to search for raw sections with one value.
        find_core: Whether to return the largest box inside the labelled core instead, see `core_box`.
        split: The split, 'test' or 'val'.

    Returns:
        The bounding box as a tuple of slices in stored coordinates (None without objects), and the z positions of
        the blank sections.
    """
    starts = [sl.start for sl in region]
    shape = [sl.stop - sl.start for sl in region]
    slab_depth = max(1, SLAB_VOXELS // (shape[1] * shape[2]))
    has_objects = [np.zeros(size, dtype=bool) for size in shape]
    blank, fractions = [], []
    for z in range(0, shape[0], slab_depth):
        depth = min(slab_depth, shape[0] - z)
        raw, labels, _ = load_volume(
            *paths, crop_shape=(depth, shape[1], shape[2]), ensure_8bit=False, ensure_instances=False,
            z_range=z_range, split=split, crop_start=(starts[0] + z, starts[1], starts[2]), trim_z=False,
        )
        objects = labels != 0
        has_objects[0][z:z + depth] = objects.any(axis=(1, 2))
        has_objects[1] |= objects.any(axis=(0, 2))
        has_objects[2] |= objects.any(axis=(0, 1))
        if find_core:
            fractions.append(block_mean(objects, CORE_BLOCK))
        if find_blank:
            sections = raw.reshape(depth, -1)
            is_blank = sections.min(axis=1) == sections.max(axis=1)
            blank += [starts[0] + z + int(i) for i in np.flatnonzero(is_blank)]
    if not has_objects[0].any():
        return None, blank
    if find_core:
        return core_box(np.concatenate(fractions), region), blank
    box = []
    for start, axis in zip(starts, has_objects):
        positions = np.flatnonzero(axis)
        box.append(slice(start + int(positions[0]), start + int(positions[-1]) + 1))
    return tuple(box), blank


def z_runs(z_box, blank):
    """Split a z range at the blank sections. Without blank sections the range is one run of any depth."""
    in_box = sorted(z for z in blank if z_box.start <= z < z_box.stop)
    if not in_box:
        return [(z_box.start, z_box.stop)]
    edges = [z_box.start - 1, *in_box, z_box.stop]
    runs = [(before + 1, after) for before, after in zip(edges[:-1], edges[1:])]
    return [(start, stop) for start, stop in runs if stop - start >= MIN_RUN_DEPTH]


def split_axis(start, stop, n_tiles):
    """Split a range into equal tiles, as (start, size) pairs. The sizes differ by one voxel at most."""
    length = stop - start
    edges = [start + (i * length) // n_tiles for i in range(n_tiles + 1)]
    return [(first, last - first) for first, last in zip(edges[:-1], edges[1:])]


def place_tiles(box, blank):
    """The (start, shape) of the tiles of one volume."""
    in_plane = [
        split_axis(sl.start, sl.stop, math.ceil((sl.stop - sl.start) / size))
        for sl, size in zip(box[1:], CROP_SHAPE[1:])
    ]
    tiles = []
    for z_start, z_stop in z_runs(box[0], blank):
        n_tiles = max(1, int((z_stop - z_start) / CROP_SHAPE[0] + 0.5))
        for tile in itertools.product(split_axis(z_start, z_stop, n_tiles), *in_plane):
            tiles.append((tuple(start for start, _ in tile), tuple(size for _, size in tile)))
    return tiles


def has_seam(labels):
    """Whether a y or x plane of a label volume is a seam, see SEAM_DATASETS."""
    for axis in (1, 2):
        first, second = np.moveaxis(labels, axis, 0)[:-1], np.moveaxis(labels, axis, 0)[1:]
        labelled = (first != 0) & (second != 0)
        n_labelled = labelled.reshape(len(first), -1).sum(axis=1)
        n_changed = ((first != second) & labelled).reshape(len(first), -1).sum(axis=1)
        fractions = n_changed / np.maximum(n_labelled, 1)
        for plane in range(SEAM_NEIGHBORS, len(fractions) - SEAM_NEIGHBORS):
            near = np.r_[fractions[plane - SEAM_NEIGHBORS:plane], fractions[plane + 1:plane + 1 + SEAM_NEIGHBORS]]
            if fractions[plane] > max(SEAM_MIN_FRACTION, SEAM_RATIO * near.max() + SEAM_OFFSET):
                return True
    return False


def contrast_to_noise(raw, labels):
    """The contrast of the objects to the background, in units of the background noise.

    The contrast is the median of the objects minus the median of the background. The noise is the median absolute
    deviation of the background, scaled by 1.4826 to the standard deviation of a normal distribution. Both are
    robust to the few bright or saturated voxels. A tile without background or without noise gets infinity.
    """
    background, objects = raw[labels == 0], raw[labels != 0]
    if background.size == 0 or objects.size == 0:
        return float("inf")
    center = np.median(background)
    noise = 1.4826 * float(np.median(np.abs(background - center)))
    return float("inf") if noise == 0 else float((np.median(objects) - center) / noise)


def check_tile(paths, z_range, start, shape, find_blank, split, find_seam=False, find_contrast=False):
    """Load a tile as the evaluation does.

    Return its object count, its scored depth, if it has a blank section, for each object its size and if a
    face of the tile cuts it, if the tile has a label seam (only searched with 'find_seam') and its contrast to
    noise (only measured with 'find_contrast', else None).
    """
    raw, labels, _ = load_evaluation_sample_3d(
        *paths, crop_shape=shape, z_range=z_range, split=split, crop_start=start
    )
    sections = raw.reshape(len(raw), -1)
    has_blank = bool(find_blank and (sections.min(axis=1) == sections.max(axis=1)).any())
    ids, sizes = object_sizes(labels)
    contrast = contrast_to_noise(raw, labels) if find_contrast else None
    return (
        len(ids), len(raw), has_blank, sizes, np.isin(ids, cut_objects(labels)), find_seam and has_seam(labels),
        contrast,
    )


def keep_scored(tiles, objects, min_scored):
    """Keep the tiles with at least 'min_scored' objects that are no slivers.

    A sliver is cut by a face of its tile and smaller than SLIVER_FRACTION of the median object of the kept tiles,
    like in the scoring (`common.find_slivers`). The median changes with the kept tiles, so the step repeats until
    no tile is left out.
    """
    kept = list(tiles)
    while kept:
        bound = SLIVER_FRACTION * float(np.median(np.concatenate([objects[tile[1:3]][0] for tile in kept])))
        scored = [
            tile for tile in kept
            if (~(objects[tile[1:3]][1] & (objects[tile[1:3]][0] < bound))).sum() >= min_scored
        ]
        if len(scored) == len(kept):
            break
        kept = scored
    return kept


def overlap(start, shape, other_start, other_shape):
    """Whether two boxes share a voxel."""
    return all(a < b + n and b < a + m for a, m, b, n in zip(start, shape, other_start, other_shape))


def other_split_boxes(dataset_name, data_root, split):
    """The crops of the other split per raw path, as (start, shape) pairs inside the region of that split."""
    other = "val" if split == "test" else "test"
    pinned = {"test": EVAL_CROPS, "val": TUNING_CROPS}[other]
    if dataset_name not in pinned:
        return {}
    raw_paths, label_paths, _, label_key = get_data_paths(dataset_name, data_root, split=other)
    crops, boxes = pinned[dataset_name][1], {}
    for raw_path, label_path in sorted_path_pairs(raw_paths, label_paths):
        if os.path.basename(raw_path) not in crops:
            continue
        _, region = volume_region(dataset_name, raw_path, label_path, label_key, other)
        boxes[raw_path] = [
            (start, tuple(min(size, sl.stop - first) for first, size, sl in zip(start, shape, region)))
            for start, shape in crops[os.path.basename(raw_path)]
        ]
    return boxes


def check_crops(dataset_name, data_root, split, volumes, kept):
    """Stop if a crop leaves its region, or shares a voxel with another crop or with a crop of the other split."""
    regions = {name: (paths[0], region) for name, paths, _, region in volumes}
    other = other_split_boxes(dataset_name, data_root, split)
    for i, (_, name, start, shape) in enumerate(kept):
        raw_path, region = regions[name]
        if any(a < sl.start or a + n > sl.stop for a, n, sl in zip(start, shape, region)):
            raise RuntimeError(f"The crop {start} of '{dataset_name}' ({name}) leaves its {split} region.")
        same = [(tile[2], tile[3]) for tile in kept[i + 1:] if tile[1] == name]
        if any(overlap(start, shape, *box) for box in [*same, *other.get(raw_path, [])]):
            raise RuntimeError(f"The crop {start} of '{dataset_name}' ({name}) overlaps another crop.")


def keep_most_objects(tiles, max_tiles):
    """Keep the tiles with the most objects. A tile is (object count, volume, start, shape)."""
    return sorted(tiles, key=lambda tile: (-tile[0], tile[1], tile[2]))[:max_tiles]


def keep_per_dataset(tiles, max_tiles):
    """Keep up to 'max_tiles' tiles of a dataset, the ones with the most objects of each volume.

    Every volume gets a share of 'max_tiles' in proportion to its tiles, and at least one tile.
    """
    groups = {}
    for tile in tiles:
        groups.setdefault(tile[1], []).append(tile)
    if len(tiles) <= max_tiles:
        return tiles
    if len(groups) > max_tiles:
        raise ValueError(f"{len(groups)} volumes do not fit into {max_tiles} tiles.")
    # One tile per volume, the rest by the largest remainder of the proportional share.
    spare = max_tiles - len(groups)
    shares = {volume: spare * (len(group) - 1) / (len(tiles) - len(groups)) for volume, group in groups.items()}
    counts = {volume: 1 + int(share) for volume, share in shares.items()}
    by_remainder = sorted(groups, key=lambda volume: (int(shares[volume]) - shares[volume], volume))
    for volume in by_remainder[:max_tiles - sum(counts.values())]:
        counts[volume] += 1
    return [tile for volume, group in groups.items() for tile in keep_most_objects(group, counts[volume])]


def keep_spread(tiles, max_tiles):
    """Keep up to 'max_tiles' tiles that hold few to many objects like all tiles do, see `spread_tiles`.

    If there are more volumes than 'max_tiles', the volumes at evenly spaced ranks of their names are taken.
    """
    volumes = sorted({tile[1] for tile in tiles})
    if len(volumes) > max_tiles:
        volumes = [volumes[int((i + 0.5) * len(volumes) / max_tiles)] for i in range(max_tiles)]
    by_place = {(tile[1], tile[2]): tile for tile in tiles if tile[1] in volumes}
    candidates = [(tile[0], tile[1], tile[2]) for tile in by_place.values()]
    return [by_place[place] for place in spread_tiles(candidates, max_tiles, min_count_fraction=0)]


def select_tiles(dataset_name, split, group, volumes, tiles):
    """Apply the limit of a dataset to its tiles. 'group' is the panel for 'test' and the model family for 'val'."""
    if split == "val":
        max_tiles = MAX_TUNING_CROPS[group]
        if group == "cells" and data_type(dataset_name) == "3d":
            return keep_spread(tiles, max_tiles)
        return keep_per_dataset(tiles, max_tiles)
    if group in MAX_CROPS_PER_VOLUME:
        return [
            tile for name, *_ in volumes
            for tile in keep_most_objects([t for t in tiles if t[1] == name], MAX_CROPS_PER_VOLUME[group])
        ]
    if group in MAX_CROPS_PER_DATASET:
        return keep_per_dataset(tiles, MAX_CROPS_PER_DATASET[group])
    return tiles


def place_crops(dataset_name, split, group, data_root, pool):
    """The crops of one dataset and split, as an entry of eval_crops.json or tuning_crops.json."""
    find_blank = dataset_name not in DATASETS_3D_LM
    find_core = data_type(dataset_name) == "dense"
    find_seam = dataset_name in SEAM_DATASETS
    min_contrast = MIN_CONTRAST_TO_NOISE.get(dataset_name)
    left_out = TUNING_VOLUMES_LEFT_OUT.get(dataset_name, ()) if split == "val" else ()
    volumes = split_volumes(dataset_name, data_root, split)
    jobs, blank_sections, n_short_runs, cores = [], {}, 0, {}
    for name, paths, z_range, region in volumes:
        if name in left_out:
            continue
        box, blank = object_extent(paths, z_range, region, find_blank, find_core, split)
        if box is None:
            continue
        if find_core:
            cores[name] = [[sl.start, sl.stop] for sl in box]
        in_box = [z for z in blank if box[0].start <= z < box[0].stop]
        if in_box:
            blank_sections[name] = in_box
            n_short_runs += len(in_box) + 1 - len(z_runs(box[0], blank))
        for start, shape in place_tiles(box, blank):
            job = pool.submit(
                check_tile, paths, z_range, start, shape, find_blank, split, find_seam, min_contrast is not None
            )
            jobs.append((name, start, shape, job))
    tiles, depths, objects, n_empty, n_blank, n_thin, n_seam = [], {}, {}, 0, 0, 0, 0
    low_contrast = []
    for name, start, shape, job in jobs:
        n_objects, depth, has_blank, sizes, is_cut, seam, contrast = job.result()
        if n_objects == 0:
            n_empty += 1
        elif has_blank:
            n_blank += 1
        elif depth < min(MIN_RUN_DEPTH, shape[0]):
            n_thin += 1
        elif seam:
            n_seam += 1
        elif min_contrast is not None and contrast < min_contrast:
            low_contrast.append(name)
        else:
            tiles.append((n_objects, name, start, shape))
            depths[(name, start)] = depth
            objects[(name, start)] = (sizes, is_cut)
    if not tiles:
        raise RuntimeError(f"No tile of '{dataset_name}' holds objects.")
    floor = TEST_CROP_MIN_COUNT_FRACTION * float(np.median([tile[0] for tile in tiles]))
    counted = [tile for tile in tiles if tile[0] >= floor]
    n_counted, min_scored = len(counted), MIN_SCORED_OBJECTS.get(dataset_name)
    if min_scored is not None:
        counted = keep_scored(counted, objects, min_scored)
        if not counted:
            raise RuntimeError(f"No tile of '{dataset_name}' holds {min_scored} scored objects.")
    kept = select_tiles(dataset_name, split, group, volumes, counted)
    starts, shapes = {name: [] for name, *_ in volumes}, {}
    for _, name, start, shape in sorted(kept, key=lambda tile: (tile[1], tile[2])):
        starts[name].append(list(start))
        shapes.setdefault(name, []).append(list(shape))
    check_crops(dataset_name, data_root, split, volumes, kept)
    counts, scored = [tile[0] for tile in kept], [depths[(tile[1], tile[2])] for tile in kept]
    note = (
        f"{len(kept)} of {len(jobs)} tiles are kept, with {min(scored)}-{max(scored)} scored slices and "
        f"{min(counts)}-{max(counts)} objects. Left out: {n_empty} without objects, {n_blank} with a blank section, "
        f"{n_thin} with objects in fewer than {MIN_RUN_DEPTH} slices, {len(tiles) - n_counted} below {floor:.1f} "
        f"objects, {len(counted) - len(kept)} over the limit."
    )
    if min_scored is not None:
        note = f"{note[:-1]}, {n_counted - len(counted)} with fewer than {min_scored} scored objects."
    if find_seam:
        note = f"{note[:-1]}, {n_seam} with a label seam."
    if min_contrast is not None:
        volumes_left_out = sorted({name.split("_image_")[0] for name in low_contrast})
        note = (
            f"{note[:-1]}, {len(low_contrast)} with a contrast to noise below {min_contrast} "
            f"(volumes {', '.join(volumes_left_out)})."
        )
    if cores:
        note += f" Labelled core (z, y, x ranges): {json.dumps(cores)}."
    if blank_sections:
        note += f" Blank sections: {json.dumps(blank_sections)}; {n_short_runs} runs between them are too short."
    if left_out:
        note += f" Volumes without crops: {json.dumps(list(left_out))}."
    print(f"{dataset_name}: {note}")
    return {"crop_shape": list(CROP_SHAPE), "crop_shapes": shapes, "note": note, "starts": starts}


def tile_starts(region, crop_shape):
    """The starts of the tiles of a region, a tuple of slices.

    The tiles do not overlap, so the rest of an axis that is no multiple of the crop stays uncovered.
    """
    axes = []
    for sl, size in zip(region, crop_shape):
        axes.append([sl.start] if sl.stop - sl.start <= size else list(range(sl.start, sl.stop - size + 1, size)))
    return list(itertools.product(*axes))


def spread_tiles(tiles, max_tiles, min_count_fraction=TEST_CROP_MIN_COUNT_FRACTION):
    """Choose up to 'max_tiles' tiles as a sample of all tiles of a dataset.

    The tiles below 'min_count_fraction' of the median object count are left out, like for the test crops. Every
    volume gets a share of 'max_tiles' in proportion to its tiles, and at least one tile. Within a volume the tiles
    at evenly spaced ranks of the object count are taken, so that the chosen tiles hold few to many objects like
    all tiles do.

    Args:
        tiles: The (object count, volume, start) of every tile.
        max_tiles: The number of tiles to choose at most.
        min_count_fraction: The fraction of the median object count below which a tile is left out.

    Returns:
        The (volume, start) of the chosen tiles.
    """
    floor = min_count_fraction * np.median([n_objects for n_objects, _, _ in tiles])
    groups = {}
    for n_objects, volume, start in sorted(tiles, key=lambda tile: (tile[1], tile[0], tile[2])):
        if n_objects >= floor:
            groups.setdefault(volume, []).append(start)
    n_tiles = sum(len(starts) for starts in groups.values())
    if n_tiles <= max_tiles:
        return [(volume, start) for volume, starts in groups.items() for start in starts]
    if len(groups) > max_tiles:
        raise ValueError(f"{len(groups)} volumes do not fit into {max_tiles} tiles.")
    # One tile per volume, the rest by the largest remainder of the proportional share.
    spare = max_tiles - len(groups)
    shares = {volume: spare * (len(starts) - 1) / (n_tiles - len(groups)) for volume, starts in groups.items()}
    counts = {volume: 1 + int(share) for volume, share in shares.items()}
    by_remainder = sorted(groups, key=lambda volume: (int(shares[volume]) - shares[volume], volume))
    for volume in by_remainder[:max_tiles - sum(counts.values())]:
        counts[volume] += 1
    chosen = []
    for volume, starts in groups.items():
        ranks = [int((i + 0.5) * len(starts) / counts[volume]) for i in range(counts[volume])]
        chosen += [(volume, starts[rank]) for rank in ranks]
    return chosen


def tile_regions(dataset_name, data_root):
    """The (sample name, loader arguments, tuning region) of every 2d tuning sample of a dataset, in loader order."""
    raw_paths, label_paths, raw_key, label_key = get_data_paths(dataset_name, data_root, split="val")
    regions = []
    for raw_path, label_path in sorted_path_pairs(raw_paths, label_paths):
        paths = (raw_path, label_path, raw_key, label_key, dataset_name)
        image, _ = load_evaluation_sample_2d(*paths)
        regions.append((os.path.basename(raw_path), paths, tuple(slice(0, size) for size in image.shape[:2])))
    names = [name for name, *_ in regions]
    if len(set(names)) != len(names):
        raise RuntimeError(f"The tuning samples of '{dataset_name}' share file names, which name their crops.")
    return regions


def count_tile_objects(paths, start):
    _, labels = load_evaluation_sample_2d(*paths, crop_start=start, crop_shape=TUNING_CROP_2D)
    return len(np.setdiff1d(np.unique(labels), [0]))


def place_tuning_crops(dataset_name, data_root):
    """The tuning crops of one 2d dataset, as an entry of tuning_crops.json."""
    regions = tile_regions(dataset_name, data_root)
    per_sample = math.ceil(MAX_TUNING_CROPS_2D / len(regions))
    tiles = []
    for name, paths, region in regions:
        sample_tiles = [
            (n_objects, name, start) for start in tile_starts(region, TUNING_CROP_2D)
            if (n_objects := count_tile_objects(paths, start)) > 0
        ]
        tiles += sorted(sample_tiles, key=lambda tile: (-tile[0], tile[2]))[:per_sample]
    kept = sorted(tiles, key=lambda tile: (-tile[0], tile[1], tile[2]))[:MAX_TUNING_CROPS_2D]
    starts = {name: [] for name, *_ in regions}
    for _, name, start in sorted(kept, key=lambda tile: (tile[1], tile[2])):
        starts[name].append(list(start))
    counts = [n for n, _, _ in kept]
    note = f"{len(kept)} crops of {len(regions)} samples, holding {min(counts)}-{max(counts)} objects."
    print(f"{dataset_name}: {note}")
    return {"crop_shape": list(TUNING_CROP_2D), "note": note, "starts": starts}


def update_json(path, update):
    """Apply 'update' to the content of a JSON file and replace the file in one step."""
    with open(path) as f:
        content = json.load(f)
    update(content)
    tmp_path = f"{path}.tmp{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(content, f, indent=1)
        f.write("\n")
    os.replace(tmp_path, path)


def write_tuning_crops(placed):
    """Add the placed crops to tuning_crops.json and to the crops this process loads with."""
    update_json(CROPS_PATHS["val"], lambda crops: crops["datasets"].update(placed))
    TUNING_CROPS.update(_read_crops(CROPS_PATHS["val"].name))


def measure_sliver_size(dataset_name, data_root, split):
    """The size bound of the slivers of one dataset and split, as an entry of sliver_sizes.json.

    Returns None for a split without objects, which is not scored.
    """
    if split == "val":  # The crops of the search, see `parameter_search.tune_parameters`.
        samples = load_data(
            dataset_name, data_root, 3, split="val", crop_shape=PIPELINE_CROP_3D,
            z_range=VAL_Z_RANGE.get(dataset_name),
        )
    else:
        samples = load_data(dataset_name, data_root, 3)
    sizes, is_cut, n_crops = [], [], 0
    for _, labels, _ in samples:
        ids, crop_sizes = object_sizes(labels)
        sizes.append(crop_sizes)
        is_cut.append(np.isin(ids, cut_objects(labels)))
        n_crops += 1
    sizes = np.concatenate(sizes) if sizes else np.array([])
    if sizes.size == 0:
        return None
    median = float(np.median(sizes))
    min_size = round(SLIVER_FRACTION * median, 1)
    return {
        "min_size": min_size, "median_size": median, "n_objects": int(sizes.size),
        "n_slivers": int((np.concatenate(is_cut) & (sizes < min_size)).sum()), "n_crops": n_crops,
    }


def write_sliver_sizes(datasets, data_root, pool, dry=False):
    """Measure the size bound of the slivers of the datasets, for every split they have, and add it to the file."""
    tasks = [
        (name, split) for name in datasets for split in ("test", "val") if split == "test" or has_val_split(name)
    ]
    jobs = {task: pool.submit(measure_sliver_size, task[0], data_root, task[1]) for task in tasks}
    measured = {}
    for (name, split), job in jobs.items():
        entry = job.result()
        if entry is None:
            print(f"{name} {split}: no object, so no size.", flush=True)
            continue
        measured.setdefault(name, {})[split] = entry
        print(
            f"{name} {split}: min_size {entry['min_size']} (median {entry['median_size']:.0f}), "
            f"{entry['n_slivers']} of {entry['n_objects']} objects in {entry['n_crops']} crops are slivers",
            flush=True,
        )
    if dry:
        return measured

    def update(stored):
        stored["rule"] = SLIVER_RULE.format(fraction=SLIVER_FRACTION)
        stored["datasets"] = dict(sorted({**stored["datasets"], **measured}.items()))

    update_json(SLIVER_SIZES_PATH, update)
    SLIVER_SIZES.update(measured)
    print(f"Written to {SLIVER_SIZES_PATH}")
    return measured


def mock_slice_labels(labels, min_size):
    """The objects of a 2d label slice: the connected pieces of each id, without the ones below 'min_size' pixels."""
    components = label(labels)
    sizes = np.bincount(components.ravel())
    small = np.nonzero(sizes < min_size)[0]
    components[np.isin(components, small[small > 0])] = 0
    return label(components).astype("uint32")


def is_annotated(labels, valid_roi, is_dense):
    """Whether a slice is annotated everywhere, so that every object in it has a label."""
    if valid_roi is not None and not valid_roi.all():
        return False
    return not is_dense or (labels != 0).mean() >= MOCK_MIN_LABELLED


def write_mock_slices(dataset_name, data_root, split):
    """Write the mock 2d slices of one split of a 3d dataset, see the module docstring."""
    source = dataset_name[:-len("_2d")]
    crop = PIPELINE_CROP_3D if split == "val" else None
    z_range = VAL_Z_RANGE.get(source) if split == "val" else None
    volumes = list(load_data(source, data_root, 3, split=split, crop_shape=crop, z_range=z_range))
    min_size = GT_MIN_SIZE_2D.get(dataset_name, MIN_OBJECT_SIZE_2D)
    candidates = sorted(
        (
            (n_objects, volume_index, z)
            for volume_index, (_, labels, valid_roi) in enumerate(volumes) for z in range(labels.shape[0])
            if is_annotated(labels[z], None if valid_roi is None else valid_roi[z], source in DATASETS_DENSE)
            and (n_objects := int(mock_slice_labels(labels[z], min_size).max())) > 0
        ),
        key=lambda candidate: (-candidate[0], candidate[1], candidate[2]),
    )
    if not candidates:
        raise RuntimeError(f"No slice of the {split} crops of '{source}' is annotated everywhere and holds objects.")
    picked = []
    for _, volume_index, z in candidates:
        if all(v != volume_index or abs(z - pz) >= MOCK_MIN_Z_DISTANCE for v, pz in picked):
            picked.append((volume_index, z))
        if len(picked) == MOCK_SLICES:
            break
    out_dir = os.path.join(data_root, MOCK_2D_ROOTS[dataset_name], dataset_name)
    os.makedirs(out_dir, exist_ok=True)
    # The slices of an earlier run are removed, since this run can pick fewer.
    for path in glob(os.path.join(out_dir, f"{split}_*.h5")):
        os.remove(path)
    for index, (volume_index, z) in enumerate(sorted(picked)):
        raw, labels, _ = volumes[volume_index]
        path = os.path.join(out_dir, f"{split}_{index:02d}.h5")
        with h5py.File(f"{path}.tmp", "w") as f:
            f.create_dataset("raw", data=np.clip(raw[z], 0, 255).astype("uint8"), compression="gzip")
            f.create_dataset("labels", data=mock_slice_labels(labels[z], min_size), compression="gzip")
            f.attrs["source"] = f"{source} {split} volume {volume_index} z {z}"
        os.replace(f"{path}.tmp", path)
    print(f"{dataset_name} {split}: {len(picked)} slices from {len(volumes)} crops.")


def cover_starts(length):
    """The starts of the fewest tiles that cover an axis, spread evenly, and the tile size."""
    size = CROP_SHAPE[1]
    if length <= size:
        return [0], length
    n_tiles = math.ceil(length / size)
    return [int(round(i * (length - size) / (n_tiles - 1))) for i in range(n_tiles)], size


def count_objects_2d(raw, labels, start, shape, min_size):
    """The number of objects in a tile, or None for a tile with a constant raw image."""
    window = tuple(slice(first, first + size) for first, size in zip(start, shape))
    patch = raw[window]
    if patch.min() == patch.max():
        return None
    return int(len(np.unique(drop_severed_objects(label(labels[window]).astype("uint32"), min_size))) - 1)


def place_test_crops_2d(dataset_name, data_root):
    """The test crops of one 2d dataset, as an entry of eval_crops.json.

    The crops cover each test image with the fewest 512 x 512 tiles, spread evenly, so neighbors overlap by a few
    pixels. An image axis below 512 pixels is one tile. Tiles with a constant raw image or with fewer than 20 % of
    the median object count of the dataset are left out. At most 16 tiles per image stay, the ones with the most
    objects.
    """
    raw_paths, label_paths, raw_key, label_key = get_data_paths(dataset_name, data_root, split="test")[:4]
    min_size = GT_MIN_SIZE_2D.get(dataset_name, 0)
    counts, shapes = {}, {}
    for raw_path, label_path in zip(raw_paths, label_paths):
        raw, labels = read_2d(raw_path, raw_key), read_2d(label_path, label_key)
        if raw.ndim == 3:
            raw = raw.mean(axis=-1)
        (ys, height), (xs, width) = cover_starts(raw.shape[0]), cover_starts(raw.shape[1])
        name = os.path.basename(raw_path)
        shapes[name] = [height, width]
        counts[name] = {
            (y, x): count_objects_2d(raw, labels, (y, x), (height, width), min_size) for y in ys for x in xs
        }
    with_objects = [n for tiles in counts.values() for n in tiles.values() if n]
    floor = TEST_CROP_MIN_COUNT_FRACTION * float(np.median(with_objects))
    full_tile = list(CROP_SHAPE[1:])
    starts, crop_shapes, kept, n_tiles = {}, {}, [], 0
    for name, tiles in counts.items():
        n_tiles += len(tiles)
        passing = sorted(((n, start) for start, n in tiles.items() if n and n >= floor), key=lambda tile: -tile[0])
        passing = passing[:MAX_CROPS_PER_IMAGE_2D]
        if not passing:
            continue
        starts[name] = [list(start) for _, start in sorted(passing, key=lambda tile: tile[1])]
        if shapes[name] != full_tile:
            crop_shapes[name] = [shapes[name]] * len(passing)
        kept.extend(n for n, _ in passing)
    note = (
        "512 x 512 tiles that cover each test image, spread evenly with a small overlap; an image axis below 512 px "
        f"is one tile. {len(kept)} of {n_tiles} tiles are kept (at most {MAX_CROPS_PER_IMAGE_2D} per image, the "
        f"ones with the most objects), holding {min(kept)}-{max(kept)} mitochondria."
    )
    print(f"{dataset_name}: {note}")
    entry = {"crop_shape": full_tile, "note": note, "starts": starts}
    if crop_shapes:
        entry["crop_shapes"] = crop_shapes
    return entry


def dump_crops(content, level=0):
    """JSON in the layout of eval_crops.json: one space per level, number lists on one line."""
    pad, inner = " " * level, " " * (level + 1)
    if isinstance(content, dict):
        items = [f"{inner}{json.dumps(key)}: {dump_crops(value, level + 1)}" for key, value in content.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(content, list):
        if all(not isinstance(item, (list, dict)) for item in content):
            return json.dumps(content)
        return "[\n" + ",\n".join(inner + dump_crops(item, level + 1) for item in content) + "\n" + pad + "]"
    return json.dumps(content)


def write_entry(path, split, dataset_name, entry):
    """Add the crops of a dataset to the JSON file and replace the file in one step. Each file keeps its layout."""
    content = {"datasets": {}}
    if os.path.exists(path):
        with open(path) as f:
            content = json.load(f)
    content["datasets"][dataset_name] = entry
    rules = {key: value for key, value in content.items() if key != "datasets"}
    rule = {"test": {"rule_main_figures_3d": RULE}, "val": {"rule_3d": TUNING_RULE}}[split]
    content = {**rules, **rule, "datasets": content["datasets"]}
    tmp_path = f"{path}.tmp{os.getpid()}"
    with open(tmp_path, "w") as f:
        f.write((dump_crops(content) if split == "test" else json.dumps(content, indent=1)) + "\n")
    os.replace(tmp_path, path)


def run_instance_labels(args, parser, pool):
    """Write the instance labels of the datasets with semantic 3d labels, for both splits."""
    unknown = sorted(set(args.datasets or []) - set(NECK_WATERSHED_DATASETS))
    if unknown:
        parser.error(f"These datasets get no instance labels: {unknown}.")
    for dataset_name in args.datasets or NECK_WATERSHED_DATASETS:
        write_instance_labels(dataset_name, args.input_path, pool)


def run_downscale(args, parser, pool):
    """Write the shrunk copies of the datasets with large objects."""
    if set(XY_DOWNSCALE) != set(DOWNSCALED_DATASETS):
        raise RuntimeError("XY_DOWNSCALE and common.DOWNSCALED_DATASETS name different datasets.")
    unknown = sorted(set(args.datasets or []) - set(XY_DOWNSCALE))
    if unknown:
        parser.error(f"These datasets are not shrunk: {unknown}.")
    for dataset_name in args.datasets or XY_DOWNSCALE:
        write_downscaled(dataset_name, args.input_path)


def run_mock_2d(args, parser, pool):
    """Write the mock 2d slices of the 3d volumes: tuning slices, and test slices for the nucleus sets."""
    unknown = sorted(set(args.datasets or []) - set(MOCK_2D_ROOTS))
    if unknown:
        parser.error(f"These datasets have no mock 2d slices: {unknown}.")
    datasets = args.datasets or list(MOCK_2D_ROOTS)
    splits = {name: ("val",) if name in DATASETS_2D_TUNING_ONLY else ("val", "test") for name in datasets}
    jobs = [pool.submit(write_mock_slices, name, args.input_path, split) for name in datasets for split in splits[name]]
    for job in jobs:
        job.result()


def run_tuning_crops_2d(args, parser, pool):
    """Place the 2d tuning crops."""
    unknown = sorted(set(args.datasets or []) - set(TUNING_CROP_DATASETS_2D))
    if unknown:
        parser.error(f"These datasets have no 2d tuning crops: {unknown}.")
    placed = {name: place_tuning_crops(name, args.input_path) for name in args.datasets or TUNING_CROP_DATASETS_2D}
    if not args.dry:
        write_tuning_crops(placed)


def run_sliver_sizes(args, parser, pool):
    """Measure the size bound of the slivers on the crops that are placed."""
    unknown = sorted(set(args.datasets or []) - set(SLIVER_DATASETS))
    if unknown:
        parser.error(f"These datasets have no slivers: {unknown}.")
    write_sliver_sizes(args.datasets or sorted(SLIVER_DATASETS), args.input_path, pool, args.dry)


def run_crops(args, parser, pool, groups):
    """Place the 3d crops of a split, and the 2d test crops of the datasets that are named."""
    group = groups[args.split]
    datasets = args.datasets or list(group)
    unknown = [name for name in datasets if name not in group and not (args.split == "test" and name in DATASETS_2D)]
    if unknown:
        parser.error(f"These datasets have no {args.split} crops: {unknown}.")
    output = args.output or str(CROPS_PATHS[args.split])
    for dataset_name in datasets:
        if dataset_name in DATASETS_2D:
            entry = place_test_crops_2d(dataset_name, args.input_path)
        else:
            entry = place_crops(dataset_name, args.split, group[dataset_name], args.input_path, pool)
        if not args.dry:
            write_entry(output, args.split, dataset_name, entry)


def main():
    groups = {"test": main_figure_datasets(), "val": tuning_datasets()}
    steps = {
        "downscale": (run_downscale, "Write the shrunk copies of the datasets with large objects."),
        "instance_labels": (run_instance_labels, "Write the instance labels of the semantic 3d labels (both splits)."),
        "mock_2d": (run_mock_2d, "Write the mock 2d slices of the 3d nucleus, mitochondria and neurite sets."),
        "tuning_crops_2d": (run_tuning_crops_2d, "Place the 2d tuning crops."),
        "sliver_sizes": (run_sliver_sizes, "Measure the size bound of the slivers (sliver_sizes.json)."),
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=list(groups), help="The test or the tuning crops (3d).")
    parser.add_argument("-d", "--datasets", nargs="+", default=None, help="Default: all datasets of the step.")
    parser.add_argument("-i", "--input_path", default=DATA_ROOT, help="The root the data lives in.")
    parser.add_argument("-o", "--output", default=None, help="The JSON file of the 3d crops. Default: of the split.")
    parser.add_argument("--n_workers", type=int, default=8, help="The processes of a step.")
    parser.add_argument("--dry", action="store_true", help="Print the crops or sizes and write nothing.")
    step = parser.add_mutually_exclusive_group()
    for name, (_, description) in steps.items():
        step.add_argument(f"--{name}", action="store_true", help=f"{description} No 3d crops are placed.")
    args = parser.parse_args()
    chosen = [name for name in steps if getattr(args, name)]
    if args.mock_2d and args.dry:
        parser.error("--mock_2d has no dry run.")
    with futures.ProcessPoolExecutor(args.n_workers) as pool:
        if chosen:
            steps[chosen[0]][0](args, parser, pool)
        else:
            run_crops(args, parser, pool, groups)


if __name__ == "__main__":
    main()
