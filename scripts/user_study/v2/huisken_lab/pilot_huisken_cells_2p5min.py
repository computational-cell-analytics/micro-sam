"""Pilot for the cell segmentation of the 2.5 min time-lapse, on the time points TL50, TL250, TL275 and TL475.

The baselines are the Hiera-U cells of 'segment_huisken_timelapse_2p5min.py' on the membrane channel and on both
channels. The pilot applies the candidate improvements and writes one segmentation per variant and time point to
'<OUTPUT_DIR>/cells_pilot/<variant>/TL<t>.tif' (full frames, as the baselines). Everything is computed on the central
768 px of the frames (CROP), which hold the embryo in all time points. Nuclei are always the post-processed Hiera-U
nuclei.

Stages (each skips the outputs that exist):
- predict: the Hiera-U AIS for the model inputs in INPUTS (single in-plane tile, normalization, z upsampling, ridge
  filter). Saves the segmentation and the raw predictions, which 'seeded' and 'hybrid' reuse.
- seeded: the seeded watershed with one seed per nucleus on the predictions ('ws_<input>'), and on the smoothed
  membrane channel within the embryo mask ('ws_raw').
- merge: joins the cells of a seeded watershed that have no membrane between them ('<variant>_merge'), for dividing
  and multi-nucleated cells and split nuclei.
- cut: removes the thin parts of the cells that leak along the outside of the embryo ('<variant>_cut').
- hybrid: the AIS cells, corrected with the nuclei ('hybrid_<input>', 'hybrid_<input>_clean').
- prompts: one cell per nucleus from point prompts with the SAM2 video predictor ('prompt_pos', 'prompt_neg').
- combine: the cells of 'hybrid', extended into the free part of the embryo by the prompt masks ('combined_<input>').
- apg: the recipe of the 3-6 hpf data, APG with 'hvit_l_cells' on the z-upsampled volume ('apg_l_z2').
- score: 'summary.tsv' and the per-nucleus comparison of the variants.
- figures: 'figures/overview_TL<t>.png', sections of a selection of variants.

The variant chosen from the pilot is 'ws_mix_mem_crop_emb_merge_cut'. 'segment_huisken_timelapse_2p5min.py' applies it
to all time points, as the run 'cells_nucleus_watershed_cut_hiera_u_hvit_t' ('segment_cells').

Usage:
    python pilot_huisken_cells_2p5min.py predict -t 50 --variants mem_crop both_crop
    python pilot_huisken_cells_2p5min.py seeded
    python pilot_huisken_cells_2p5min.py score
"""

import os
import json
import time
import argparse

# Without expandable segments, the Hiera-U blocks of 14 slices do not fit into 10 GB of GPU memory (fragmentation).
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import tifffile  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

import segment_huisken_timelapse_2p5min as base  # noqa: E402

PILOT_DIR = os.path.join(base.OUTPUT_DIR, "cells_pilot")
TIMEPOINTS = (50, 250, 275, 475)
NUCLEI_RUN = "nuclei_hiera_u_hvit_t"
BASELINES = {"base_membrane": "cells_membrane_hiera_u_hvit_t", "base_both": "cells_both_hiera_u_hvit_t"}
# The embryo spans y 307-728, x 292-720 in all time points: the central 768 px are one default tile with its halo.
CROP = (slice(None), slice(128, 896), slice(128, 896))
FRAME_SHAPE = (96, 1024, 1024)
N_THREADS = 4
FORCE = False  # Set by '--force': recompute the outputs that exist.

# The model inputs of the Hiera-U AIS. All but 'mem_tiled' are a single in-plane tile, the central 768 px.
# 'membrane_percentiles': the membrane is normalized with these percentiles of the volume instead of the 2nd / 98th
# percentile of every z-slice. The nucleus channel of 'both' always has the volume percentiles of the nuclei run.
# 'z_scale': linear upsampling in z before the model, the choice for the 3-6 hpf data.
# 'ridge' / 'clahe': the ridge filter and contrast enhancement of the static membrane volume of the earlier data.
# 'mem_tiled' is the baseline (default tiling of the full frame) and only checks the pilot against it.
INPUTS = {
    "mem_crop": {"channels": "membrane"},
    "mem_norm_crop": {"channels": "membrane", "membrane_percentiles": (2, 99.8)},
    "both_crop": {"channels": "both"},
    "mem_crop_z2": {"channels": "membrane", "z_scale": 2},
    "both_crop_z2": {"channels": "both", "z_scale": 2},
    "mem_crop_ridge": {"channels": "membrane", "ridge": 0.5, "clahe": 0.02},
    "mem_tiled": {"channels": "membrane", "crop": False},
}
NUCLEUS_PERCENTILES = base.HIERA_U_SETTINGS["nuclei"]["norm_percentiles"]
RIDGE_SIGMAS = (1, 2)
CLEAR_MEMBRANE_SIGMAS, CLEAR_MEMBRANE_MIN_SIZE = (2, 3), 60
EMBRYO_MASK_SIGMA = (1, 8, 8)


#
# Paths and data
#


def variant_path(variant, t):
    if variant in BASELINES:
        return base.output_path(BASELINES[variant], t)
    return os.path.join(PILOT_DIR, variant, f"TL{t}.tif")


def prediction_path(name, t):
    return os.path.join(PILOT_DIR, "predictions", name, f"TL{t}.npy")


def cache_path(name, t):
    return os.path.join(PILOT_DIR, "cache", f"TL{t}_{name}.npy")


def load_variant(variant, t):
    """The segmentation of a variant in the crop."""
    return tifffile.imread(variant_path(variant, t))[CROP]


def save_variant(variant, t, segmentation, info=None):
    """Write the segmentation of the crop as a full frame, and its info next to it."""
    out = variant_path(variant, t)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    full = np.zeros(FRAME_SHAPE, dtype="uint32")
    full[CROP] = segmentation
    if info is not None:
        with open(out.replace(".tif", ".json"), "w") as f:
            json.dump(info, f, indent=2)
    tifffile.imwrite(out + ".tmp", full, compression="zlib")
    os.replace(out + ".tmp", out)


def is_done(variant, t):
    """Whether the output of a variant exists; never with '--force'."""
    return os.path.exists(variant_path(variant, t)) and not FORCE


def load_nuclei(t):
    return tifffile.imread(base.final_path(NUCLEI_RUN, t))[CROP]


def load_membrane(t):
    return base.load_channel(t, base.MEMBRANE_CHANNEL)[CROP]


def cached(name, t, compute):
    """The array 'cache/TL<t>_<name>.npy', computed on the first call."""
    path = cache_path(name, t)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path + ".tmp.npy", compute())
        os.replace(path + ".tmp.npy", path)
    return np.load(path)


def z_indices(n_slices, z_scale):
    """The slices of the upsampled volume that lie on the slices of the volume, and the inverse.

    The linear upsampling ('ndimage.zoom', order 1) keeps the first and the last slice, so slice i of the volume is
    at i * (n_up - 1) / (n - 1) in the upsampled volume.
    """
    n_up = n_slices * z_scale
    down = np.round(np.arange(n_slices) * (n_up - 1) / (n_slices - 1)).astype("int64")
    up = np.round(np.arange(n_up) * (n_slices - 1) / (n_up - 1)).astype("int64")
    return down, up


def upsample_z(volume, z_scale):
    return ndimage.zoom(volume.astype("float32"), (z_scale, 1, 1), order=1)


def normalized_membrane(t):
    """The membrane channel of the crop, relative to its 2nd / 99.8th percentile."""
    def compute():
        membrane = load_membrane(t).astype("float32")
        lower, upper = np.percentile(membrane, (2, 99.8))
        return ((membrane - lower) / (upper - lower)).astype("float16")
    return cached("membrane", t, compute).astype("float32")


def bright_embryo(t):
    """The bright part of the embryo in the crop: the smoothed membrane channel above its Otsu threshold.

    The interior of the embryo, large cells with dim membranes, is not part of it.
    """
    def compute():
        from skimage.filters import threshold_otsu
        smoothed = ndimage.gaussian_filter(load_membrane(t).astype("float32"), EMBRYO_MASK_SIGMA)
        mask = smoothed > threshold_otsu(smoothed[:, ::4, ::4])
        mask = np.stack([ndimage.binary_fill_holes(z) for z in mask])
        return ndimage.binary_fill_holes(mask)
    return cached("embryo", t, compute)


def embryo_mask(t):
    """The embryo in the crop: the convex hull of its bright part in every z-slice, so with its dim interior."""
    def compute():
        from skimage.morphology import convex_hull_image
        return np.stack([convex_hull_image(z) if z.any() else z for z in bright_embryo(t)])
    return cached("embryo_hull", t, compute)


def ridge_filter(volume):
    """The ridge filter (Sato) of every z-slice, relative to its 0.1st / 99.9th percentile."""
    from skimage.filters import sato
    ridges = np.stack([sato(z, sigmas=RIDGE_SIGMAS, black_ridges=False) for z in volume]).astype("float32")
    lower, upper = np.percentile(ridges[:, ::2, ::2], (0.1, 99.9))
    return np.clip((ridges - lower) / (upper - lower), 0, 1)


def clear_membranes(t):
    """The clearly visible in-plane membranes of the crop, the reference of the outline measures in 'score'.

    A coarse ridge filter of every z-slice above its Otsu threshold within the embryo, without the small pieces.
    It is conservative: dim membranes and membranes parallel to the imaging plane are not part of it.
    """
    def compute():
        from skimage.filters import sato, threshold_otsu
        membrane, embryo = np.clip(normalized_membrane(t), 0, 1), bright_embryo(t)
        ridges = np.stack([sato(z, sigmas=CLEAR_MEMBRANE_SIGMAS, black_ridges=False) for z in membrane])
        clear = (ridges > threshold_otsu(ridges[embryo][::7])) & embryo
        for z in range(len(clear)):
            pieces, _ = ndimage.label(clear[z])
            clear[z] &= (np.bincount(pieces.ravel()) >= CLEAR_MEMBRANE_MIN_SIZE)[pieces]
        return clear
    return cached("clear_membranes", t, compute)


#
# Stage 'predict': the Hiera-U AIS for the model inputs
#


def enhance_membrane(membrane, ridge, clahe):
    """The ridge and contrast enhancement of the earlier data ('enhance' in 'explore_huisken_data.py')."""
    from skimage.exposure import equalize_adapthist
    volume = membrane.astype("float32")
    lower, upper = np.percentile(volume, (0.1, 99.9))
    volume = np.clip((volume - lower) / (upper - lower), 0, 1)
    volume = (1 - ridge) * volume + ridge * ridge_filter(volume)
    lower, upper = np.percentile(volume, (0.1, 99.9))
    volume = np.clip((volume - lower) / (upper - lower), 0, 1).astype("float32")
    return np.stack([equalize_adapthist(z, clip_limit=clahe) for z in volume]).astype("float32")


def channel_normalization(bounds):
    """The normalization of a tile (C, z, y, x): fixed bounds for a channel, or the library default if None."""
    from micro_sam.v2.normalization import normalize_raw

    def normalize(tile):
        normalized = np.empty(tile.shape, dtype="float32")
        for channel, bound in enumerate(bounds):
            if bound is None:  # The 2nd / 98th percentile of every z-slice of the tile.
                normalized[channel] = normalize_raw(tile[channel:channel + 1], axis=(-2, -1))[0]
            else:
                lower, upper = bound
                normalized[channel] = np.clip((tile[channel] - lower) / (upper - lower + 1e-7), 0, 1)
        return normalized

    return normalize


def model_input(t, settings):
    """The input volume of the model and its normalization (None for the library default) for the settings."""
    crop = CROP if settings.get("crop", True) else (slice(None),) * 3
    membrane_full = base.load_channel(t, base.MEMBRANE_CHANNEL)
    membrane = membrane_full[crop]
    bounds = [None]
    if "membrane_percentiles" in settings:
        bounds = [tuple(float(b) for b in np.percentile(membrane_full, settings["membrane_percentiles"]))]
    if "ridge" in settings:
        membrane = enhance_membrane(membrane, settings["ridge"], settings["clahe"])
    z_scale = settings.get("z_scale", 1)
    if z_scale > 1:
        membrane = upsample_z(membrane, z_scale)
    if settings["channels"] == "membrane":
        volume = membrane
    else:
        nuclei_full = base.load_channel(t, base.NUCLEUS_CHANNEL)
        bounds = bounds + [tuple(float(b) for b in np.percentile(nuclei_full, NUCLEUS_PERCENTILES)), None]
        nuclei = nuclei_full[crop]
        if z_scale > 1:
            nuclei = upsample_z(nuclei, z_scale)
        volume = np.stack([membrane, nuclei, np.zeros_like(membrane)], axis=-1)
    normalization = None if all(bound is None for bound in bounds) else channel_normalization(bounds)
    return volume, normalization, bounds


def run_predict(variants, timepoints):
    import torch
    from micro_sam.v2.instance_segmentation import get_unisam2_segmentation_generator

    todo = [(name, t) for t in timepoints for name in variants if not is_done(name, t)]
    if not todo:
        return
    network, params = base.load_hiera_u("cuda"), base.load_hiera_u_params()
    for name, t in todo:
        settings = INPUTS[name]
        start = time.time()
        volume, normalization, bounds = model_input(t, settings)
        if settings.get("crop", True):
            tile_shape, halo = (base.HIERA_U_Z_TILE, *volume.shape[1:3]), (base.HIERA_U_Z_HALO, 0, 0)
        else:
            tile_shape, halo = (base.HIERA_U_Z_TILE, 512, 512), (base.HIERA_U_Z_HALO, 128, 128)
        # Always the tiled segmenter: the other one ignores the tiling and uses z blocks of 4 + 2 * 2 slices.
        segmenter = get_unisam2_segmentation_generator(network, is_tiled=True, device="cuda")
        segmenter.initialize(volume, ndim=3, tile_shape=tile_shape, halo=halo, batch_size=None,
                             normalization=normalization)
        segmentation = segmenter.generate(mode="sparse", **params).astype("uint32")
        prediction = segmenter._prediction
        z_scale = settings.get("z_scale", 1)
        if z_scale > 1:
            segmentation = segmentation[z_indices(FRAME_SHAPE[0], z_scale)[0]]
        info = {"input": settings, "normalization_bounds": bounds, "tile_shape": tile_shape, "halo": halo,
                "n_objects": len(np.unique(segmentation)) - 1, "seconds": round(time.time() - start, 1)}
        if settings.get("crop", True):
            os.makedirs(os.path.dirname(prediction_path(name, t)), exist_ok=True)
            np.save(prediction_path(name, t), prediction.astype("float16"))
            save_variant(name, t, segmentation, info)
        else:  # The check against the baseline: already a full frame.
            os.makedirs(os.path.dirname(variant_path(name, t)), exist_ok=True)
            tifffile.imwrite(variant_path(name, t), segmentation, compression="zlib")
        print(f"predict {name} TL{t}: {info['n_objects']} objects in {info['seconds']} s, bounds {bounds}", flush=True)
        del segmenter, prediction
        torch.cuda.empty_cache()


def load_prediction(name, t):
    """The predictions (foreground, 3 distances, boundary) of a model input, at the z scale of the input."""
    return np.load(prediction_path(name, t)).astype("float32")


#
# Stage 'seeded': one cell per nucleus by a seeded watershed
#

# The variant: the model input whose predictions give the height map and the mask, and the weight of the smoothed
# membrane channel in the height map. The model does not predict the membranes that are parallel to the imaging
# plane, so with its height map alone one nucleus takes a whole stack of cells in z; the membrane channel shows
# these membranes. Without a model input ('ws_raw') the height map is the membrane channel within the embryo mask.
# The third entry adds the embryo mask to the foreground of the model ('_emb'): the foreground covers only about
# 60 % of the embryo, and a nucleus outside of it gets a cell of its own size. With 'surface' ('_surf') the embryo
# mask is cut back to the outer membrane first, see 'outside_surface'.
SEEDED = {
    "ws_mem_crop": ("mem_crop", 0.0, False), "ws_both_crop": ("both_crop", 0.0, False),
    "ws_mix_mem_crop": ("mem_crop", 2.0, False), "ws_mix_both_crop": ("both_crop", 2.0, False),
    "ws_mix_mem_crop_z2": ("mem_crop_z2", 2.0, False), "ws_mix_both_crop_z2": ("both_crop_z2", 2.0, False),
    "ws_mix_mem_crop_emb": ("mem_crop", 2.0, True), "ws_mix_mem_crop_z2_emb": ("mem_crop_z2", 2.0, True),
    "ws_mix_mem_crop_surf": ("mem_crop", 2.0, "surface"), "ws_mix_mem_crop_z2_surf": ("mem_crop_z2", 2.0, "surface"),
    "ws_raw": (None, 1.0, True),
}
MEMBRANE_SMOOTHING = (0, 2, 2)
# The embryo mask ends up to 20 px outside of the outer membrane. The cell that crosses this membrane first takes
# the whole gap between the membrane and the mask, a thin sheet around the embryo. 'outside_surface' removes the
# gap from the mask: only within 'max_depth' px below the surface of the mask (in-plane), and only where the gap
# ends within 'tolerance' px of a membrane ('surface_membranes'). The gap itself is not dark, it is the outer
# flank of the membrane, so a threshold on the intensity does not find it.
SURFACE = {"max_depth": 20, "tolerance": 3}


def to_input_z(volume, name):
    """Labels or a mask at the z scale of a model input (nearest slice)."""
    z_scale = INPUTS[name].get("z_scale", 1)
    return volume if z_scale == 1 else volume[z_indices(FRAME_SHAPE[0], z_scale)[1]]


def from_input_z(volume, name):
    """A volume at the z scale of a model input back at the slices of the data."""
    z_scale = INPUTS[name].get("z_scale", 1)
    return volume if z_scale == 1 else volume[..., z_indices(FRAME_SHAPE[0], z_scale)[0], :, :]


def model_heightmap(prediction, params):
    """The height map of the watershed in 'flow_instance_segmentation': foreground, distances and boundary."""
    from micro_sam.v2.postprocessing import watershed_heightmap
    heightmap = watershed_heightmap(prediction[0], prediction[1:4], params["foreground_weight"])
    heightmap += np.float32(params["boundary_weight"]) * np.clip(prediction[4], 0, 1)
    return np.ascontiguousarray(heightmap, dtype="float32")


def seeded_watershed(heightmap, seeds, mask):
    """The watershed from the seeds within the mask; the seeds are part of the mask. Unreached parts stay 0."""
    from bioimage_cpp.segmentation import watershed
    seeds = np.ascontiguousarray(seeds, dtype="uint32")
    return watershed(heightmap, markers=seeds, mask=np.ascontiguousarray(mask | (seeds > 0))).astype("uint32")


def smoothed_membrane(t):
    return ndimage.gaussian_filter(normalized_membrane(t), MEMBRANE_SMOOTHING)


def surface_membranes(t):
    """The membranes that can bound the embryo: the clear in-plane membranes and all bright membrane signal.

    The bright signal (smoothed membrane channel above its Otsu threshold within the embryo) adds the membranes
    that are oblique to the imaging plane, towards the top and the bottom of the embryo, which are too wide for
    the ridge filter of 'clear_membranes'.
    """
    from skimage.filters import threshold_otsu
    membrane = smoothed_membrane(t)
    return clear_membranes(t) | (membrane > threshold_otsu(membrane[embryo_mask(t)][::5]))


def outside_surface(heightmap, seeds, embryo, membranes, settings=SURFACE):
    """The part of the embryo mask that lies outside of the outer membrane of the embryo.

    A watershed with an additional seed for the background (everything outside of the embryo mask) floods the gap
    between the mask and the outer membrane from the outside. Where the outer membrane is dim it also floods the
    cells behind it, so its result is only taken close to the surface of the mask and where it stops at a
    membrane; elsewhere the embryo mask stays as it is.

    Args:
        heightmap: The height map of the seeded watershed.
        seeds: The seeds of the cells (the nuclei).
        embryo: The embryo mask.
        membranes: The membranes that can bound the embryo ('surface_membranes').
        settings: The 'max_depth' and 'tolerance' in px, see SURFACE.

    Returns:
        The mask of the voxels to remove from the embryo mask.
    """
    background = int(seeds.max()) + 1
    with_background = np.where(embryo | (seeds > 0), seeds, background)
    flooded = seeded_watershed(heightmap, with_background, np.ones(embryo.shape, dtype="bool")) == background
    near_membrane = dilate_in_plane(membranes, settings["tolerance"])
    outside = np.zeros(embryo.shape, dtype="bool")
    for z in np.where(embryo.any(axis=(1, 2)))[0]:
        claimed = flooded[z] & embryo[z]
        if not claimed.any():
            continue
        depth = ndimage.distance_transform_edt(embryo[z])
        # The voxel where the flooded region ends, for every voxel of it: the closest voxel that is not flooded.
        _, (y, x) = ndimage.distance_transform_edt(flooded[z], return_indices=True)
        ends_at_surface = near_membrane[z][y, x] & (depth[y, x] < settings["max_depth"])
        outside[z] = claimed & (depth < settings["max_depth"]) & ends_at_surface
    return outside


def seeded_inputs(source, membrane_weight, with_embryo, t, params):
    """The height map and the mask of a seeded watershed, at the z scale of the model input 'source'."""
    if source is None:
        return np.ascontiguousarray(smoothed_membrane(t), dtype="float32"), embryo_mask(t)
    prediction = load_prediction(source, t)
    heightmap = model_heightmap(prediction, params)
    if membrane_weight:
        membrane, z_scale = smoothed_membrane(t), INPUTS[source].get("z_scale", 1)
        heightmap += np.float32(membrane_weight) * (upsample_z(membrane, z_scale) if z_scale > 1 else membrane)
    mask = prediction[0] > params["foreground_threshold"]
    if with_embryo:
        mask |= to_input_z(embryo_mask(t), source)
    return heightmap, mask


def run_seeded(variants, timepoints):
    params = base.load_hiera_u_params()
    for t in timepoints:
        nuclei = load_nuclei(t)
        for variant in variants:
            if is_done(variant, t):
                continue
            (source, membrane_weight, with_embryo), start = SEEDED[variant], time.time()
            heightmap, mask = seeded_inputs(source, membrane_weight, with_embryo, t, params)
            removed = 0
            if with_embryo == "surface":
                outside = outside_surface(heightmap, to_input_z(nuclei, source), to_input_z(embryo_mask(t), source),
                                          to_input_z(surface_membranes(t), source))
                mask &= ~outside
                removed = int(from_input_z(outside, source).sum())
            if source is None:
                segmentation = seeded_watershed(heightmap, nuclei, mask)
            else:
                segmentation = from_input_z(seeded_watershed(heightmap, to_input_z(nuclei, source), mask), source)
                mask = from_input_z(mask, source)
            info = {"source": source, "membrane_weight": membrane_weight, "with_embryo_mask": with_embryo,
                    "n_cells": len(np.unique(segmentation)) - 1,
                    "n_nuclei": len(np.unique(nuclei)) - 1,
                    "mask_without_cell": round(float(np.mean(segmentation[mask] == 0)), 4),
                    "removed_outside_surface": removed,
                    "seconds": round(time.time() - start, 1)}
            save_variant(variant, t, segmentation, info)
            print(f"seeded {variant} TL{t}: {info}", flush=True)


#
# Shared measures: nuclei per cell, contact faces
#


def assign_nuclei(cells, nuclei, min_overlap=0.5):
    """Assign every nucleus to the cell that holds at least 'min_overlap' of its voxels.

    Returns:
        The cell of every assigned nucleus {nucleus: cell} and the sizes of all nuclei {nucleus: size}.
    """
    mask = nuclei > 0
    nucleus_ids, sizes = np.unique(nuclei[mask], return_counts=True)
    size_of = dict(zip(nucleus_ids.tolist(), sizes.tolist()))
    pairs, counts = np.unique(np.stack([nuclei[mask], cells[mask]]), axis=1, return_counts=True)
    owner = {nucleus: cell for (nucleus, cell), count in zip(pairs.T.tolist(), counts.tolist())
             if cell != 0 and count >= min_overlap * size_of[nucleus]}
    return owner, size_of


def face_table(segmentation, maps):
    """The contact faces between the objects of a segmentation.

    Args:
        segmentation: The objects, (Z, Y, X).
        maps: Named volumes to average over the faces, e.g. the boundary prediction.

    Returns:
        A dict of arrays with one entry per pair of touching objects: the ids 'a' < 'b', the number 'n' of voxel
        pairs across the face and the mean of every map over these pairs.
    """
    offset = int(segmentation.max()) + 1
    keys, values = [], {name: [] for name in maps}
    for axis in range(3):
        lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        first, second = segmentation[lower], segmentation[upper]
        face = (first != second) & (first > 0) & (second > 0)
        first, second = first[face].astype("int64"), second[face].astype("int64")
        keys.append(np.minimum(first, second) * offset + np.maximum(first, second))
        for name, volume in maps.items():
            values[name].append(0.5 * (volume[lower][face] + volume[upper][face]))
    pairs, inverse, counts = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    table = {"a": pairs // offset, "b": pairs % offset, "n": counts}
    for name in maps:
        table[name] = np.bincount(inverse, weights=np.concatenate(values[name]), minlength=len(pairs)) / counts
    return table


def face_contrast(segmentation, membrane):
    """The membrane signal on the contact faces of the cells, relative to the interior of the two cells.

    Args:
        segmentation: The cells, (Z, Y, X).
        membrane: The smoothed, normalized membrane channel.

    Returns:
        The table of 'face_table' with the mean 'membrane' on every face and its 'contrast', the ratio to the mean
        membrane signal in the interior of the two cells. About 1 means that there is no membrane on the face.
    """
    table = face_table(segmentation, {"membrane": membrane})
    border = np.zeros(segmentation.shape, dtype=bool)
    for axis in range(3):
        lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        different = segmentation[lower] != segmentation[upper]
        border[lower] |= different
        border[upper] |= different
    interior = np.where(dilate_in_plane(border, 2), 0, segmentation)
    index = np.arange(int(segmentation.max()) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.asarray(ndimage.mean(membrane, labels=interior, index=index))
        # A cell without interior (thinner than the margin) has the level of all its voxels.
        whole = np.nan_to_num(np.asarray(ndimage.mean(membrane, labels=segmentation, index=index)))
    level = np.where(np.isfinite(level), level, whole)
    table["contrast"] = table["membrane"] / np.maximum(0.5 * (level[table["a"]] + level[table["b"]]), 1e-3)
    return table


def join_cells(segmentation, pairs):
    """Join the cells of every pair; a joined cell gets the smallest of its ids."""
    parent = np.arange(int(segmentation.max()) + 1)

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    for first, second in pairs:
        first, second = find(first), find(second)
        parent[max(first, second)] = min(first, second)
    return np.array([find(cell) for cell in range(len(parent))], dtype="uint32")[segmentation]


#
# Stage 'merge': join the cells of a seeded watershed that have no membrane between them
#

# Two cells are joined if the membrane signal on their contact face is at most 'max_contrast' times the signal in
# their interior, for a face of at least 'min_face' voxel pairs. This is a dividing cell before the membrane has
# formed, a cell with several nuclei or a nucleus that is segmented in two pieces.
MERGE_RULE = {"max_contrast": 1.25, "min_face": 100}
# Only for the watersheds on the membrane: with the nucleus channel as input the model predicts a boundary around
# the nuclei, which leaves some nuclei a cell of their own size inside the cell of a neighbour.
# And not for 'ws_raw': its faces within the embryo mask are often not on a membrane (33 pairs joined at TL250).
MERGED = {f"{variant}_merge": variant for variant in ("ws_mix_mem_crop", "ws_mix_mem_crop_z2")}
# With the embryo mask the rule fails: in the dim interior of the embryo the contrast of a membrane is as low as
# without one (111 pairs joined at TL475). These variants take the pairs that are found within the foreground of
# the model instead; the ids of the cells are those of the nuclei in both.
MERGED_WITH_PAIRS_OF = {
    "ws_mix_mem_crop_emb_merge": ("ws_mix_mem_crop_emb", "ws_mix_mem_crop_merge"),
    "ws_mix_mem_crop_z2_emb_merge": ("ws_mix_mem_crop_z2_emb", "ws_mix_mem_crop_z2_merge"),
    "ws_mix_mem_crop_surf_merge": ("ws_mix_mem_crop_surf", "ws_mix_mem_crop_merge"),
    "ws_mix_mem_crop_z2_surf_merge": ("ws_mix_mem_crop_z2_surf", "ws_mix_mem_crop_z2_merge"),
}


def membrane_free_faces(segmentation, membrane, rule=MERGE_RULE):
    """The pairs of cells without a membrane between them, as (a, b, face size, contrast)."""
    table = face_contrast(segmentation, membrane)
    free = (table["n"] >= rule["min_face"]) & (table["contrast"] <= rule["max_contrast"])
    return [(int(a), int(b), int(n), round(float(c), 3)) for a, b, n, c in
            zip(table["a"][free], table["b"][free], table["n"][free], table["contrast"][free])]


def run_merge(variants, timepoints):
    for t in timepoints:
        membrane = None
        for variant in variants:
            if is_done(variant, t) or not os.path.exists(variant_path(MERGED[variant], t)):
                continue
            membrane = smoothed_membrane(t) if membrane is None else membrane
            segmentation = load_variant(MERGED[variant], t)
            pairs = membrane_free_faces(segmentation, membrane)
            merged = join_cells(segmentation, [pair[:2] for pair in pairs])
            info = {"source": MERGED[variant], "rule": MERGE_RULE, "joined_pairs": pairs,
                    "n_cells": len(np.unique(merged)) - 1}
            save_variant(variant, t, merged, info)
            print(f"merge {variant} TL{t}: {len(pairs)} pairs joined, {info['n_cells']} cells: {pairs}", flush=True)
        for variant, (source, pairs_of) in MERGED_WITH_PAIRS_OF.items():
            needed = [variant_path(source, t), variant_path(pairs_of, t)]
            if is_done(variant, t) or not all(os.path.exists(path) for path in needed):
                continue
            with open(variant_path(pairs_of, t).replace(".tif", ".json")) as f:
                pairs = json.load(f)["joined_pairs"]
            merged = join_cells(load_variant(source, t), [pair[:2] for pair in pairs])
            info = {"source": source, "pairs_of": pairs_of, "joined_pairs": pairs,
                    "n_cells": len(np.unique(merged)) - 1}
            save_variant(variant, t, merged, info)
            print(f"merge {variant} TL{t}: {len(pairs)} pairs of '{pairs_of}' joined, {info['n_cells']} cells",
                  flush=True)


#
# Stage 'cut': remove the parts of the cells that leak along the outside of the embryo
#

# The embryo mask ends up to 20 px outside of the outer membrane. In this gap the watershed of the '_emb' variants
# has no membrane to stop at: single cells run around the embryo as a thin sheet (TL475: cell 97 with 268,858
# voxels, of which 26,000 are its body). Such a part is much thinner than the body of the cell with the nucleus:
# it is found with the distance to the boundary of the cell and removed. 'radius' (px): parts thinner than twice
# this radius are not part of the body; 'min_size' (voxels) of a connected thin part that is removed; 'z_scale':
# the size of a voxel in z relative to y and x (the embryo is about as high as wide with it).
LEAK = {"radius": 8, "min_size": 2000, "z_scale": 6}
CUT = {"ws_mix_mem_crop_emb_merge_cut": "ws_mix_mem_crop_emb_merge"}


def cell_body(cell, nuclei, radius, sampling):
    """The body of a cell: its thick part around the nuclei, without the thin parts that hang on it.

    Args:
        cell: The mask of the cell, with background around it.
        nuclei: The mask of the nuclei.
        radius: Parts of the cell that are thinner than twice this radius (px) are not part of the body.
        sampling: The size of a voxel for the distances.

    Returns:
        The mask of the body: the part of the cell that is deeper than the radius inside of it and connected to a
        nucleus, grown back by the radius.
    """
    depth = ndimage.distance_transform_edt(cell, sampling=sampling)
    seeds = nuclei & cell
    core, n = ndimage.label((depth > radius) | seeds)
    if n == 0:
        return cell
    # Without a nucleus voxel in the cell the body is the largest thick part.
    keep = np.unique(core[seeds]) if seeds.any() else [np.bincount(core.ravel())[1:].argmax() + 1]
    core = np.isin(core, keep)
    return cell & (ndimage.distance_transform_edt(~core, sampling=sampling) <= radius + 1)


def cut_leaks(cells, nuclei, settings=LEAK):
    """Remove the thin parts of the cells that run along the outside of the embryo.

    A connected part of a cell outside of its body ('cell_body') is removed if it has at least 'min_size' voxels and
    lies at the outside of the embryo: half of its voxels are within two radii of the background. Thin parts in the
    interior of the embryo stay, as removing them would leave holes.

    Args:
        cells: The cells, (Z, Y, X).
        nuclei: The nuclei, (Z, Y, X).
        settings: See LEAK.

    Returns:
        The cells without these parts, and the removed parts as a list of [cell id, voxels].
    """
    radius, sampling = settings["radius"], (settings["z_scale"], 1, 1)
    to_outside = ndimage.distance_transform_edt(cells > 0, sampling=sampling)
    result, removed = cells.copy(), []
    for cell_id, box in enumerate(ndimage.find_objects(cells), start=1):
        if box is None:
            continue
        cell = np.pad(cells[box] == cell_id, 1)
        thin = (cell & ~cell_body(cell, np.pad(nuclei[box] > 0, 1), radius, sampling))[1:-1, 1:-1, 1:-1]
        if thin.sum() < settings["min_size"]:
            continue
        parts, _ = ndimage.label(thin)
        sizes = np.bincount(parts.ravel())
        for part in np.flatnonzero(sizes >= settings["min_size"]):
            part_mask = parts == part
            if part > 0 and np.median(to_outside[box][part_mask]) <= 2 * radius:
                result[box][part_mask] = 0
                removed.append([cell_id, int(sizes[part])])
    return result, sorted(removed, key=lambda entry: -entry[1])


def run_cut(variants, timepoints):
    for t in timepoints:
        nuclei = load_nuclei(t)
        for variant in variants:
            if is_done(variant, t) or not os.path.exists(variant_path(CUT[variant], t)):
                continue
            start = time.time()
            cells, removed = cut_leaks(load_variant(CUT[variant], t), nuclei)
            info = {"source": CUT[variant], "leak": LEAK, "removed_parts": removed,
                    "removed_voxels": sum(size for _, size in removed), "n_cells": len(np.unique(cells)) - 1,
                    "seconds": round(time.time() - start, 1)}
            save_variant(variant, t, cells, info)
            print(f"cut {variant} TL{t}: {len(removed)} parts of {len(set(cell for cell, _ in removed))} cells "
                  f"removed, {info['removed_voxels']} voxels, largest {removed[:4]}, {info['seconds']} s", flush=True)


#
# Stage 'hybrid': the AIS cells, corrected with the nuclei
#

# The variant and the AIS variant it corrects; '<variant>_clean' is written along with it. The height map for the
# splits and the seeded watershed for the nuclei without a cell are always those of the membrane input, see MERGED.
HYBRID = {f"hybrid_{source}": source for source in ("mem_crop", "both_crop", "mem_crop_z2", "both_crop_z2")}
HYBRID_HEIGHTMAP, HYBRID_SEEDED = ("mem_crop", 2.0, False), "ws_mix_mem_crop_emb"


def keep_cells_with_nucleus(cells, nuclei):
    """Merge each cell without a nucleus into the cell with a nucleus that it touches most, or remove it.

    As for the 3-6 hpf data ('segment_huisken_timelapse_membrane.py'). Returns the cells and the numbers of merged
    and removed cells.
    """
    owner, _ = assign_nuclei(cells, nuclei)
    anchored = set(owner.values())
    anchored_ids = np.array(sorted(anchored), dtype=cells.dtype)
    lut = np.arange(int(cells.max()) + 1, dtype=cells.dtype)
    unanchored = [int(cell) for cell in np.unique(cells)[1:] if int(cell) not in anchored]
    slices = ndimage.find_objects(cells)
    changed = True
    while changed:  # A piece can touch a cell with a nucleus only through other pieces.
        changed = False
        for cell in unanchored:
            if lut[cell] in anchored:
                continue
            bb = tuple(slice(max(axis.start - 2, 0), axis.stop + 2) for axis in slices[cell - 1])
            mask = cells[bb] == cell
            border = lut[cells[bb]][ndimage.binary_dilation(mask, iterations=2) & ~mask]
            border = border[np.isin(border, anchored_ids)]
            if border.size:
                lut[cell] = np.bincount(border).argmax()
                changed = True
    removed = [cell for cell in unanchored if lut[cell] not in anchored]
    lut[removed] = 0
    return lut[cells], len(unanchored) - len(removed), len(removed)


def hybrid_cells(cells, nuclei, seeded, heightmap, membrane):
    """Correct the cells of the automatic segmentation with the nuclei.

    1. A cell with several nuclei is split by a seeded watershed within the cell; parts without a membrane between
       them are joined again (MERGE_RULE), so a dividing cell stays one cell.
    2. A nucleus without a cell gets its region of the seeded watershed of all nuclei, where no cell with a nucleus
       is. Cells without a nucleus are kept.

    Args:
        cells: The cells of the automatic segmentation, (Z, Y, X).
        nuclei: The nuclei.
        seeded: The seeded watershed of all nuclei, with the ids of the nuclei.
        heightmap: The height map of the seeded watershed.
        membrane: The smoothed, normalized membrane channel.

    Returns:
        The corrected cells and the record of the changes.
    """
    owner, _ = assign_nuclei(cells, nuclei)
    members = {}
    for nucleus, cell in owner.items():
        members.setdefault(cell, []).append(nucleus)
    result, next_id = cells.copy(), int(cells.max()) + 1
    slices = ndimage.find_objects(cells)
    info = {"split_cells": [], "kept_with_several_nuclei": [], "added_cells": [], "nuclei_without_region": []}

    for cell, cell_nuclei in sorted(members.items()):
        if len(cell_nuclei) < 2:
            continue
        bb = tuple(slice(max(axis.start - 3, 0), axis.stop + 3) for axis in slices[cell - 1])
        mask = cells[bb] == cell
        seeds = np.where(mask & np.isin(nuclei[bb], cell_nuclei), nuclei[bb], 0)
        parts = np.where(mask, seeded_watershed(np.ascontiguousarray(heightmap[bb]), seeds, mask), 0)
        pairs = membrane_free_faces(parts, membrane[bb])
        parts = join_cells(parts, [pair[:2] for pair in pairs])
        part_ids = np.unique(parts)[1:]
        for k, part in enumerate(part_ids):
            if k > 0:
                result[bb][parts == part] = next_id
                next_id += 1
        record = {"cell": int(cell), "nuclei": sorted(cell_nuclei), "n_parts": len(part_ids), "joined": pairs}
        info["split_cells" if len(part_ids) > 1 else "kept_with_several_nuclei"].append(record)

    owner, sizes = assign_nuclei(result, nuclei)
    with_nucleus = np.isin(result, sorted(set(owner.values())))
    seeded_slices = ndimage.find_objects(seeded)
    for nucleus in sorted(set(sizes) - set(owner)):
        bb = seeded_slices[nucleus - 1] if nucleus <= len(seeded_slices) else None
        region = None if bb is None else (seeded[bb] == nucleus) & ~with_nucleus[bb]
        if region is not None and region.any():
            # The part that holds most of the nucleus.
            components, n_components = ndimage.label(region)
            overlap = ndimage.sum(nuclei[bb] == nucleus, components, range(1, n_components + 1))
            region = components == (1 + int(np.argmax(overlap)))
        if region is None or np.sum(region & (nuclei[bb] == nucleus)) < 0.5 * sizes[nucleus]:
            info["nuclei_without_region"].append(int(nucleus))
            continue
        result[bb][region] = next_id
        info["added_cells"].append({"nucleus": int(nucleus), "cell": next_id, "size": int(region.sum())})
        next_id += 1
    return result, info


def run_hybrid(variants, timepoints):
    params = base.load_hiera_u_params()
    for t in timepoints:
        nuclei, membrane = load_nuclei(t), None
        for variant in variants:
            source = HYBRID[variant]
            needed = [variant_path(source, t), variant_path(HYBRID_SEEDED, t)]
            if is_done(f"{variant}_clean", t) or not all(os.path.exists(p) for p in needed):
                continue
            membrane = smoothed_membrane(t) if membrane is None else membrane
            heightmap, _ = seeded_inputs(*HYBRID_HEIGHTMAP, t, params)
            cells, info = hybrid_cells(
                load_variant(source, t), nuclei, load_variant(HYBRID_SEEDED, t), heightmap, membrane,
            )
            owner, _ = assign_nuclei(cells, nuclei)
            info["cells_without_nucleus"] = sorted(set(np.unique(cells)[1:].tolist()) - set(owner.values()))
            save_variant(variant, t, cells, info)
            clean, n_merged, n_removed = keep_cells_with_nucleus(cells, nuclei)
            save_variant(f"{variant}_clean", t, clean, {"merged_into_a_neighbour": n_merged, "removed": n_removed})
            print(f"hybrid {variant} TL{t}: {len(info['split_cells'])} cells split, "
                  f"{len(info['kept_with_several_nuclei'])} kept with several nuclei, {len(info['added_cells'])} "
                  f"cells added, {len(info['nuclei_without_region'])} nuclei without region, "
                  f"{len(info['cells_without_nucleus'])} cells without nucleus ({n_merged} merged into a neighbour, "
                  f"{n_removed} removed in '_clean')", flush=True)


#
# Stage 'prompts': one cell per nucleus from point prompts, with the SAM2 video predictor
#

# The variant and its number of negative points, placed in the nearest other nuclei on the anchor slice.
PROMPTS = {"prompt_pos": 0, "prompt_neg": 4}
PROMPT_MODEL = "hvit_l_cells"
PROMPT_SETTINGS = {
    # A nucleus can be anchored on the slices with at least this fraction of its largest cross-section. Among
    # them the slice that most nuclei share is taken, because every anchor slice costs one propagation pass.
    "anchor_min_area": 0.6,
    "objects_per_pass": 16, "early_stop_patience": 2,
    # Two masks with at least this intersection over union cover the same region, see 'resolve_overlaps'.
    "duplicate_iou": 0.6,
    "min_size": 500,  # as the automatic segmentation
}


def interior_point(mask):
    """The point of a 2d mask that is farthest from its border."""
    distances = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return np.unravel_index(int(np.argmax(distances)), mask.shape)


def nucleus_prompts(nuclei, n_negatives, settings):
    """The point prompts of every nucleus.

    Args:
        nuclei: The nuclei, (Z, Y, X).
        n_negatives: The number of negative points per nucleus.
        settings: See PROMPT_SETTINGS.

    Returns:
        The anchors {nucleus: (z, y, x)}, the positive point of every nucleus in its interior, and the negatives
        {nucleus: [(y, x), ...]}, the interior points of the nearest other nuclei on the anchor slice.
    """
    ids = np.unique(nuclei)[1:]
    slices = ndimage.find_objects(nuclei)
    areas = np.zeros((int(nuclei.max()) + 1, nuclei.shape[0]), dtype="int64")
    for nucleus in ids:
        bb = slices[nucleus - 1]
        areas[nucleus, bb[0]] = (nuclei[bb] == nucleus).sum(axis=(1, 2))
    eligible = areas >= settings["anchor_min_area"] * areas.max(axis=1, keepdims=True)
    eligible[0] = False

    # Greedy: the slice that anchors most of the remaining nuclei, the larger total cross-section for a tie.
    anchor_slice, remaining = {}, set(ids.tolist())
    while remaining:
        rows = np.array(sorted(remaining))
        counts = eligible[rows].sum(axis=0)
        best = np.flatnonzero(counts == counts.max())
        z = int(best[np.argmax((areas[rows] * eligible[rows])[:, best].sum(axis=0))])
        for nucleus in rows[eligible[rows, z]].tolist():
            anchor_slice[nucleus] = z
            remaining.discard(nucleus)

    # The interior point of every nucleus on every anchor slice it is part of.
    points = {}
    for z in sorted(set(anchor_slice.values())):
        for nucleus in np.unique(nuclei[z])[1:].tolist():
            bb = slices[nucleus - 1][1:]
            y, x = interior_point(nuclei[z][bb] == nucleus)
            points[(z, nucleus)] = (int(y) + bb[0].start, int(x) + bb[1].start)

    anchors = {nucleus: (z, *points[(z, nucleus)]) for nucleus, z in anchor_slice.items()}
    negatives = {}
    for nucleus, (z, y, x) in anchors.items():
        others = [(float(np.hypot(py - y, px - x)), (py, px)) for (pz, other), (py, px) in points.items()
                  if pz == z and other != nucleus]
        negatives[nucleus] = [point for _, point in sorted(others)[:n_negatives]] if n_negatives else []
    return anchors, negatives


def collect_masks(video_segments, batch, shape):
    """The mask of every object of a propagation pass, cropped to its bounding box ({nucleus: (bb, mask)})."""
    per_object = {}
    for frame, masks in sorted(video_segments.items()):
        for object_id, mask in masks.items():
            mask = np.asarray(mask).squeeze()[:shape[1], :shape[2]]
            rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            if len(rows) == 0:
                continue
            bb = (slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1))
            per_object.setdefault(object_id, []).append((int(frame), bb, mask[bb].copy()))
    records = {}
    for object_id, entries in per_object.items():
        z0, z1 = entries[0][0], entries[-1][0] + 1
        y0, y1 = min(bb[0].start for _, bb, _ in entries), max(bb[0].stop for _, bb, _ in entries)
        x0, x1 = min(bb[1].start for _, bb, _ in entries), max(bb[1].stop for _, bb, _ in entries)
        local = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
        for frame, bb, mask in entries:
            local[frame - z0, bb[0].start - y0:bb[0].stop - y0, bb[1].start - x0:bb[1].stop - x0] = mask
        records[batch[object_id - 1]] = ((slice(z0, z1), slice(y0, y1), slice(x0, x1)), local)
    return records


def propagate_nucleus_prompts(propagator, anchors, negatives, settings, shape):
    """Propagate the prompts of all nuclei through the volume, the nuclei of an anchor slice together."""
    by_slice = {}
    for nucleus, (z, _, _) in sorted(anchors.items()):
        by_slice.setdefault(z, []).append(nucleus)
    n = settings["objects_per_pass"]
    passes = [group[i:i + n] for _, group in sorted(by_slice.items()) for i in range(0, len(group), n)]
    records = {}
    for batch in passes:
        # Only the objects are reset: the features of the volume stay cached.
        propagator.reset_tracking()
        for object_id, nucleus in enumerate(batch, start=1):
            z, y, x = anchors[nucleus]
            points = [(y, x)] + negatives[nucleus]
            propagator.add_prompt_set(
                frame_id=z, points=np.array(points, dtype="float32"),
                point_labels=np.array([1] + [0] * len(negatives[nucleus]), dtype="int32"), object_id=object_id,
            )
        video_segments = propagator.propagate_prompts(early_stop_patience=settings["early_stop_patience"])
        records.update(collect_masks(video_segments, batch, shape))
    return records, len(passes)


def keep_prompted_component(mask, bb, prompts):
    """The connected components of a mask (in its bounding box) that contain one of the prompt points."""
    components, _ = ndimage.label(mask)
    keep = set()
    for z, y, x in prompts:
        local = (z - bb[0].start, y - bb[1].start, x - bb[2].start)
        if all(0 <= c < size for c, size in zip(local, mask.shape)) and components[local] > 0:
            keep.add(int(components[local]))
    return np.isin(components, list(keep)) if keep else np.zeros_like(mask)


def intersection(first, second):
    """The number of voxels that two masks, each (bounding box, mask), share."""
    (bb_a, mask_a), (bb_b, mask_b) = first, second
    common = tuple(slice(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(bb_a, bb_b))
    if any(c.start >= c.stop for c in common):
        return 0
    local_a = tuple(slice(c.start - a.start, c.stop - a.start) for c, a in zip(common, bb_a))
    local_b = tuple(slice(c.start - b.start, c.stop - b.start) for c, b in zip(common, bb_b))
    return int(np.sum(mask_a[local_a] & mask_b[local_b]))


def in_crop(records, anchors):
    """The masks and anchors of the full frame in the coordinates of the crop."""
    offset = (0, CROP[1].start, CROP[2].start)
    stop = (FRAME_SHAPE[0], CROP[1].stop - CROP[1].start, CROP[2].stop - CROP[2].start)
    cropped = {}
    for nucleus, (bb, mask) in records.items():
        new = tuple(slice(max(b.start - o, 0), min(b.stop - o, s)) for b, o, s in zip(bb, offset, stop))
        if any(n.start >= n.stop for n in new):
            continue
        local = tuple(slice(n.start + o - b.start, n.stop + o - b.start) for n, o, b in zip(new, offset, bb))
        cropped[nucleus] = (new, mask[local])
    return cropped, {nucleus: (z, y - offset[1], x - offset[2]) for nucleus, (z, y, x) in anchors.items()}


def resolve_overlaps(records, anchors, nuclei, heightmap, membrane, settings):
    """Turn the overlapping masks of the nuclei into one label volume.

    1. Of every mask only the component with its prompt is kept; a mask without its prompt is dropped.
    2. Masks with an intersection over union of at least 'duplicate_iou' cover the same region. This is one cell
       with several nuclei (a dividing or multi-nucleated cell, a nucleus in two pieces), or cells that are
       stacked in z: the propagation does not stop at a membrane that is parallel to the imaging plane. The
       region is divided between its nuclei by a seeded watershed, and the parts without a membrane between them
       are joined again (MERGE_RULE), as for the cells with several nuclei in 'hybrid_cells'.
    3. Where masks still overlap the smaller one wins: a mask that leaks over its neighbours is cut back to what
       they leave of it.
    4. Of every cell only the parts with one of its prompts are kept (its largest part if a smaller mask covers
       all its prompts), and cells below 'min_size' are removed.

    Args:
        records: The mask of every nucleus {nucleus: (bounding box, mask)}.
        anchors: The prompt point of every nucleus {nucleus: (z, y, x)}.
        nuclei: The nuclei.
        heightmap: The height map of the seeded watershed.
        membrane: The smoothed, normalized membrane channel.
        settings: See PROMPT_SETTINGS.

    Returns:
        The segmentation, with the id of the first nucleus of every cell, and the statistics of the steps.
    """
    shape = nuclei.shape
    stats = {"n_prompts": len(anchors), "empty_masks": len(anchors) - len(records)}
    masks = {}
    for nucleus, (bb, mask) in records.items():
        mask = keep_prompted_component(mask, bb, [anchors[nucleus]])
        if mask.any():
            masks[nucleus] = (bb, mask)
    stats["masks_without_their_prompt"] = len(records) - len(masks)

    # Join the duplicates (union-find over the pairs above the intersection over union).
    parent = {nucleus: nucleus for nucleus in masks}

    def find(nucleus):
        while parent[nucleus] != nucleus:
            parent[nucleus] = parent[parent[nucleus]]
            nucleus = parent[nucleus]
        return nucleus

    ids = sorted(masks)
    sizes = {nucleus: int(masks[nucleus][1].sum()) for nucleus in ids}
    duplicates = []
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            shared = intersection(masks[first], masks[second])
            if shared and shared / (sizes[first] + sizes[second] - shared) >= settings["duplicate_iou"]:
                duplicates.append((first, second))
                parent[max(find(first), find(second))] = min(find(first), find(second))
    regions = {}
    for nucleus in ids:
        regions.setdefault(find(nucleus), []).append(nucleus)
    stats["duplicate_pairs"] = duplicates

    claims = np.zeros(shape, dtype="uint8")
    for bb, mask in masks.values():
        claims[bb] += mask
    claimed = claims > 0
    stats["voxels_claimed_more_than_once"] = round(float(np.mean(claims[claimed] > 1)), 4) if claimed.any() else 0.0
    del claims, claimed

    # The cells {cell: (bounding box, mask)} and their nuclei; a shared region is divided between its nuclei.
    cells, groups = {}, {}
    stats["regions_split_at_a_membrane"], stats["cells_with_several_nuclei"] = [], {}
    for members in regions.values():
        if len(members) == 1:
            cells[members[0]], groups[members[0]] = masks[members[0]], members
            continue
        bbs = [masks[nucleus][0] for nucleus in members]
        bb = tuple(slice(min(b[a].start for b in bbs), max(b[a].stop for b in bbs)) for a in range(3))
        union = np.zeros(tuple(axis.stop - axis.start for axis in bb), dtype=bool)
        for nucleus in members:
            own, mask = masks[nucleus]
            union[tuple(slice(o.start - b.start, o.stop - b.start) for o, b in zip(own, bb))] |= mask
        seeds = np.where(union & np.isin(nuclei[bb], members), nuclei[bb], 0)
        parts = np.where(union, seeded_watershed(np.ascontiguousarray(heightmap[bb]), seeds, union), 0)
        joined = join_cells(parts, [pair[:2] for pair in membrane_free_faces(parts, membrane[bb])])
        part_ids = np.unique(joined)[1:].tolist()
        for part in part_ids:
            cells[part] = (bb, joined == part)
            groups[part] = sorted(int(n) for n in np.unique(parts[joined == part]) if n > 0)
            if len(groups[part]) > 1:
                stats["cells_with_several_nuclei"][str(part)] = groups[part]
        if len(part_ids) > 1:
            stats["regions_split_at_a_membrane"].append(sorted(members))

    # Paint from the largest to the smallest cell.
    segmentation = np.zeros(shape, dtype="uint32")
    for cell in sorted(cells, key=lambda cell: int(cells[cell][1].sum()), reverse=True):
        bb, mask = cells[cell]
        segmentation[bb][mask] = cell

    # Keep the parts with a prompt and remove the small cells.
    stats["prompts_covered_by_another_cell"], stats["removed_small"] = [], []
    for cell, bb in enumerate(ndimage.find_objects(segmentation), start=1):
        if bb is None or cell not in groups:
            continue
        mask = segmentation[bb] == cell
        kept = keep_prompted_component(mask, bb, [anchors[nucleus] for nucleus in groups[cell]])
        if not kept.any():
            components, n_components = ndimage.label(mask)
            kept = components == (1 + int(np.argmax(ndimage.sum(mask, components, range(1, n_components + 1)))))
            stats["prompts_covered_by_another_cell"].append(int(cell))
        if kept.sum() < settings["min_size"]:
            kept[:] = False
            stats["removed_small"].append(int(cell))
        segmentation[bb][mask & ~kept] = 0
    stats["n_cells"] = len(np.unique(segmentation)) - 1
    return segmentation, stats


def masks_path(name, t):
    return os.path.join(PILOT_DIR, "cache", f"TL{t}_{name}_masks.npz")


def save_masks(name, t, records):
    """Save the propagated masks of the nuclei, so that the overlaps can be resolved again without the model."""
    arrays = {}
    for nucleus, (bb, mask) in records.items():
        arrays[f"bb_{nucleus}"] = np.array([[axis.start, axis.stop] for axis in bb])
        arrays[f"mask_{nucleus}"] = np.packbits(mask)
    np.savez_compressed(masks_path(name, t), **arrays)


def load_masks(name, t):
    records = {}
    with np.load(masks_path(name, t)) as arrays:
        for key in arrays.files:
            if key.startswith("bb_"):
                nucleus, bounds = int(key[3:]), arrays[key]
                shape = tuple(int(stop - start) for start, stop in bounds)
                mask = np.unpackbits(arrays[f"mask_{nucleus}"], count=int(np.prod(shape))).reshape(shape)
                records[nucleus] = (tuple(slice(int(start), int(stop)) for start, stop in bounds), mask.astype(bool))
    return records


def run_prompts(variants, timepoints):
    import torch
    from micro_sam.v2.util import get_sam2_model, precompute_image_embeddings
    from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D

    todo = [(t, [name for name in variants if not is_done(name, t)]) for t in timepoints]
    todo = [(t, names) for t, names in todo if names]
    if not todo:
        return
    predictor = get_sam2_model(PROMPT_MODEL, input_type="videos")
    params = base.load_hiera_u_params()
    for t, names in todo:
        membrane = base.load_channel(t, base.MEMBRANE_CHANNEL)
        nuclei = tifffile.imread(base.final_path(NUCLEI_RUN, t))
        heightmap, _ = seeded_inputs(*HYBRID_HEIGHTMAP, t, params)
        start = time.time()
        with precompute_image_embeddings(predictor, membrane, ndim=3, verbose=False) as embeddings:
            seconds_embeddings = time.time() - start
            for name in names:
                start = time.time()
                anchors, negatives = nucleus_prompts(nuclei, PROMPTS[name], PROMPT_SETTINGS)
                propagator = PromptableSegmentation3D(predictor, membrane, embeddings)
                records, n_passes = propagate_nucleus_prompts(
                    propagator, anchors, negatives, PROMPT_SETTINGS, membrane.shape
                )
                propagator.reset_predictor()
                seconds_propagation = time.time() - start
                save_masks(name, t, records)
                outside = sum(int(mask.sum()) for _, mask in records.values())
                records, crop_anchors = in_crop(records, anchors)
                outside -= sum(int(mask.sum()) for _, mask in records.values())
                segmentation, stats = resolve_overlaps(
                    records, crop_anchors, nuclei[CROP], heightmap, smoothed_membrane(t), PROMPT_SETTINGS,
                )
                info = {"model": PROMPT_MODEL, "n_negatives": PROMPTS[name], "settings": PROMPT_SETTINGS,
                        "n_passes": n_passes, "anchors": {str(n): list(a) for n, a in anchors.items()},
                        "negatives": {str(n): [list(p) for p in ps] for n, ps in negatives.items()},
                        "voxels_outside_the_crop": outside, "seconds_embeddings": round(seconds_embeddings, 1),
                        "seconds_propagation": round(seconds_propagation, 1),
                        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 1), **stats}
                save_variant(name, t, segmentation, info)
                print(f"prompts {name} TL{t}: {stats['n_cells']} cells from {stats['n_prompts']} prompts in "
                      f"{n_passes} passes, {seconds_propagation:.0f} s (+ {seconds_embeddings:.0f} s embeddings); "
                      + ", ".join(f"{key} {value}" for key, value in stats.items()), flush=True)
                del propagator, records
                torch.cuda.empty_cache()


#
# Stage 'combine': the corrected AIS cells, extended by the prompt masks
#

# The automatic segmentation finds the small outer cells but leaves the large inner cells of the embryo, with their
# dim membranes, mostly empty (it covers 40 to 60 % of the embryo); the prompt masks do cover them. The variant:
# the cells that are extended and the prompt variant whose masks extend them.
COMBINED = {
    "combined_both_crop_z2": ("hybrid_both_crop_z2_clean", "prompt_pos"),
    "combined_mem_crop_z2": ("hybrid_mem_crop_z2_clean", "prompt_pos"),
}


def extend_cells(cells, nuclei, records, embryo):
    """Extend the cells into the free part of the embryo with the prompt masks of their nuclei.

    A free voxel of the embryo goes to the cell whose nucleus has a prompt mask there, the smallest mask if there
    are several. Only the additions that are connected to the cell are kept.

    Args:
        cells: The cells, (Z, Y, X).
        nuclei: The nuclei.
        records: The prompt mask of every nucleus {nucleus: (bounding box, mask)}.
        embryo: The mask of the embryo.

    Returns:
        The extended cells and the number of added voxels per cell.
    """
    owner, _ = assign_nuclei(cells, nuclei)
    extension = np.zeros(cells.shape, dtype="uint32")
    for nucleus in sorted(records, key=lambda nucleus: int(records[nucleus][1].sum()), reverse=True):
        if nucleus in owner:
            bb, mask = records[nucleus]
            extension[bb][mask] = owner[nucleus]
    extension[(cells > 0) | ~embryo] = 0
    result = np.where(extension > 0, extension, cells).astype("uint32")
    added = {}
    for cell, bb in enumerate(ndimage.find_objects(result), start=1):
        if bb is None or not (extension[bb] == cell).any():
            continue
        components, n_components = ndimage.label(result[bb] == cell)
        connected = np.unique(components[cells[bb] == cell])
        loose = (components > 0) & ~np.isin(components, connected)
        result[bb][loose] = 0
        added[int(cell)] = int(np.sum((extension[bb] == cell) & ~loose))
    return result, added


def run_combine(variants, timepoints):
    for t in timepoints:
        nuclei, embryo = load_nuclei(t), embryo_mask(t)
        for variant in variants:
            source, prompts = COMBINED[variant]
            needed = [variant_path(source, t), masks_path(prompts, t)]
            if is_done(variant, t) or not all(os.path.exists(path) for path in needed):
                continue
            cells = load_variant(source, t)
            records, _ = in_crop(load_masks(prompts, t), {})
            result, added = extend_cells(cells, nuclei, records, embryo)
            info = {"cells": source, "prompt_masks": prompts, "n_cells": len(np.unique(result)) - 1,
                    "embryo_covered_before": round(float(np.mean(cells[embryo] > 0)), 3),
                    "embryo_covered": round(float(np.mean(result[embryo] > 0)), 3), "added_voxels": added}
            save_variant(variant, t, result, info)
            print(f"combine {variant} TL{t}: {len(added)} of {info['n_cells']} cells extended, embryo covered "
                  f"{info['embryo_covered_before']} -> {info['embryo_covered']}", flush=True)


#
# Stage 'apg': the recipe of the 3-6 hpf data
#

# APG with 'hvit_l_cells' on the membrane channel of the crop (768 px, so a single tile), with the library defaults.
# For the 3-6 hpf data the volume was upsampled x2 in z. '<variant>_clean' is written along with it.
APG = {"apg_l_z2": {"model": "hvit_l_cells", "z_scale": 2}, "apg_l": {"model": "hvit_l_cells", "z_scale": 1}}


def run_apg(variants, timepoints):
    import shutil
    import tempfile
    import torch
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

    for variant in variants:
        todo = [t for t in timepoints if not is_done(f"{variant}_clean", t)]
        if not todo:
            continue
        settings = APG[variant]
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=settings["model"], segmentation_mode="apg", ndim=3,
        )
        for t in todo:
            start = time.time()
            volume = load_membrane(t)
            if settings["z_scale"] > 1:
                volume = upsample_z(volume, settings["z_scale"])
            embedding_dir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", tempfile.gettempdir()))
            torch.cuda.reset_peak_memory_stats()
            try:
                segmentation = automatic_instance_segmentation(
                    predictor, segmenter, input_path=volume, ndim=3, batch_size=None, verbose=False,
                    embedding_path=os.path.join(embedding_dir, "embeddings.zarr"),
                )
            finally:
                shutil.rmtree(embedding_dir, ignore_errors=True)
            if settings["z_scale"] > 1:
                segmentation = segmentation[z_indices(FRAME_SHAPE[0], settings["z_scale"])[0]]
            segmentation = segmentation.astype("uint32")
            info = {**settings, "n_objects": len(np.unique(segmentation)) - 1,
                    "seconds": round(time.time() - start, 1),
                    "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 1)}
            save_variant(variant, t, segmentation, info)
            clean, n_merged, n_removed = keep_cells_with_nucleus(segmentation, load_nuclei(t))
            save_variant(f"{variant}_clean", t, clean, {"merged_into_a_neighbour": n_merged, "removed": n_removed})
            print(f"apg {variant} TL{t}: {info}; without nucleus: {n_merged} merged into a neighbour, "
                  f"{n_removed} removed in '_clean'", flush=True)


#
# Stage 'score': measures without ground truth, and the cells of every nucleus across the variants
#

OUTLINE_TOLERANCE = 2  # px in-plane, between an outline and the membrane
SEAM = 383  # the tile border of the default tiling (x, y = 511 | 512 of the frame) in the crop


def in_plane_outlines(segmentation):
    """The voxels on an in-plane outline: next to another label, and of these the ones between two cells."""
    outline = np.zeros(segmentation.shape, dtype=bool)
    between_cells = np.zeros(segmentation.shape, dtype=bool)
    for axis in (1, 2):
        lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        first, second = segmentation[lower], segmentation[upper]
        different = first != second
        both = different & (first > 0) & (second > 0)
        for side in (lower, upper):
            outline[side] |= different
            between_cells[side] |= both
    return outline, between_cells


def dilate_in_plane(mask, radius):
    return ndimage.binary_dilation(mask, structure=ndimage.generate_binary_structure(3, 1)[1:2], iterations=radius)


def seam_ratio(segmentation):
    """The label changes across the tile border of the default tiling, relative to the planes around it."""
    ratios = []
    for axis in (1, 2):
        moved = np.moveaxis(segmentation, axis, 0)
        changes = np.array([np.sum((moved[i] != moved[i + 1]) & ((moved[i] > 0) | (moved[i + 1] > 0)))
                            for i in range(SEAM - 40, SEAM + 41)])
        others = np.delete(changes, 40)
        ratios.append(changes[40] / max(np.median(others), 1))
    return float(np.mean(ratios))


def score_variant(segmentation, nuclei, t):
    """The measures of one segmentation of a time point, see the README of the pilot for their meaning."""
    membrane, strong, embryo = normalized_membrane(t), clear_membranes(t), embryo_mask(t)
    sizes = np.bincount(segmentation.ravel())
    sizes = sizes[1:][sizes[1:] > 0]
    owner, nucleus_size = assign_nuclei(segmentation, nuclei)
    per_cell = np.bincount(list(owner.values()), minlength=int(segmentation.max()) + 1)
    cell_ids = np.unique(segmentation)[1:]
    row = {
        "n_cells": len(cell_ids), "n_nuclei": len(nucleus_size),
        "cells_0_nuclei": int(np.sum(per_cell[cell_ids] == 0)),
        "cells_1_nucleus": int(np.sum(per_cell[cell_ids] == 1)),
        "cells_2plus_nuclei": int(np.sum(per_cell[cell_ids] >= 2)),
        "nuclei_without_cell": len(nucleus_size) - len(owner),
        "median_volume": float(np.median(sizes)) if len(sizes) else 0.0, "largest_volume": int(sizes.max(initial=0)),
        "cells_below_2000": int(np.sum(sizes < 2000)),
    }
    # The nucleus / cell volume ratio of the cells with one nucleus.
    cell_size = np.bincount(segmentation.ravel())
    ratios = [nucleus_size[nucleus] / cell_size[cell] for nucleus, cell in owner.items() if per_cell[cell] == 1]
    row["median_nc_ratio"] = float(np.median(ratios)) if ratios else float("nan")
    # Cells that are hardly larger than their nucleus.
    row["cells_below_2x_nucleus"] = int(np.sum(np.array(ratios) > 0.5))

    # The outlines against the clearly visible membranes.
    outline, between_cells = in_plane_outlines(segmentation)
    near_outline = dilate_in_plane(outline, OUTLINE_TOLERANCE)
    row["membrane_on_outline"] = float(np.mean(near_outline[strong]))
    row["membrane_inside_cells"] = float(np.mean((segmentation > 0)[strong] & ~near_outline[strong]))
    near_membrane = dilate_in_plane(strong, OUTLINE_TOLERANCE)
    row["cell_faces_on_membrane"] = float("nan")
    if between_cells.any():
        row["cell_faces_on_membrane"] = float(np.mean(near_membrane[between_cells]))
    interior = (segmentation > 0) & ~dilate_in_plane(outline, OUTLINE_TOLERANCE + 1)
    if between_cells.any() and interior.any():
        row["face_contrast"] = float(membrane[between_cells].mean() / max(membrane[interior].mean(), 1e-3))
    else:
        row["face_contrast"] = float("nan")
    row["embryo_covered"] = float(np.mean(segmentation[embryo] > 0))
    row["cells_outside_embryo"] = float(np.mean(~embryo[segmentation > 0])) if len(sizes) else float("nan")
    row["seam_ratio"] = seam_ratio(segmentation)
    return row


# Not variants: the check against the baseline, and a merge of 'ws_raw' that was dropped (see MERGED).
EXCLUDED = ("mem_tiled", "ws_raw_merge")


def available_variants(t):
    names = list(BASELINES)
    if os.path.isdir(PILOT_DIR):
        names += sorted(name for name in os.listdir(PILOT_DIR)
                        if name not in EXCLUDED and os.path.exists(variant_path(name, t)))
    return names


def run_score(variants, timepoints):
    import pandas as pd
    path = os.path.join(PILOT_DIR, "summary.tsv")
    table = pd.read_csv(path, sep="\t") if os.path.exists(path) else pd.DataFrame(columns=["variant", "timepoint"])
    for t in timepoints:
        nuclei = load_nuclei(t)
        names = [name for name in (variants or available_variants(t)) if os.path.exists(variant_path(name, t))]
        centers = ndimage.center_of_mass(nuclei > 0, nuclei, np.unique(nuclei)[1:])
        compare = {"nucleus": np.unique(nuclei)[1:], "z": [int(c[0]) for c in centers],
                   "y": [int(c[1]) + CROP[1].start for c in centers],
                   "x": [int(c[2]) + CROP[2].start for c in centers]}
        for name in names:
            segmentation = load_variant(name, t)
            # The cell of every nucleus, its volume and the number of nuclei in it.
            owner, _ = assign_nuclei(segmentation, nuclei)
            volume, per_cell = np.bincount(segmentation.ravel()), np.bincount(list(owner.values()) or [0])
            compare[f"{name}:cell"] = [owner.get(int(n), 0) for n in compare["nucleus"]]
            compare[f"{name}:volume"] = [int(volume[owner[int(n)]]) if int(n) in owner else 0
                                         for n in compare["nucleus"]]
            compare[f"{name}:n_nuclei"] = [int(per_cell[owner[int(n)]]) if int(n) in owner else 0
                                           for n in compare["nucleus"]]
            done = (table["variant"] == name) & (table["timepoint"] == t)
            modified = os.path.getmtime(variant_path(name, t))
            if done.any() and float(table.loc[done, "modified"].iloc[0]) == modified and not FORCE:
                continue
            row = {"variant": name, "timepoint": t, "modified": modified, **score_variant(segmentation, nuclei, t)}
            table = pd.concat([table[~done], pd.DataFrame([row])], ignore_index=True)
            table.to_csv(path, sep="\t", index=False)
            print(f"score {name} TL{t}: " + ", ".join(
                f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}"
                for key, value in row.items() if key not in ("variant", "timepoint", "modified")), flush=True)
        compare = pd.DataFrame(compare)
        compare.to_csv(os.path.join(PILOT_DIR, f"cells_per_nucleus_TL{t}.tsv"), sep="\t", index=False)
        # Where to look: the nuclei whose cell differs most in volume between the variants of the figures.
        volumes = compare[[f"{name}:volume" for name in FIGURE_VARIANTS if f"{name}:volume" in compare]]
        if volumes.shape[1] > 1:
            spread = volumes.max(axis=1) / volumes.replace(0, np.nan).min(axis=1)
            differences = pd.concat([compare[["nucleus", "z", "y", "x"]], volumes], axis=1)
            differences.insert(4, "largest_to_smallest", spread.round(1))
            differences.insert(5, "n_without_cell", (volumes == 0).sum(axis=1))
            differences = differences.sort_values(["n_without_cell", "largest_to_smallest"], ascending=False)
            differences.to_csv(os.path.join(PILOT_DIR, f"differences_TL{t}.tsv"), sep="\t", index=False)
    table = table.sort_values(["timepoint", "variant"])
    table.to_csv(path, sep="\t", index=False)
    print(f"Saved {path}")


#
# Stage 'figures': sections of the variants
#

FIGURE_VARIANTS = (
    "base_membrane", "base_both", "both_crop_z2", "hybrid_both_crop_z2_clean", "ws_mix_mem_crop_emb_merge",
    "ws_mix_mem_crop_emb_merge_cut", "ws_mix_mem_crop_surf_merge", "ws_mix_mem_crop_z2_surf_merge", "prompt_pos",
    "prompt_neg",
    "combined_both_crop_z2", "combined_mem_crop_z2", "apg_l_z2_clean",
)


def run_figures(variants, timepoints):
    """Write 'figures/overview_TL<t>.png': three z-slices and an x-z section of every variant."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    os.makedirs(os.path.join(PILOT_DIR, "figures"), exist_ok=True)
    colors = np.random.RandomState(0).uniform(0.25, 1.0, size=(4096, 3))
    for t in timepoints:
        names = [name for name in variants if os.path.exists(variant_path(name, t))]
        membrane, nuclei, embryo = np.clip(normalized_membrane(t), 0, 1) ** 0.7, load_nuclei(t), embryo_mask(t)
        zs, ys, xs = (np.flatnonzero(embryo.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
        view = (slice(max(ys[0] - 20, 0), ys[-1] + 20), slice(max(xs[0] - 20, 0), xs[-1] + 20))
        slices = [int(zs[0] + fraction * (zs[-1] - zs[0])) for fraction in (0.25, 0.5, 0.75)]
        y_section = int((ys[0] + ys[-1]) // 2)
        sections = [((z, *view), 1, f"z {z}") for z in slices]
        sections.append(((slice(None), y_section, view[1]), 4, f"x-z at y {y_section + CROP[1].start} (z x4)"))
        fig, axes = plt.subplots(len(names), 4, figsize=(22, 5.3 * len(names)), squeeze=False)
        for row, name in enumerate(names):
            cells = load_variant(name, t)
            for ax, (section, aspect, title) in zip(axes[row], sections):
                image = np.repeat(membrane[section][..., np.newaxis], 3, axis=-1)
                labels = cells[section]
                inside = labels > 0
                image[inside] = 0.6 * image[inside] + 0.4 * colors[labels[inside] % len(colors)]
                image[find_boundaries(labels, mode="inner")] = (1.0, 1.0, 1.0)
                image[find_boundaries(nuclei[section], mode="inner")] = (1.0, 0.9, 0.0)
                ax.imshow(image, aspect=aspect, interpolation="nearest")
                ax.set_title(f"{name}: {len(np.unique(cells)) - 1} cells, {title}", fontsize=13)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"TL{t}: cells (colors, white outlines) on the membrane channel, nuclei in yellow", fontsize=18)
        plt.tight_layout(rect=(0, 0, 1, 0.985))
        plt.savefig(os.path.join(PILOT_DIR, "figures", f"overview_TL{t}.png"), dpi=55)
        plt.close()
        print(f"figures TL{t}: {names}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["predict", "seeded", "merge", "cut", "hybrid", "prompts", "combine", "apg",
                                          "score", "figures"])
    parser.add_argument("-t", "--timepoints", nargs="+", default=None,
                        help="Time points or ranges like 50-475; default: the four of the pilot.")
    parser.add_argument("--variants", nargs="+", default=None, help="The variants of the stage, default: all.")
    parser.add_argument("--force", action="store_true", help="Recompute the outputs that exist.")
    return parser.parse_args()


def main():
    global FORCE
    args = parse_args()
    FORCE = args.force
    args.timepoints = list(TIMEPOINTS) if args.timepoints is None else base.parse_timepoints(args.timepoints)
    if args.stage == "predict":
        run_predict(args.variants or [name for name in INPUTS if name != "mem_tiled"], args.timepoints)
    elif args.stage == "seeded":
        run_seeded(args.variants or list(SEEDED), args.timepoints)
    elif args.stage == "merge":
        run_merge(args.variants or list(MERGED), args.timepoints)
    elif args.stage == "cut":
        run_cut(args.variants or list(CUT), args.timepoints)
    elif args.stage == "hybrid":
        run_hybrid(args.variants or list(HYBRID), args.timepoints)
    elif args.stage == "prompts":
        run_prompts(args.variants or list(PROMPTS), args.timepoints)
    elif args.stage == "combine":
        run_combine(args.variants or list(COMBINED), args.timepoints)
    elif args.stage == "apg":
        run_apg(args.variants or ["apg_l_z2"], args.timepoints)
    elif args.stage == "score":
        run_score(args.variants, args.timepoints)
    elif args.stage == "figures":
        run_figures(args.variants or list(FIGURE_VARIANTS), args.timepoints)


if __name__ == "__main__":
    main()
