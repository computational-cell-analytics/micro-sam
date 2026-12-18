"""Segmentation of nuclei and cells in the Platynereis time-lapse with 2.5 min interval (huisken_data/classic_lsm/
timelapse_2.5min).

The time-lapse has 86 time points, TL50 to TL475 in steps of 5, each (96, 1024, 1024) uint16 (ZYX), no voxel size in
the tif, one tif per time point and channel: Ch1 is the membrane channel, Ch2 the nuclei (as C01 / C02 of the 3-6 hpf
time-lapse; in the mid slice Ch1 is one connected network, Ch2 compact blobs). Every time point is segmented on its
own. The embryo lies within the central 768 px of the frames (y, x from 291 to 728 in all time points), which are one
default tile of the model with its halo ('center_crop').

The result:
- Nuclei ('nuclei_hiera_u_hvit_t'): AIS with 'hvit_t_cells' and the Hiera-U decoder on Ch2, the staged decoder
  checkpoint of epoch 57 (HIERA_U_CHECKPOINT) with the 3d parameters of the search on epoch 29 (HIERA_U_PARAMS). In z
  the blocks span the 14 slices of the decoder training (HIERA_U_Z_TILE + 2 * HIERA_U_Z_HALO). The input is
  normalized with the 2nd / 99.9th percentile of the whole volume and segmented in a single in-plane tile, the
  central one (HIERA_U_SETTINGS). The nuclei are < 1 % of the voxels, so the library default at that time, the
  2nd / 98th percentile of every tile and z-slice, has its upper bound in the diffuse signal of some cells. These
  cells then saturate like a nucleus: they were segmented as one large object, the chromosomes of a dividing nucleus
  in them were missed, and the bounds differed between the tiles, whose border runs through the center of the embryo.
- Post-processing of these nuclei for the dividing cells ('postprocess_nuclei', POSTPROCESSING): after the breakdown
  of the nuclear envelope the stain fills the cell, and the model segments this diffuse signal, with or without the
  chromosomes in it (33 of 8,252 objects), or it misses a compact chromatin mass (18 in 86 time points). An object on
  diffuse signal is replaced by the chromatin inside of it, and chromatin without an object is added. The model
  output stays in 'nuclei_hiera_u_hvit_t', the result is in 'nuclei_hiera_u_hvit_t_postprocessed', with the changes
  of every time point in 'TL<t>.json'; '--merge', '--summary' and '--view' take the post-processed nuclei.
- Cells ('cells_nucleus_watershed_cut_hiera_u_hvit_t', 'segment_cells', CELLS): one cell per nucleus. A watershed
  from the post-processed nuclei floods the embryo on the Hiera-U predictions for Ch1 plus the smoothed membrane
  channel. Cells without a membrane between them are joined: a dividing cell before the membrane has formed, a cell
  with several nuclei or a nucleus in two pieces. The thin parts of cells that leak along the outside of the embryo
  are cut off. The id of a cell is the id of its nucleus (the smallest one for a joined cell).

Baselines, AIS on the raw volumes: nuclei on Ch2, cells on Ch1 and cells on both channels, with 'hvit_l_cells' and its
default decoder ('automatic_instance_segmentation' with the library defaults) and, for the cells, with Hiera-U (library
default tiling in-plane and normalization). Both channels go to the encoder as RGB = (membrane, nucleus, zeros), the
order of the training data with membrane and nucleus channels (TissueNet 'rgb', pan_multiplex, see
'micro_sam/v2/transforms/raw.py'). Every channel is normalized on its own, so the zero channel stays zero.

The choices were made in pilots on TL50, TL250, TL275 and TL475: 'nuclei_pilot' and 'nuclei_diffuse_pilot' in
OUTPUT_DIR for the nuclei ('view_huisken_nuclei_pilot.py'), 'cells_pilot' with its README for the cells
('pilot_huisken_cells_2p5min.py', 'view_huisken_cells_pilot.py').

The results in OUTPUT_DIR were computed with the library before the integration of the Hiera-U decoder (commit
38ab4042 on the branch 'new-tracking-analysis'). The script now uses the interface of the library after it. What
differs from the stored results:
- The library normalizes a volume with the 2nd / 98th percentile of the whole volume, before with the percentiles of
  every tile and z-slice. The nuclei use their own percentiles of the volume and 'predict_membrane' normalizes every
  z-slice itself, as before; the baselines use the default of the library and change with it.
- The library pads the tiles at the image border by reflection; this affects the tiled baselines.
- 'hvit_l_cells' now has a Hiera-U decoder, so its baselines are from another decoder than the stored ones.

Usage:
    python segment_huisken_timelapse_2p5min.py --runs nuclei_hiera_u_hvit_t  # the nuclei, one tif per time point
    python segment_huisken_timelapse_2p5min.py --postprocess  # the post-processing of these nuclei (CPU)
    python segment_huisken_timelapse_2p5min.py --runs cells_nucleus_watershed_cut_hiera_u_hvit_t  # the cells
    python segment_huisken_timelapse_2p5min.py --runs cells_membrane_hvit_l_cells -t 50 250 475  # a baseline
    python segment_huisken_timelapse_2p5min.py --merge  # all time points of every run into one h5 per run
    python segment_huisken_timelapse_2p5min.py --summary  # object counts, sizes and nuclei per cell per time point
    python segment_huisken_timelapse_2p5min.py --view -t 50 250  # raw data and all runs in napari
"""

import os
import json
import time
import argparse

# Without expandable segments, the Hiera-U blocks of 14 slices do not fit into 10 GB of GPU memory (fragmentation).
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import h5py  # noqa: E402
import tifffile  # noqa: E402
import numpy as np  # noqa: E402


DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/huisken_data"
INPUT_DIR = os.path.join(DATA_ROOT, "classic_lsm", "timelapse_2.5min")
# huisken_data/ belongs to another user and is not group-writable, hence a folder next to it.
OUTPUT_DIR = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/huisken_timelapse_2.5min"
TIMEPOINTS = tuple(range(50, 476, 5))
MEMBRANE_CHANNEL, NUCLEUS_CHANNEL = 1, 2
INTERVAL_MIN = 2.5

DECODER_ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/decoder_training"
HIERA_U_NAME = "hiera_u_hvit_t_cells_epoch57_d922e2b3"
HIERA_U_CHECKPOINT = os.path.join(DECODER_ROOT, "evaluation", HIERA_U_NAME, "checkpoints", f"{HIERA_U_NAME}.pt")
HIERA_U_PARAMS = os.path.join(
    DECODER_ROOT, "tuning", "hiera_u_hvit_t_cells_epoch29_9a812c61", "3d", "best_parameters.json"
)
# Blocks of 10 + 2 * 2 = 14 slices, the z of the decoder training and of its evaluation ('evaluate_decoder.Z_TILE').
HIERA_U_Z_TILE, HIERA_U_Z_HALO = 10, 2
# The settings of the Hiera-U runs per input; an input that is not listed is segmented with the library defaults.
# 'norm_percentiles': the input is normalized with these percentiles of the whole volume, instead of the 2nd / 98th
# percentile of the library. 'center_tile': only the central tile is segmented, see 'center_crop'.
HIERA_U_SETTINGS = {"nuclei": {"norm_percentiles": (2, 99.9), "center_tile": True}}

MODELS = ("hvit_l_cells", "hiera_u_hvit_t")
INPUTS = ("nuclei", "cells_membrane", "cells_both")
# The AIS runs: the nuclei of the result ('nuclei_hiera_u_hvit_t') and the baselines.
RUNS = {f"{inp}_{model}": (inp, model) for inp in INPUTS for model in MODELS}
# The cells of the result: one cell per nucleus, from the post-processed nuclei of NUCLEI_RUN ('segment_cells').
NUCLEI_RUN = "nuclei_hiera_u_hvit_t"
WATERSHED_RUN = "cells_nucleus_watershed_cut_hiera_u_hvit_t"
ALL_RUNS = (*RUNS, WATERSHED_RUN)

# The settings of 'segment_cells'. They are set on four time points of this time-lapse ('cells_pilot').
CELLS = {
    # The membrane channel relative to these percentiles of the central tile, smoothed, is added with this weight to
    # the height map of the model: where the model predicts no cell (the large inner cells), it alone guides the
    # watershed.
    "membrane_percentiles": (2, 99.8), "membrane_smoothing": (0, 2, 2), "membrane_weight": 2.0,
    # The embryo is the convex hull, per z-slice, of the membrane channel smoothed with this sigma above its Otsu
    # threshold. The watershed runs in the embryo and in the foreground of the model.
    "embryo_smoothing": (1, 8, 8),
    # Two cells are joined if the membrane signal on their contact face is at most 'max_contrast' times the signal
    # in their interior, for a face of at least 'min_face' voxel pairs.
    "max_contrast": 1.25, "min_face": 100,
    # The embryo mask ends up to 20 px outside of the outer membrane. In this gap the watershed has no membrane to
    # stop at: single cells run around the embryo as a thin sheet (TL475: one cell with 268,858 voxels, of which
    # 26,000 are its body). Parts of a cell that are thinner than twice 'leak_radius' (px) are not part of its body;
    # such a part is removed if it has at least 'min_leak_size' voxels and lies at the outside of the embryo.
    # 'z_scale' is the size of a voxel in z relative to y and x (the embryo is about as high as wide with it).
    "leak_radius": 8, "min_leak_size": 2000, "z_scale": 6,
}
# The time points where the two channels are offset in-plane: the shift (y, x) in px that moves the nuclei onto the
# membrane channel, estimated as the shift with the lowest membrane signal inside the nuclei (0 to 3 px for the other
# time points). Without it the seeds lie partly across membranes and too many cells are joined (TL440: 31 pairs
# instead of 18). The cells of these time points follow the membrane channel, so they are offset from the nucleus
# channel by this shift.
SEED_SHIFTS = {300: (-6, 0), 440: (-5, 1)}

# The post-processing of the nuclei for the dividing cells ('postprocess_nuclei'), for the runs in POSTPROCESSED_RUNS.
# All intensities are relative to the 'norm_percentiles' of the volume and smoothed in-plane ('smoothing_sigma') for
# the thresholds. The values are set on this time-lapse, from the 33 objects on diffuse signal and the 18 chromatin
# masses without an object in its 86 time points; they are not checked on other data.
POSTPROCESSING = {
    "norm_percentiles": (2, 99.9), "smoothing_sigma": (0, 1, 1),
    # An object is on diffuse signal if it lies within diffuse signal (the median of the ring of 'ring_radius' px
    # around it; 0.15 to 0.33 for the 33 objects) and is dim (its median) or less dim with a bright core (its median
    # and 99th percentile / median). A nucleus lies on dark ground (ring below 0.1), also a dim one and a small one
    # with a bright spot, which is as dim and as contrasted as these objects in the late time points.
    "diffuse_ring": 0.12, "ring_radius": 6, "dim_median": 0.3, "diffuse_median": 0.4, "diffuse_contrast": 4.0,
    # The chromatin of such an object: above 'chromatin_factor' times the median of the object, closed in-plane.
    "chromatin_factor": 2.0, "closing_radius": 4, "min_chromatin_size": 200,
    # Chromatin without an object: a connected mass above 'spot_threshold', less than 'spot_max_overlap' of it in
    # an object of the model.
    "spot_threshold": 0.5, "min_spot_size": 200, "spot_max_overlap": 0.25,
}
POSTPROCESSED_RUNS = ("nuclei_hiera_u_hvit_t",)
CHUNKS = (1, 32, 256, 256)


def load_channel(t, channel):
    return tifffile.imread(os.path.join(INPUT_DIR, f"img_TL{t}_Ch{channel}.tif"))


def load_input(t, inp):
    """The input volume of a run: (Z, Y, X) for one channel, (Z, Y, X, 3) = (membrane, nucleus, zeros) for both."""
    if inp == "nuclei":
        return load_channel(t, NUCLEUS_CHANNEL)
    if inp == "cells_membrane":
        return load_channel(t, MEMBRANE_CHANNEL)
    membrane, nuclei = load_channel(t, MEMBRANE_CHANNEL), load_channel(t, NUCLEUS_CHANNEL)
    return np.stack([membrane, nuclei, np.zeros_like(membrane)], axis=-1)


def default_tiling(spatial_shape):
    """The library's default 3d tiling for decoder-based AIS, as 'automatic_instance_segmentation' resolves it."""
    from micro_sam.v2.automatic_segmentation import _resolve_tiling
    tile_shape, halo, is_tiled = _resolve_tiling(spatial_shape, None, None, with_z_axis=True)
    return tile_shape, halo, is_tiled


def center_crop(spatial_shape, tile_shape, halo):
    """The (y, x) slices of the central tile: a tile with its halo on both sides, the model input of the tiling."""
    sizes = [min(tile + 2 * h, size) for tile, h, size in zip(tile_shape[1:], halo[1:], spatial_shape[1:])]
    return tuple(slice((size - n) // 2, (size - n) // 2 + n) for size, n in zip(spatial_shape[1:], sizes))


def volume_bounds(volume, percentiles):
    """The percentiles of every channel of the whole volume, as the 'norm_bounds' of the segmenter."""
    channels = volume[..., np.newaxis] if volume.ndim == 3 else volume
    lower, upper = (bound.astype("float32") for bound in np.percentile(channels, percentiles, axis=(0, 1, 2)))
    return lower, upper


def normalize_slices(volume, percentiles=(2, 98)):
    """Normalize every z-slice of the volume, (..., Y, X), with its own percentiles."""
    volume = volume.astype("float32")
    lower, upper = np.percentile(volume, percentiles, axis=(-2, -1), keepdims=True).astype("float32")
    return np.clip((volume - lower) / (upper - lower + 1e-7), 0, 1).astype("float32")


# The 'norm_bounds' for an input that is already normalized to [0, 1], e.g. with 'normalize_slices'.
NORMALIZED = (np.float32(0), np.float32(1))


def load_hiera_u(device):
    """The segmenter with the SAM2 model and the Hiera-U decoder of HIERA_U_CHECKPOINT."""
    from micro_sam.v2.util import get_sam2_model
    from micro_sam.v2.instance_segmentation import get_decoder, get_unisam2_segmentation_generator
    decoder = get_decoder("hvit_t_cells", checkpoint=HIERA_U_CHECKPOINT, device=device)
    print(f"Hiera-U: {HIERA_U_CHECKPOINT}, encoder {decoder.encoder_model_type}")
    model = get_sam2_model(decoder.encoder_model_type, device=device)
    return get_unisam2_segmentation_generator(decoder, model=model, device=device)


def load_hiera_u_params():
    with open(HIERA_U_PARAMS) as f:
        return json.load(f)["params"]


class Segmenter:
    """Segments the volumes of one model; the model is loaded once."""

    def __init__(self, model):
        import torch
        self.model = model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if model == "hvit_l_cells":
            from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter
            self.predictor, self.segmenter = get_predictor_and_segmenter(
                model_type="hvit_l_cells", segmentation_mode="ais", ndim=3, device=self.device,
            )
        else:
            self.network = load_hiera_u(self.device)
            self.params = load_hiera_u_params()
            print("Hiera-U parameters:", self.params)

    def tiling(self, spatial_shape):
        tile_shape, halo, is_tiled = default_tiling(spatial_shape)
        if self.model == "hvit_l_cells" or not is_tiled:
            return tile_shape, halo, is_tiled
        return (HIERA_U_Z_TILE, *tile_shape[1:]), (HIERA_U_Z_HALO, *halo[1:]), is_tiled

    def __call__(self, volume, inp):
        """Segment the volume of the input 'inp'. Returns the segmentation, the tiling and the normalization."""
        spatial_shape = volume.shape[:3]
        tile_shape, halo, is_tiled = self.tiling(spatial_shape)
        norm = "2 / 98 pct of the volume"
        if self.model == "hvit_l_cells":
            from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
            # No tile_shape / halo: the library resolves its default tiling itself (the same as 'tiling').
            segmentation = automatic_instance_segmentation(
                self.predictor, self.segmenter, input_path=volume, ndim=3, batch_size=None, verbose=False,
            )
        else:
            settings = HIERA_U_SETTINGS.get(inp, {})
            norm_bounds, crop = None, None
            if settings.get("norm_percentiles"):
                norm_bounds = volume_bounds(volume, settings["norm_percentiles"])
                norm = (f"{settings['norm_percentiles']} pct of the volume = "
                        f"{[bound.tolist() for bound in norm_bounds]}")
            if settings.get("center_tile") and is_tiled:
                crop = (slice(None), *center_crop(spatial_shape, tile_shape, halo))
                volume = volume[crop]
                tile_shape, halo = (tile_shape[0], *volume.shape[1:3]), (halo[0], 0, 0)
            # The segmenter takes the in-plane tiling and the z blocks apart; a crop is a single in-plane tile.
            in_plane = dict(tile_shape=tile_shape[1:], halo=halo[1:]) if is_tiled and crop is None else {}
            z_blocks = dict(z_block=tile_shape[0], z_halo=halo[0]) if is_tiled else {}
            self.network.initialize(
                volume, ndim=3, batch_size=None, norm_bounds=norm_bounds, **in_plane, **z_blocks,
            )
            segmentation = self.network.generate(mode="sparse", **self.params)
            self.network.clear_state()
            if crop is not None:
                full = np.zeros(spatial_shape, dtype=segmentation.dtype)
                full[crop] = segmentation
                segmentation = full
        return segmentation.astype("uint32"), tile_shape, halo, norm


def run_dir(run):
    return os.path.join(OUTPUT_DIR, run)


def output_path(run, t):
    return os.path.join(run_dir(run), f"TL{t}.tif")


def run_segmentation(runs, timepoints):
    """Segment the AIS runs, see RUNS."""
    import torch
    by_model = {}
    for run in runs:
        by_model.setdefault(RUNS[run][1], []).append(run)
    for model, model_runs in by_model.items():
        todo = [(run, t) for run in model_runs for t in timepoints if not os.path.exists(output_path(run, t))]
        if not todo:
            continue
        segmenter = Segmenter(model)
        for run, t in todo:
            os.makedirs(run_dir(run), exist_ok=True)
            volume = load_input(t, RUNS[run][0])
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = time.time()
            segmentation, tile_shape, halo, norm = segmenter(volume, RUNS[run][0])
            seconds = time.time() - start
            # Written under a temporary name first, so that a time point cut off by preemption is not taken as done.
            out = output_path(run, t)
            tifffile.imwrite(out + ".tmp", segmentation, compression="zlib")
            os.replace(out + ".tmp", out)
            channel_means = [round(float(volume[..., c].mean()), 1) for c in range(3)] if volume.ndim == 4 else None
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
            print(
                f"{run} TL{t}: {len(np.unique(segmentation)) - 1} objects in {seconds:.1f} s, input {volume.shape}"
                f"{f' channel means {channel_means}' if channel_means else ''}, tile {tile_shape} halo {halo}, "
                f"normalization {norm}, peak GPU {peak:.1f} GiB", flush=True,
            )


def postprocessed_path(run, t, ext="tif"):
    return os.path.join(OUTPUT_DIR, f"{run}_postprocessed", f"TL{t}.{ext}")


def final_path(run, t):
    """The result of a run for a time point: the post-processed segmentation if the run has one."""
    return postprocessed_path(run, t) if run in POSTPROCESSED_RUNS else output_path(run, t)


def relative_intensity(raw, percentiles):
    """The intensities relative to the two percentiles of the volume (0 and 1), without clipping."""
    raw = raw.astype("float32")
    lower, upper = np.percentile(raw, percentiles)
    return (raw - lower) / (upper - lower)


def disk(radius):
    return np.hypot(*np.mgrid[-radius:radius + 1, -radius:radius + 1]) <= radius


def center_of(mask, bb):
    """The center of mass of a mask within the bounding box 'bb', in the coordinates of the volume."""
    return [int(round(float(np.mean(c))) + s.start) for c, s in zip(np.nonzero(mask), bb)]


def find_diffuse_objects(segmentation, intensity, params):
    """Find the objects that lie on the diffuse signal of a dividing cell instead of on a nucleus.

    Args:
        segmentation: The nuclei, (Z, Y, X).
        intensity: The relative intensity of the nucleus channel, see 'relative_intensity'.
        params: The parameters, see POSTPROCESSING.

    Returns:
        The (id, median intensity) of the objects on diffuse signal.
    """
    from scipy import ndimage
    pad = params["ring_radius"] + 2
    footprint = disk(params["ring_radius"])[np.newaxis]
    diffuse = []
    for i, bb in enumerate(ndimage.find_objects(segmentation), 1):
        if bb is None:
            continue
        bb = tuple(slice(max(s.start - p, 0), s.stop + p) for s, p in zip(bb, (0, pad, pad)))
        labels, values = segmentation[bb], intensity[bb]
        mask = labels == i
        median, bright = np.percentile(values[mask], [50, 99])
        ring = ndimage.binary_dilation(mask, structure=footprint) & (labels == 0)
        surroundings = np.median(values[ring]) if ring.any() else 0.0
        bright_core = median < params["diffuse_median"] and bright > params["diffuse_contrast"] * max(median, 1e-3)
        if surroundings > params["diffuse_ring"] and (median < params["dim_median"] or bright_core):
            diffuse.append((i, float(median)))
    return diffuse


def replace_by_chromatin(segmentation, smoothed, diffuse, params):
    """Replace the objects on diffuse signal by the chromatin inside of them.

    The chromatin of an object are its voxels above a multiple of its median intensity, closed in-plane so that the
    chromosomes of a plate or cluster stay together. A connected piece that touches another object joins this object
    (the object was the diffuse signal next to a nucleus or plate that is segmented already). The other pieces above
    the minimal size become objects, so the two plates of an anaphase are two objects. The rest is removed.

    Args:
        segmentation: The nuclei, (Z, Y, X).
        smoothed: The smoothed relative intensity of the nucleus channel.
        diffuse: The (id, median intensity) of the objects to replace, see 'find_diffuse_objects'.
        params: The parameters, see POSTPROCESSING.

    Returns:
        The new segmentation and a record of the change for every object.
    """
    from scipy import ndimage
    pad = params["closing_radius"] + 1
    footprint = disk(params["closing_radius"])[np.newaxis]
    result, next_id = segmentation.copy(), int(segmentation.max()) + 1
    slices = ndimage.find_objects(segmentation)
    records = []
    for i, median in diffuse:
        bb = tuple(slice(max(s.start - p, 0), s.stop + p) for s, p in zip(slices[i - 1], (2, pad, pad)))
        mask = segmentation[bb] == i
        chromatin = mask & (smoothed[bb] > params["chromatin_factor"] * median)
        chromatin = (ndimage.binary_closing(chromatin, structure=footprint) | chromatin) & mask
        pieces, n_pieces = ndimage.label(chromatin)
        view = result[bb]
        view[mask] = 0
        kept, joined = [], []
        for k in range(1, n_pieces + 1):
            piece = pieces == k
            size = int(piece.sum())
            neighbors = view[ndimage.binary_dilation(piece) & ~mask]
            neighbors = neighbors[neighbors > 0]
            if len(neighbors):
                view[piece] = np.bincount(neighbors).argmax()
                joined.append(size)
            elif size >= params["min_chromatin_size"]:
                # The first piece keeps the id of the object.
                view[piece] = next_id if kept else i
                next_id += 1 if kept else 0
                kept.append(size)
        outcome = "replaced by its chromatin" if kept else ("joined to a neighbor" if joined else "removed")
        records.append({"id": i, "center_zyx": center_of(mask, bb), "size": int(mask.sum()), "median": round(median, 3),
                        "outcome": outcome, "chromatin_sizes": kept, "joined_sizes": joined})
    return result, records


def add_missed_chromatin(result, segmentation, smoothed, params):
    """Add the bright, compact chromatin that the model has not segmented, e.g. a plate right after a division.

    Args:
        result: The segmentation to add the objects to, changed in-place.
        segmentation: The nuclei of the model. The overlap is taken with them, so that the signal of an object that
            'replace_by_chromatin' has reduced to its chromatin is not added again.
        smoothed: The smoothed relative intensity of the nucleus channel.
        params: The parameters, see POSTPROCESSING.

    Returns:
        A record for every added object.
    """
    from scipy import ndimage
    masses, _ = ndimage.label(smoothed > params["spot_threshold"])
    sizes = np.bincount(masses.ravel())
    overlap = np.bincount(masses[segmentation > 0], minlength=len(sizes)) / np.maximum(sizes, 1)
    missed = np.where((sizes >= params["min_spot_size"]) & (overlap < params["spot_max_overlap"]))[0]
    slices = ndimage.find_objects(masses)
    next_id = int(max(result.max(), segmentation.max())) + 1
    records = []
    for m in missed[missed > 0]:
        bb = slices[m - 1]
        view = result[bb]
        mask = (masses[bb] == m) & (view == 0)
        view[mask] = next_id
        records.append({"id": next_id, "center_zyx": center_of(mask, bb), "size": int(mask.sum()),
                        "overlap_with_objects": round(float(overlap[m]), 3)})
        next_id += 1
    return records


def postprocess_nuclei(segmentation, raw, params=POSTPROCESSING):
    """Correct the nuclei of the dividing cells: diffuse signal instead of chromatin and chromatin without an object.

    Args:
        segmentation: The nuclei of the model, (Z, Y, X).
        raw: The nucleus channel.
        params: The parameters, see POSTPROCESSING.

    Returns:
        The post-processed nuclei and the report of the changes.
    """
    from scipy import ndimage
    intensity = relative_intensity(raw, params["norm_percentiles"])
    smoothed = ndimage.gaussian_filter(intensity, params["smoothing_sigma"])
    diffuse = find_diffuse_objects(segmentation, intensity, params)
    result, replaced = replace_by_chromatin(segmentation, smoothed, diffuse, params)
    added = add_missed_chromatin(result, segmentation, smoothed, params)
    report = {"n_objects_model": len(np.unique(segmentation)) - 1, "n_objects": len(np.unique(result)) - 1,
              "diffuse_objects": replaced, "added_chromatin": added}
    return result, report


def run_postprocessing(runs, timepoints):
    """Post-process the nuclei of the runs in POSTPROCESSED_RUNS; writes 'TL<t>.tif' and the changes as 'TL<t>.json'."""
    for run in runs:
        if run not in POSTPROCESSED_RUNS:
            continue
        os.makedirs(os.path.dirname(postprocessed_path(run, timepoints[0])), exist_ok=True)
        for t in timepoints:
            out = postprocessed_path(run, t)
            if os.path.exists(out):
                continue
            assert os.path.exists(output_path(run, t)), f"{run}: TL{t} is not segmented yet."
            start = time.time()
            segmentation, report = postprocess_nuclei(tifffile.imread(output_path(run, t)),
                                                      load_channel(t, NUCLEUS_CHANNEL))
            with open(postprocessed_path(run, t, "json"), "w") as f:
                json.dump({"timepoint": t, **report}, f, indent=2)
            tifffile.imwrite(out + ".tmp", segmentation.astype("uint32"), compression="zlib")
            os.replace(out + ".tmp", out)
            print(f"{run} TL{t}: {report['n_objects_model']} -> {report['n_objects']} objects in "
                  f"{time.time() - start:.1f} s", flush=True)
            for record in report["diffuse_objects"]:
                print(f"    diffuse object {record['id']} at {record['center_zyx']}, {record['size']} voxels, median "
                      f"{record['median']}: {record['outcome']} {record['chromatin_sizes'] or ''}", flush=True)
            for record in report["added_chromatin"]:
                print(f"    added object {record['id']} at {record['center_zyx']}, {record['size']} voxels", flush=True)

        # The totals over all time points that are post-processed, also the ones of an earlier call.
        reports = []
        for t in TIMEPOINTS:
            if os.path.exists(postprocessed_path(run, t)):
                with open(postprocessed_path(run, t, "json")) as f:
                    reports.append(json.load(f))
        outcomes = [record["outcome"] for report in reports for record in report["diffuse_objects"]]
        outcomes = {outcome: outcomes.count(outcome) for outcome in sorted(set(outcomes))}
        print(f"{run}: {len(reports)} of {len(TIMEPOINTS)} time points post-processed, "
              f"{sum(r['n_objects_model'] for r in reports)} -> {sum(r['n_objects'] for r in reports)} objects; "
              f"diffuse objects: {outcomes}, added chromatin: {sum(len(r['added_chromatin']) for r in reports)}")


def predict_membrane(network, membrane):
    """The Hiera-U predictions for the membrane channel of the central tile, as a single in-plane tile.

    Every z-slice is normalized with its own 2nd / 98th percentile: the normalization that CELLS was set with.

    Returns:
        The foreground, the three distances and the boundary, (5, Z, Y, X).
    """
    import torch
    network.initialize(
        normalize_slices(membrane), ndim=3, z_block=HIERA_U_Z_TILE, z_halo=HIERA_U_Z_HALO, batch_size=None,
        norm_bounds=NORMALIZED,
    )
    # Rounded to float16, as the predictions were stored in the pilot that set CELLS.
    prediction = network.get_state()["prediction"].astype("float16").astype("float32")
    network.clear_state()
    torch.cuda.empty_cache()
    return prediction


def embryo_hull(membrane, sigma):
    """The embryo: the convex hull, in every z-slice, of the smoothed membrane channel above its Otsu threshold.

    The threshold alone misses the interior of the embryo, large cells with dim membranes.
    """
    from scipy import ndimage
    from skimage.filters import threshold_otsu
    from skimage.morphology import convex_hull_image
    smoothed = ndimage.gaussian_filter(membrane.astype("float32"), sigma)
    bright = smoothed > threshold_otsu(smoothed[:, ::4, ::4])
    bright = ndimage.binary_fill_holes(np.stack([ndimage.binary_fill_holes(z) for z in bright]))
    return np.stack([convex_hull_image(z) if z.any() else z for z in bright])


def seeded_watershed(heightmap, seeds, mask):
    """The watershed from the seeds within the mask; the seeds are part of the mask. Unreached parts stay 0."""
    from bioimage_cpp.segmentation import watershed
    seeds = np.ascontiguousarray(seeds, dtype="uint32")
    return watershed(heightmap, markers=seeds, mask=np.ascontiguousarray(mask | (seeds > 0))).astype("uint32")


def membrane_free_pairs(cells, membrane, settings):
    """Find the pairs of touching cells without a membrane between them.

    Args:
        cells: The cells, (Z, Y, X).
        membrane: The smoothed, relative membrane channel.
        settings: 'max_contrast' and 'min_face', see CELLS.

    Returns:
        The pairs as (id, id, voxel pairs across the contact face, contrast). The contrast is the mean membrane
        signal on the face relative to the mean in the interior of the two cells; about 1 without a membrane.
    """
    from scipy import ndimage
    offset = int(cells.max()) + 1
    keys, values = [], []
    border = np.zeros(cells.shape, dtype=bool)
    for axis in range(3):
        lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        first, second = cells[lower], cells[upper]
        border[lower] |= first != second
        border[upper] |= first != second
        face = (first != second) & (first > 0) & (second > 0)
        first, second = first[face].astype("int64"), second[face].astype("int64")
        keys.append(np.minimum(first, second) * offset + np.maximum(first, second))
        values.append(0.5 * (membrane[lower][face] + membrane[upper][face]))
    pairs, inverse, counts = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    on_face = np.bincount(inverse, weights=np.concatenate(values), minlength=len(pairs)) / counts
    first, second = pairs // offset, pairs % offset

    # The interior of a cell: 2 px in-plane from its border. A cell without interior has the level of all its voxels.
    in_plane = ndimage.generate_binary_structure(3, 1)[1:2]
    interior = np.where(ndimage.binary_dilation(border, structure=in_plane, iterations=2), 0, cells)
    index = np.arange(offset)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.asarray(ndimage.mean(membrane, labels=interior, index=index))
        whole = np.nan_to_num(np.asarray(ndimage.mean(membrane, labels=cells, index=index)))
    level = np.where(np.isfinite(level), level, whole)
    contrast = on_face / np.maximum(0.5 * (level[first] + level[second]), 1e-3)

    free = (counts >= settings["min_face"]) & (contrast <= settings["max_contrast"])
    return [(int(a), int(b), int(n), round(float(c), 3))
            for a, b, n, c in zip(first[free], second[free], counts[free], contrast[free])]


def join_cells(cells, pairs):
    """Join the cells of every pair; a joined cell gets the smallest of its ids."""
    parent = np.arange(int(cells.max()) + 1)

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    for first, second in pairs:
        first, second = find(first), find(second)
        parent[max(first, second)] = min(first, second)
    return np.array([find(cell) for cell in range(len(parent))], dtype="uint32")[cells]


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
    from scipy import ndimage
    depth = ndimage.distance_transform_edt(cell, sampling=sampling)
    seeds = nuclei & cell
    core, n = ndimage.label((depth > radius) | seeds)
    if n == 0:
        return cell
    # Without a nucleus voxel in the cell the body is the largest thick part.
    keep = np.unique(core[seeds]) if seeds.any() else [np.bincount(core.ravel())[1:].argmax() + 1]
    core = np.isin(core, keep)
    return cell & (ndimage.distance_transform_edt(~core, sampling=sampling) <= radius + 1)


def cut_leaks(cells, nuclei, settings):
    """Remove the thin parts of the cells that run along the outside of the embryo.

    A connected part of a cell outside of its body ('cell_body') is removed if it has at least 'min_leak_size' voxels
    and lies at the outside of the embryo: half of its voxels are within two radii of the background. Thin parts in
    the interior of the embryo stay, as removing them would leave holes.

    Args:
        cells: The cells, (Z, Y, X).
        nuclei: The nuclei, (Z, Y, X).
        settings: 'leak_radius', 'min_leak_size' and 'z_scale', see CELLS.

    Returns:
        The cells without these parts, and the removed parts as a list of [cell id, voxels].
    """
    from scipy import ndimage
    radius, sampling = settings["leak_radius"], (settings["z_scale"], 1, 1)
    to_outside = ndimage.distance_transform_edt(cells > 0, sampling=sampling)
    result, removed = cells.copy(), []
    for cell_id, box in enumerate(ndimage.find_objects(cells), start=1):
        if box is None:
            continue
        cell = np.pad(cells[box] == cell_id, 1)
        thin = (cell & ~cell_body(cell, np.pad(nuclei[box] > 0, 1), radius, sampling))[1:-1, 1:-1, 1:-1]
        if thin.sum() < settings["min_leak_size"]:
            continue
        parts, _ = ndimage.label(thin)
        sizes = np.bincount(parts.ravel())
        for part in np.flatnonzero(sizes >= settings["min_leak_size"]):
            part_mask = parts == part
            if part > 0 and np.median(to_outside[box][part_mask]) <= 2 * radius:
                result[box][part_mask] = 0
                removed.append([cell_id, int(sizes[part])])
    return result, sorted(removed, key=lambda entry: -entry[1])


def segment_cells(prediction, membrane, nuclei, params, settings=CELLS):
    """Segment one cell per nucleus.

    Args:
        prediction: The Hiera-U predictions for the membrane channel, see 'predict_membrane'.
        membrane: The membrane channel, (Z, Y, X).
        nuclei: The nuclei, (Z, Y, X); the seeds.
        params: The parameters of the Hiera-U post-processing: 'foreground_weight' and 'boundary_weight' of its
            height map and its 'foreground_threshold'.
        settings: See CELLS.

    Returns:
        The cells and the report: the joined pairs, the removed parts and the share of the embryo that is covered.
    """
    from scipy import ndimage
    from micro_sam.v2.postprocessing import watershed_heightmap

    # The relative membrane channel is rounded to float16, as it was stored in the pilot that set CELLS.
    relative = membrane.astype("float32")
    lower, upper = np.percentile(relative, settings["membrane_percentiles"])
    relative = ((relative - lower) / (upper - lower)).astype("float16").astype("float32")
    smoothed = ndimage.gaussian_filter(relative, settings["membrane_smoothing"])

    # The height map of 'flow_instance_segmentation' (foreground, distances and boundary), plus the membrane.
    heightmap = watershed_heightmap(prediction[0], prediction[1:4], params["foreground_weight"])
    heightmap += np.float32(params["boundary_weight"]) * np.clip(prediction[4], 0, 1)
    heightmap = np.ascontiguousarray(heightmap, dtype="float32")
    heightmap += np.float32(settings["membrane_weight"]) * smoothed
    foreground = prediction[0] > params["foreground_threshold"]

    # The pairs without a membrane are found on the cells within the foreground of the model: in the dim interior of
    # the embryo the contrast of a membrane is as low as without one.
    pairs = membrane_free_pairs(seeded_watershed(heightmap, nuclei, foreground), smoothed, settings)
    embryo = embryo_hull(membrane, settings["embryo_smoothing"])
    cells = seeded_watershed(heightmap, nuclei, foreground | embryo)
    cells = join_cells(cells, [pair[:2] for pair in pairs])
    cells, removed = cut_leaks(cells, nuclei, settings)
    report = {"n_cells": len(np.unique(cells)) - 1, "n_nuclei": len(np.unique(nuclei)) - 1, "joined_pairs": pairs,
              "removed_parts": removed, "removed_voxels": sum(size for _, size in removed),
              "embryo_covered": round(float(np.mean(cells[embryo] > 0)), 4)}
    return cells, report


def run_cell_segmentation(timepoints):
    """Segment the cells of WATERSHED_RUN; writes 'TL<t>.tif' and the report of the time point as 'TL<t>.json'."""
    import torch
    todo = [t for t in timepoints if not os.path.exists(output_path(WATERSHED_RUN, t))]
    missing = [t for t in todo if not os.path.exists(final_path(NUCLEI_RUN, t))]
    if missing:
        print(f"{WATERSHED_RUN}: no post-processed nuclei of {NUCLEI_RUN} for {len(missing)} time points, e.g. "
              f"{missing[:5]}; these are skipped.")
    todo = [t for t in todo if t not in missing]
    if not todo:
        return
    os.makedirs(run_dir(WATERSHED_RUN), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, params = load_hiera_u(device), load_hiera_u_params()
    for t in todo:
        start = time.time()
        membrane, nuclei = load_channel(t, MEMBRANE_CHANNEL), tifffile.imread(final_path(NUCLEI_RUN, t))
        # The central tile holds the embryo; the nuclei are segmented in it as well.
        tile_shape, halo, _ = default_tiling(membrane.shape)
        crop = (slice(None), *center_crop(membrane.shape, tile_shape, halo))
        shift = SEED_SHIFTS.get(t, (0, 0))
        seeds = nuclei[crop]
        if any(shift):  # The embryo is far from the border of the tile, so nothing wraps around.
            seeds = np.roll(seeds, shift, axis=(1, 2))
        cells, report = segment_cells(predict_membrane(network, membrane[crop]), membrane[crop], seeds, params)
        segmentation = np.zeros(membrane.shape, dtype="uint32")
        segmentation[crop] = cells
        report = {"timepoint": t, "nuclei_shift_yx": list(shift), **report, "seconds": round(time.time() - start, 1)}
        out = output_path(WATERSHED_RUN, t)
        with open(out.replace(".tif", ".json"), "w") as f:
            json.dump(report, f, indent=2)
        tifffile.imwrite(out + ".tmp", segmentation, compression="zlib")
        os.replace(out + ".tmp", out)
        print(f"{WATERSHED_RUN} TL{t}: {report['n_cells']} cells for {report['n_nuclei']} nuclei, "
              f"{len(report['joined_pairs'])} pairs joined, {len(report['removed_parts'])} leaked parts removed "
              f"({report['removed_voxels']} voxels), embryo covered {report['embryo_covered']}, "
              f"{report['seconds']} s", flush=True)


def run_attrs(run):
    if run == WATERSHED_RUN:
        return {"input": "Ch1 (membrane)", "engine": "watershed from the nuclei, see 'segment_cells'",
                "model": "hvit_t_cells + Hiera-U", "checkpoint": HIERA_U_CHECKPOINT,
                "parameters": json.dumps(load_hiera_u_params()), "z_tile": HIERA_U_Z_TILE, "z_halo": HIERA_U_Z_HALO,
                "tiling": "a single in-plane tile, the central default tile with its halo",
                "nuclei": f"{NUCLEI_RUN}, post-processed", "settings": json.dumps(CELLS),
                "nuclei_shifts_yx": json.dumps(SEED_SHIFTS), "timepoints": TIMEPOINTS, "interval_min": INTERVAL_MIN}
    inp, model = RUNS[run]
    channels = {"nuclei": "Ch2 (nuclei)", "cells_membrane": "Ch1 (membrane)",
                "cells_both": "RGB = (Ch1 membrane, Ch2 nuclei, zeros)"}[inp]
    attrs = {"input": channels, "engine": "ais", "timepoints": TIMEPOINTS, "interval_min": INTERVAL_MIN}
    if model == "hvit_l_cells":
        attrs.update(model="hvit_l_cells (default decoder)", parameters="library defaults")
    else:
        attrs.update(model="hvit_t_cells + Hiera-U", checkpoint=HIERA_U_CHECKPOINT,
                     parameters=json.dumps(load_hiera_u_params()), z_tile=HIERA_U_Z_TILE, z_halo=HIERA_U_Z_HALO)
        settings = HIERA_U_SETTINGS.get(inp, {})
        if settings.get("norm_percentiles"):
            attrs.update(normalization=f"{settings['norm_percentiles']} percentiles of the volume of a time point")
        if settings.get("center_tile"):
            attrs.update(tiling="a single in-plane tile, the central default tile with its halo")
    if run in POSTPROCESSED_RUNS:
        attrs.update(postprocessing=json.dumps(POSTPROCESSING))
    return attrs


def merge(runs):
    """Write the segmentations of all time points of every run to '<OUTPUT_DIR>/<run>.h5', (T, Z, Y, X)."""
    for run in runs:
        paths = [final_path(run, t) for t in TIMEPOINTS]
        missing = [t for t, path in zip(TIMEPOINTS, paths) if not os.path.exists(path)]
        assert not missing, f"{run}: {len(missing)} of {len(TIMEPOINTS)} time points missing, e.g. {missing[:5]}"
        shape = (len(TIMEPOINTS),) + tifffile.imread(paths[0]).shape
        path = os.path.join(OUTPUT_DIR, f"{run}.h5")
        with h5py.File(path + ".tmp", "w") as f:
            ds = f.create_dataset("segmentation", shape=shape, dtype="uint32", chunks=CHUNKS, compression="gzip")
            ds.attrs["axes"] = "tzyx"
            for key, value in run_attrs(run).items():
                ds.attrs[key] = value
            for i, p in enumerate(paths):
                ds[i] = tifffile.imread(p)
        os.replace(path + ".tmp", path)
        print(f"Saved {shape} to {path}")


def nuclei_per_cell(cells, nuclei):
    """The number of nuclei per cell: a nucleus belongs to the cell that holds more than half of its voxels."""
    mask = nuclei > 0
    pairs, counts = np.unique(np.stack([nuclei[mask], cells[mask]]), axis=1, return_counts=True)
    nucleus_ids, sizes = np.unique(nuclei[mask], return_counts=True)
    size_of = dict(zip(nucleus_ids.tolist(), sizes.tolist()))
    owners = [cell for (nucleus, cell), count in zip(pairs.T.tolist(), counts.tolist())
              if cell != 0 and count > 0.5 * size_of[nucleus]]
    cell_ids = np.unique(cells)[1:]
    n_nuclei = dict.fromkeys(cell_ids.tolist(), 0)
    for cell in owners:
        n_nuclei[cell] += 1
    return np.array(list(n_nuclei.values())), len(owners), len(nucleus_ids)


def summary(timepoints):
    rows = []
    for t in timepoints:
        done = [run for run in ALL_RUNS if os.path.exists(final_path(run, t))]
        segmentations = {run: tifffile.imread(final_path(run, t)) for run in done}
        for run, seg in segmentations.items():
            inp, model = RUNS.get(run, ("cells", "hiera_u_hvit_t"))
            sizes = np.bincount(seg.ravel())[1:]
            sizes = sizes[sizes > 0]
            row = {"run": run, "timepoint": t, "n_objects": len(sizes),
                   "median_volume": float(np.median(sizes)) if len(sizes) else 0.0}
            nuclei = segmentations.get(f"nuclei_{model}")
            if inp != "nuclei" and nuclei is not None:
                n_nuclei, n_assigned, n_total = nuclei_per_cell(seg, nuclei)
                row.update(
                    cells_with_one_nucleus=float(np.mean(n_nuclei == 1)) if len(n_nuclei) else 0.0,
                    cells_without_nucleus=float(np.mean(n_nuclei == 0)) if len(n_nuclei) else 0.0,
                    nuclei_in_a_cell=n_assigned / max(n_total, 1),
                )
            rows.append(row)
            print(row, flush=True)
    import pandas as pd
    table = pd.DataFrame(rows)
    path = os.path.join(OUTPUT_DIR, "summary.tsv")
    table.to_csv(path, sep="\t", index=False)
    print(f"Saved {path}")
    print(table.groupby("run").mean(numeric_only=True).drop(columns="timepoint").round(3).to_string())


def lazy_timepoints(paths, cache_size=2):
    """The volumes of the tif files as one array (t, z, y, x) that reads a time point only when it is shown.

    Args:
        paths: The tif files, one per time point, with the same shape and data type.
        cache_size: The number of time points that are kept in memory.

    Returns:
        The dask array.
    """
    from functools import lru_cache

    import dask
    import dask.array as da

    series = tifffile.TiffFile(paths[0]).series[0]
    read = dask.delayed(lru_cache(maxsize=cache_size)(tifffile.imread), pure=True)
    return da.stack([da.from_delayed(read(path), shape=series.shape, dtype=series.dtype) for path in paths])


def view(timepoints, runs):
    """Show the two channels and the runs in napari. A time point is read when it is shown, so all 86 fit."""
    import napari
    viewer = napari.Viewer()
    for channel, name in ((MEMBRANE_CHANNEL, "membrane (Ch1)"), (NUCLEUS_CHANNEL, "nuclei (Ch2)")):
        paths = [os.path.join(INPUT_DIR, f"img_TL{t}_Ch{channel}.tif") for t in timepoints]
        image = lazy_timepoints(paths)
        # The contrast limits are given, otherwise napari reads the full series for them.
        limits = np.percentile(tifffile.imread(paths[0])[::2, ::4, ::4], [1, 99.9])
        viewer.add_image(image, name=name, blending="additive", contrast_limits=limits,
                         colormap="magenta" if channel == MEMBRANE_CHANNEL else "green")
    for run in runs:
        # For a post-processed run both, the output of the model and the post-processed result.
        versions = [(run, output_path)]
        if run in POSTPROCESSED_RUNS:
            versions.append((f"{run}_postprocessed", postprocessed_path))
        for name, get_path in versions:
            if all(os.path.exists(get_path(run, t)) for t in timepoints):
                viewer.add_labels(lazy_timepoints([get_path(run, t) for t in timepoints]), name=name, visible=False)
    viewer.dims.axis_labels = ("t", "z", "y", "x")
    # The title names the time point, as the slider only counts the positions.
    viewer.dims.events.current_step.connect(
        lambda event: setattr(viewer, "title", f"TL{timepoints[viewer.dims.current_step[0]]}")
    )
    viewer.title = f"TL{timepoints[viewer.dims.current_step[0]]}"
    napari.run()


def parse_timepoints(values):
    timepoints = []
    for value in values:
        start, _, stop = value.partition("-")
        timepoints.extend(range(int(start), int(stop or start) + 1, 5))
    unknown = sorted(set(timepoints) - set(TIMEPOINTS))
    assert not unknown, f"Not a time point of the data: {unknown}"
    return timepoints


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-t", "--timepoints", nargs="+", default=[f"{TIMEPOINTS[0]}-{TIMEPOINTS[-1]}"],
        help="Time points (TL numbers) or ranges, e.g. '50 250 475' or '50-100'."
    )
    parser.add_argument("--runs", nargs="+", default=list(ALL_RUNS), choices=ALL_RUNS,
                        help="The runs to segment, post-process, merge or show; default: all.")
    parser.add_argument("--postprocess", action="store_true",
                        help="Post-process the nuclei of the runs in POSTPROCESSED_RUNS (needs their segmentation).")
    parser.add_argument("--merge", action="store_true", help="Merge all time points of the runs into one h5 each.")
    parser.add_argument("--summary", action="store_true", help="Write summary.tsv for the time points.")
    parser.add_argument("--view", action="store_true", help="Show the time points in napari.")
    args = parser.parse_args()

    timepoints = parse_timepoints(args.timepoints)
    if args.postprocess:
        run_postprocessing(args.runs, timepoints)
    elif args.merge:
        merge(args.runs)
    elif args.summary:
        summary(timepoints)
    elif args.view:
        view(timepoints, args.runs)
    else:
        run_segmentation([run for run in args.runs if run in RUNS], timepoints)
        if WATERSHED_RUN in args.runs:
            run_cell_segmentation(timepoints)


if __name__ == "__main__":
    main()
