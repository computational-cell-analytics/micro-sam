"""Tracking of the nuclei in the Platynereis time-lapse with 2.5 min interval (huisken_data/classic_lsm/
timelapse_2.5min), on the post-processed nuclei of 'segment_huisken_timelapse_2p5min.py'.

The approach is the one of the 3-6 hpf time-lapse ('explore_huisken_data.py --track_nuclei / --fix_tracks'):
- The pretrained 'ctc' model of trackastra predicts the associations between the nuclei of nearby time points, from
  the nucleus channel and the segmentation. Every time point is normalized with its own percentiles
  (NORM_PERCENTILES, the default of trackastra). A time point without nuclei is left out, so that the tracks link
  the time points before and after it.
- The associations are linked with the ILP and delta_t = 3 (a link can skip up to two time points), the setting of
  the accepted 3-6 hpf result. '--compare' prints the lineage statistics for the other settings.
- The lineage is fixed afterwards ('fix_lineage'): a daughter of at most SHORT_DAUGHTER_LENGTH time points that does
  not divide is a piece of its sister and merged into it, and a track with a single child (a gap link) is merged
  with the child.

Only the bounding box of the nuclei of the tracked time points goes to the model, because the embryo covers less than
a fifth of the frame. The results are in OUTPUT_DIR/nuclei_tracking: '<name>.h5' with the linked tracks and
'<name>_fixed.h5' with the fixed lineage, each with
- 'segmentation': (T, Z, Y, X), the nuclei with the id of their track,
- 'lineage': (track_id, t_start, t_end, parent_id), the format of the cell tracking challenge,
- 'tracks': (track_id, t, z, y, x), the centers of the nuclei for napari,
- 'timepoints': the TL number of each index of the time axis; 't', 't_start' and 't_end' are indices into it.
The name is 'nuclei_tracks' for the whole time-lapse and 'nuclei_tracks_TL<first>-<last>' for a part of it.

Usage:
    python track_huisken_timelapse_2p5min.py  # the whole time-lapse, on one GPU
    python track_huisken_timelapse_2p5min.py -t 250-300  # only these time points
    python track_huisken_timelapse_2p5min.py --compare -t 250-300  # greedy and ILP linking with delta_t 1 to 3
    python track_huisken_timelapse_2p5min.py --fix  # only the fix of the lineage, from '<name>.h5'
    python track_huisken_timelapse_2p5min.py --view_lineages  # the nuclei as points, colored by their lineage
    python track_huisken_timelapse_2p5min.py --view -t 250-300  # raw data, segmentations and tracks of a time range
Both viewers show the fixed tracks of the whole time-lapse, restricted to the time points of '-t' if it is given;
'--tracks_path' selects another result. '--view' reads a time point when it is shown, '--view_lineages' reads only
the tracks.
"""

import os
import json
import time
import argparse
import colorsys
from collections import Counter

import h5py
import tifffile
import numpy as np
from scipy import ndimage

import segment_huisken_timelapse_2p5min as base


TRACKING_DIR = os.path.join(base.OUTPUT_DIR, "nuclei_tracking")
TRACKASTRA_MODEL = "ctc"
TRACKING_MODES = ("greedy", "greedy_nodiv", "ilp")
# The linking of the accepted result of the 3-6 hpf time-lapse.
DEFAULT_MODE, DEFAULT_DELTA_T = "ilp", 3
NORM_PERCENTILES = (1, 99.8)
# A daughter of at most this many time points is a piece of its sister, not a division.
SHORT_DAUGHTER_LENGTH = 2
# The margin (z, y, x) around the bounding box of the nuclei.
CROP_MARGIN = (2, 16, 16)
# The size of the points of '--view_lineages' in px; a nucleus is 20 to 35 px wide.
POINT_SIZE = 14
LINEAGE_COLUMNS = ["track_id", "t_start", "t_end", "parent_id"]
TRACK_COLUMNS = ["track_id", "t", "z", "y", "x"]


def nuclei_path(t):
    return base.final_path(base.NUCLEI_RUN, t)


def get_name(timepoints):
    if tuple(timepoints) == base.TIMEPOINTS:
        return "nuclei_tracks"
    return f"nuclei_tracks_TL{timepoints[0]}-{timepoints[-1]}"


def get_bounding_box(timepoints):
    """The bounding box (z, y, x) of the nuclei of all time points with CROP_MARGIN, and the shape of a volume."""
    lower, upper, shape = None, None, None
    for t in timepoints:
        nuclei = tifffile.imread(nuclei_path(t))
        shape = nuclei.shape
        coords = [np.flatnonzero(nuclei.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
        if len(coords[0]) == 0:
            continue
        start, stop = np.array([c[0] for c in coords]), np.array([c[-1] + 1 for c in coords])
        lower = start if lower is None else np.minimum(lower, start)
        upper = stop if upper is None else np.maximum(upper, stop)
    assert lower is not None, "No nuclei in the time points."
    lower = np.maximum(lower - CROP_MARGIN, 0)
    upper = np.minimum(upper + CROP_MARGIN, shape)
    return tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper)), shape


def load_timepoints(timepoints, crop):
    """The normalized nucleus channel (float32) and the nuclei of the time points within the crop, (T, Z, Y, X).

    The nuclei are uint16, because trackastra makes several copies of them (3.4 GB each for the whole time-lapse).
    """
    shape = (len(timepoints),) + tuple(s.stop - s.start for s in crop)
    raw, nuclei = np.zeros(shape, dtype="float32"), np.zeros(shape, dtype="uint16")
    for i, t in enumerate(timepoints):
        frame = base.load_channel(t, base.NUCLEUS_CHANNEL)[crop].astype("float32")
        lower, upper = np.percentile(frame, NORM_PERCENTILES)
        raw[i] = np.clip((frame - lower) / max(upper - lower, 1e-6), 0, 1)
        frame = tifffile.imread(nuclei_path(t))[crop]
        assert frame.max() <= np.iinfo(nuclei.dtype).max
        nuclei[i] = frame
    return raw, nuclei


def predict_associations(raw, nuclei):
    """Predict the associations between the nuclei of nearby time points with trackastra.

    Args:
        raw: The normalized nucleus channel, (T, Z, Y, X).
        nuclei: The nuclei, (T, Z, Y, X).

    Returns:
        The model, the predictions and the indices of the time points with nuclei, which are the ones tracked.
    """
    import torch
    from trackastra.model import Trackastra
    from trackastra.data import build_windows, get_features
    from trackastra.model.predict import predict_windows

    frames = np.array([i for i in range(len(nuclei)) if nuclei[i].any()])
    skipped = sorted(set(range(len(nuclei))) - set(frames.tolist()))
    print(f"Tracking {len(frames)} of {len(nuclei)} time points" + (f", without the indices {skipped}" * bool(skipped)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Trackastra.from_pretrained(TRACKASTRA_MODEL, device=device)
    model.transformer.eval()
    # The steps of 'Trackastra._predict'. The window of the model covers the links over up to window - 1 time points.
    window = model.transformer.config["window"]
    if skipped:  # Indexing with the frames copies the data, which is only needed if a time point is left out.
        raw, nuclei = raw[frames], nuclei[frames]
    features = get_features(
        detections=nuclei, imgs=raw, features=model.train_args["features"],
        ndim=model.transformer.config["coord_dim"],
    )
    windows = build_windows(features, window_size=window, as_torch=True)
    predictions = predict_windows(
        windows=windows, features=features, model=model.transformer, delta_t=window - 1, spatial_dim=nuclei.ndim - 1,
        batch_size=model.batch_size,
    )
    return model, predictions, frames


def link_associations(model, predictions, mode, delta_t):
    """Link the nuclei with greedy or ILP linking. 'delta_t' > 1 links over gaps of up to delta_t - 1 time points."""
    return model._track_from_predictions(predictions, mode=mode, delta_t=delta_t)


def get_graph_stats(graph):
    """Count the divisions, the broken tracks and the nuclei of the last time point that trace back to the first one."""
    import networkx as nx

    times = {node: graph.nodes[node]["time"] for node in graph}
    first, last = min(times.values()), max(times.values())
    roots = [n for n in graph if graph.in_degree(n) == 0]
    traced = set()
    for founder in (n for n in roots if times[n] == first):
        traced |= {n for n in nx.descendants(graph, founder) if times[n] == last}
    n_last = sum(1 for t in times.values() if t == last)
    return {
        "divisions": sum(1 for n in graph if graph.out_degree(n) == 2),
        "starts without parent": sum(1 for n in roots if times[n] > first),
        "single time point": sum(1 for n in roots if graph.out_degree(n) == 0),
        "gap links": sum(1 for u, v in graph.edges if times[v] - times[u] > 1),
        "last t traced to first t": f"{len(traced)}/{n_last}",
    }


def get_lineage_stats(lineage, tracks):
    """The same counts as 'get_graph_stats' for a lineage (track_id, t_start, t_end, parent_id) and its tracks."""
    parents = {int(track_id): int(parent) for track_id, _, _, parent in lineage}
    starts = {int(track_id): int(t_start) for track_id, t_start, _, _ in lineage}
    n_children = Counter(parent for parent in parents.values() if parent > 0)
    n_frames = Counter(tracks[:, 0].astype(int))
    first, last = int(tracks[:, 1].min()), int(tracks[:, 1].max())
    last_ids = np.unique(tracks[tracks[:, 1] == last, 0]).astype(int)
    traced = 0
    for track_id in last_ids:
        while parents[track_id] > 0:
            track_id = parents[track_id]
        traced += starts[track_id] == first
    return {
        "tracks": len(lineage),
        "divisions": sum(1 for n in n_children.values() if n == 2),
        "single children": sum(1 for n in n_children.values() if n == 1),
        "starts without parent": sum(1 for i in parents if parents[i] == 0 and starts[i] > first),
        "single time point": sum(1 for n in n_frames.values() if n == 1),
        "last t traced to first t": f"{traced}/{len(last_ids)}",
    }


def format_stats(stats):
    return ", ".join(f"{key}: {value}" for key, value in stats.items())


def get_napari_tracks(segmentation, offset=(0, 0, 0)):
    """Get the tracks as napari (track_id, t, z, y, x) rows from the centers of the tracked nuclei."""
    rows = []
    for t, frame in enumerate(segmentation):
        ids = np.unique(frame)
        ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        centers = np.array(ndimage.center_of_mass(frame > 0, frame, ids)) + np.array(offset)
        rows.extend([(track_id, t, *center) for track_id, center in zip(ids, centers)])
    return np.array(rows, dtype="float32").reshape(-1, 5)


def fix_lineage(lineage, tracks):
    """Merge the false divisions and the gap links of the lineage.

    A daughter whose track and its gap links cover at most SHORT_DAUGHTER_LENGTH time points is merged into its
    sister. Then each track with one child is merged with the child.

    Args:
        lineage: The lineage, (track_id, t_start, t_end, parent_id) rows.
        tracks: The napari tracks, (track_id, t, z, y, x) rows.

    Returns:
        The fixed lineage and the map from each old track id to its new id.
    """
    rows = {int(track_id): [int(t_start), int(t_end), int(parent)] for track_id, t_start, t_end, parent in lineage}
    n_frames = Counter(tracks[:, 0].astype(int))
    new_ids = {track_id: track_id for track_id in rows}

    def get_children(track_id):
        return [child for child, (_, _, parent) in rows.items() if parent == track_id]

    def get_chain(track_id):
        chain = [track_id]
        while len(get_children(chain[-1])) == 1:
            chain.extend(get_children(chain[-1]))
        return chain

    def merge(track_id, target):
        rows[target][0] = min(rows[target][0], rows[track_id][0])
        rows[target][1] = max(rows[target][1], rows[track_id][1])
        for child in get_children(track_id):
            rows[child][2] = target
        del rows[track_id]
        new_ids[track_id] = target

    last = int(tracks[:, 1].max())
    n_short = 0
    for parent in sorted(rows):
        children = get_children(parent) if parent in rows else []
        if len(children) != 2:
            continue
        chains = [get_chain(child) for child in children]
        lengths = [sum(n_frames[track_id] for track_id in chain) for chain in chains]
        # A daughter that divides again or reaches the end of the time-lapse is not a piece of its sister.
        candidates = [
            i for i in range(2) if lengths[i] <= SHORT_DAUGHTER_LENGTH and not get_children(chains[i][-1])
            and rows[chains[i][-1]][1] < last
        ]
        if not candidates:
            continue
        short = min(candidates, key=lambda i: lengths[i])
        for track_id in chains[short]:
            merge(track_id, children[1 - short])
        n_short += 1

    n_gaps = 0
    for track_id in sorted(rows, key=lambda i: rows[i][0]):
        while track_id in rows and len(get_children(track_id)) == 1:
            merge(get_children(track_id)[0], track_id)
            n_gaps += 1
    print(f"Merged {n_short} short daughters into their sisters and {n_gaps} tracks into their parents")

    for track_id in new_ids:
        while new_ids[new_ids[track_id]] != new_ids[track_id]:
            new_ids[track_id] = new_ids[new_ids[track_id]]
    fixed = np.array([[track_id, *row] for track_id, row in sorted(rows.items())], dtype="int64").reshape(-1, 4)
    return fixed, new_ids


def save_tracks(path, segmentation, crop, shape, lineage, tracks, timepoints, attrs):
    """Save the tracked nuclei, at their place in the full frames, with the lineage and the tracks."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path + ".tmp", "w") as f:
        ds = f.create_dataset(
            "segmentation", shape=(len(timepoints),) + tuple(shape), dtype="uint32", chunks=base.CHUNKS,
            compression="gzip",
        )
        for i, frame in enumerate(segmentation):
            ds[(i,) + tuple(crop)] = frame
        ds.attrs["axes"] = "tzyx"
        ds.attrs["crop_zyx"] = [[s.start, s.stop] for s in crop]
        for key, value in attrs.items():
            ds.attrs[key] = value
        f.create_dataset("lineage", data=lineage).attrs["columns"] = LINEAGE_COLUMNS
        f.create_dataset("tracks", data=tracks).attrs["columns"] = TRACK_COLUMNS
        f.create_dataset("timepoints", data=np.array(timepoints, dtype="int64"))
    os.replace(path + ".tmp", path)
    print(f"Saved the tracks to {path}")


def load_tracks(path):
    """Load the tracked nuclei within their crop, the crop, the lineage, the tracks, the time points and the attrs."""
    with h5py.File(path, "r") as f:
        ds = f["segmentation"]
        attrs = dict(ds.attrs)
        crop = tuple(slice(int(start), int(stop)) for start, stop in attrs.pop("crop_zyx"))
        segmentation = np.stack([ds[(i,) + crop] for i in range(ds.shape[0])])
        return segmentation, crop, ds.shape[1:], f["lineage"][:], f["tracks"][:], f["timepoints"][:], attrs


def track_nuclei(timepoints, mode, delta_t, path):
    """Track the nuclei of the time points with trackastra and save the tracked nuclei and the lineage."""
    from trackastra.tracking import apply_solution_graph_to_masks, graph_to_ctc

    start = time.time()
    crop, shape = get_bounding_box(timepoints)
    raw, nuclei = load_timepoints(timepoints, crop)
    print(f"Loaded {raw.shape} (crop {[(s.start, s.stop) for s in crop]}) in {time.time() - start:.0f} s", flush=True)

    start = time.time()
    model, predictions, frames = predict_associations(raw, nuclei)
    print(f"Predicted the associations in {time.time() - start:.0f} s", flush=True)
    del raw
    start = time.time()
    graph = link_associations(model, predictions, mode, delta_t)
    all_frames = len(frames) == len(nuclei)
    tracked = apply_solution_graph_to_masks(graph, nuclei if all_frames else nuclei[frames])
    ctc_tracks, labels = graph_to_ctc(graph, tracked)
    del tracked
    print(f"Linked {len(ctc_tracks)} tracks with {mode}, delta_t {delta_t}, in {time.time() - start:.0f} s", flush=True)
    assert ctc_tracks["label"].max() <= np.iinfo(labels.dtype).max

    if all_frames:
        segmentation = labels
    else:
        segmentation = np.zeros(nuclei.shape, dtype=labels.dtype)
        segmentation[frames] = labels
    # The times of the lineage are indices of the tracked frames; map them to the indices of all time points.
    lineage = ctc_tracks[["label", "t1", "t2", "parent"]].to_numpy().astype("int64").reshape(-1, 4)
    lineage[:, 1], lineage[:, 2] = frames[lineage[:, 1]], frames[lineage[:, 2]]
    tracks = get_napari_tracks(segmentation, offset=[s.start for s in crop])
    assert set(np.unique(tracks[:, 0]).astype(int)) <= set(lineage[:, 0].tolist())

    n_objects = [len(np.unique(frame)) - 1 for frame in nuclei]
    n_tracked = [len(np.unique(frame)) - 1 for frame in segmentation]
    print(f"Nuclei per time point: {sum(n_objects)} segmented, {sum(n_tracked)} in the tracks")
    print("Linked:", format_stats(get_lineage_stats(lineage, tracks)))
    attrs = {
        "nuclei": f"{base.NUCLEI_RUN}, post-processed", "model": TRACKASTRA_MODEL, "mode": mode, "delta_t": delta_t,
        "norm_percentiles": NORM_PERCENTILES, "interval_min": base.INTERVAL_MIN,
    }
    save_tracks(path, segmentation, crop, shape, lineage, tracks, timepoints, attrs)


def fix_tracks(path):
    """Fix the lineage of the tracked nuclei and save it with the relabeled nuclei to '<name>_fixed.h5'.

    Returns:
        The statistics of the lineage before and after the fix.
    """
    segmentation, crop, shape, lineage, tracks, timepoints, attrs = load_tracks(path)
    before = get_lineage_stats(lineage, tracks)
    lineage, new_ids = fix_lineage(lineage, tracks)

    relabel = np.zeros(int(segmentation.max()) + 1, dtype="uint32")
    for track_id, new_id in new_ids.items():
        relabel[track_id] = new_id
    segmentation = relabel[segmentation]
    tracks = get_napari_tracks(segmentation, offset=[s.start for s in crop])
    after = get_lineage_stats(lineage, tracks)
    print("Fixed:", format_stats(after))

    attrs["short_daughter_length"] = SHORT_DAUGHTER_LENGTH
    output_path = path.replace(".h5", "_fixed.h5")
    save_tracks(output_path, segmentation, crop, shape, lineage, tracks, timepoints, attrs)
    stats = {"timepoints": [int(t) for t in timepoints], "linked": before, "fixed": after}
    with open(output_path.replace(".h5", ".json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def compare_tracking(timepoints, modes=("greedy", "ilp"), delta_ts=(1, 2, 3)):
    """Predict the associations once, then link them with each mode and delta_t and print the lineage statistics."""
    crop, _ = get_bounding_box(timepoints)
    raw, nuclei = load_timepoints(timepoints, crop)
    model, predictions, _ = predict_associations(raw, nuclei)
    for mode in modes:
        for delta_t in delta_ts:
            start = time.time()
            graph = link_associations(model, predictions, mode, delta_t)
            stats = format_stats(get_graph_stats(graph))
            print(f"{mode} delta_t={delta_t} ({time.time() - start:.0f} s): {stats}", flush=True)


def get_lineage_ids(lineage):
    """Map each track to its lineage, the id of the track without a parent that it descends from, and to its
    generation, the number of divisions since that track.
    """
    parents = {int(track_id): int(parent) for track_id, _, _, parent in lineage}
    roots, generations = {}, {}
    for track_id in parents:
        root, generation = track_id, 0
        while parents[root] > 0:
            root, generation = parents[root], generation + 1
        roots[track_id], generations[track_id] = root, generation
    return roots, generations


def get_lineage_colors(lineage_ids):
    """One color (RGBA) per lineage: evenly spaced hues at three levels of saturation and brightness, with the hues
    of the levels offset against each other. Lineages with consecutive ids differ in the level.
    """
    levels = ((0.9, 1.0), (0.5, 1.0), (1.0, 0.6))
    n_hues = int(np.ceil(len(lineage_ids) / len(levels)))
    colors = {}
    for i, lineage_id in enumerate(sorted(lineage_ids)):
        level, k = i % len(levels), i // len(levels)
        hue = (k + level / len(levels)) / n_hues
        colors[lineage_id] = (*colorsys.hsv_to_rgb(hue, *levels[level]), 1.0)
    return colors


def load_track_tables(path, timepoints=None):
    """Load the lineage and the tracks, without the nuclei, optionally for a part of the tracked time points.

    Args:
        path: The h5 file with the tracks.
        timepoints: The time points (TL numbers) to keep, by default all of the file.

    Returns:
        The lineage of all tracks, the tracks (track_id, t, z, y, x) of the time points, sorted by track and time
        and with t as index into these time points, the index of each time point in the file and the time points.
    """
    with h5py.File(path, "r") as f:
        lineage, tracks, all_timepoints = f["lineage"][:], f["tracks"][:], f["timepoints"][:].tolist()
    timepoints = all_timepoints if timepoints is None else sorted(timepoints)
    missing = sorted(set(timepoints) - set(all_timepoints))
    assert not missing, f"{path} does not have the time points {missing}"
    indices = [all_timepoints.index(t) for t in timepoints]
    tracks = tracks[np.isin(tracks[:, 1], indices)]
    tracks[:, 1] = np.searchsorted(indices, tracks[:, 1])
    tracks = tracks[np.lexsort((tracks[:, 1], tracks[:, 0]))]
    return lineage, tracks, indices, timepoints


def get_lineage_points(path, timepoints=None):
    """The centers of the tracked nuclei as points with their lineage. Only the tracks are read, not the nuclei.

    Args:
        path: The h5 file with the tracks.
        timepoints: The time points (TL numbers) to show, by default all of the file.

    Returns:
        The points (t, z, y, x), their features (track id, lineage, generation, time point), their colors (RGBA,
        one color per lineage) and the time points of the time axis.
    """
    import pandas as pd

    lineage, tracks, _, timepoints = load_track_tables(path, timepoints)
    roots, generations = get_lineage_ids(lineage)
    track_ids = tracks[:, 0].astype("int64")
    features = pd.DataFrame({
        "track_id": track_ids,
        "lineage": [roots[track_id] for track_id in track_ids],
        "generation": [generations[track_id] for track_id in track_ids],
        "timepoint": np.array(timepoints)[tracks[:, 1].astype("int64")],
    })
    # The colors are set from all lineages of the file, so a lineage has the same color for any choice of time points.
    lineage_colors = get_lineage_colors(set(roots.values()))
    colors = np.array([lineage_colors[lineage_id] for lineage_id in features["lineage"]], dtype="float32")
    return tracks[:, 1:], features, colors, timepoints


def show_timepoint_in_title(viewer, timepoints):
    """The title names the time point, as the slider only counts the positions."""
    viewer.dims.axis_labels = ("t", "z", "y", "x")
    viewer.dims.events.current_step.connect(
        lambda event: setattr(viewer, "title", f"TL{timepoints[viewer.dims.current_step[0]]}")
    )
    viewer.dims.set_current_step(0, 0)
    viewer.title = f"TL{timepoints[0]}"


def view_lineages(path, timepoints=None):
    """Show the centers of the tracked nuclei as points in napari, colored by their lineage.

    The view is in 3D, with the nuclei of one time point. In the 2D view only the nuclei with their center in the
    current z-slice are shown.
    """
    import napari

    points, features, colors, timepoints = get_lineage_points(path, timepoints)
    # The time axis comes first, so it needs its own scale.
    scale = (1, base.CELLS["z_scale"], 1, 1)
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_points(
        points, features=features, face_color=colors, border_width=0, size=POINT_SIZE, scale=scale,
        name="nuclei by lineage",
    )
    show_timepoint_in_title(viewer, timepoints)
    napari.run()


def get_track_layers(path, timepoints=None):
    """The napari layers of 'view_tracks' as (data, arguments, layer type). The volumes are dask arrays that read a
    time point only when it is shown.

    Args:
        path: The h5 file with the tracks.
        timepoints: The time points (TL numbers) to show, by default all of the file.

    Returns:
        The layers and the time points of the time axis.
    """
    import dask.array as da
    from napari.utils.colormaps import DirectLabelColormap

    lineage, tracks, indices, timepoints = load_track_tables(path, timepoints)
    # The time axis comes first in each layer, so it needs its own scale.
    scale = (1, base.CELLS["z_scale"], 1, 1)
    layers = []

    # The raw data.
    for channel, name in ((base.MEMBRANE_CHANNEL, "membrane (Ch1)"), (base.NUCLEUS_CHANNEL, "nuclei (Ch2)")):
        paths = [os.path.join(base.INPUT_DIR, f"img_TL{t}_Ch{channel}.tif") for t in timepoints]
        # The contrast limits are given, otherwise napari reads the full series for them.
        limits = np.percentile(tifffile.imread(paths[0])[::2, ::4, ::4], [1, 99.9])
        is_nuclei = channel == base.NUCLEUS_CHANNEL
        layers.append((base.lazy_timepoints(paths), dict(
            name=name, contrast_limits=limits, blending="additive", scale=scale, visible=is_nuclei,
            colormap="gray" if is_nuclei else "magenta",
        ), "image"))

    # The segmentations of every time point, with the ids of the time point.
    for name, run in (("nuclei segmentation", base.NUCLEI_RUN), ("cell segmentation", base.WATERSHED_RUN)):
        paths = [base.final_path(run, t) for t in timepoints]
        if all(os.path.exists(seg_path) for seg_path in paths):
            layers.append((base.lazy_timepoints(paths), dict(name=name, scale=scale, visible=False), "labels"))

    # The tracked nuclei: the id of a nucleus is the id of its track. The file stays open for the viewer.
    dataset = h5py.File(path, "r")["segmentation"]
    tracked = da.from_array(dataset, chunks=(1,) + dataset.shape[1:])[indices]
    layers.append((tracked, dict(name="tracked nuclei", scale=scale), "labels"))
    # The same nuclei with the color of their lineage, the colors of 'view_lineages'.
    roots, _ = get_lineage_ids(lineage)
    lineage_colors = get_lineage_colors(set(roots.values()))
    color_dict = {track_id: lineage_colors[root] for track_id, root in roots.items()}
    color_dict.update({0: (0, 0, 0, 0), None: (0, 0, 0, 0)})
    colormap = DirectLabelColormap(color_dict=color_dict)
    arguments = dict(name="tracked nuclei by lineage", scale=scale, visible=False, colormap=colormap)
    layers.append((tracked, arguments, "labels"))

    # The tracks. The napari graph maps each track to its parent track, for the divisions.
    shown = set(tracks[:, 0].astype(int).tolist())
    graph = {
        int(track_id): [int(parent)] for track_id, _, _, parent in lineage if track_id in shown and parent in shown
    }
    layers.append((tracks, dict(name="tracks", graph=graph, scale=scale, tail_length=10), "tracks"))
    return layers, timepoints


def view_tracks(path, timepoints=None):
    """Show the raw data, the segmentations, the tracked nuclei and the tracks of the time points in napari."""
    import napari
    from napari.layers import Layer

    layers, timepoints = get_track_layers(path, timepoints)
    viewer = napari.Viewer()
    for data, arguments, layer_type in layers:
        viewer.add_layer(Layer.create(data, arguments, layer_type))
    show_timepoint_in_title(viewer, timepoints)
    napari.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-t", "--timepoints", nargs="+", default=[f"{base.TIMEPOINTS[0]}-{base.TIMEPOINTS[-1]}"],
        help="Time points (TL numbers) or ranges, e.g. '250-300'. They are tracked as one consecutive series."
    )
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=TRACKING_MODES, help="The linking of trackastra.")
    parser.add_argument("--delta_t", type=int, default=DEFAULT_DELTA_T, help="Link over up to delta_t time points.")
    parser.add_argument("--compare", action="store_true", help="Compare the linking modes and delta_t.")
    parser.add_argument("--fix", action="store_true", help="Only fix the lineage of the saved tracks.")
    parser.add_argument(
        "--view_lineages", action="store_true",
        help="Show the centers of the nuclei of the fixed tracks as points in napari, colored by their lineage."
    )
    parser.add_argument(
        "--view", action="store_true",
        help="Show the raw data, the segmentations, the tracked nuclei as masks and the tracks in napari."
    )
    parser.add_argument(
        "--tracks_path", help="The tracks for the viewers, by default the fixed tracks of the whole time-lapse."
    )
    parser.add_argument("--output_dir", default=TRACKING_DIR, help="The folder of the tracking results.")
    args = parser.parse_args()

    timepoints = sorted(base.parse_timepoints(args.timepoints))
    path = os.path.join(args.output_dir, f"{get_name(timepoints)}.h5")
    if args.compare:
        compare_tracking(timepoints)
    elif args.view_lineages or args.view:
        tracks_path = args.tracks_path or os.path.join(args.output_dir, f"{get_name(base.TIMEPOINTS)}_fixed.h5")
        print(f"Showing {len(timepoints)} time points of {tracks_path}")
        (view_lineages if args.view_lineages else view_tracks)(tracks_path, timepoints)
    else:
        if not args.fix:
            track_nuclei(timepoints, args.mode, args.delta_t, path)
        fix_tracks(path)


if __name__ == "__main__":
    main()
