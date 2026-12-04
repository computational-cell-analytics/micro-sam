"""View the tracked nuclei of the Platynereis time-lapse with 2.5 min interval ('track_huisken_timelapse_2p5min.py')
as maximum projections over windows in z.

The volume of each time point is cut to the bounding box of the nuclei and split along z into windows of WINDOW
slices, which are projected to one plane each. For the default of 10 slices this gives 8 planes of 452 x 454 px
instead of 96 slices of 1024 x 1024 px, so the whole time-lapse fits into memory (0.6 GB). The viewer shows
- the nucleus channel: the maximum over the window,
- the tracked nuclei as a labels layer with the id of their lineage as value, so all nuclei of a lineage have the
  same color. A lineage is all nuclei that descend from one track without a parent; the lineages are numbered from
  1. Where two nuclei of a window lie above each other, the mask of the brighter one is shown.
- the tracks of the nuclei in the current window, colored by their lineage: the line through the centers of the mask
  of a nucleus, with a tail of TAIL_LENGTH time points. napari does not restrict tracks to the current plane, so they
  are exchanged when the plane changes.

The window: a nucleus spans 8 slices (median; 5 to 13 for 90 % of the nuclei). With 10 slices, 0.1 % of the area of
the nuclei is covered by a second nucleus at TL50, 1.8 % at TL250 and 5.6 % at TL475 (4.1 % / 10 planes with 8
slices, 6.6 % / 6 planes with 13 slices, 37.5 % for a projection of the full volume). A nucleus is on average in 1.7
of the windows, so it can show up in two neighbouring planes.

The projections are computed once per window and tracking result and saved next to the tracks, as
'<tracks>_zmax<window>.h5' (about 2 min for the 86 time points).

Usage:
    python view_huisken_tracks_projected.py  # the whole time-lapse
    python view_huisken_tracks_projected.py -t 250-300  # only these time points
    python view_huisken_tracks_projected.py --window 13  # another window
    python view_huisken_tracks_projected.py --precompute  # only compute the projections
"""

import os
import argparse

import h5py
import numpy as np
from scipy import ndimage

import segment_huisken_timelapse_2p5min as base
import track_huisken_timelapse_2p5min as tracking


WINDOW = 10
TAIL_LENGTH = 10
TRACKS_PATH = os.path.join(tracking.TRACKING_DIR, f"{tracking.get_name(base.TIMEPOINTS)}_fixed.h5")


def get_projection_path(tracks_path, window):
    return tracks_path.replace(".h5", f"_zmax{window}.h5")


def project_timepoint(raw, labels, window):
    """Project a volume and its labels over windows in z.

    Args:
        raw: The volume, (Z, Y, X).
        labels: The labels of the volume, (Z, Y, X).
        window: The number of slices per window. The last window is shorter if Z is not a multiple of it.

    Returns:
        The maximum of the volume over each window, (Z / window, Y, X), and the labels of each window: the label of
        the brightest labeled voxel along z.
    """
    n_planes = int(np.ceil(raw.shape[0] / window))
    raw_projection = np.zeros((n_planes,) + raw.shape[1:], dtype=raw.dtype)
    label_projection = np.zeros((n_planes,) + raw.shape[1:], dtype=labels.dtype)
    for plane in range(n_planes):
        z = slice(plane * window, (plane + 1) * window)
        raw_projection[plane] = raw[z].max(axis=0)
        # Background is 0 and a labeled voxel at least 1, so that a label always wins over the background.
        brightness = np.where(labels[z] > 0, raw[z].astype("int64") + 1, 0)
        brightest = brightness.argmax(axis=0)
        label_projection[plane] = np.take_along_axis(labels[z], brightest[None], axis=0)[0]
    return raw_projection, label_projection


def compute_projections(tracks_path, window):
    """Project the nucleus channel and the tracked nuclei of all time points of the tracks and save the result.

    The file has 'raw' and 'segmentation' (T, planes, Y, X), 'tracks' with the rows (track_id, t, plane, y, x) for
    every plane that shows the nucleus, with the center of its mask in that plane, 'lineage' and 'timepoints'.
    """
    path = get_projection_path(tracks_path, window)
    with h5py.File(tracks_path, "r") as f_in, h5py.File(path + ".tmp", "w") as f:
        segmentation = f_in["segmentation"]
        crop = tuple(slice(int(start), int(stop)) for start, stop in segmentation.attrs["crop_zyx"])
        timepoints = f_in["timepoints"][:]
        assert f_in["lineage"][:, 0].max() <= np.iinfo("uint16").max
        n_planes = int(np.ceil((crop[0].stop - crop[0].start) / window))
        shape = (len(timepoints), n_planes) + tuple(s.stop - s.start for s in crop[1:])
        chunks = (1,) + shape[1:]
        ds_raw = f.create_dataset("raw", shape=shape, dtype="uint16", chunks=chunks, compression="gzip")
        ds_seg = f.create_dataset("segmentation", shape=shape, dtype="uint16", chunks=chunks, compression="gzip")
        rows = []
        for i, t in enumerate(timepoints):
            raw = base.load_channel(int(t), base.NUCLEUS_CHANNEL)[crop]
            ds_raw[i], labels = project_timepoint(raw, segmentation[(i,) + crop], window)
            ds_seg[i] = labels
            for plane, plane_labels in enumerate(labels):
                ids = np.unique(plane_labels)
                ids = ids[ids > 0]
                centers = ndimage.center_of_mass(plane_labels > 0, plane_labels, ids)
                rows.extend([(track_id, i, plane, *center) for track_id, center in zip(ids, centers)])
            print(f"TL{t}: projected to {n_planes} planes", flush=True)
        for ds in (ds_raw, ds_seg):
            ds.attrs["axes"], ds.attrs["window"] = "tpyx", window
            ds.attrs["crop_zyx"] = [[s.start, s.stop] for s in crop]
            ds.attrs["tracks"] = os.path.basename(tracks_path)
        ds = f.create_dataset("tracks", data=np.array(rows, dtype="float32").reshape(-1, 5))
        ds.attrs["columns"] = ["track_id", "t", "plane", "y", "x"]
        f.create_dataset("lineage", data=f_in["lineage"][:]).attrs["columns"] = tracking.LINEAGE_COLUMNS
        f.create_dataset("timepoints", data=timepoints)
    os.replace(path + ".tmp", path)
    print(f"Saved the projections to {path}")
    return path


def get_lineage_numbers(lineage):
    """Map each track id to the number of its lineage, counted from 1 in the order of the first tracks."""
    roots, _ = tracking.get_lineage_ids(lineage)
    numbers = {root: number for number, root in enumerate(sorted(set(roots.values())), start=1)}
    return {track_id: numbers[root] for track_id, root in roots.items()}


def load_projections(path, timepoints=None):
    """Load the projections into memory, optionally only for a part of the time points.

    Returns:
        The nucleus channel and the masks, (T, planes, Y, X), the tracks (track_id, t, plane, y, x) sorted by track
        and time, with t as index into the time points, the lineage, the time points and the z-range of each plane
        in the full volume.
    """
    with h5py.File(path, "r") as f:
        all_timepoints = f["timepoints"][:].tolist()
        timepoints = all_timepoints if timepoints is None else sorted(timepoints)
        missing = sorted(set(timepoints) - set(all_timepoints))
        assert not missing, f"{path} does not have the time points {missing}"
        indices = [all_timepoints.index(t) for t in timepoints]
        raw = np.stack([f["raw"][i] for i in indices])
        masks = np.stack([f["segmentation"][i] for i in indices])
        tracks, lineage = f["tracks"][:], f["lineage"][:]
        window, (z_start, z_stop) = int(f["raw"].attrs["window"]), f["raw"].attrs["crop_zyx"][0]
    tracks = tracks[np.isin(tracks[:, 1], indices)]
    tracks[:, 1] = np.searchsorted(indices, tracks[:, 1])
    tracks = tracks[np.lexsort((tracks[:, 1], tracks[:, 0]))]
    z_ranges = [(int(z), int(min(z + window, z_stop)) - 1) for z in range(int(z_start), int(z_stop), window)]
    return raw, masks, tracks, lineage, timepoints, z_ranges


def get_plane_tracks(tracks, lineage, lineage_numbers, n_planes):
    """The tracks, their lineage and their graph for each plane.

    Returns:
        For each plane the rows (track_id, t, plane, y, x), the lineage of each row and the napari graph, which
        maps a track to its parent track if both are in the plane. None for a plane without tracks.
    """
    plane_tracks = []
    for plane in range(n_planes):
        rows = tracks[tracks[:, 2] == plane]
        if len(rows) == 0:
            plane_tracks.append(None)
            continue
        track_ids = rows[:, 0].astype(int)
        shown = set(track_ids.tolist())
        graph = {
            int(track_id): [int(parent)] for track_id, _, _, parent in lineage if track_id in shown and parent in shown
        }
        plane_tracks.append((rows, {"lineage": [lineage_numbers[track_id] for track_id in track_ids]}, graph))
    return plane_tracks


def show_plane_tracks(layer, plane_tracks):
    """Exchange the tracks of the layer for the ones of a plane. For a plane without tracks the layer keeps its
    tracks and is hidden until a plane with tracks is shown.
    """
    if plane_tracks is None:
        layer.metadata["hidden_for_empty_plane"] = layer.visible
        layer.visible = False
        return
    rows, properties, graph = plane_tracks
    # Setting the data resets the properties and the graph.
    layer.data = rows
    layer.features = properties
    layer.color_by = "lineage"
    layer.graph = graph
    if layer.metadata.pop("hidden_for_empty_plane", False):
        layer.visible = True


def setup_viewer(viewer, path, timepoints=None):
    """Add the nucleus channel, the masks and the tracks to the viewer and connect the tracks to the current plane.

    Args:
        viewer: The napari viewer (or its model).
        path: The file with the projections.
        timepoints: The time points (TL numbers) to show, by default all of the file.

    Returns:
        The time points of the time axis.
    """
    raw, masks, tracks, lineage, timepoints, z_ranges = load_projections(path, timepoints)
    lineage_numbers = get_lineage_numbers(lineage)
    plane_tracks = get_plane_tracks(tracks, lineage, lineage_numbers, n_planes=raw.shape[1])
    # The masks with the number of the lineage instead of the track id.
    track_to_lineage = np.zeros(int(lineage[:, 0].max()) + 1, dtype=masks.dtype)
    track_to_lineage[list(lineage_numbers)] = list(lineage_numbers.values())
    masks = track_to_lineage[masks]

    viewer.add_image(raw, name="nuclei (Ch2)", contrast_limits=np.percentile(raw[::4, :, ::2, ::2], [1, 99.95]))
    viewer.add_labels(masks, name="lineages", opacity=0.5)
    # The layer starts with the tracks of the plane in the middle of the embryo, or the closest one with tracks.
    with_tracks = [plane for plane, entry in enumerate(plane_tracks) if entry is not None]
    start = min(with_tracks, key=lambda plane: abs(plane - raw.shape[1] // 2))
    rows, properties, graph = plane_tracks[start]
    layer = viewer.add_tracks(
        rows, features=properties, graph=graph, color_by="lineage", tail_length=TAIL_LENGTH, head_length=0,
        tail_width=3, name="tracks",
    )
    viewer.dims.axis_labels = ("t", "z", "y", "x")
    viewer.dims.set_current_step(0, 0)
    viewer.dims.set_current_step(1, start)
    state = {"plane": start}

    def update(event=None):
        t, plane = viewer.dims.current_step[:2]
        viewer.title = f"TL{timepoints[t]}, z {z_ranges[plane][0]}-{z_ranges[plane][1]}"
        if plane != state["plane"]:
            state["plane"] = plane
            show_plane_tracks(layer, plane_tracks[plane])

    viewer.dims.events.current_step.connect(update)
    update()
    return timepoints


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-t", "--timepoints", nargs="+", help="Time points (TL numbers) or ranges to show, e.g. '250-300'."
    )
    parser.add_argument("--window", type=int, default=WINDOW, help="The number of z-slices per projection.")
    parser.add_argument("--tracks_path", default=TRACKS_PATH, help="The tracks of 'track_huisken_timelapse_2p5min.py'.")
    parser.add_argument("--precompute", action="store_true", help="Only compute and save the projections.")
    args = parser.parse_args()

    path = get_projection_path(args.tracks_path, args.window)
    if not os.path.exists(path):
        compute_projections(args.tracks_path, args.window)
    if args.precompute:
        return

    import napari
    print(f"napari {napari.__version__}")
    viewer = napari.Viewer()
    setup_viewer(viewer, path, base.parse_timepoints(args.timepoints) if args.timepoints else None)
    napari.run()


if __name__ == "__main__":
    main()
