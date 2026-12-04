"""Export of the results of the Platynereis time-lapse with 2.5 min interval (huisken_data/classic_lsm/
timelapse_2.5min): the nuclei, the cells and the tracking of the nuclei with its lineage (see README.md).

Everything is written to EXPORT_DIR, 'README.md' there describes the files:
- '<NAME>.ome.zarr' (--ome_zarr): the two channels and the label images 'nuclei' and 'cells' over time.
- 'tracks.csv', 'lineage.csv' and 'tracks.geff' (--tables): the tracks and the lineage as tables and as a graph.
- 'fiji_mastodon/' (--bdv, --mastodon): the data as BigDataViewer XML / HDF5 and the tracks as MaMuT XML, which
  Mastodon imports, and as a table with one row per spot.
- '<NAME>_fiji_mastodon.zip' (--zip): 'fiji_mastodon/', the tables and the label images as tifs for Fiji, one per
  time point. The tifs are uncompressed and only exist in the archive.

In all exports the id of a nucleus is the id of its track, and the id of a cell is the track id of its nucleus (of
the nucleus with the smallest id in the nucleus segmentation if the cell has several nuclei). The positions are in
voxels of the full frames. The tifs have no voxel size; the exports with a voxel size use 1 for y and x and Z_SCALE
for z, the estimate that was used for the segmentation of the cells.

Usage:
    python export_huisken_timelapse_2p5min.py --tables --ome_zarr --bdv --mastodon
    python export_huisken_timelapse_2p5min.py --zip  # needs the files of --tables, --bdv and --mastodon
"""

import io
import os
import time
import zipfile
import argparse
from xml.etree import ElementTree

import h5py
import tifffile
import numpy as np
import pandas as pd

import segment_huisken_timelapse_2p5min as base
from track_huisken_timelapse_2p5min import TRACKING_DIR
from analyze_huisken_nc_ratio_2p5min import NUCLEUS_TABLE_PATH
from plot_huisken_lineage_ratio import add_generations

EXPORT_DIR = os.path.join(base.OUTPUT_DIR, "export")
NAME = "platynereis_timelapse_2.5min"
TRACKS_PATH = os.path.join(TRACKING_DIR, "nuclei_tracks_fixed.h5")
ZARR_PATH = os.path.join(EXPORT_DIR, f"{NAME}.ome.zarr")
PARTNER_DIR = os.path.join(EXPORT_DIR, "fiji_mastodon")
ZIP_PATH = os.path.join(EXPORT_DIR, f"{NAME}_fiji_mastodon.zip")
BDV_PATH = os.path.join(PARTNER_DIR, f"{NAME}.h5")
MAMUT_PATH = os.path.join(PARTNER_DIR, f"{NAME}_mamut.xml")
README_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_readme")

# The size of a voxel in z relative to y and x, see CELLS of the segmentation.
Z_SCALE = float(base.CELLS["z_scale"])
CHANNELS = {"membrane": base.MEMBRANE_CHANNEL, "nuclei": base.NUCLEUS_CHANNEL}
LABELS = ("nuclei", "cells")
# The setups of the BigDataViewer file: the two channels, then the label images.
BDV_SETUPS = ("membrane", "nuclei", "nuclei_labels", "cell_labels")
BDV_DOWNSCALING = [[1, 2, 2]]
ZARR_CHUNKS, ZARR_SHARDS = (32, 256, 256), (96, 1024, 1024)


def load_labels(index, t, tracks):
    """Load the nuclei and the cells of a time point with the track ids as values.

    Args:
        index: The index of the time point in the tracking result.
        t: The TL number of the time point.
        tracks: The 'segmentation' dataset of the tracking result.

    Returns:
        The nuclei and the cells, uint16.
    """
    tracked = tracks[index]
    nuclei = tifffile.imread(base.final_path(base.NUCLEI_RUN, t))
    cells = tifffile.imread(base.output_path(base.WATERSHED_RUN, t))
    assert np.array_equal(tracked > 0, nuclei > 0), f"TL{t}: the tracks are not from the current nuclei"
    mask = nuclei > 0
    pairs = np.unique(np.stack([nuclei[mask], tracked[mask]]), axis=1)
    track_of = np.zeros(int(max(nuclei.max(), cells.max())) + 1, dtype="uint16")
    track_of[pairs[0]] = pairs[1]
    # A cell has the id of the nucleus that was its seed.
    cell_ids = np.unique(cells)[1:]
    assert track_of[cell_ids].all(), f"TL{t}: a cell without the nucleus of its id"
    assert tracked.max() < 2 ** 15, "The track ids do not fit into the int16 of BigDataViewer"
    return tracked.astype("uint16"), track_of[cells]


def iterate_timepoints(timepoints):
    """Yield (index, TL number, nuclei, cells) for the time points."""
    with h5py.File(TRACKS_PATH, "r") as f:
        index_of = {int(t): index for index, t in enumerate(f["timepoints"][:])}
        for t in timepoints:
            yield (index_of[t], t, *load_labels(index_of[t], t, f["segmentation"]))


def build_graph():
    """The tracking as a graph and the lineage of the tracks.

    Returns:
        The nodes: one row per nucleus and time point with 'node_id', 'track_id', 'lineage_id' (the id of the first
            track of its lineage), 't' (the index of the time point), 'timepoint' (its TL number), the center
            'z', 'y', 'x' in voxels, 'nucleus_volume' in voxels, 'radius' (of the sphere of this volume, in units of
            the voxel size in y and x) and 'parent_node_id': the node of the same nucleus at the time point before
            or, for the first node of a daughter, the last node of its mother; 0 for a node without parent.
        The lineage: one row per track with its first and last time point, its mother ('parent_id', 0 for none),
            'lineage_id' and 'generation' (the number of divisions since the first track of the lineage).
    """
    with h5py.File(TRACKS_PATH, "r") as f:
        lineage = pd.DataFrame(f["lineage"][:], columns=["track_id", "t_start", "t_end", "parent_id"])
        nodes = pd.DataFrame(f["tracks"][:], columns=["track_id", "t", "z", "y", "x"])
        timepoints = f["timepoints"][:]
    lineage = add_generations(lineage.set_index("track_id")).rename(columns={"root": "lineage_id"})
    nodes = nodes.astype({"track_id": "int64", "t": "int64"}).sort_values(["track_id", "t"]).reset_index(drop=True)
    assert not nodes.duplicated(["track_id", "t"]).any()
    nodes.insert(0, "node_id", np.arange(1, len(nodes) + 1))
    nodes.insert(2, "lineage_id", nodes["track_id"].map(lineage["lineage_id"]))
    nodes.insert(4, "timepoint", timepoints[nodes["t"]])

    volumes = pd.read_csv(NUCLEUS_TABLE_PATH, sep="\t").groupby(["track_id", "t"])["nucleus_volume"].sum()
    nodes["nucleus_volume"] = volumes.reindex(pd.MultiIndex.from_frame(nodes[["track_id", "t"]])).to_numpy()
    assert nodes["nucleus_volume"].notna().all(), f"{NUCLEUS_TABLE_PATH} is not from the current tracks"
    nodes["nucleus_volume"] = nodes["nucleus_volume"].astype("int64")
    nodes["radius"] = (3 * nodes["nucleus_volume"] * Z_SCALE / (4 * np.pi)) ** (1 / 3)

    same_track = nodes["track_id"] == nodes["track_id"].shift(1)
    parent = nodes["node_id"].shift(1).where(same_track, 0).astype("int64")
    # The first node of a daughter is linked to the last node of its mother before it. This is the last node of the
    # mother, except for the track 180: it has a node at the first time point of its daughters (TL345).
    by_track = {track_id: track for track_id, track in nodes.groupby("track_id")}
    for index in nodes.index[~same_track]:
        mother = lineage.at[nodes.at[index, "track_id"], "parent_id"]
        if mother > 0:
            before = by_track[mother][by_track[mother]["t"] < nodes.at[index, "t"]]
            parent[index] = before["node_id"].iloc[-1]
    nodes["parent_node_id"] = parent

    lineage.insert(2, "timepoint_start", timepoints[lineage["t_start"]])
    lineage.insert(3, "timepoint_end", timepoints[lineage["t_end"]])
    lineage = lineage.drop(columns="from_start").reset_index()
    return nodes, lineage


def export_tables(folder):
    """Write the tracks and the lineage as csv and the tracks as geff to a folder."""
    import geff
    import networkx as nx
    nodes, lineage = build_graph()
    os.makedirs(folder, exist_ok=True)
    nodes.to_csv(os.path.join(folder, "tracks.csv"), index=False, float_format="%.2f")
    lineage.to_csv(os.path.join(folder, "lineage.csv"), index=False)

    graph = nx.DiGraph()
    properties = ["t", "z", "y", "x", "track_id", "lineage_id", "timepoint", "nucleus_volume", "radius"]
    for row in nodes.itertuples():
        graph.add_node(row.node_id, **{name: getattr(row, name) for name in properties})
    graph.add_edges_from(nodes.loc[nodes["parent_node_id"] > 0, ["parent_node_id", "node_id"]].to_numpy().tolist())
    geff.write(
        graph, os.path.join(folder, "tracks.geff"), axis_names=["t", "z", "y", "x"],
        axis_types=["time", "space", "space", "space"], axis_units=["minute", None, None, None],
        axis_scales=[base.INTERVAL_MIN, Z_SCALE, 1.0, 1.0], overwrite=True,
    )
    print(f"Saved {len(nodes)} nodes, {graph.number_of_edges()} edges and {len(lineage)} tracks to {folder}")


def get_multiscale(name, axes):
    scale = {"t": base.INTERVAL_MIN, "c": 1.0, "z": Z_SCALE, "y": 1.0, "x": 1.0}
    types = {"t": {"type": "time", "unit": "minute"}, "c": {"type": "channel"}}
    return {
        "name": name, "axes": [{"name": ax, **types.get(ax, {"type": "space"})} for ax in axes],
        "datasets": [{"path": "s0", "coordinateTransformations": [
            {"type": "scale", "scale": [scale[ax] for ax in axes]}
        ]}],
    }


def export_ome_zarr(timepoints):
    """Write the channels and the label images of all time points as OME-Zarr 0.5 (resumable per time point)."""
    import zarr
    from zarr.codecs import BloscCodec
    n_timepoints, shape = len(base.TIMEPOINTS), base.load_channel(base.TIMEPOINTS[0], base.MEMBRANE_CHANNEL).shape
    root = zarr.open_group(ZARR_PATH, mode="a", zarr_format=3)
    if "s0" not in root:
        # The channels compress best without shuffle, the labels with it.
        root.create_array(
            "s0", shape=(n_timepoints, len(CHANNELS), *shape), dtype="uint16", chunks=(1, 1, *ZARR_CHUNKS),
            shards=(1, 1, *ZARR_SHARDS), compressors=BloscCodec(cname="zstd", clevel=5, shuffle="noshuffle"),
            fill_value=0, dimension_names=list("tczyx"),
        )
        colors = {"membrane": "FF00FF", "nuclei": "00FF00"}
        root.attrs["ome"] = {"version": "0.5", "multiscales": [get_multiscale(NAME, "tczyx")], "omero": {
            "name": NAME, "rdefs": {"model": "color"}, "channels": [
                {"label": name, "color": colors[name], "active": True,
                 "window": {"min": 0, "max": 65535, "start": 0, "end": 65535}} for name in CHANNELS
            ],
        }}
        labels = root.create_group("labels")
        labels.attrs["ome"] = {"version": "0.5", "labels": list(LABELS)}
        for name in LABELS:
            group = labels.create_group(name)
            group.create_array(
                "s0", shape=(n_timepoints, *shape), dtype="uint16", chunks=(1, *ZARR_CHUNKS),
                shards=(1, *ZARR_SHARDS), compressors=BloscCodec(cname="zstd", clevel=5, shuffle="shuffle"),
                fill_value=0, dimension_names=list("tzyx"),
            )
            group.attrs["ome"] = {
                "version": "0.5", "multiscales": [get_multiscale(name, "tzyx")], "image-label": {"version": "0.5"},
            }
        root.attrs["timepoints"] = list(base.TIMEPOINTS)
        root.attrs["done"] = []
    image, labels = root["s0"], {name: root["labels"][name]["s0"] for name in LABELS}
    done = set(root.attrs["done"])
    for index, t, nuclei, cells in iterate_timepoints([t for t in timepoints if t not in done]):
        start = time.time()
        for c, channel in enumerate(CHANNELS.values()):
            image[index, c] = base.load_channel(t, channel)
        labels["nuclei"][index], labels["cells"][index] = nuclei, cells
        done.add(t)
        root.attrs["done"] = sorted(done)
        print(f"OME-Zarr TL{t}: {time.time() - start:.0f} s", flush=True)


def export_bdv(timepoints):
    """Write the channels and the label images as BigDataViewer XML / HDF5 (resumable per time point)."""
    from pybdv import make_bdv
    from pybdv.metadata import get_data_path
    os.makedirs(PARTNER_DIR, exist_ok=True)
    done_path = BDV_PATH.replace(".h5", ".done")
    done = set(np.loadtxt(done_path, dtype=int, ndmin=1).tolist()) if os.path.exists(done_path) else set()
    for index, t, nuclei, cells in iterate_timepoints([t for t in timepoints if t not in done]):
        start = time.time()
        volumes = [base.load_channel(t, channel) for channel in CHANNELS.values()] + [nuclei, cells]
        for setup, (name, volume) in enumerate(zip(BDV_SETUPS, volumes)):
            make_bdv(
                volume, BDV_PATH, downscale_factors=BDV_DOWNSCALING,
                downscale_mode="nearest" if name.endswith("labels") else "mean", resolution=[Z_SCALE, 1.0, 1.0],
                unit="pixel", setup_id=setup, timepoint=index, setup_name=name,
                attributes={"channel": {"id": setup, "name": name}}, overwrite="all",
            )
        done.add(t)
        np.savetxt(done_path, sorted(done), fmt="%d")
        print(f"BigDataViewer TL{t}: {time.time() - start:.0f} s", flush=True)
    xml_path = BDV_PATH.replace(".h5", ".xml")
    assert get_data_path(xml_path) == os.path.basename(BDV_PATH), "The xml must point to the h5 next to it"


def write_mamut_xml(nodes, path):
    """Write the tracks in the format of MaMuT / TrackMate, for the BigDataViewer file next to it.

    A spot is a nucleus at one time point with its track id as name. A track of this format is a whole lineage: all
    spots that are connected by links, also over the divisions. The positions are in the units of the BigDataViewer
    file: voxels in y and x, Z_SCALE per slice in z. The elements and attributes are the ones that the importer of
    Mastodon reads (org.mastodon.mamut.io.importer.trackmate.TrackMateImporter).
    """
    shape = base.load_channel(base.TIMEPOINTS[0], base.MEMBRANE_CHANNEL).shape
    root = ElementTree.Element("TrackMate", version="7.11.1")
    model = ElementTree.SubElement(root, "Model", spatialunits="pixel", timeunits="frame")

    def declare(parent, tag, features):
        element = ElementTree.SubElement(parent, tag)
        for key, name, dimension, isint in features:
            ElementTree.SubElement(element, "Feature", feature=key, name=name, shortname=name, dimension=dimension,
                                   isint="true" if isint else "false")

    declarations = ElementTree.SubElement(model, "FeatureDeclarations")
    declare(declarations, "SpotFeatures", [
        ("QUALITY", "Quality", "QUALITY", False), ("POSITION_X", "X", "POSITION", False),
        ("POSITION_Y", "Y", "POSITION", False), ("POSITION_Z", "Z", "POSITION", False),
        ("POSITION_T", "T", "TIME", False), ("FRAME", "Frame", "NONE", True), ("RADIUS", "Radius", "LENGTH", False),
        ("VISIBILITY", "Visibility", "NONE", True),
    ])
    declare(declarations, "EdgeFeatures", [
        ("SPOT_SOURCE_ID", "Source spot ID", "NONE", True), ("SPOT_TARGET_ID", "Target spot ID", "NONE", True),
        ("LINK_COST", "Link cost", "NONE", False),
    ])
    declare(declarations, "TrackFeatures", [
        ("TRACK_INDEX", "Track index", "NONE", True), ("TRACK_ID", "Track ID", "NONE", True),
        ("NUMBER_SPOTS", "Number of spots", "NONE", True),
    ])

    spots = ElementTree.SubElement(model, "AllSpots", nspots=str(len(nodes)))
    for t, frame in nodes.groupby("t"):
        in_frame = ElementTree.SubElement(spots, "SpotsInFrame", frame=str(t))
        for row in frame.itertuples():
            ElementTree.SubElement(
                in_frame, "Spot", ID=str(row.node_id), name=str(row.track_id), QUALITY="-1.0",
                POSITION_X=f"{row.x:.2f}", POSITION_Y=f"{row.y:.2f}", POSITION_Z=f"{row.z * Z_SCALE:.2f}",
                POSITION_T=f"{float(t)}", FRAME=str(t), RADIUS=f"{row.radius:.2f}", VISIBILITY="1",
            )

    tracks = ElementTree.SubElement(model, "AllTracks")
    filtered = ElementTree.SubElement(model, "FilteredTracks")
    for index, (lineage_id, members) in enumerate(nodes.groupby("lineage_id")):
        track = ElementTree.SubElement(
            tracks, "Track", name=f"Lineage_{lineage_id}", TRACK_INDEX=str(index), TRACK_ID=str(index),
            NUMBER_SPOTS=str(len(members)),
        )
        for row in members[members["parent_node_id"] > 0].itertuples():
            ElementTree.SubElement(track, "Edge", SPOT_SOURCE_ID=str(row.parent_node_id),
                                   SPOT_TARGET_ID=str(row.node_id), LINK_COST="-1.0")
        ElementTree.SubElement(filtered, "TrackID", TRACK_ID=str(index))

    settings = ElementTree.SubElement(root, "Settings")
    # The folder is empty: MaMuT and Mastodon look for the file next to this one.
    ElementTree.SubElement(
        settings, "ImageData", filename=os.path.basename(BDV_PATH).replace(".h5", ".xml"), folder="",
        width=str(shape[2]), height=str(shape[1]), nslices=str(shape[0]), nframes=str(len(base.TIMEPOINTS)),
        pixelwidth="1.0", pixelheight="1.0", voxeldepth=str(Z_SCALE), timeinterval="1.0",
    )
    ElementTree.SubElement(settings, "InitialSpotFilter", feature="QUALITY", value="0.0", isabove="true")
    ElementTree.SubElement(settings, "SpotFilterCollection")
    ElementTree.SubElement(settings, "TrackFilterCollection")
    ElementTree.indent(root)
    ElementTree.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def export_mastodon():
    """Write the tracks for Mastodon: as MaMuT XML and as a table with one row per spot."""
    nodes, _ = build_graph()
    os.makedirs(PARTNER_DIR, exist_ok=True)
    write_mamut_xml(nodes, MAMUT_PATH)
    table = pd.DataFrame({
        "id": nodes["node_id"], "parent_id": nodes["parent_node_id"].where(nodes["parent_node_id"] > 0, -1),
        "label": nodes["track_id"], "frame": nodes["t"], "x": nodes["x"], "y": nodes["y"],
        "z": nodes["z"] * Z_SCALE, "radius": nodes["radius"],
    })
    table.to_csv(os.path.join(PARTNER_DIR, "mastodon_spots.csv"), index=False, float_format="%.2f")
    print(f"Saved {len(nodes)} spots to {MAMUT_PATH} and mastodon_spots.csv")


def write_readmes():
    """Copy the descriptions of the export from 'export_readme' to the export folders."""
    os.makedirs(PARTNER_DIR, exist_ok=True)
    for name, folder in (("README.md", EXPORT_DIR), ("README_fiji_mastodon.txt", PARTNER_DIR)):
        with open(os.path.join(README_DIR, name)) as f_in, open(os.path.join(folder, name), "w") as f_out:
            f_out.write(f_in.read())


def export_zip(timepoints):
    """Write the archive for Fiji and Mastodon: PARTNER_DIR, the tables and the label tifs of all time points."""
    assert os.path.exists(BDV_PATH) and os.path.exists(MAMUT_PATH), "Run --bdv and --mastodon first"
    tmp_path = ZIP_PATH + ".tmp"
    top = os.path.splitext(os.path.basename(ZIP_PATH))[0]
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in sorted(os.listdir(PARTNER_DIR)):
            if name.endswith(".done"):
                continue
            # The h5 is compressed already.
            compression = zipfile.ZIP_STORED if name.endswith(".h5") else zipfile.ZIP_DEFLATED
            target = name if name.startswith("README") else os.path.join("mastodon", name)
            archive.write(os.path.join(PARTNER_DIR, name), os.path.join(top, target), compress_type=compression)
        for name in ("tracks.csv", "lineage.csv"):
            archive.write(os.path.join(EXPORT_DIR, name), os.path.join(top, "tables", name))
        for _, t, nuclei, cells in iterate_timepoints(timepoints):
            start = time.time()
            for name, labels in (("nuclei", nuclei), ("cells", cells)):
                buffer = io.BytesIO()
                # As the raw tifs: ImageJ tifs without a voxel size. The display range covers all track ids.
                tifffile.imwrite(buffer, labels, imagej=True, metadata={"axes": "ZYX", "min": 0, "max": 450})
                archive.writestr(os.path.join(top, "fiji", f"{name}_TL{t}.tif"), buffer.getvalue())
            print(f"Tifs TL{t}: {time.time() - start:.0f} s", flush=True)
    os.replace(tmp_path, ZIP_PATH)
    print(f"Saved {ZIP_PATH}: {os.path.getsize(ZIP_PATH) / 1e9:.1f} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", action="store_true", help="Write tracks.csv, lineage.csv and tracks.geff.")
    parser.add_argument("--ome_zarr", action="store_true", help="Write the OME-Zarr.")
    parser.add_argument("--bdv", action="store_true", help="Write the BigDataViewer XML / HDF5.")
    parser.add_argument("--mastodon", action="store_true", help="Write the MaMuT XML and the table for Mastodon.")
    parser.add_argument("--zip", action="store_true", help="Write the archive for Fiji and Mastodon.")
    parser.add_argument("-t", "--timepoints", nargs="+", help="Time points for a test, e.g. '50 250' or '50-100'.")
    args = parser.parse_args()
    timepoints = base.parse_timepoints(args.timepoints) if args.timepoints else list(base.TIMEPOINTS)
    os.makedirs(EXPORT_DIR, exist_ok=True)
    write_readmes()
    if args.tables:
        export_tables(EXPORT_DIR)
    if args.ome_zarr:
        export_ome_zarr(timepoints)
    if args.bdv:
        export_bdv(timepoints)
    if args.mastodon:
        export_mastodon()
    if args.zip:
        export_zip(timepoints)


if __name__ == "__main__":
    main()
