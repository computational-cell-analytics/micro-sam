"""Export of the image data of the Platynereis time-lapse 'timelapse_2.5min' for Mastodon and BigDataViewer, to view
it together with the segmentation and the tracks of 'platynereis_timelapse_2.5min_fiji_mastodon.zip'.

The script is standalone. It needs numpy, h5py, tifffile and pybdv (conda-forge or pip: 'pybdv').

Input: the folder with the tifs of the microscope, 'img_TL<t>_Ch<1|2>.tif' for the time points of the tracking (TL50
to TL475 in steps of 5), each 96 x 1024 x 1024 voxels (z, y, x), Ch1 = membranes, Ch2 = nuclei.

Output, in the output folder:
- 'platynereis_timelapse_2.5min_raw.xml' / '.h5': the two channels as BigDataViewer XML / HDF5, with the voxel size
  and the frames of the segmentation and the tracks: 1 x 1 x 6 (x, y, z) in pixel units and frame 0 = TL50,
  frame = (TL - 50) / 5. The values are the ones of the tifs. The export can be stopped and started again, it
  continues with the time points that are missing ('platynereis_timelapse_2.5min_raw.done' lists the done frames).
- If the output folder is the folder 'mastodon/' of 'platynereis_timelapse_2.5min_fiji_mastodon.zip', i.e. it has
  'platynereis_timelapse_2.5min_segmentation.h5' and 'platynereis_timelapse_2.5min_mamut.xml', also:
  - 'platynereis_timelapse_2.5min_raw_and_segmentation.xml' / '.h5': one BigDataViewer data set with four sources,
    'membranes (Ch1)', 'nuclei (Ch2)', 'nuclei' and 'cells' (the label images). The HDF5 only links to the data in
    the raw HDF5 and in the HDF5 of the segmentation, which have to stay in the same folder.
  - 'platynereis_timelapse_2.5min_raw_and_segmentation_mamut.xml': the tracks for this data set. Mastodon imports
    it ('import MaMuT project' in the launcher) and shows the tracks on the raw data and on the label images.

Usage:
    python export_huisken_timelapse_2p5min_images.py -i <folder with the tifs> -o <folder>/mastodon
    # A test with the first three time points:
    python export_huisken_timelapse_2p5min_images.py -i <folder with the tifs> -o <test folder> -t 50-60
"""

import os
import argparse
from xml.etree import ElementTree

import h5py
import tifffile
import numpy as np

NAME = "platynereis_timelapse_2.5min"
RAW_NAME = f"{NAME}_raw"
COMBINED_NAME = f"{NAME}_raw_and_segmentation"
SEGMENTATION_NAME = f"{NAME}_segmentation"
MAMUT_NAME = f"{NAME}_mamut"

# The time points of the tracking, TL50 to TL475 in steps of 5; frame i is TIMEPOINTS[i].
TIMEPOINTS = tuple(range(50, 476, 5))
SHAPE = (96, 1024, 1024)
# The size of a voxel in z relative to y and x, as in the segmentation and the tracks.
Z_SCALE = 6.0
# The setups of the raw data: (channel of the tifs, name).
CHANNELS = ((1, "membranes (Ch1)"), (2, "nuclei (Ch2)"))
LABELS = ("nuclei", "cells")
DOWNSCALING = [[1, 2, 2], [1, 2, 2]]
CHUNKS = (16, 64, 64)


def parse_timepoints(values):
    """Parse time points such as '50 250' or '50-100' (in steps of 5)."""
    timepoints = []
    for value in values:
        start, _, stop = value.partition("-")
        timepoints.extend(range(int(start), int(stop or start) + 1, 5))
    unknown = sorted(set(timepoints) - set(TIMEPOINTS))
    assert not unknown, f"Not a time point of the tracking: {unknown}"
    return timepoints


def done_frames(folder):
    """The frames in the raw HDF5 of a folder."""
    path = os.path.join(folder, f"{RAW_NAME}.done")
    return sorted(np.loadtxt(path, dtype=int, ndmin=1).tolist()) if os.path.exists(path) else []


def export_raw(input_dir, output_dir, timepoints):
    """Write the two channels as BigDataViewer XML / HDF5 (resumable per time point)."""
    from pybdv import make_bdv
    path = os.path.join(output_dir, f"{RAW_NAME}.h5")
    done = set(done_frames(output_dir))
    todo = [t for t in timepoints if TIMEPOINTS.index(t) not in done]
    names = [f"img_TL{t}_Ch{channel}.tif" for t in todo for channel, _ in CHANNELS]
    missing = [name for name in names if not os.path.exists(os.path.join(input_dir, name))]
    assert not missing, f"{len(missing)} tifs are missing in {input_dir}, e.g. {missing[:3]}"
    for t in todo:
        frame = TIMEPOINTS.index(t)
        for setup, (channel, name) in enumerate(CHANNELS):
            volume = tifffile.imread(os.path.join(input_dir, f"img_TL{t}_Ch{channel}.tif"))
            assert volume.shape == SHAPE and volume.dtype == np.uint16, (t, channel, volume.shape, volume.dtype)
            # BigDataViewer stores 16 bit as int16 and reads it as unsigned, so the values are kept.
            make_bdv(
                volume, path, downscale_factors=DOWNSCALING, downscale_mode="mean", resolution=[Z_SCALE, 1.0, 1.0],
                unit="pixel", setup_id=setup, timepoint=frame, setup_name=name,
                attributes={"channel": {"id": setup, "name": name}}, overwrite="all", chunks=CHUNKS,
            )
        done.add(frame)
        np.savetxt(os.path.join(output_dir, f"{RAW_NAME}.done"), sorted(done), fmt="%d")
        print(f"TL{t} (frame {frame}) done, {os.path.getsize(path) / 1e9:.2f} GB", flush=True)


def read_setups(path, setups):
    """The 'resolutions' and 'subdivisions' of setups of a BigDataViewer HDF5 and its number of frames."""
    with h5py.File(path, "r") as f:
        n_frames = sum(key.startswith("t") for key in f)
        return [{key: f[f"s{setup:02d}/{key}"][:] for key in ("resolutions", "subdivisions")} for setup in setups], \
            n_frames


def write_combined_xml(path, names, n_frames):
    """Write the BigDataViewer XML for the combined HDF5."""
    root = ElementTree.Element("SpimData", version="0.2")
    ElementTree.SubElement(root, "BasePath", type="relative").text = "."
    sequence = ElementTree.SubElement(root, "SequenceDescription")
    loader = ElementTree.SubElement(sequence, "ImageLoader", format="bdv.hdf5")
    ElementTree.SubElement(loader, "hdf5", type="relative").text = os.path.basename(path).replace(".xml", ".h5")
    setups = ElementTree.SubElement(sequence, "ViewSetups")
    channels = ElementTree.SubElement(setups, "Attributes", name="channel")
    for setup, name in enumerate(names):
        channel = ElementTree.SubElement(channels, "Channel")
        ElementTree.SubElement(channel, "id").text = str(setup)
        ElementTree.SubElement(channel, "name").text = name
    for setup, name in enumerate(names):
        view_setup = ElementTree.SubElement(setups, "ViewSetup")
        ElementTree.SubElement(view_setup, "id").text = str(setup)
        ElementTree.SubElement(view_setup, "name").text = name
        ElementTree.SubElement(view_setup, "size").text = " ".join(str(n) for n in SHAPE[::-1])
        voxel_size = ElementTree.SubElement(view_setup, "voxelSize")
        ElementTree.SubElement(voxel_size, "unit").text = "pixel"
        ElementTree.SubElement(voxel_size, "size").text = f"1.0 1.0 {Z_SCALE}"
        ElementTree.SubElement(ElementTree.SubElement(view_setup, "attributes"), "channel").text = str(setup)
    timepoints = ElementTree.SubElement(sequence, "Timepoints", type="range")
    ElementTree.SubElement(timepoints, "first").text = "0"
    ElementTree.SubElement(timepoints, "last").text = str(n_frames - 1)
    registrations = ElementTree.SubElement(root, "ViewRegistrations")
    affine = f"1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 {Z_SCALE} 0.0"
    for frame in range(n_frames):
        for setup in range(len(names)):
            registration = ElementTree.SubElement(registrations, "ViewRegistration", timepoint=str(frame),
                                                  setup=str(setup))
            transform = ElementTree.SubElement(registration, "ViewTransform", type="affine")
            ElementTree.SubElement(transform, "affine").text = affine
    ElementTree.indent(root)
    ElementTree.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def write_combined_mamut(in_path, out_path, n_frames):
    """Copy the MaMuT XML of the segmentation for the combined data set, with the spots of the first n_frames only."""
    tree = ElementTree.parse(in_path)
    root = tree.getroot()
    image_data = root.find("Settings/ImageData")
    image_data.set("filename", f"{COMBINED_NAME}.xml")
    image_data.set("nframes", str(n_frames))

    model = root.find("Model")
    all_spots = model.find("AllSpots")
    for in_frame in list(all_spots):
        if int(in_frame.get("frame")) >= n_frames:
            all_spots.remove(in_frame)
    kept = {spot.get("ID") for spot in all_spots.iter("Spot")}
    all_spots.set("nspots", str(len(kept)))
    all_tracks, filtered = model.find("AllTracks"), model.find("FilteredTracks")
    for track in list(all_tracks):
        for edge in list(track):
            if edge.get("SPOT_SOURCE_ID") not in kept or edge.get("SPOT_TARGET_ID") not in kept:
                track.remove(edge)
        spots = {edge.get(key) for edge in track for key in ("SPOT_SOURCE_ID", "SPOT_TARGET_ID")}
        if spots:
            track.set("NUMBER_SPOTS", str(len(spots)))
            continue
        all_tracks.remove(track)
        for track_id in filtered.findall("TrackID"):
            if track_id.get("TRACK_ID") == track.get("TRACK_ID"):
                filtered.remove(track_id)
    ElementTree.indent(root)
    tree.write(out_path, encoding="UTF-8", xml_declaration=True)
    return len(kept)


def export_combined(output_dir):
    """Write the BigDataViewer XML / HDF5 of raw data and labels and the MaMuT XML for it.

    The HDF5 has the metadata of the four setups and, per frame and setup, an external link to the group of the frame
    in the raw HDF5 or in the HDF5 of the segmentation. The links have no folder: HDF5 looks for the files in the
    folder of the combined HDF5.
    """
    frames = done_frames(output_dir)
    n_frames = len(frames)
    assert frames == list(range(n_frames)), f"The combined data set needs the frames from 0 on, the raw has {frames}"
    raw_name, segmentation_name = f"{RAW_NAME}.h5", f"{SEGMENTATION_NAME}.h5"
    raw_setups, _ = read_setups(os.path.join(output_dir, raw_name), range(len(CHANNELS)))
    segmentation_setups, n_segmentation = read_setups(os.path.join(output_dir, segmentation_name), range(2))
    assert n_segmentation == len(TIMEPOINTS), f"{segmentation_name} has {n_segmentation} frames"

    # (file of the link, setup in that file, metadata) for the setups 0 to 3.
    sources = [(raw_name, setup, meta) for setup, meta in enumerate(raw_setups)]
    sources += [(segmentation_name, setup, meta) for setup, meta in enumerate(segmentation_setups)]
    path = os.path.join(output_dir, f"{COMBINED_NAME}.h5")
    with h5py.File(path, "w") as f:
        for setup, (file_name, source, meta) in enumerate(sources):
            for key, value in meta.items():
                f.create_dataset(f"s{setup:02d}/{key}", data=value)
            for frame in frames:
                f[f"t{frame:05d}/s{setup:02d}"] = h5py.ExternalLink(file_name, f"t{frame:05d}/s{source:02d}")
    write_combined_xml(path.replace(".h5", ".xml"), [name for _, name in CHANNELS] + list(LABELS), n_frames)
    n_spots = write_combined_mamut(os.path.join(output_dir, f"{MAMUT_NAME}.xml"),
                                   os.path.join(output_dir, f"{COMBINED_NAME}_mamut.xml"), n_frames)
    print(f"Saved {COMBINED_NAME}.xml / .h5 and {COMBINED_NAME}_mamut.xml ({n_frames} frames, {n_spots} spots)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input_dir", required=True, help="The folder with the tifs 'img_TL<t>_Ch<1|2>.tif'.")
    parser.add_argument("-o", "--output_dir", required=True,
                        help="The output folder, best the folder 'mastodon/' of the archive with the segmentation.")
    parser.add_argument("-t", "--timepoints", nargs="+",
                        help="Only these time points (TL numbers), e.g. '50-60' for a test. Default: all.")
    args = parser.parse_args()
    timepoints = parse_timepoints(args.timepoints) if args.timepoints else list(TIMEPOINTS)
    os.makedirs(args.output_dir, exist_ok=True)
    export_raw(args.input_dir, args.output_dir, timepoints)
    segmentation_files = [f"{SEGMENTATION_NAME}.h5", f"{MAMUT_NAME}.xml"]
    if all(os.path.exists(os.path.join(args.output_dir, name)) for name in segmentation_files):
        export_combined(args.output_dir)
    else:
        print(f"{' and '.join(segmentation_files)} are not in {args.output_dir}: only the raw data was exported")


if __name__ == "__main__":
    main()
