# Platynereis time-lapse 2.5 min: export of the segmentation and the tracking

Nuclei, cells and the tracking of the nuclei with its lineage for the time-lapse
`huisken_data/classic_lsm/timelapse_2.5min` (Huisken lab), made with micro-sam2. Only the results are here, not
the raw data. The export is written by
`scripts/user_study/v2/huisken_lab/export_huisken_timelapse_2p5min.py` in the micro-sam repository; the README in
that folder describes how the results were made.

## Data and conventions

- 86 time points, TL50 to TL475 in steps of 5 (2.5 min apart). The index of a time point is `t = (TL - 50) / 5`.
- Each time point is a stack of 96 x 1024 x 1024 voxels (z, y, x). The raw data has one tif per time point and
  channel, `img_TL<t>_Ch1.tif` (membranes) and `img_TL<t>_Ch2.tif` (nuclei). All label images have the size of
  these tifs.
- The id of a nucleus is the id of its track, in all files. The id of a cell is the track id of its nucleus, so a
  cell keeps its id over time and its daughters get new ids.
- Positions are in voxels of the full frames. The tifs of the microscope have no voxel size. Where a voxel size is
  needed it is 1 in y and x and 6 in z. The 6 is an estimate (the embryo is about as high as wide with it), not a
  value from the microscope.

## Files

| File | Content |
|---|---|
| `platynereis_timelapse_2.5min_segmentation.ome.zarr` | the label images `nuclei` and `cells` over time |
| `tracks.csv` | the tracks: one row per nucleus and time point |
| `lineage.csv` | the lineage: one row per track |
| `tracks.geff` | the tracks as a graph in the GEFF format |
| `fiji_mastodon/` | the label images and the tracks for BigDataViewer and Mastodon, see `README_fiji_mastodon.txt` there |
| `platynereis_timelapse_2.5min_fiji_mastodon.zip` | `fiji_mastodon/`, the two tables and the label images as tifs for Fiji; this is the file for the collaboration partners |

### OME-Zarr

OME-Zarr 0.5 (zarr version 3, one shard per time point), two label images with a single resolution level:

- `nuclei/s0`, `cells/s0`: (t, z, y, x) = (86, 96, 1024, 1024), uint16.
- The scale in the metadata is 2.5 min in t and (6, 1, 1) in z, y, x. The attribute `timepoints` of the root lists
  the TL number of each index of the time axis.

### tracks.csv

| Column | Content |
|---|---|
| `node_id` | the id of the row |
| `track_id` | the track of the nucleus: one cell cycle, from the birth of the nucleus to its division |
| `lineage_id` | the lineage of the track: the id of its first track, a nucleus of TL50 |
| `t`, `timepoint` | the index of the time point and its TL number |
| `z`, `y`, `x` | the center of the nucleus in voxels |
| `nucleus_volume` | in voxels |
| `radius` | the radius of a sphere of this volume, in voxels of y and x (with the z scale of 6) |
| `parent_node_id` | the row of the same nucleus at the time point before or, for the first row of a daughter, the last row of its mother; 0 for the first row of a lineage |

### lineage.csv

`track_id`, `t_start`, `t_end` (indices), `timepoint_start`, `timepoint_end` (TL numbers), `parent_id` (the track of
the mother, 0 for none), `lineage_id` and `generation` (the number of divisions since the first track of the lineage).

### tracks.geff

A directed graph with the rows of `tracks.csv` as nodes (properties `t`, `z`, `y`, `x`, `track_id`, `lineage_id`,
`timepoint`, `nucleus_volume`, `radius`) and one edge from each parent to its child. Read it with
`geff.read(path, backend="networkx")`.

## Viewing in napari

```python
import zarr
import napari
import tifffile
import pandas as pd
import dask
import dask.array as da

folder = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/huisken_timelapse_2.5min/export"
raw_folder = "/mnt/vast-nhr/projects/cidas/cca/data/huisken_data/classic_lsm/timelapse_2.5min"
root = zarr.open_group(f"{folder}/platynereis_timelapse_2.5min_segmentation.ome.zarr", mode="r")
tracks, lineage = pd.read_csv(f"{folder}/tracks.csv"), pd.read_csv(f"{folder}/lineage.csv")
scale = (1, 6, 1, 1)  # t, z, y, x


def load_raw(channel):
    """The raw data of a channel (1 = membranes, 2 = nuclei) over time; a tif is read when it is shown."""
    read = dask.delayed(tifffile.imread)
    stacks = [
        da.from_delayed(read(f"{raw_folder}/img_TL{t}_Ch{channel}.tif"), shape=(96, 1024, 1024), dtype="uint16")
        for t in root.attrs["timepoints"]
    ]
    return da.stack(stacks)


viewer = napari.Viewer()
viewer.add_image(load_raw(1), name="membrane", scale=scale, colormap="magenta", blending="additive")
viewer.add_image(load_raw(2), name="nuclei", scale=scale, colormap="green", blending="additive")
viewer.add_labels(da.from_zarr(root["cells/s0"]), name="cells", scale=scale, visible=False)
viewer.add_labels(da.from_zarr(root["nuclei/s0"]), name="tracked nuclei", scale=scale)
graph = {row.track_id: [row.parent_id] for row in lineage.itertuples() if row.parent_id > 0}
viewer.add_tracks(
    tracks[["track_id", "t", "z", "y", "x"]].to_numpy(), graph=graph, scale=scale, name="tracks",
    features=tracks[["lineage_id", "nucleus_volume"]],
)
napari.run()
```

Only the time point that is shown is read. The raw data is read from its tifs; leave out the two `add_image`
lines to see the results alone.

## What to know when checking

- 8,237 nuclei in 328 tracks and 38 lineages, 145 divisions. The cells are not tracked themselves, a cell is
  linked to a track through its nucleus.
- A link can skip up to two time points (89 of the 8,199 links), so a track can have time points without a nucleus.
- A cell without a membrane between its nuclei has several nuclei: a dividing cell before the new membrane is
  visible, or cells that the segmentation has joined. Its id is the track of one of its nuclei (the one with the
  smallest id in the nucleus segmentation of the time point).
- At 30 nuclei the segmentation has two pieces for one nucleus. They have the same track id and one row in
  `tracks.csv`, at their common center. In four cases the two pieces lie in two cells, which then have the same id
  (TL275: 178; TL365: 271; TL395: 271 and 318).
- At TL300 and TL440 the nucleus channel is offset from the membrane channel by 5 to 6 px in y. The nuclei follow
  the nucleus channel and the cells the membrane channel.
- The track 180 has a nucleus at TL345, the first time point of its daughters 270 and 271. This nucleus is about
  90 px away from the nucleus of the track at TL340 and likely a false link. In the graph the daughters are linked
  to the nucleus of TL340, which so has three children.
- The 3 to 4 large inner cells do not have stable borders over time: small cells at the surface take over their
  volume at some time points.
- Open points of the tracking: 18 tracks end before TL475 without a division, one track starts without a mother at
  TL440, and 8 of the 112 complete cell cycles are shorter than 6 time points and may be false divisions.
- The files for BigDataViewer and Mastodon follow the formats that these programs read (the MaMuT XML was compared
  with the importer of Mastodon in its source code). Opening them in Fiji and Mastodon was not tested on the
  cluster, please check this before the archive is sent.
