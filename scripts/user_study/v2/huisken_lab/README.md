# Huisken lab: Platynereis time-lapses

## Final results of the 2.5 min time-lapse

All results are in `/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/huisken_timelapse_2.5min/` (`<OUT>` below).

| Result | Location | Format |
|---|---|---|
| **Nucleus segmentation** | `<OUT>/nuclei_hiera_u_hvit_t_postprocessed/TL<t>.tif` | one tif per time point, (96, 1024, 1024) uint32 |
| **Cell segmentation** | `<OUT>/cells_nucleus_watershed_cut_hiera_u_hvit_t/TL<t>.tif` | one tif per time point, (96, 1024, 1024) uint32 |
| **Nucleus tracking** | `<OUT>/nuclei_tracking/nuclei_tracks_fixed.h5` | one h5 for all time points, see below |

Raw data: `/mnt/vast-nhr/projects/cidas/cca/data/huisken_data/classic_lsm/timelapse_2.5min/img_TL<t>_Ch<c>.tif`,
86 time points (TL50 to TL475 in steps of 5), Ch1 = membranes, Ch2 = nuclei, no voxel size in the files.

State of 2026-12-04: all three results were checked by eye and accepted.

### Content of the results

- **Nuclei**: 8,267 objects in the 86 time points (37 at TL50, 165 at TL475). The ids are per time point.
  `TL<t>.json` lists the changes of the post-processing for the time point.
- **Cells**: 7,753 objects (35 to 153 per time point), one cell per nucleus. The id of a cell is the id of its
  nucleus at that time point, the smallest one if nuclei were joined into one cell. `TL<t>.json` has the settings,
  the joined nuclei and the removed leaks. At TL300 and TL440 the nucleus channel is offset from the membrane
  channel by 5 to 6 px; the cells follow the membrane channel.
- **Tracking** (`nuclei_tracks_fixed.h5`): 328 tracks with 145 divisions in 38 lineages; 164 of the 165 nuclei at
  TL475 trace back to a nucleus at TL50.
  - `segmentation`: (86, 96, 1024, 1024) uint32, the nuclei with the id of their track as value. The foreground is
    identical to the nucleus segmentation.
  - `lineage`: rows (track_id, t_start, t_end, parent_id), parent_id 0 for a track without a parent.
  - `tracks`: rows (track_id, t, z, y, x), the centers of the nuclei (the format of the napari tracks layer).
  - `timepoints`: the TL number of each index of the time axis; `t`, `t_start` and `t_end` are indices into it.
  - `nuclei_tracks_fixed.json`: the lineage statistics before and after the fix of the lineage.

The cells are not tracked themselves. A cell is linked to a track through its nucleus: the cell id is the id of a
nucleus in the nucleus segmentation, and the same voxels have the track id in `segmentation` of the tracking.

### Other folders in `<OUT>` (not the final results)

- `nuclei_hiera_u_hvit_t`: the nuclei before the post-processing.
- `nuclei_tracking/nuclei_tracks.h5`: the tracks before the fix of the lineage (447 tracks, 172 divisions).
- `nuclei_tracking/nuclei_tracks_fixed_zmax10.h5`: the projections for `view_huisken_tracks_projected.py`.
- `nuclei_tracking/nuclei_tracks_TL250-300*`: the test of the tracking on 11 time points.
- `cells_nucleus_watershed_hiera_u_hvit_t`: an earlier version of the cells, rejected (artefacts at the surface).
- `cells_nucleus_watershed_cut_hiera_u_hvit_t/uncut`: the cells before the leaks were cut off.
- `nuclei_hvit_l_cells`, `cells_membrane_*`, `cells_both_*`, `nuclei_hiera_u_hvit_t_library_defaults`: baselines.
- `nuclei_pilot`, `nuclei_diffuse_pilot`, `cells_pilot` (with its own README): the pilots behind the choices.
- `jobs`: frozen code copies and logs of the runs.

### How the results were made

Each script documents its method and settings in its docstring.

```
# Nuclei: AIS with hvit_t_cells + Hiera-U decoder on Ch2, then the post-processing for dividing cells.
python segment_huisken_timelapse_2p5min.py --runs nuclei_hiera_u_hvit_t
python segment_huisken_timelapse_2p5min.py --postprocess

# Cells: watershed from the nuclei on the Hiera-U predictions for Ch1 and the membrane channel.
python segment_huisken_timelapse_2p5min.py --runs cells_nucleus_watershed_cut_hiera_u_hvit_t

# Tracking of the nuclei: trackastra ('ctc' model), ILP linking with delta_t 3, then the fix of the lineage.
python track_huisken_timelapse_2p5min.py
```

The results were computed with the library before the integration of the Hiera-U decoder (commit 38ab4042 on the
branch `new-tracking-analysis`). The scripts now use the interface of the library after it, with the same decoder,
normalization, single tile and z blocks. A run of TL250 with it (2026-12-18) gave the same objects as the stored
result, with small differences at the object borders: 89 of 89 nuclei and 86 of 86 cells matched at IoU 0.5. The
baselines are not reproduced: `hvit_l_cells` has another decoder now, and the default normalization and the padding
of the tiles changed (see the docstring of `segment_huisken_timelapse_2p5min.py`).

### Viewing

```
# Raw data, nuclei and cells in 3D per time point (the segmentation layers start hidden).
python segment_huisken_timelapse_2p5min.py --view -t 250-300 \
    --runs nuclei_hiera_u_hvit_t cells_nucleus_watershed_cut_hiera_u_hvit_t

# The tracking, whole time-lapse: nucleus channel, nuclei labeled by lineage and tracks, as maximum projections over
# z windows of 10 slices.
python view_huisken_tracks_projected.py

# The tracking as points only, colored by lineage, in 3D.
python track_huisken_timelapse_2p5min.py --view_lineages

# Raw data, segmentations, tracked nuclei and tracks in 3D for a time range.
python track_huisken_timelapse_2p5min.py --view -t 250-300
```

### Open points of the tracking

- 18 tracks end before TL475 without a division, 8 of them between TL455 and TL470; one track starts without a
  parent at TL440.
- 8 of the 112 complete cell cycles are shorter than 6 time points (15 min; the median is 22 time points). They
  were not checked individually and may be false divisions.
- The linking (ILP, delta_t 3) and the fix of the lineage are taken over from the 3-6 hpf time-lapse;
  `--compare` was not run on this time-lapse.

## N/C ratio of the 2.5 min time-lapse

N/C ratio = nucleus volume / cytoplasm volume, with cytoplasm volume = cell volume - nucleus volume
(`../nc_ratio.py`). It replaces the cell / nucleus volume ratio R of the 3-6 hpf time-lapse: N/C = 1 / (R - 1).
The results are in `<OUT>/nc_ratio/`:

| File | Content |
|---|---|
| `nc_ratio_cells.tsv` | one row per cell and time point: volumes (voxels), N/C ratio, track id, `outlier` (empty for the cells in the ratio) |
| `nuclei.tsv` | one row per object of the nucleus segmentation: track, volume, cell, `chromatin` (changed by the post-processing) |
| `nc_ratio_summary.tsv`, `cell_counts.tsv` | median, quartiles and mean of the N/C ratio and the cell numbers per time point |
| `nc_ratio.png` | the N/C ratio and the cell numbers over time (of `analyze_huisken_nc_ratio_2p5min.py`) |

`plot_huisken_lineage_nc_ratio_2p5min.py` saves its plots in `<OUT>/plots/`:

| File | Content |
|---|---|
| `nc_ratio.png` | the N/C ratio and the cell numbers over time |
| `lineage_tree.png` | the N/C ratio on the lineage |
| `lineage_cycles.png` | the N/C ratio and the volumes over the cell cycle, colored by generation |
| `nc_ratio_panels.svg/png` | the paper panels: the pooled cell cycle and mother vs. daughter (of `plot_huisken_nc_ratio_panels_2p5min.py`) |

```
python analyze_huisken_nc_ratio_2p5min.py  # the tables and nc_ratio.png; --plot for the filters and the plot only
python plot_huisken_lineage_nc_ratio_2p5min.py  # the plots in <OUT>/plots
# The same plots from the copy of the results, in ../results/platynereis-tracking/plots:
python plot_huisken_lineage_nc_ratio_2p5min.py --result_dir ../results/platynereis-tracking/nc_ratio \
    --tracks ../results/platynereis-tracking/nuclei_tracks_fixed.h5
```

State of 2026-12-04: the analysis and its filters were checked and accepted. The median N/C ratio rises from 0.20
at TL50 (30 cells) to 0.49 at TL475 (111 cells). 6,006 of the 7,753 cells (one per time point) are in the ratio.

### Which cells are in the ratio

The N/C ratio of a time point is the median over its cells. A cell is left out for one of the reasons below (the
column `outlier` of `nc_ratio_cells.tsv`). If several apply, the one that comes first in the table is named.

| Reason | Cells | Rule | Why |
|---|---|---|---|
| `several_nuclei`, `no_nucleus` | 438, 3 | the cell does not have exactly one nucleus (a nucleus belongs to the cell that holds at least half of it) | 236 are the two daughter nuclei of a division before the new membrane is found, 202 are cells that the segmentation has joined |
| `nucleus_outside` | 2 | less than 0.9 of the nucleus volume is in the cell | a track with pieces in two cells |
| `mitosis` | 500 | the last 2 time points of a track that divides, the first 2 time points of a daughter, and the nuclei that the post-processing of the nuclei has changed | the nucleus is chromatin without a nuclear volume: the volume drops to about half two time points before a division and is lowest one time point after it. The divisions are not synchronous, so the time points come from the lineage of each track (the 3-6 hpf analysis left out fixed time points) |
| `nucleus_drop` | 77 | the nucleus is below 0.5 of its largest volume in the 3 time points before | the rule of the 3-6 hpf analysis; it finds condensed chromatin where the lineage has no division |
| `volume_jump` | 388 | the cell volume differs by more than a factor of 2, up or down, from the median of its track | a cell does not grow during the cleavages and a track is one cell cycle, so the volume is constant over a track (80 % of the cells are within 0.83 to 1.29 of the median). The jumps are small cells at the surface that take over a large inner cell at some time points (20,000 to 700,000 voxels), and the inner cells that lose this volume. The 3-6 hpf analysis only left out cells above 3 times the median |
| `small_cytoplasm` | 339 | N/C ratio above 2 | the cell is little more than its nucleus: flat cells in the bright surface of the embryo. The same threshold as in the 3-6 hpf analysis (cell / nucleus volume below 1.5) |

Other choices of the measurement:

- The nuclei are the tracked nuclei: two pieces of one nucleus with the same track count as one nucleus.
- At TL300 and TL440 the nuclei are shifted onto the membrane channel as for the seeds of the cells (`SEED_SHIFTS`).
- The growth of the nucleus after a division is kept: from the third time point of a daughter on its cell is in
  the ratio, so the N/C ratio rises within each cell cycle (`lineage_cycles.png`).
- The plot shows the median and the quartiles; the mean is drawn as well. It is more sensitive to the cells with
  little cytoplasm.
- The filters change the median by at most 0.03 (compared in five windows of 10 time points, against the cells
  with one nucleus without any other filter). They matter for the mean and for the plots on the lineage.

The thresholds are the constants at the top of `analyze_huisken_nc_ratio_2p5min.py`. Image examples of the volume
jumps and of the cells with little cytoplasm are in `<OUT>/nc_ratio/filter_examples/`.

Open points:

- The volume of the 3 to 4 large inner cells is not stable over time (tracks 31, 40, 46, 254, 258). The volume
  jump filter removes the time points that differ from the median of the track, but for these tracks the median
  itself is uncertain.
- The root tracks 7, 11, 12 and 31 do not divide in the whole time-lapse; not checked by eye.
- The nuclei are 6 to 8 slices thick, so the blur along z enlarges them; the absolute N/C values are likely too high.

## Export of the 2.5 min time-lapse

`<OUT>/export/` has the results for checking and for the collaboration partners, without the raw data;
`README.md` there describes all files (its source is `export_readme/`).

| File | Content |
|---|---|
| `platynereis_timelapse_2.5min_segmentation.ome.zarr` | the label images `nuclei` and `cells` over time (OME-Zarr 0.5) |
| `tracks.csv`, `lineage.csv`, `tracks.geff` | the tracks (one row per nucleus and time point), the lineage (one row per track) and the tracks as a GEFF graph |
| `fiji_mastodon/` | BigDataViewer XML / HDF5 of the label images, the tracks as MaMuT XML for Mastodon and as a table |
| `platynereis_timelapse_2.5min_fiji_mastodon.zip` | `fiji_mastodon/`, the tables and the label images as uncompressed tifs for Fiji, one per time point |

In the export the id of a nucleus is the id of its track, and the id of a cell is the track id of its nucleus.
The voxel size is 1 in y and x and 6 in z, the estimate of the cell segmentation (`CELLS["z_scale"]`).

```
python export_huisken_timelapse_2p5min.py --tables --ome_zarr --bdv --mastodon
python export_huisken_timelapse_2p5min.py --zip
```

Opening the files in Fiji and Mastodon was not tested on the cluster. The MaMuT XML was compared with the source
code of the importer of Mastodon.

### Image data for Mastodon

The partners asked for the image data next to the results. `export_huisken_timelapse_2p5min_images.py` writes it;
the script is standalone (no imports from this folder) so that it can be shared, and takes the folder of the tifs
and the output folder as arguments. With the folder `mastodon/` of the results archive as output folder it also
writes the combined files, with the tracks copied from the MaMuT XML there. `export_readme/README_images.txt`
describes the files for the partners.

| File | Content |
|---|---|
| `platynereis_timelapse_2.5min_raw.xml` / `.h5` | Ch1 and Ch2 of the 86 time points as BigDataViewer XML / HDF5, voxel size and frames as the labels |
| `platynereis_timelapse_2.5min_raw_and_segmentation.xml` / `.h5` | raw and labels as one data set with four sources; the HDF5 only has external links to the raw HDF5 and to `mastodon/platynereis_timelapse_2.5min_segmentation.h5` of the results archive |
| `platynereis_timelapse_2.5min_raw_and_segmentation_mamut.xml` | the tracks for this data set, for the import in Mastodon |

```
python export_huisken_timelapse_2p5min_images.py -i <DATA>/classic_lsm/timelapse_2.5min -o <folder>/mastodon
```

The raw HDF5 is about 0.21 GB per time point (gzip, 3 levels), 18 GB for all 86. A test for TL50 to TL60 is in
`<OUT>/export_images_test/`, together with the label files of the results archive.

## Scripts of the 2.5 min time-lapse

| Script | Purpose |
|---|---|
| `segment_huisken_timelapse_2p5min.py` | nuclei, post-processing, cells, baselines, summary, viewer |
| `track_huisken_timelapse_2p5min.py` | tracking of the nuclei, fix of the lineage, viewers |
| `view_huisken_tracks_projected.py` | viewer for the tracking on z projections |
| `analyze_huisken_nc_ratio_2p5min.py`, `plot_huisken_lineage_nc_ratio_2p5min.py` | the N/C ratio over time and on the lineage |
| `export_huisken_timelapse_2p5min.py`, `export_readme/` | the export as OME-Zarr, tables, BigDataViewer / Mastodon files and tifs |
| `export_huisken_timelapse_2p5min_images.py` | the raw data as BigDataViewer file, with the labels and tracks for Mastodon |
| `pilot_huisken_cells_2p5min.py`, `view_huisken_cells_pilot.py`, `view_huisken_nuclei_pilot.py` | the pilots on TL50, TL250, TL275 and TL475 |

## Earlier data

The other scripts belong to the 3-6 hpf time-lapse (`segment_huisken_timelapse.py`,
`segment_huisken_timelapse_membrane.py`, the sweeps, `analyze_huisken_volume_ratio.py`,
`plot_huisken_lineage_ratio.py`, `check_platynereis_timelapse.py`) and to the expansion microscopy and embryo data
(`explore_huisken_data.py`, `export_*.py`, `plot_expanded_platynereis_sizes.py`). The results of the 3-6 hpf
time-lapse are described in
`/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/huisken_data/platynereis_timelapse_3-6hpf/README.md`.
