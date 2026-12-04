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

## Scripts of the 2.5 min time-lapse

| Script | Purpose |
|---|---|
| `segment_huisken_timelapse_2p5min.py` | nuclei, post-processing, cells, baselines, summary, viewer |
| `track_huisken_timelapse_2p5min.py` | tracking of the nuclei, fix of the lineage, viewers |
| `view_huisken_tracks_projected.py` | viewer for the tracking on z projections |
| `pilot_huisken_cells_2p5min.py`, `view_huisken_cells_pilot.py`, `view_huisken_nuclei_pilot.py` | the pilots on TL50, TL250, TL275 and TL475 |

## Earlier data

The other scripts belong to the 3-6 hpf time-lapse (`segment_huisken_timelapse.py`,
`segment_huisken_timelapse_membrane.py`, the sweeps, `analyze_huisken_volume_ratio.py`,
`plot_huisken_lineage_ratio.py`, `check_platynereis_timelapse.py`) and to the expansion microscopy and embryo data
(`explore_huisken_data.py`, `export_*.py`, `plot_expanded_platynereis_sizes.py`). The results of the 3-6 hpf
time-lapse are described in
`/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/huisken_data/platynereis_timelapse_3-6hpf/README.md`.
