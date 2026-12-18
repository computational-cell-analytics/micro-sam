# User study: location of the latest OME-Zarr exports

All exports hold segmentation results only (label images `nuclei` and `cells`, uint16, 0 is background), not the raw
data. State of 2026-12-06.

## Spheroid imaged in EM (Beghin lab)

`/mnt/vast-nhr/projects/cidas/cca/data/beghin_data/PF_Dish_C_pin3new_Spheroid3_segmentation.ome.zarr`

- Written 2026-11-26. `cells` and `nuclei` with the levels `s0` to `s3`; `s0` is (869, 3068, 2864), voxel size
  100 x 33.2 x 33.2 nm (z, y, x). A cell has the id of its nucleus. The root attributes list the excluded, joined
  and seed-only objects.
- Raw data: `beghin_data/em_spheroids/PF_Dish_C_pin3new_Spheroid3.ome.zarr`.
- Script: `scripts/user_study/v2/beghin_lab/explore_beghin_em_data.py` (`export_segmentations`).

## Spheroids imaged in confocal (Beghin lab, MCF7 with DAPI, E-cadherin, beta-tubulin)

`/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/beghin_data/mcf7_spheroids/export/`

- `Composite_s21_segmentation.ome.zarr`
- `Composite_s23_segmentation.ome.zarr`
- `Composite_s33_segmentation.ome.zarr`

- Written 2026-12-06. One OME-Zarr per stack with `cells` and `nuclei`, level `s0` only, (62, 512, 512), voxel size
  1.5 x 0.414 x 0.414 um (z, y, x). The ids of the nuclei and of the cells are independent; a cell can hold several
  nuclei.
- Raw data: `beghin_data/mcf7_spheroids/dapi_ecadh_btub/Composite_s<id>.tif`.
- Script: `scripts/user_study/v2/beghin_lab/export_mcf7_spheroids.py`. The folder has a `README.md`.

## Platynereis time-lapse with nucleus tracking (Huisken lab, 2.5 min)

`/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/huisken_timelapse_2.5min/export/platynereis_timelapse_2.5min_segmentation.ome.zarr`

- Written 2026-12-04. `cells` and `nuclei`, level `s0` only, (86, 96, 1024, 1024) = (t, z, y, x) for the time points
  TL50 to TL475 in steps of 5. The id of a nucleus is the id of its track and a cell has the id of its nucleus. The
  raw tifs have no voxel size.
- The tracks are next to it in the same folder: `tracks.csv`, `lineage.csv`, `tracks.geff`.
- Raw data: `huisken_data/classic_lsm/timelapse_2.5min/img_TL<t>_Ch<1|2>.tif`.
- Script: `scripts/user_study/v2/huisken_lab/export_huisken_timelapse_2p5min.py`. The folder has a `README.md`.
