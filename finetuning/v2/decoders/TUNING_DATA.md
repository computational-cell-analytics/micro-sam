# Tuning and test data of the post-processing search (cells)

The tables are read from the code: the tuning pools are `parameter_search.IN_DOMAIN_CELLS`, the pinned tuning crops
`evaluation/tuning_crops.json`, the test panels `PANEL_DATASETS` of
`scripts/plotting/v2/for_paper/plots_for_figure{2,3}.py`, and the counts `common.n_samples`.

## Scoring rules

The parameter search and the test score the same way (`parameter_search.compute_metrics`,
`common.run_dataset_evaluation`).

- **Dense datasets** (`common.DATASETS_DENSE`: the neurite volumes, `platynereis_cells` and
  `synapsenet_compartments`) are segmented with the multicut and ranked by the CREMI score. The two EM cell
  datasets are in this group because their objects fill the volume and their labels hold many small fragments next
  to the large objects, which mSA counts like the large ones.
- **Label zero** is the ignore label of every dataset that is scored by the CREMI score (`common.cremi_metrics`,
  `common.CREMI_IGNORE_LABEL`): its voxels are left out of the ground truth and of the segmentation. It marks voxels
  without annotation (53 % of the `xpress`, 43 % of the `liconn`, 35 % of the `synapseweb` test crops; `cremi` and
  `fafb` have none). The dense segmentation has no background, so its segments there would count as splits of one
  object. The results hold `ignored_fraction`, the share of these voxels.
- **Slivers**: the light microscopy volumes and `densecell` (`common.SLIVER_DATASETS`) are scored on crops of 32
  slices, which cut almost every object, and a part of the pieces is a sliver of a cell that lies outside the crop.
  An object that touches a face of its crop and is smaller than a tenth of the median object of its dataset
  (`common.SLIVER_FRACTION`) is a sliver (`common.exclude_slivers`): it is cleared in the ground truth, the
  segmentation is cleared in its place, and the predicted objects on a crop face below the same size are dropped.
  A crop whose objects are all slivers is skipped. The size per dataset and split is measured on the ground truth
  of all crops of the split and stored in `evaluation/sliver_sizes.json`. The results hold `gt_slivers`, the number
  of ground-truth slivers left out. The EM organelle volumes keep their scoring.
- **SA50 for `cartocell`** (`common.DATASETS_SA50`): its cells are thin (about 12 x 17 x 17 voxels), so the ground
  truth shrunk by one voxel already scores mSA 0.01. It is ranked and reported by SA50 instead of mSA.
- **Annotated regions**: the search scores inside `valid_roi` and with `common.LABELLED_ONLY_DATASETS` like the
  test, so predictions in tissue without annotation are no false positives.
- **Connected components** are applied to the labels of every tuning and test crop after cropping
  (`common.load_volume`; label zero is kept), so the pieces of an id that do not touch in the crop are separate
  objects.
- **Stored results**: a result, sample row or sweep of a dense dataset without `ignored_fraction`, or of a sliver
  dataset without `gt_slivers`, was scored before these rules and is computed again (`common.result_is_current`,
  `parameter_search.sweep_cache_is_current`, `sweep_is_done`).

## Tuning crops

OOD datasets are never tuned on. The 3D and dense datasets tune on crops of up to 32 x 512 x 512 of their held-out
data; where one center crop per volume does not represent the data, the crops are pinned in
`evaluation/tuning_crops.json` (the `note` of an entry says how it was placed).

- `plantseg_root`, `nucverse3d`, `gonuclear`, `celegans_atlas` and `embedseg_platy_nuclei` tune on up to 10 tiles
  that are placed like their test crops (`tune_set.py`): tiles centered in the tuning region, without the tiles
  below 20 % of the median object count, spread over the volumes and over the object counts
  (`parameter_search.spread_tiles`). No model score enters the choice. The center crops of `plantseg_root` sit in
  the dense core of the root (36 and 46 cells, while 72 of the 98 test crops hold at most 20), and one crop per
  collection of `nucverse3d` made the glia slab a third of the tuning data (2 of its 54 test crops).
- `nis3d` and `densecell` take all edge-aligned tiles of their slab (`tune_set.py`).
- `cartocell` ships only two small validation volumes of another acquisition, so six of its 60 test volumes tune
  instead (`common.CARTOCELL_TUNING_TEST_VOLUMES`, 9 tiles placed by hand); the test split holds the other 54.
- `platynereis_cells` is read inside the bounding boxes of its labels (`common.PLATYNEREIS_CELLS_VAL_ROIS`; half of
  each tuning volume is an unlabelled halo) and tunes on the 6 tiles of these boxes. `synapsenet_compartments`
  tunes on one tile per tuning tomogram, its whole tuning region.
- `orgline` is in the 2D pool because a third of its test images hold one organoid of about 100000 pixels, which
  needs a longer flow travel than any other 2D tuning dataset.
- Of the 2D tuning samples, 31 have no labelled object and are not scored.

After a change of the test or tuning crops:

```bash
python tune_set.py candidates && python tune_set.py write        # only for the crops that tune_set.py places
python ../evaluation/parameter_search.py prepare --sliver_sizes --threads 4 [-d <datasets>]   # about 5 minutes
```

`tune_decoder.py` refuses stored predictions that belong to other tuning crops, so a checkpoint that was searched
before needs a new session folder (`-e`) for the datasets whose crops changed.

## Settings

| setting | segmentation | ranked by | tuning datasets | tuning samples |
|---|---|---|---|---|
| 2D | flow | mSA | 31 | 3609 |
| 3D | flow | mSA (13 datasets), SA50 (1 dataset) | 14 | 105 |
| dense (3D EM) | multicut | CREMI (label zero ignored) | 8 | 21 |

Tuning samples are images (2D) or crops of up to 32 x 512 x 512 (3D, dense). OOD datasets are never tuned on.

## Tuning data

### 2D (flow, mSA)

| dataset | tuning samples | ranked by | crops | test panel (ID) |
|---|---|---|---|---|
| `bitdepth_nucseg` | 8 | mSA | images | not in a panel |
| `bmgd` | 82 | mSA | images | fluorescence nuclei |
| `cell_acdc` | 13 | mSA | images | label-free cells |
| `cellbindb` | 55 | mSA | images | fluorescence nuclei |
| `cellular` | 8 | mSA | images | not in a panel |
| `cpm17` | 32 | mSA | images | histopathology nuclei |
| `cvz_fluo_cell` | 15 | mSA | images | fluorescence cells |
| `cvz_fluo_dapi` | 9 | mSA | images | not in a panel |
| `deepbacs_label_free` | 3 | mSA | images | not in a panel |
| `dynamicnuclearnet` | 500 of 1417 | mSA | images | fluorescence nuclei |
| `enseg` | 31 | mSA | images | not in a panel |
| `flywing` | 252 | mSA | images | fluorescence cells |
| `glysac` | 34 | mSA | images | histopathology nuclei |
| `histo_miner` | 212 | mSA | images | histopathology nuclei |
| `ifnuclei` | 5 | mSA | images | fluorescence nuclei |
| `livecell` | 540 | mSA | images | label-free cells |
| `microbeseg` | 5 | mSA | images | not in a panel |
| `monuseg` | 37 | mSA | images | histopathology nuclei |
| `neurips_cellseg_fluorescence` | 32 | mSA | images | fluorescence cells |
| `neurips_cellseg_label_free` | 69 | mSA | images | label-free cells |
| `omnipose_bact_fluor` | 15 | mSA | images | fluorescence cells |
| `omnipose_bact_phase` | 25 | mSA | images | label-free cells |
| `pannuke` | 500 of 505 | mSA | images | histopathology nuclei |
| `puma` | 26 | mSA | images | histopathology nuclei |
| `tissuenet` | 500 of 3118 | mSA | images | fluorescence cells |
| `tsakiroglou` | 4 | mSA | images | not in a panel |
| `u20s` | 20 | mSA | images | fluorescence nuclei |
| `vicar` | 55 | mSA | images | label-free cells |
| `astih` | 5 | mSA | images | not in a panel |
| `tumor_spheroid` | 2 | mSA | images | not in a panel |
| `orgline` | 515 | mSA | images | label-free cells |

### 3D (flow)

| dataset | tuning samples | ranked by | crops | test panel (ID) |
|---|---|---|---|---|
| `plantseg_root` | 10 | mSA | pinned tiles, placed like the test crops | fluorescence cells |
| `pnas_arabidopsis` | 20 | mSA | center crop per volume | fluorescence cells |
| `cartocell` | 9 | SA50 | pinned tiles | fluorescence cells |
| `phmamm` | 10 | mSA | center crop per volume | fluorescence cells |
| `wing_disc` | 2 | mSA | center crop per volume | fluorescence cells |
| `embedseg_organoid` | 11 | mSA | center crop per volume | fluorescence cells |
| `embedseg_mouse_skull` | 1 | mSA | center crop per volume | fluorescence nuclei |
| `embedseg_platy_nuclei` | 3 | mSA | pinned tiles, placed like the test crops | fluorescence nuclei |
| `nis3d` | 4 | mSA | pinned tiles, all tiles of the slab | fluorescence nuclei |
| `celegans_atlas` | 10 | mSA | pinned tiles, placed like the test crops | fluorescence nuclei |
| `gonuclear` | 10 | mSA | pinned tiles, placed like the test crops | fluorescence nuclei |
| `nucverse3d` | 10 | mSA | pinned tiles, placed like the test crops | fluorescence nuclei |
| `densecell` | 4 | mSA | pinned tiles, all tiles of the slab | not in a panel |
| `embedseg_platy_ish` | 1 | mSA | center crop per volume | not in a panel |

### Dense (multicut, CREMI score)

| dataset | tuning samples | ranked by | crops | test panel (ID) |
|---|---|---|---|---|
| `cremi` | 2 | CREMI | center crop per volume | EM neurites |
| `fafb` | 1 | CREMI | center crop per volume | EM neurites |
| `hemibrain` | 1 | CREMI | center crop per volume | EM neurites |
| `zebrafinch_j0126` | 1 | CREMI | center crop per volume | EM neurites |
| `liconn` | 1 | CREMI | center crop per volume | EM neurites |
| `xpress` | 1 | CREMI | center crop per volume | not in a panel |
| `platynereis_cells` | 6 | CREMI | pinned tiles | not in a panel |
| `synapsenet_compartments` | 8 | CREMI | pinned tiles | not in a panel |

`snemi` is in the EM neurites panel but has never been tuned on.

## Test data

ID: the dataset (other images or volumes of it) is in the training data. OOD: it is not. "tuned in" names the pool
an ID dataset has tuning data in; "-" means it has none.

### Overview

| figure | panel | metric | ID datasets (samples) | of these tuned | OOD datasets (samples) |
|---|---|---|---|---|---|
| Fig. 2 (2D) | label-free cells | mSA | 6 (2095) | 6 | 6 (1514) |
| Fig. 2 (2D) | fluorescence nuclei | mSA | 6 (942) | 5 | 6 (1467) |
| Fig. 2 (2D) | histopathology nuclei | mSA | 6 (3047) | 6 | 6 (462) |
| Fig. 2 (2D) | fluorescence cells | mSA | 6 (1440) | 5 | 6 (173) |
| Fig. 3 (3D) | fluorescence cells | mSA / SA50 | 6 (367) | 6 | 3 (327) |
| Fig. 3 (3D) | fluorescence nuclei | mSA | 6 (92) | 6 | 6 (199) |
| Fig. 3 (3D) | EM neurites | CREMI | 6 (134) | 5 | 6 (72) |

Extended Data Fig. 1 uses the same datasets. The EM cell datasets are scored for the supplement only.

### Fig. 2: 2D

| panel | domain | dataset | test samples | segmentation | metric | tuned in |
|---|---|---|---|---|---|---|
| label-free cells | ID | `livecell` | 1510 | flow | mSA | 2D |
| label-free cells | ID | `neurips_cellseg_label_free` | 31 | flow | mSA | 2D |
| label-free cells | ID | `cell_acdc` | 12 | flow | mSA | 2D |
| label-free cells | ID | `vicar` | 55 | flow | mSA | 2D |
| label-free cells | ID | `omnipose_bact_phase` | 143 | flow | mSA | 2D |
| label-free cells | ID | `orgline` | 344 | flow | mSA | 2D |
| label-free cells | OOD | `deepseas` | 576 | flow | mSA | - |
| label-free cells | OOD | `bbbc010` | 20 | flow | mSA | - |
| label-free cells | OOD | `yeastsam` | 44 | flow | mSA | - |
| label-free cells | OOD | `cellapp` | 184 | flow | mSA | - |
| label-free cells | OOD | `bac_mother` | 534 | flow | mSA | - |
| label-free cells | OOD | `ecoli_microcolony_lineage` | 156 | flow | mSA | - |
| fluorescence nuclei | ID | `dsb` | 49 | flow | mSA | - |
| fluorescence nuclei | ID | `dynamicnuclearnet` | 717 | flow | mSA | 2D |
| fluorescence nuclei | ID | `bmgd` | 69 | flow | mSA | 2D |
| fluorescence nuclei | ID | `ifnuclei` | 37 | flow | mSA | 2D |
| fluorescence nuclei | ID | `u20s` | 15 | flow | mSA | 2D |
| fluorescence nuclei | ID | `cellbindb` | 55 | flow | mSA | 2D |
| fluorescence nuclei | OOD | `arvidsson` | 10 | flow | mSA | - |
| fluorescence nuclei | OOD | `hela_cytonuc` | 268 | flow | mSA | - |
| fluorescence nuclei | OOD | `covid_if_nuclei` | 44 | flow | mSA | - |
| fluorescence nuclei | OOD | `cardioblast_nuclei` | 30 | flow | mSA | - |
| fluorescence nuclei | OOD | `mif_tonsil` | 10 | flow | mSA | - |
| fluorescence nuclei | OOD | `micro_bench` | 1105 | flow | mSA | - |
| histopathology nuclei | ID | `glysac` | 25 | flow | mSA | 2D |
| histopathology nuclei | ID | `histo_miner` | 212 | flow | mSA | 2D |
| histopathology nuclei | ID | `monuseg` | 14 | flow | mSA | 2D |
| histopathology nuclei | ID | `cpm17` | 32 | flow | mSA | 2D |
| histopathology nuclei | ID | `puma` | 42 | flow | mSA | 2D |
| histopathology nuclei | ID | `pannuke` | 2722 | flow | mSA | 2D |
| histopathology nuclei | OOD | `cytodark0` | 27 | flow | mSA | - |
| histopathology nuclei | OOD | `pcns` | 272 | flow | mSA | - |
| histopathology nuclei | OOD | `khoshdeli` | 32 | flow | mSA | - |
| histopathology nuclei | OOD | `beacon` | 67 | flow | mSA | - |
| histopathology nuclei | OOD | `cd47_ihcnusc` | 16 | flow | mSA | - |
| histopathology nuclei | OOD | `amonuseg` | 48 | flow | mSA | - |
| fluorescence cells | ID | `tissuenet` | 1324 | flow | mSA | 2D |
| fluorescence cells | ID | `neurips_cellseg_fluorescence` | 19 | flow | mSA | 2D |
| fluorescence cells | ID | `flywing` | 42 | flow | mSA | 2D |
| fluorescence cells | ID | `omnipose_bact_fluor` | 17 | flow | mSA | 2D |
| fluorescence cells | ID | `cvz_fluo_cell` | 23 | flow | mSA | 2D |
| fluorescence cells | ID | `deepbacs_fluorescence` | 15 | flow | mSA | - |
| fluorescence cells | OOD | `covid_if_cells` | 44 | flow | mSA | - |
| fluorescence cells | OOD | `hpa` | 9 | flow | mSA | - |
| fluorescence cells | OOD | `medussa` | 51 | flow | mSA | - |
| fluorescence cells | OOD | `mif_tonsil_cells` | 10 | flow | mSA | - |
| fluorescence cells | OOD | `fusionx` | 7 | flow | mSA | - |
| fluorescence cells | OOD | `wing_disc_timelapse` | 52 | flow | mSA | - |

### Fig. 3: 3D

| panel | domain | dataset | test samples | segmentation | metric | tuned in |
|---|---|---|---|---|---|---|
| fluorescence cells | ID | `cartocell` | 68 | flow | SA50 | 3D |
| fluorescence cells | ID | `embedseg_organoid` | 11 | flow | mSA | 3D |
| fluorescence cells | ID | `phmamm` | 70 | flow | mSA | 3D |
| fluorescence cells | ID | `plantseg_root` | 98 | flow | mSA | 3D |
| fluorescence cells | ID | `pnas_arabidopsis` | 118 | flow | mSA | 3D |
| fluorescence cells | ID | `wing_disc` | 2 | flow | mSA | 3D |
| fluorescence cells | OOD | `cshaper` | 105 | flow | mSA | - |
| fluorescence cells | OOD | `morphonet_patiria` | 4 | flow | mSA | - |
| fluorescence cells | OOD | `plantseg_ovules` | 218 | flow | mSA | - |
| fluorescence nuclei | ID | `celegans_atlas` | 14 | flow | mSA | 3D |
| fluorescence nuclei | ID | `embedseg_mouse_skull` | 2 | flow | mSA | 3D |
| fluorescence nuclei | ID | `embedseg_platy_nuclei` | 2 | flow | mSA | 3D |
| fluorescence nuclei | ID | `gonuclear` | 18 | flow | mSA | 3D |
| fluorescence nuclei | ID | `nis3d` | 2 | flow | mSA | 3D |
| fluorescence nuclei | ID | `nucverse3d` | 54 | flow | mSA | 3D |
| fluorescence nuclei | OOD | `bbbc032` | 18 | flow | mSA | - |
| fluorescence nuclei | OOD | `bbbc033` | 4 | flow | mSA | - |
| fluorescence nuclei | OOD | `bbbc050` | 76 | flow | mSA | - |
| fluorescence nuclei | OOD | `blastospim` | 72 | flow | mSA | - |
| fluorescence nuclei | OOD | `morphonet_celegans` | 25 | flow | mSA | - |
| fluorescence nuclei | OOD | `nus_organoids` | 4 | flow | mSA | - |
| EM neurites | ID | `cremi` | 12 | multicut | CREMI | dense |
| EM neurites | ID | `fafb` | 44 | multicut | CREMI | dense |
| EM neurites | ID | `hemibrain` | 24 | multicut | CREMI | dense |
| EM neurites | ID | `liconn` | 25 | multicut | CREMI | dense |
| EM neurites | ID | `snemi` | 4 | multicut | CREMI | - |
| EM neurites | ID | `zebrafinch_j0126` | 25 | multicut | CREMI | dense |
| EM neurites | OOD | `humanneurons` | 16 | multicut | CREMI | - |
| EM neurites | OOD | `ionsem` | 4 | multicut | CREMI | - |
| EM neurites | OOD | `isbi2012` | 1 | multicut | CREMI | - |
| EM neurites | OOD | `microns_basil` | 1 | multicut | CREMI | - |
| EM neurites | OOD | `nisb` | 25 | multicut | CREMI | - |
| EM neurites | OOD | `synapseweb` | 25 | multicut | CREMI | - |

### Supplement

| panel | domain | dataset | test samples | segmentation | metric | tuned in |
|---|---|---|---|---|---|---|
| EM cells | ID | `platynereis_cells` | 12 | multicut | CREMI | dense |
| EM cells | ID | `densecell` | 1 | flow | mSA | 3D |
| EM cells | ID | `synapsenet_compartments` | 8 | multicut | CREMI | dense |
| - | ID | `embedseg_platy_ish` | 2 | flow | mSA | 3D |
| X-ray neurites | ID | `xpress` | 1 | multicut | CREMI | dense |
