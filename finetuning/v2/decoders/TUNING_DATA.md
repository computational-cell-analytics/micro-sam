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
  without annotation (53 % of the `xpress`, 43 % of the `liconn`, 6 % of the `synapseweb` test crops; `cremi` and
  `fafb` have none). The dense segmentation has no background, so its segments there would count as splits of one
  object. The results hold `ignored_fraction`, the share of these voxels.
- **Slivers**: the light microscopy volumes, `densecell` and the EM organelle volumes (`common.SLIVER_DATASETS`) are
  scored on crops of up to 64
  slices, which cut almost every object, and a part of the pieces is a sliver of a cell that lies outside the crop.
  An object that touches a face of its crop and is smaller than a tenth of the median object of its dataset
  (`common.SLIVER_FRACTION`) is a sliver (`common.exclude_slivers`): it is cleared in the ground truth, the
  segmentation is cleared in its place, and the predicted objects on a crop face below the same size are dropped.
  A crop whose objects are all slivers is skipped. The size per dataset and split is measured on the ground truth
  of all crops of the split and stored in `evaluation/sliver_sizes.json`. The results hold `gt_slivers`, the number
  of ground-truth slivers left out.
- **Border seed fix**: the sparse search seeds like the test (`flow_instance_segmentation` with `fill_unseeded`):
  a foreground region that touches the border of the crop and holds no seed becomes an object of its own
  (`parameter_search.score_image_sparse_cached`, since 2026-12-16; the searches before scored without it).
- **SA50 for `cartocell`** (`common.DATASETS_SA50`): its cells are thin (about 12 x 17 x 17 voxels), so the ground
  truth shrunk by one voxel already scores mSA 0.01. It is ranked and reported by SA50 instead of mSA.
- **Annotated regions**: the search scores inside `valid_roi` and with `common.LABELLED_ONLY_DATASETS` like the
  test, so predictions in tissue without annotation are no false positives. `etchacell_nucleus`, `placenta_nucleus`
  and `mito_anf` label only a part of their objects (`mito_anf`: the mitochondria of traced nerve fibers), so a
  predicted object that touches no labelled object is removed before scoring, for every method.
- **Shrunk copies** (`common.DOWNSCALED_DATASETS`): `bbbc032` (factor 3) and `synapseweb` (factor 2) have objects
  that are much larger in y and x than in the training data. Every method is evaluated on a copy shrunk in y and x
  (raw: linear interpolation, labels: nearest neighbor, z unchanged), written by
  `preprocess_data_for_evaluation.py --downscale` before the crops are placed. `synapseweb` has about 2 nm pixels
  against 4 to 9 nm in the neurite training data, so its copy has 4 nm pixels and 11 test crops.
- **Connected components** are applied to the labels of every tuning and test crop after cropping
  (`common.load_volume`; label zero is kept), so the pieces of an id that do not touch in the crop are separate
  objects.
- **Smallest object**: objects below 10 pixels (2D) or 10 voxels (3D) are removed from the ground truth and from
  the segmentation (`common.MIN_OBJECT_SIZE_2D`, `MIN_OBJECT_SIZE_3D`). The dense datasets keep every segment of the
  segmentation, because a removed segment would count as one segment with label zero in the CREMI score.
- **Label seams**: the labels of `zebrafinch_j0126` are an automatic segmentation that was made in blocks. At some
  block faces the id of an object changes, so the object is cut in two. Tuning and test tiles with such a seam are
  left out (`preprocess_data_for_evaluation.SEAM_DATASETS`): 75 of 200 test tiles and 38 of 100 tuning tiles.
- **Semantic 3d labels**: `lucchi`, `asem_mito`, `human_liver_em` and `macrophage_a431_mito` have mitochondria
  masks without instances. Their instances come from the neck watershed, which separates mitochondria that touch
  (`common.NECK_WATERSHED_DATASETS`, written by `preprocess_data_for_evaluation.py --instance_labels`). `snemi_mito`
  stays on connected components.
- **Stored results**: a result, sample row or sweep of a dense dataset without `ignored_fraction`, or of a sliver
  dataset without `gt_slivers`, was scored before these rules and is computed again (`common.result_is_current`,
  `parameter_search.sweep_cache_is_current`, `sweep_is_done`).

## Tuning crops

No parameter is searched on OOD datasets; the only thing chosen on their tuning crops is the inference scale (see
below). The 3D and dense datasets tune on the crops in `evaluation/tuning_crops.json`,
which `evaluation/preprocess_data_for_evaluation.py --split val` places with the rule of the test crops (the `note`
of an entry gives its numbers):

- The crops tile the bounding box of the objects in the tuning region, for the dense datasets the largest box
  inside the labelled core. The z axis is split into round(depth / 64) equal tiles, each in-plane axis into the
  fewest equal tiles of at most 512 pixels. EM: a blank raw section splits the z axis.
- Per dataset at most 10 tiles stay for the cells models and 5 for the organelle models, shared over the volumes in
  proportion to their tiles. The sparse 3D datasets of the cells models take the tiles at evenly spaced ranks of
  the object count (`parameter_search.spread_tiles`), so that they hold few to many objects like the test crops.
  The other datasets take the tiles with the most objects, like their test crops. No model score enters the choice.
- `cartocell` ships only two small validation volumes of another acquisition, so six of its 60 test volumes tune
  instead (`common.CARTOCELL_TUNING_TEST_VOLUMES`); the two validation volumes get no crop
  (`TUNING_VOLUMES_LEFT_OUT`) and the test split holds the other 54.
- `platynereis_cells` is read inside the bounding boxes of its labels (`common.PLATYNEREIS_CELLS_VAL_ROIS`; half of
  each tuning volume is an unlabelled halo).
- `orgline` is in the 2D pool because a third of its test images hold one organoid of about 100000 pixels, which
  needs a longer flow travel than any other 2D tuning dataset.
- Of the 2D tuning samples, 28 have no labelled object and are not scored.
- `histo_miner` is not tuned on: the dataset has a train and a validation folder only, and the validation
  folder is its test split.

## Inference scale (EM mitochondria and nucleus volumes)

The mitochondria of the out-of-domain volumes are up to several times smaller or larger in pixels than the ones of the
training data, and the decoder then finds no foreground for most of them. MitoNet and NucleoNet choose an inference
scale per dataset on tuning data (`tune_empanada_scale`), and micro-sam2 does the same for the volumes of the
mitochondria and nucleus panels of Figure 6 (`common.INFERENCE_SCALES`, `parameter_search.tune_inference_scale`):

- The volume is resized in y and x by the scale (linear interpolation), segmented with the unchanged tuned
  parameters, and the segmentation is resized back (nearest neighbor) and scored on the grid of the volume. The z
  spacing of the post-processing is multiplied by the scale.
- Per dataset, the scale of 0.5, 1 and 2 with the best mean mSA on its tuning crops is taken. Scale 1 stays unless
  another scale gains more than 0.02, the rule of the baselines. No test crop is read.
- The in-domain volumes use their tuning crops of the parameter search. The other volumes of the panels get tuning
  crops for it (mitochondria: the 14 out-of-domain volumes and `parlakgul_liver_eval`; nuclei: the out-of-domain
  volumes, `dauer_larva_nucleus` and `human_organoids_nucleus`) (`preprocess_data_for_evaluation.scale_tuning_datasets`, at most
  5 per dataset, in the tuning region of each volume and apart from the test crops). `placenta_nucleus` has no data
  held out from the test, so it gets no scale and stays at 1.
- `tune_decoder.py scale` writes `<session>/inference_scale/<mode>/<dataset>.json`, and `evaluate_decoder.py
  --params` segments a dataset at its stored scale and stores it in the result (`inference_scale`).

After a change of the test or tuning crops:

```bash
python ../evaluation/preprocess_data_for_evaluation.py --instance_labels   # only for a new data root or rule
python ../evaluation/preprocess_data_for_evaluation.py                # the 3D test crops, first
python ../evaluation/preprocess_data_for_evaluation.py --split val    # the 3D tuning crops
python ../evaluation/preprocess_data_for_evaluation.py --sliver_sizes --n_workers 4 [-d <datasets>]   # about 5 minutes
```

`tune_decoder.py` refuses stored predictions that belong to other tuning crops, so a checkpoint that was searched
before needs a new session folder (`-e`) for the datasets whose crops changed.

## Settings

| setting | segmentation | ranked by | tuning datasets | tuning samples |
|---|---|---|---|---|
| 2D | flow | mSA | 35 | 3488 |
| 3D | flow | mSA (13 datasets), SA50 (1 dataset) | 14 | 84 |
| dense (3D EM) | multicut | CREMI (label zero ignored) | 8 | 61 |

Tuning samples are images (2D) or crops of up to 64 x 512 x 512 (3D, dense). OOD datasets are never tuned on.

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
| `deepbacs_fluorescence` | 10 | mSA | images | fluorescence cells |
| `deepbacs_label_free` | 3 | mSA | images | not in a panel |
| `dsb` | 51 | mSA | images | fluorescence nuclei |
| `dynamicnuclearnet` | 500 of 1417 | mSA | images | fluorescence nuclei |
| `enseg` | 31 | mSA | images | not in a panel |
| `flywing` | 252 | mSA | images | fluorescence cells |
| `glysac` | 34 | mSA | images | histopathology nuclei |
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
| `cremi_2d` | 10 | mSA | images | not in a panel (mock 2D slices of `cremi`) |
| `fafb_2d` | 10 | mSA | images | not in a panel (mock 2D slices of `fafb`) |
| `hemibrain_2d` | 10 | mSA | images | not in a panel (mock 2D slices of `hemibrain`) |

The `_2d` datasets are mock 2D slices: per dataset the 10 sections with the most objects of its 3D tuning crops,
at least 4 sections apart inside one crop (`preprocess_data_for_evaluation.py --mock_2d`). They are tuning data
only. `zebrafinch_j0126`, `liconn` and `xpress` have none: less than 95 % of their sections is labelled, so a
correct object in a part without labels would count as a false positive.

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
| fluorescence nuclei | ID | `dsb` | 49 | flow | mSA | 2D |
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
| histopathology nuclei | ID | `histo_miner` | 212 | flow | mSA | - |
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
| fluorescence cells | ID | `deepbacs_fluorescence` | 15 | flow | mSA | 2D |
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
| EM neurites | OOD | `synapseweb` | 11 | multicut | CREMI | - |

### Supplement

| panel | domain | dataset | test samples | segmentation | metric | tuned in |
|---|---|---|---|---|---|---|
| EM cells | ID | `platynereis_cells` | 12 | multicut | CREMI | dense |
| EM cells | ID | `densecell` | 1 | flow | mSA | 3D |
| EM cells | ID | `synapsenet_compartments` | 8 | multicut | CREMI | dense |
| - | ID | `embedseg_platy_ish` | 2 | flow | mSA | 3D |
| X-ray neurites | ID | `xpress` | 1 | multicut | CREMI | dense |
