# Decoder training on frozen uSAM2 encoders

Training of a hybrid 2D/3D segmentation decoder for automatic instance segmentation on top of the image encoder
of a trained uSAM2 model. The encoder is frozen, only the decoder is updated.

- Decoders: the Hiera U-Net decoder (`hiera_u`, default) and the C3F2 decoder (`c3f2`, `--decoder`), implemented
  in `torch_em.model.hybrid_unetr`.
- Library code: `micro_sam/v2/training/decoder_training.py` (`FrozenEncoderHybridUNETR`, `DecoderTrainer`,
  `train_decoder`), tests in `test/test_v2_decoder_training.py`.
- Outputs: `/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/decoder_training`
  (`data_check/`, `calibration/`, `checkpoints/<run>/`, `logs/`, `jobs/`, `tuning/`, `evaluation/`). Override with
  `DECODER_SAVE_ROOT`.

| Script | Purpose |
|---|---|
| `submit_decoder_training.py` | Submit the calibration and the training as Slurm jobs |
| `check_data.py`, `calibrate_decoder.py` | Check the training data; choose the batch size and the number of slices for a GPU |
| `train_decoder.py` | Run the training |
| `submit_checkpoint_evaluation.py` | Submit the parameter search and the test of a checkpoint as Slurm jobs |
| `tune_decoder.py` | Search the post-processing parameters for a checkpoint |
| `evaluate_decoder.py` | Score a checkpoint on the test data |
| `tune_set.py` | Place the 3D tuning crops that are chosen from tiles (`evaluation/tuning_crops.json`) |

## Set-up

The data and the settings are the ones of the automatic segmentation branch in the joint training of the model
that provides the encoder (`finetuning/v2/generalist/train_joint.py` for the cells models,
`finetuning/v2/generalist/em_organelles/` for the organelle models; `micro_sam.v2.training.train_joint_sam2`).

| Setting | Value |
|---|---|
| Data | `_build_joint_datasets(dataset_choice=..., distance_type="geodesic", with_boundaries=True)`; 50 validation samples per dataset |
| Targets | Geodesic directed distances with boundaries: foreground, three directed distances, boundary (the instance channel of the joint targets is not used) |
| Loss and metric | `DirectedDistanceLoss(mask_distances_in_bg=True, with_boundaries=True, boundary_dice_weight=0.5)` |
| Optimizer | AdamW, default weight decay (0.01) |
| Scheduler | `ReduceLROnPlateau(mode="min", factor=0.9, patience=10)` on the validation loss, per epoch (`--scheduler_patience`) |
| Precision | bfloat16 autocast |
| Gradient clipping, early stopping | none |

Differences to the joint training:

- Learning rate 1e-4 instead of 1e-5, since the decoder is trained from scratch.
- The encoder comes from the trained model (e.g. `hvit_t_cells`) and is frozen: no gradients, evaluation mode,
  applied under `torch.no_grad()`. It encodes in chunks of 32 images, since the windowed attention of Hiera fails in
  bfloat16 for 64 or more images per call ('CUDA error: invalid configuration argument').
- The projections of the stride-4 and stride-8 features (`decoder.proj_s4`, `decoder.proj_s8`) are initialized
  from `sam_mask_decoder.conv_s0/conv_s1` of the trained model and are trained with the decoder.
- One GPU. The batch size for 2D and the number of slices for 3D are set by the calibration.
- The workers of the training loader are restarted in every epoch (`common.build_loaders`): with persistent
  workers their host memory grows over the epochs until the job runs out of memory.

The data and the number of epochs follow from the model (`common.dataset_choice`, `common.n_epochs`): the epochs
are the ones of the joint training of the model.

| Model | Data (`dataset_choice`) | Training samples 2D / 3D | Iterations per epoch | Epochs |
|---|---|---|---|---|
| `hvit_t_cells` | cells (`all`) | 27,225 / 13,594 | 14,275 | 75 |
| `hvit_s_cells` | cells (`all`) | 27,225 / 13,594 | 14,275 | 73 |
| `hvit_l_cells` | cells (`all`) | 27,225 / 13,594 | 14,275 | 79 |
| `hvit_s_em_mito` | mitochondria (`em_mito`) | 13,695 / 8,392 | 8,735 | 140 |
| `hvit_s_em_nuclei` | nuclei (`em_nucleus`) | 8,135 / 7,105 | 7,309 | 160 |

The checkpoints (`checkpoints/<run>/{best,latest,epoch-*}.pt`, run = `<decoder>_<model>`) hold only the decoder
weights (`model_state` and `decoder_state`, both with the prefix `decoder.`), the `decoder_config` and the
`encoder_model_type`. Load them with `FrozenEncoderHybridUNETR.load_decoder_state(checkpoint["decoder_state"])`.

## Training

```bash
# 1. Data check and calibration on a H100 (one job).
python submit_decoder_training.py calibrate

# 2. Training with the calibrated settings, as a chain of 48 h jobs that resume from the latest checkpoint.
python submit_decoder_training.py train --batch_size_2d <B> --z_slice <Z> --n_jobs <N>

# Several models: one chain of jobs per model.
python submit_decoder_training.py train --batch_size_2d 40 --z_slice 14 --n_jobs 2 \
    --model_type hvit_s_cells hvit_l_cells hvit_s_em_mito hvit_s_em_nuclei

# Append a job to a chain: one model per call.
python submit_decoder_training.py train --batch_size_2d 40 --z_slice 14 --model_type <model> --resume \
    --after <last job of its chain>
```

- `check_data.py` builds the loaders, counts datasets and samples per group, and draws samples from every
  dataset (shapes, value ranges, finite targets, foreground). For several numbers of slices it shows which ones all
  3D datasets support. Results: `data_check/`.
- `calibrate_decoder.py sweep` measures memory and time per training step for the candidate settings and
  selects the largest ones below 80 % of the GPU memory. `calibrate_decoder.py loop` runs training iterations and a
  validation pass with the loaders and extrapolates the duration of the training. Results: `calibration/`.
- `train_decoder.py` runs the training. `--resume` continues from the latest checkpoint up to the total number of
  epochs.
- All jobs go to `grete-h100:shared` by default with one H100 (`--partition`, `--gpu`, `--constraint`, `--account`
  and `--env` select another queue, GPU, account and environment, e.g. `--gpu 1 --constraint "inet&80gb_vram"` for
  the first free GPU with 80 GB).
- The jobs run from a frozen copy of this folder that also holds `micro_sam`, `torch_em` and `elf` as they are
  checked out at submission (`frozen_versions.json` in the copy: commit, branch, uncommitted changes), and import
  them from there (`PYTHONPATH`). A checkout of another branch does not change a pending or running job.
  `run_info_<job>.json` of a run records where the packages were imported from.

Calibration on a H100 (93 GiB): the memory is about 1.6 GiB per slice and the throughput 55 - 60 slices per
second for all settings, so larger batches do not shorten an epoch. Selected: 2D batch size 40 (68 GiB, the largest
below 80 % of the memory), 14 slices for 3D (the value of the joint training) with batch size 1. With these
settings the jobs are submitted with 48 CPUs and 250 GB of host memory, and an epoch of the cells data takes
1.9 - 2.4 h on a H100, depending on the encoder.

## Parameter search and test of a checkpoint

```bash
# The search and the test for all settings, as a few Slurm jobs.
python submit_checkpoint_evaluation.py --checkpoint <root>/checkpoints/hiera_u_hvit_t_cells/best.pt [--dry-run]
# For a training that still runs: stage the checkpoint when its job has ended, then start the other jobs.
python submit_checkpoint_evaluation.py --checkpoint <root>/checkpoints/<run>/best.pt --after_job <job id>

# The single steps, here.
python tune_decoder.py predict --checkpoint <checkpoint> --data 3d     # GPU, minutes
python tune_decoder.py search --checkpoint <checkpoint> --data 3d      # CPU
python evaluate_decoder.py --checkpoint <checkpoint> --params <root>/tuning/<staged checkpoint>/3d/best_parameters.json \
    --datasets <datasets of the setting>
# Check of the test: the first N samples of every dataset with the library defaults.
python evaluate_decoder.py --checkpoint <checkpoint> --n_samples 2 --skip_failed -e <root>/evaluation/smoke
```

The checkpoint is staged first (`<run>_epoch<k>_<checksum>.pt`, decoder entries only), since the training
overwrites `best.pt`. The checksum of the training checkpoint names the search sessions and the result files.
torch_em stores the training datasets in the checkpoints; they are not rebuilt when loading
(`evaluate_decoder.load_training_checkpoint`).

### Search (`tune_decoder.py`)

The search is the one of `finetuning/v2/evaluation/parameter_search.py` (`search`), once per setting: `2d` (flow,
31 datasets), `3d` (flow, 14 datasets, 105 crops) and `dense` (multicut, 8 datasets, 21 crops). `TUNING_DATA.md`
lists the tuning data and the scoring rules.

- Stages, each on all tuning datasets of the setting; the best combination has the best mean relative score over
  the datasets:
  1. the broad grid (`BROAD_GRIDS_2D`, `BROAD_GRIDS_3D`), without boundary terms;
  2. up to two rounds one step past the grid edges that the best combination sits on;
  3. the boundary stage (`BOUNDARY_GRID`). Sparse: the 20 best combinations with `boundary_weight` (the predicted
     boundary as a ridge on the watershed height map) in {0, 0.25, 0.5, 1} and `boundary_mask_threshold` (the first
     watershed stays off the boundary pixels) in {off, 0.3, 0.5, 0.7}. Dense: the 10 best oversegmentation settings
     with `boundary_weight` in {0.25, 0.5, 0.75, 1} and every `beta` swept so far. For the multicut the weight
     mixes the predicted boundary into the boundary map, which is the inverted foreground otherwise
     (`micro_sam.v2.postprocessing.multicut_boundary_map`);
  4. sparse only: the winner with every `min_size` of `MIN_SIZE_VALUES`. Each dataset takes the value that scores
     best on its tuning data (`min_size_per_dataset`); it keeps the value of the winner unless another one is better.
- `predict` stores the decoder outputs of the tuning samples (`<session>/predictions/`), with the z blocks and the
  padding of small images of the test. `search` scores from them and needs no GPU. It uses the queue of
  `parameter_search.SlurmRunner` (sharded sweeps, claims, resume) with worker slots inside the job;
  `tune_decoder.py worker` lets a further job take tasks of a running search. Finished sweeps are kept: a search
  that is started again continues with the open tasks (`--retry_failed` also runs failed ones again).
- The predictions of a dataset are stored with its tuning crops; the search stops if they are not the current ones.
- Output: `<root>/tuning/<staged checkpoint>/<setting>/` with `best_parameters.json` (checksum, best parameters,
  `min_size_per_dataset`, summary), `selection/<setting>_ais/hvit_t.csv` (the 50 best combinations) and
  `tuning/<setting>/<stage>/` (all sweeps, with the per-sample scores).
- `search --check` uses small grids to check the pipeline; the test refuses such a result for a full run.

### Test (`evaluate_decoder.py`)

The checkpoint is scored on the datasets of the automatic segmentation panels of Figures 2 and 3 of the paper
(read from `PANEL_DATASETS` in `scripts/plotting/v2/for_paper/plots_for_figure{2,3}.py`) and on the in-domain
datasets in `SUPPLEMENT_DATASETS`: 86 datasets (48 for 2d, 23 for 3d, 15 for dense).

- The pipeline is the one of `finetuning/v2/evaluation/evaluate_automatic_segmentation.py` (`run_evaluation`): the
  same test samples and crops, padding, upscaling, tiling of large images (384 + 2 x 64 pixels), postprocessing and
  metrics. The decoder model has the input and output convention of the UniSAM2 model.
- Volumes are predicted in blocks of 10 + 2 x 2 = 14 slices, the number of slices of the training (`--z_tile`,
  `--z_halo`; the UniSAM2 models use 4 + 2 x 2). These blocks need about 9.1 GiB of GPU memory and
  `PYTORCH_ALLOC_CONF=expandable_segments:True` (set by the script).
- Postprocessing parameters: without `--params` the library defaults of `hvit_t_cells` (`DEFAULT_MODEL_TYPE`),
  which were tuned for the UNETR decoder (results `..._ais_default_...`). With `--params` the result of the search
  for the checkpoint (results `..._ais_tuned_...`): the best parameters of the setting of a dataset, with the
  `min_size` of the dataset itself where it has tuning data. The parameters must belong to the checkpoint
  (checksum), and a dataset without a session is an error.
- Results: `<experiment>/results/<dataset>_micro_sam2_hvit_t_ais_{default,tuned}[_n<N>]_ckpt-<checksum>.csv`.
  Errors of a dataset (e.g. out of GPU memory) are listed in `<experiment>/failed.json` with `--skip_failed`.

### Jobs (`submit_checkpoint_evaluation.py`)

One job per setting runs the whole pipeline on one 10 GB GPU slice of `grete:preemptible`: predictions of the
tuning data, search on the CPUs of the job, test with the parameters it found. The 2d and 3d settings have a second
job that takes tasks of the same search and scores the other half of the test samples.

- No job waits for the result of another one. All jobs have `--requeue` and continue after a preemption:
  prediction markers, finished sweeps and the per-sample result rows are kept, and a search with a result is not
  started again.
- Sizes (`JOBS`): 2d 2 x 32 CPUs / 48 GB, 3d 2 x 32 CPUs / 64 GB, dense 16 CPUs / 40 GB. A search took about
  1200 - 1400 (2d), 970 (3d) and 17 (dense) core hours. `--n_jobs`, `--cpus` and `--mem` change the sizes per
  setting (`<setting>=<value>`), e.g. `--n_jobs 2d=6 3d=4 --cpus 2d=16 3d=16` for more and smaller jobs.
- `--max_shards` sets the number of tasks that the search splits the sweep of a dataset into (default 16). Single
  tasks take up to 16 h (livecell) with 16, which is lost when a job is preempted. `tune_decoder.LONG_SWEEPS` puts
  the tasks of the longest datasets first in the queue.
- With `--after_job <job id>` nothing is staged at submission: a small job stages the checkpoint when that job has
  ended and writes the paths of the copy to `staged.env`, and the jobs of the settings start when it is done. The
  frozen code, the scripts, the logs and `jobs.json` are then in
  `<root>/evaluation/submissions/<run>_after<job id>_<time>`; the results are in the usual folders,
  `<root>/tuning/<staged checkpoint>` and `<root>/evaluation/<staged checkpoint>`.

## Results for hvit_t_cells

Test of the two decoders on the frozen `hvit_t_cells` encoder, each with the parameters of its own search, next to
the UniSAM2 decoder of `hvit_t_cells` with the library defaults. Means over the test datasets:

| Decoder | 2D mSA (48 datasets) | 3D mSA (22 datasets) | Dense CREMI (15 datasets, lower is better) |
|---|---|---|---|
| Hiera-U, epoch 29 of 75 | 0.410 | 0.398 | 0.567 |
| C3F2, epoch 18 | 0.386 | 0.416 | 0.558 |
| UniSAM2 decoder (`hvit_t_cells`) | 0.384 | 0.395 | 0.504 |

`cartocell` is reported by SA50 and not part of the 3D mean: 0.337 (Hiera-U), 0.359 (C3F2), 0.154 (UniSAM2
decoder). Hiera-U is the decoder that is trained for the other encoders.
