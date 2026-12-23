"""Finetune a cells model ('hvit_s_cells' by default) with the Hiera-U decoder jointly for interactive and automatic
segmentation.

The interactive SAM2 model and the Hiera-U decoder share one trainable image encoder. The SAM2 model starts from the
registered weights of the model and the decoder from the Hiera-U decoder trained on its frozen encoder
(finetuning/v2/decoders/train_decoder.py).

The data are the round 2 Gruen lab crops: five (10-16, 1024, 1024) stacks of adult heart tissue with three
channels and 3d cell labels. The crop of one stack validates, the others train. Each crop feeds a 2d task
(single slices) and a 3d task (z-stacks). Training reads the raw uint16 intensities, which the training pipeline
percentile-normalizes per channel.
"""

import os
import re
import argparse
from glob import glob
from functools import partial

import h5py
import tifffile
import numpy as np

import torch

import torch_em
from torch_em.model.hybrid_unetr import HybridUNETR
from torch_em.data import MinInstanceSampler, ConcatDataset

from micro_sam.util import get_device
from micro_sam.v2.models.util import CustomActivation
from micro_sam.v2.datasets.wrapper import UniDataWrapper
from micro_sam.v2.transforms.raw import _normalize_percentile
from micro_sam.v2.loss.custom_sam2_loss import CustomSAM2Loss
from micro_sam.v2.transforms.labels import _JointGeodesicLabelTransform
from micro_sam.v2.loss.directed_distance_based import DirectedDistanceLoss
from micro_sam.v2.training.training import _configure_joint_speed, _check_compile
from micro_sam.v2.training.decoder_training import SAM2MultiScaleEncoder, load_decoder_checkpoint
from micro_sam.v2.datasets.generalist_loader import _configure_training_normalization, _prepare_data_loader
from micro_sam.v2.training import get_sam2_train_model, ConvertToSam2VideoBatch, JointSam2Trainer, JointSam2Logger


DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/gruen_lab_data/round_2_annotation/manual_annotation141226"

# The 'RGB' crops store WGA (membrane), DAPI (nuclei) and sarcomeric actinin. This is the order that the v6
# generalist saw for multi-channel cell data: membrane, nucleus, extra stain.
CHANNEL_NAMES = ("membrane", "nuclei", "sarcomeric_actinin")

# The channel sets to train on. 'membrane_nuclei' sets the third channel (sarcomeric actinin) to zero, the format of
# the Gruen lab 'RB' crops. Membrane and nuclei are the channels that the round 1 crops share with round 2, whose third
# channel is a different stain.
CHANNEL_SETS = ("all", "membrane_nuclei")

# The crop of this stack validates. The two crops of stack 14611 overlap, so they must stay in one split.
VAL_STACK = "14606"

# The folder for the data, the checkpoints, the logs and the evaluation of this use case.
EXPERIMENT_ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/gruen_lab_round_2"

DECODER = "hiera_u"
DECODER_ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/decoder_training/checkpoints"


def get_decoder_checkpoint(model_type):
    """The Hiera-U decoder trained on the frozen encoder of a model."""
    return os.path.join(DECODER_ROOT, f"{DECODER}_{model_type}", "best.pt")


def get_run_name(model_type, channels="all"):
    return f"gruen_lab_round_2_{DECODER}_{model_type}" + ("" if channels == "all" else f"_{channels}")


# The model of the first training run (2026-12-14), which the evaluation reads.
MODEL_TYPE = "hvit_t_cells"
DECODER_CHECKPOINT = get_decoder_checkpoint(MODEL_TYPE)
NAME = get_run_name(MODEL_TYPE)

# The 2d batch size per backbone follows the v6 configs (finetuning/v2/generalist/train_joint.py). The 3d group uses
# 10 slices instead of 14, the depth of the shortest crop, so that the 3d patches see as much z-context as possible
# (the 3d inference is best on the whole stack). The objects per interactive step are 3 instead of 5: with 5, these
# dense crops run out of memory on an 80GB A100 with 'hvit_t'.
BATCH_SIZE_2D = {"hvit_t": 14, "hvit_s": 12}
Z_SLICES, MAX_NUM_OBJECTS = 10, 3

# The small cells between the cardiomyocytes are the most important objects. A small cell has fewer voxels than
# this in 3d (pixels in 2d) and does not touch the patch border in y and x. Training patches without a small cell
# are kept with this probability, so that most patches show at least one small cell.
SMALL_CELL_SIZE = {2: 3000, 3: 20000}
P_WITHOUT_SMALL_CELL = 0.25

# The boundary Dice weight of the joint training and of the decoder training.
BOUNDARY_DICE_WEIGHT = 0.5


def prepare_data(out_dir, channels="all"):
    """Store the annotated crops as channel-first h5 files.

    Each file holds 'raw' (the uint16 raw intensities in the order of CHANNEL_NAMES), 'raw_normalized'
    (the uint8 crop as normalized by the Gruen lab, kept for reference) and 'labels' (the instance labels).
    The raw arrays are (C, Z, Y, X), as torch-em expects for multi-channel data.

    Args:
        out_dir: The folder for the h5 files.
        channels: The channel set, one of CHANNEL_SETS. With 'membrane_nuclei' the third channel of 'raw' is zero.

    Returns:
        The paths to the h5 files, one per crop.
    """
    assert channels in CHANNEL_SETS, channels
    os.makedirs(out_dir, exist_ok=True)
    label_paths = sorted(glob(os.path.join(DATA_ROOT, "masks", "Mask_*.tif")))
    assert len(label_paths) == 5, label_paths

    paths = []
    for label_path in label_paths:
        key = os.path.basename(label_path)[len("Mask_"):]
        stack, crop, y, x, z_start, z_stop = re.search(r"_(\d{5})_crop(\d+)_y(\d+)_x(\d+)_z(\d+)-(\d+)", key).groups()
        out_path = os.path.join(out_dir, f"{stack}_crop{crop}.h5")
        paths.append(out_path)
        if os.path.exists(out_path):
            continue

        labels = tifffile.imread(label_path)  # (Z, Y, X)
        raw = tifffile.imread(os.path.join(DATA_ROOT, "raw_crops", f"RGB_{key}")).transpose(3, 0, 1, 2)
        raw_normalized = tifffile.imread(os.path.join(DATA_ROOT, "crops", f"RGB_{key}")).transpose(3, 0, 1, 2)
        assert raw.shape == raw_normalized.shape == (3, *labels.shape), (raw.shape, raw_normalized.shape)
        if channels == "membrane_nuclei":
            raw[2] = 0

        with h5py.File(out_path, "w") as f:
            f.attrs.update({"source": f"RGB_{key}", "stack": stack, "y": int(y), "x": int(x)})
            f.attrs.update({"z_start": int(z_start), "z_stop": int(z_stop), "channels": channels})
            ds = f.create_dataset("raw", data=np.ascontiguousarray(raw), compression="gzip")
            ds.attrs["channel_names"] = list(CHANNEL_NAMES)
            f.create_dataset("raw_normalized", data=raw_normalized, compression="gzip")
            f.create_dataset("labels", data=labels.astype("uint32"), compression="gzip")
    return paths


def split_crops(paths):
    """Validate on the crops of VAL_STACK and train on the others."""
    val_paths = [p for p in paths if os.path.basename(p).startswith(f"{VAL_STACK}_")]
    assert len(val_paths) > 0, VAL_STACK
    for path in paths:
        with h5py.File(path, "r") as f:
            n = len(np.unique(f["labels"][:])) - 1
        print(f"{os.path.basename(path)}: {n} objects ({'val' if path in val_paths else 'train'})")
    return [p for p in paths if p not in val_paths], val_paths


class SmallCellSampler(MinInstanceSampler):
    """Accept patches with at least 'min_num_instances' objects, and most of them only with a small cell.

    A small cell is an object with fewer than 'max_size' pixels in the patch that does not touch the patch border in
    y and x, so that a cardiomyocyte cut by the border does not count. Patches without a small cell are accepted
    with the probability 'p_without'.
    """
    def __init__(self, max_size, p_without, min_num_instances=3):
        super().__init__(min_num_instances=min_num_instances, exclude_ids=[0])
        self.max_size = max_size
        self.p_without = p_without

    def __call__(self, x, y):
        if not super().__call__(x, y):
            return False
        ids, sizes = np.unique(y, return_counts=True)
        border = np.unique(np.concatenate([y[..., 0, :].ravel(), y[..., -1, :].ravel(), y[..., 0].ravel(),
                                           y[..., -1].ravel()]))
        small = (ids != 0) & (sizes < self.max_size) & ~np.isin(ids, border)
        return bool(small.any()) or np.random.rand() < self.p_without


def get_dataset(paths, ndim, n_samples, small_cell_sampling=False):
    """Get the 2d (single slices) or the 3d (z-stacks) dataset for the crops.

    The raw transform normalizes each channel over the patch: over the slice in 2d, over the stack in 3d.
    The training normalization later replaces the fixed percentiles with random ones. With 'small_cell_sampling',
    most patches show a small cell (SmallCellSampler).
    """
    if ndim == 2:
        patch_shape, axis, group_key = (1, 512, 512), (1, 2), 2
    else:
        patch_shape, axis, group_key = (Z_SLICES, 512, 512), (1, 2, 3), (3, Z_SLICES)

    ds = torch_em.default_segmentation_dataset(
        raw_paths=paths, raw_key="raw", label_paths=paths, label_key="labels",
        patch_shape=patch_shape, ndim=ndim, with_channels=True, is_seg_dataset=True, n_samples=n_samples,
        raw_transform=partial(_normalize_percentile, axis=axis),
        label_transform2=_JointGeodesicLabelTransform(with_boundaries=True),
        sampler=(
            SmallCellSampler(SMALL_CELL_SIZE[ndim], P_WITHOUT_SMALL_CELL) if small_cell_sampling
            else MinInstanceSampler(min_num_instances=3, exclude_ids=[0])
        ),
        label_dtype=torch.float32,
    )
    return UniDataWrapper(ds, source_ndim=ndim, group_key=group_key)


def get_loaders(
    data_dir, n_samples_2d, n_samples_3d, n_val_samples_2d, n_val_samples_3d, n_workers, batch_size_2d,
    small_cell_sampling=False, channels="all",
):
    """Build the train and val loaders with a 2d and a 3d dataset each. Only training samples the small cells."""
    train_paths, val_paths = split_crops(prepare_data(data_dir, channels))

    train_ds = [
        get_dataset(train_paths, 2, n_samples_2d, small_cell_sampling),
        get_dataset(train_paths, 3, n_samples_3d, small_cell_sampling),
    ]
    val_ds = [get_dataset(val_paths, 2, n_val_samples_2d), get_dataset(val_paths, 3, n_val_samples_3d)]
    _configure_training_normalization(train_ds, val_ds)

    batch_size_per_group = {2: batch_size_2d}
    train_loader = _prepare_data_loader(
        ConcatDataset(*train_ds), batch_size=1, shuffle=True,
        batch_size_per_group=batch_size_per_group, num_workers=n_workers,
    )
    val_loader = _prepare_data_loader(
        ConcatDataset(*val_ds), batch_size=1, shuffle=False,
        batch_size_per_group=batch_size_per_group, num_workers=n_workers, deterministic=True,
    )
    return train_loader, val_loader


def get_models(device, compile, model_type, init_checkpoint=None):
    """Build the interactive SAM2Train and the automatic Hiera-U model with a shared image encoder.

    The SAM2 model starts from the registered weights of 'model_type', with the prompt settings of the v6 recipe.
    The decoder starts from its Hiera-U decoder (get_decoder_checkpoint), including its projections of the stride-4
    and stride-8 features.
    With 'init_checkpoint', both start from a checkpoint of this training instead (its weights only).
    """
    sam2_model = get_sam2_train_model(
        model_type=model_type, device=device,
        prob_to_use_pt_input=1.0,
        prob_to_use_box_input=0.5,
        num_frames_to_correct=2,
        rand_frames_to_correct=True,
        prob_to_sample_from_gt=0.1,
        add_all_frames_to_correct_as_cond=True,
        num_correction_pt_per_frame=7,
        num_init_cond_frames_for_train=2,
        bidirectional=True,
    )
    # No chunks for the encoder: the joint training trains it.
    encoder = SAM2MultiScaleEncoder(sam2_model.image_encoder, img_size=sam2_model.image_size, max_batch_size=None)
    unetr = HybridUNETR(
        backbone="sam2", encoder=encoder, decoder=DECODER, out_channels=5, use_sam_stats=True,
        final_activation=CustomActivation(), perform_range_checks=False,
    )

    decoder_checkpoint = get_decoder_checkpoint(model_type) if init_checkpoint is None else init_checkpoint
    checkpoint = load_decoder_checkpoint(decoder_checkpoint)
    assert checkpoint["encoder_model_type"] == model_type, checkpoint["encoder_model_type"]
    assert checkpoint["decoder_config"] == unetr.decoder_config, checkpoint["decoder_config"]
    prefix = "decoder."
    unetr.decoder.load_state_dict({k[len(prefix):]: v for k, v in checkpoint["decoder_state"].items()})
    print(f"Decoder from '{decoder_checkpoint}', epoch {checkpoint['epoch'] + 1}.")
    if init_checkpoint is not None:
        # The encoder is part of the SAM2 model, so this also sets the encoder of the decoder.
        sam2_model.load_state_dict(checkpoint["model_state"])
        print(f"SAM2 model from '{init_checkpoint}'.")
    unetr.to(device)

    _configure_joint_speed(sam2_model, unetr, _check_compile(compile))
    return sam2_model, unetr


class HybridJointSam2Trainer(JointSam2Trainer):
    """The joint trainer that also stores the decoder config and the model type, as the decoder training does.

    The model type is set as the attribute 'encoder_model_type' after the trainer is built: an extra constructor
    argument would break the serialization of the trainer arguments in torch_em.
    """
    encoder_model_type = MODEL_TYPE

    def save_checkpoint(self, name, current_metric, best_metric, **extra_save_dict):
        extra_save_dict.setdefault("decoder_config", self.unetr.decoder_config)
        extra_save_dict.setdefault("encoder_model_type", self.encoder_model_type)
        super().save_checkpoint(name, current_metric, best_metric, **extra_save_dict)


def train(args):
    device = get_device(None)
    data_dir = args.data_dir
    if data_dir is None:
        suffix = "" if args.channels == "all" else f"_{args.channels}"
        data_dir = os.path.join(EXPERIMENT_ROOT, f"data_round_2{suffix}")
    train_loader, val_loader = get_loaders(
        data_dir, args.n_samples_2d, args.n_samples_3d, args.n_val_samples_2d, args.n_val_samples_3d,
        args.n_workers, BATCH_SIZE_2D[args.model_type[:6]], args.small_cell_sampling, args.channels,
    )
    compile = None
    if args.compile:
        compile = ["encoder", "loss"] + (["decoder"] if args.compile_decoder else [])
    sam2_model, unetr = get_models(device, compile, args.model_type, args.init_checkpoint)

    sam2_params = list(sam2_model.parameters())
    unetr_decoder_params = [p for n, p in unetr.named_parameters() if not n.startswith("encoder")]
    optimizer = torch.optim.AdamW(
        sam2_params + unetr_decoder_params, lr=args.lr, fused=torch.device(device).type == "cuda"
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.9, patience=args.patience)

    trainer = HybridJointSam2Trainer(
        name=args.name or get_run_name(args.model_type, args.channels),
        model=sam2_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        lr_scheduler=scheduler,
        logger=JointSam2Logger,
        log_image_interval=50,
        compile_model=False,
        mixed_precision=True,
        mixed_precision_dtype="bfloat16",
        early_stopping=args.early_stopping,
        save_root=args.save_root,
        unetr=unetr,
        convert_inputs=ConvertToSam2VideoBatch(max_num_objects=MAX_NUM_OBJECTS, largest_first=False),
        interactive_loss=CustomSAM2Loss(
            use_focal_loss=True, focal_weight=1.0, use_object_score_loss=True, average_over_frames=False,
            compile_kernels=args.compile,
        ),
        automatic_loss=DirectedDistanceLoss(
            mask_distances_in_bg=True, with_boundaries=True, boundary_dice_weight=BOUNDARY_DICE_WEIGHT
        ),
        automatic_metric_weight=0.25,
    )
    trainer.encoder_model_type = args.model_type
    fit_kwargs = {"epochs": args.n_epochs} if args.n_iterations is None else {"iterations": args.n_iterations}
    latest = os.path.join(args.save_root, "checkpoints", trainer.name, "latest.pt")
    if args.resume and os.path.exists(latest):
        assert args.n_iterations is None, "Resume works with epochs only."
        # The trainer counts the epochs from the checkpoint on, so pass the missing ones.
        finished = load_decoder_checkpoint(latest)["epoch"] + 1
        if finished >= args.n_epochs:
            print(f"'{trainer.name}' has already finished {finished} epochs.")
            return
        print(f"Resume '{trainer.name}' after {finished} epochs.")
        fit_kwargs.update(epochs=args.n_epochs - finished, load_from_checkpoint="latest")
    trainer.fit(**fit_kwargs, overwrite_training=True)


def main():
    parser = argparse.ArgumentParser(description="Finetune a cells model and Hiera-U jointly on the Gruen lab crops.")
    parser.add_argument("--model_type", default="hvit_s_cells", choices=["hvit_t_cells", "hvit_s_cells"])
    parser.add_argument("--data_dir", default=None,
                        help="Folder of the h5 crops. Default: EXPERIMENT_ROOT/data_round_2 (+ channel set).")
    parser.add_argument("--channels", default="all", choices=CHANNEL_SETS, help="The channels to train on.")
    parser.add_argument("--save_root", default=EXPERIMENT_ROOT, help="Folder for the checkpoints and logs.")
    parser.add_argument("--name", default=None, help="The checkpoint name.")
    parser.add_argument("--n_epochs", type=int, default=50)
    parser.add_argument("--n_iterations", type=int, default=None, help="Train for iterations instead of epochs.")
    parser.add_argument("--n_samples_2d", type=int, default=576, help="2d slices per epoch (48 batches of 12).")
    parser.add_argument("--n_samples_3d", type=int, default=240, help="3d stacks per training epoch (240 batches).")
    parser.add_argument("--n_val_samples_2d", type=int, default=16, help="2d slices per validation epoch.")
    parser.add_argument("--n_val_samples_3d", type=int, default=9, help="3d stacks per validation epoch.")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--patience", type=int, default=3, help="Epochs without improvement before LR decay.")
    parser.add_argument("--early_stopping", type=int, default=None, help="Epochs without improvement before stopping.")
    parser.add_argument("--n_workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint, if it exists.")
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True,
        help="Compile the encoder and the loss.",
    )
    parser.add_argument("--compile_decoder", action="store_true", help="Also compile the Hiera-U decoder.")
    parser.add_argument("--init_checkpoint", default=None,
                        help="Start the SAM2 model and the decoder from a checkpoint of this training (weights only).")
    parser.add_argument("--small_cell_sampling", action="store_true",
                        help="Train mostly on patches with a small cell, see SmallCellSampler.")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
