import os
import re
import sys
import time
import traceback
from datetime import timedelta
from typing import Any, Dict, List, Optional, Union

import numpy as np

import torch
import torch._dynamo
import torch._inductor.config
import torch.distributed as dist
from torch.utils.data import DataLoader

from micro_sam.v2.transforms.raw import VideoAugment
from micro_sam.v2.util import has_registered_decoder
from micro_sam.v2.loss.custom_sam2_loss import CustomSAM2Loss
from micro_sam.util import get_device, training_autocast_dtype
from micro_sam.v2.loss.semantic_loss import CustomCombinedLoss
from .util import get_sam2_train_model, ConvertToSam2VideoBatch
from .joint_sam2_trainer import JointSam2Trainer, JointSam2Logger
from micro_sam.v1.training.semantic_sam_trainer import CustomDiceLoss
from micro_sam.v2.loss.directed_distance_based import DirectedDistanceLoss
from .sam2_trainer import Sam2Trainer, Sam2Logger, UniSAM2Trainer, UniSAM2Logger


def _no_wd_names(model):
    """Return the set of parameter names that must have weight_decay=0.

    Matches the MOSE finetune config: bias params and all LayerNorm params.
    """
    names = set()
    for mn, m in model.named_modules():
        if isinstance(m, torch.nn.LayerNorm):
            for pn, _ in m.named_parameters(recurse=False):
                names.add(f"{mn}.{pn}" if mn else pn)
    for pn, _ in model.named_parameters():
        if "bias" in pn:
            names.add(pn)
    return names


def _param_lr_map(model, lr, vision_lr, layer_decay):
    """Return {param_name: learning_rate} for layer-decayed vision encoder params.

    Per the MOSE finetune YAML:
    - pos_embed gets vision_lr (no decay, override to scale=1.0 in YAML)
    - trunk block k gets vision_lr * layer_decay^(n_blocks - k)
      (block 0 is shallowest, gets the most decay)
    - other trunk params (patch_embed, stem norm, etc.) get vision_lr * layer_decay^n_blocks
    - non-trunk encoder params (neck, fpn, etc.) get vision_lr unchanged
    - non-encoder params get lr
    """
    n_blocks = 0
    for name, _ in model.named_parameters():
        m = re.search(r"image_encoder\.trunk\.blocks\.(\d+)\.", name)
        if m:
            n_blocks = max(n_blocks, int(m.group(1)) + 1)

    param_lr = {}
    for name, _ in model.named_parameters():
        if not name.startswith("image_encoder"):
            param_lr[name] = lr
        elif "pos_embed" in name:
            param_lr[name] = vision_lr
        else:
            m = re.search(r"image_encoder\.trunk\.blocks\.(\d+)\.", name)
            if m:
                k = int(m.group(1))
                param_lr[name] = vision_lr * (layer_decay ** (n_blocks - k))
            elif name.startswith("image_encoder.trunk"):
                param_lr[name] = vision_lr * (layer_decay ** n_blocks)
            else:
                param_lr[name] = vision_lr
    return param_lr


def _build_optimizer(model, lr, vision_lr=None, layer_decay=1.0):
    no_wd = _no_wd_names(model)

    if vision_lr is None:
        decay = [p for n, p in model.named_parameters() if n not in no_wd and p.requires_grad]
        no_decay = [p for n, p in model.named_parameters() if n in no_wd and p.requires_grad]
        return torch.optim.AdamW([
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=lr)

    p_lr_map = _param_lr_map(model, lr=lr, vision_lr=vision_lr, layer_decay=layer_decay)
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        p_lr = p_lr_map[name]
        p_wd = 0.0 if name in no_wd else 0.1
        key = (f"{p_lr:.12e}", p_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": p_lr, "weight_decay": p_wd}
        groups[key]["params"].append(param)
    return torch.optim.AdamW(list(groups.values()))


def _build_scheduler(optimizer, patience=5, factor=0.9, mode="min"):
    """ReduceLROnPlateau scheduler keyed on the validation metric.

    torch-em's DefaultTrainer calls lr_scheduler.step(current_metric) after each
    validation, so the LR is multiplied by `factor` after `patience` epochs without
    improvement in the validation metric (lower is better).
    """
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=factor, patience=patience)


def train_sam2(
    name: str,
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = 10,
    max_num_objects: int = 20,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    peft_kwargs: Optional[Dict] = None,
    device: Optional[Union[str, torch.device]] = None,
    lr: float = 1e-5,
    vision_lr: Optional[float] = None,
    save_root: Optional[Union[str, os.PathLike]] = None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    prob_to_use_pt_input: float = 0.5,
    prob_to_use_box_input: float = 0.5,
    num_frames_to_correct: int = 1,
    rand_frames_to_correct: bool = True,
    prob_to_sample_from_gt: float = 0.1,
    add_all_frames_to_correct_as_cond: bool = True,
    num_correction_pt_per_frame: int = 7,
    num_init_cond_frames: int = 2,
    clip_grad_norm: Optional[float] = None,
    layer_decay: float = 1.0,
    scheduler_kwargs: Optional[Dict[str, Any]] = None,
    largest_first: bool = False,
    augment: bool = False,
    bidirectional: bool = False,
    use_focal_loss: bool = False,
    focal_weight: float = 20.0,
    use_object_score_loss: bool = False,
    average_over_frames: bool = False,
) -> None:
    """Train SAM2 for interactive segmentation with SAM2's native prompting strategy.

    Uses SAM2Train (full model with video memory) which handles both 2D (T=1) and
    3D/video (T>1) batches. All prompting logic - initial point/box/mask selection
    and iterative correction from error regions - is embedded in the model forward
    pass. Pass a MixedLoader(loader_2d, loader_3d) as train_loader for joint 2D+3D
    training. Build the loaders for your own data with
    `micro_sam.v2.training.loaders.default_sam2_loader` and ``mode="interactive"``.

    Args:
        name: Checkpoint/log folder name.
        model_type: SAM2 variant - one of "hvit_t", "hvit_s", "hvit_l".
        train_loader: DataLoader yielding (x, y) tuples with integer instance labels.
            x: (B,C,H,W) for 2D or (B,C,Z,H,W) for 3D in [0, 1].
                `default_sam2_loader` normalizes the images to this range.
            y: (B,1,H,W) or (B,1,Z,H,W) with integer instance IDs.
        val_loader: Same format as train_loader, used for validation.
        n_epochs: Training epochs.
        n_iterations: Override n_epochs with a fixed iteration budget.
        early_stopping: Stop after this many epochs without improvement (None = off).
        max_num_objects: Max objects sampled per image/volume per step.
        checkpoint_path: Custom checkpoint path. Downloads default weights if None.
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder and apply the PEFT method.
        device: Training device. Auto-selects if None.
        lr: Learning rate. The original SAM2 training uses 1e-5 for the tiny model.
        vision_lr: Separate LR for the image encoder. If None, uses lr for all parameters.
            The original SAM2 training uses 6e-6 for the tiny model.
        save_root: Root directory for checkpoints and logs.
        save_every_kth_epoch: Save a separate checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration. This is distinct from checkpoint_path, which supplies
            the pretrained SAM2 weights to start from.
        prob_to_use_pt_input: Probability of using point/box prompts (vs mask propagation).
        prob_to_use_box_input: Conditional probability of using a box instead of a click.
        num_frames_to_correct: Max frames per volume that receive iterative correction
            clicks. Set equal to the number of z-slices to correct every frame.
        rand_frames_to_correct: Randomly sample 1..num_frames_to_correct frames to
            correct per step rather than always correcting the maximum.
        prob_to_sample_from_gt: Probability of sampling a correction click from GT
            instead of the error region - reduces overfitting to error patterns.
        add_all_frames_to_correct_as_cond: Add frames that receive correction clicks
            as conditioning frames for memory propagation.
        num_correction_pt_per_frame: Number of correction clicks per frame per correction
            round. SAM2 default is 7.
        num_init_cond_frames: Number of initial conditioning frames (frames that receive
            the first prompt before any correction round). The MOSE finetune config uses 2.
        clip_grad_norm: Max gradient norm for clipping. Disabled by default; SAM2's own
            finetuning uses 0.1.
        scheduler_kwargs: ReduceLROnPlateau kwargs (mode, factor, patience). Defaults to
            factor=0.9, patience=5.
        layer_decay: Multiplicative LR decay applied per trunk block toward shallower
            layers (block 0 gets vision_lr * layer_decay^n_blocks). The MOSE finetune
            config uses 0.9. Only active when vision_lr is set. Default 1.0 = no decay.
        augment: Apply SAM2 MOSE-style data augmentations (RandomHorizontalFlip,
            RandomAffine, ColorJitter, RandomGrayscale) before each forward pass.
            Augmentations are applied consistently across frames for 3D volumes.
        bidirectional: If True, use bidirectional propagation during training: a random
            z-frame is chosen as the start frame each step, with propagation and correction
            clicks applied in both directions. No effect for 2D (T=1) batches.
        use_focal_loss: Add SAM2's sigmoid focal mask loss on top of the Dice loss in
            CustomSAM2Loss. Off by default for a simpler micro_sam-style loss.
        focal_weight: Weight of the focal mask loss when enabled. SAM2 uses 20; set to 1
            to keep it on equal footing with the Dice loss.
        use_object_score_loss: Supervise SAM2's object-presence score with a BCE loss in
            CustomSAM2Loss. Off by default for a simpler micro_sam-style loss.
        average_over_frames: Average the interactive loss over frames instead of summing,
            so 2D and 3D batches share a scale when training on mixed 2D + 3D data.
    """
    t_start = time.time()

    device = get_device(device)
    model = get_sam2_train_model(
        model_type=model_type,
        device=device,
        checkpoint_path=checkpoint_path,
        peft_kwargs=peft_kwargs,
        prob_to_use_pt_input=prob_to_use_pt_input,
        prob_to_use_box_input=prob_to_use_box_input,
        num_frames_to_correct=num_frames_to_correct,
        rand_frames_to_correct=rand_frames_to_correct,
        prob_to_sample_from_gt=prob_to_sample_from_gt,
        add_all_frames_to_correct_as_cond=add_all_frames_to_correct_as_cond,
        num_correction_pt_per_frame=num_correction_pt_per_frame,
        num_init_cond_frames_for_train=num_init_cond_frames,
        bidirectional=bidirectional,
    )

    interactive_loss = CustomSAM2Loss(
        use_focal_loss=use_focal_loss, focal_weight=focal_weight,
        use_object_score_loss=use_object_score_loss, average_over_frames=average_over_frames,
    )

    augmentor = VideoAugment() if augment else None
    convert_inputs = ConvertToSam2VideoBatch(
        max_num_objects=max_num_objects, largest_first=largest_first, augmentor=augmentor,
    )

    optimizer = _build_optimizer(model, lr=lr, vision_lr=vision_lr, layer_decay=layer_decay)
    scheduler = _build_scheduler(optimizer, **(scheduler_kwargs or {}))

    trainer = Sam2Trainer(
        name=name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        lr_scheduler=scheduler,
        logger=Sam2Logger,
        log_image_interval=100,
        compile_model=False,
        early_stopping=early_stopping,
        save_root=save_root,
        convert_inputs=convert_inputs,
        loss=interactive_loss,
        clip_grad_norm=clip_grad_norm,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    trainer.fit(**fit_kwargs)

    elapsed = time.time() - t_start
    h, m, s = int(elapsed // 3600), int(elapsed % 3600 // 60), int(elapsed % 60)
    print(f"Training took {elapsed:.1f}s (= {h:02}:{m:02}:{s:02})")


def _train_sam2_rank(
    rank: int,
    local_rank: int,
    name: str,
    model_type: str,
    input_path: str,
    n_epochs: int,
    n_iterations: Optional[int],
    early_stopping: Optional[int],
    max_num_objects: int,
    checkpoint_path,
    peft_kwargs,
    lr: float,
    save_root,
    save_every_kth_epoch: Optional[int],
    overwrite_training: bool,
    load_from_checkpoint: Optional[Union[str, os.PathLike]],
    prob_to_use_pt_input: float,
    prob_to_use_box_input: float,
    num_frames_to_correct: int,
    rand_frames_to_correct: bool,
    prob_to_sample_from_gt: float,
    add_all_frames_to_correct_as_cond: bool,
    num_correction_pt_per_frame: int,
    num_init_cond_frames: int,
    clip_grad_norm: Optional[float],
    layer_decay: float,
    scheduler_kwargs: Optional[Dict[str, Any]],
    vision_lr: Optional[float],
    batch_size: int,
    batch_size_2d: int,
    z_slices: List[int],
    dataset_choice: str,
    n_workers: int,
    find_unused_parameters: bool,
    largest_first: bool,
    augment: bool,
    bidirectional: bool = False,
    use_focal_loss: bool = False,
    focal_weight: float = 20.0,
    use_object_score_loss: bool = False,
    average_over_frames: bool = False,
):
    """Single-rank torchrun worker for train_sam2_multi_gpu."""
    from torch_em.multi_gpu_training import DDP

    from micro_sam.v2.datasets.generalist_loader import _build_interactive_datasets, seed_worker
    from micro_sam.v2.datasets.sampler import DistributedUniBatchSampler, _build_group_map

    dist.init_process_group("nccl")
    world_size = dist.get_world_size()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Each rank builds its own copy of the datasets.
    train_ds, val_ds = _build_interactive_datasets(input_path, z_slices, dataset_choice)

    batch_size_per_group = {2: batch_size_2d} if batch_size_2d != batch_size else None

    train_sampler = DistributedUniBatchSampler(
        group_per_index=_build_group_map(train_ds),
        batch_size=batch_size,
        batch_size_per_group=batch_size_per_group,
        shuffle=True,
        rank=rank,
        world_size=world_size,
    )
    val_sampler = DistributedUniBatchSampler(
        group_per_index=_build_group_map(val_ds),
        batch_size=batch_size,
        batch_size_per_group=batch_size_per_group,
        shuffle=False,
        rank=rank,
        world_size=world_size,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=train_sampler, num_workers=n_workers,
        pin_memory=True, persistent_workers=n_workers > 0,
    )
    train_loader.shuffle = True
    # Non-persistent workers + a deterministic worker_init_fn re-seed each epoch, so the
    # validation crops are identical across epochs (see seed_worker / Sam2Trainer._validate_impl).
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_sampler=val_sampler, num_workers=n_workers,
        pin_memory=True, persistent_workers=False, worker_init_fn=seed_worker,
    )
    val_loader.shuffle = False

    model = get_sam2_train_model(
        model_type=model_type,
        device=device,
        checkpoint_path=checkpoint_path,
        peft_kwargs=peft_kwargs,
        prob_to_use_pt_input=prob_to_use_pt_input,
        prob_to_use_box_input=prob_to_use_box_input,
        num_frames_to_correct=num_frames_to_correct,
        rand_frames_to_correct=rand_frames_to_correct,
        prob_to_sample_from_gt=prob_to_sample_from_gt,
        add_all_frames_to_correct_as_cond=add_all_frames_to_correct_as_cond,
        num_correction_pt_per_frame=num_correction_pt_per_frame,
        num_init_cond_frames_for_train=num_init_cond_frames,
        bidirectional=bidirectional,
    )
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=find_unused_parameters)

    interactive_loss = CustomSAM2Loss(
        use_focal_loss=use_focal_loss, focal_weight=focal_weight,
        use_object_score_loss=use_object_score_loss, average_over_frames=average_over_frames,
    )

    augmentor = VideoAugment() if augment else None
    convert_inputs = ConvertToSam2VideoBatch(
        max_num_objects=max_num_objects, largest_first=largest_first, augmentor=augmentor,
    )

    optimizer = _build_optimizer(model, lr=lr, vision_lr=vision_lr, layer_decay=layer_decay)
    scheduler = _build_scheduler(optimizer, **(scheduler_kwargs or {}))

    trainer = Sam2Trainer(
        name=name,
        model=ddp_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        lr_scheduler=scheduler,
        logger=Sam2Logger,
        log_image_interval=100,
        compile_model=False,
        early_stopping=early_stopping,
        save_root=save_root,
        convert_inputs=convert_inputs,
        loss=interactive_loss,
        clip_grad_norm=clip_grad_norm,
        rank=rank,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    _fit_and_shut_down(trainer, fit_kwargs)


def _fit_and_shut_down(trainer, fit_kwargs):
    """Run the training and tear the process group down only after a clean finish.

    A rank that fails mid-collective must not destroy its communicator: the other ranks are still waiting in that
    collective, the destroy blocks on them, and the traceback never prints before the NCCL timeout an hour later.
    Instead the traceback is flushed and the process exits at once, so torchrun terminates the other ranks.
    """
    try:
        trainer.fit(**fit_kwargs)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    dist.destroy_process_group()


def train_sam2_multi_gpu(
    name: str,
    model_type: str,
    input_path: str,
    batch_size: int = 2,
    batch_size_2d: Optional[int] = None,
    z_slices: Optional[List[int]] = None,
    dataset_choice: str = "all",
    n_workers: int = 16,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = 10,
    max_num_objects: int = 20,
    checkpoint_path=None,
    peft_kwargs: Optional[Dict] = None,
    lr: float = 1e-5,
    vision_lr: Optional[float] = None,
    save_root=None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    prob_to_use_pt_input: float = 0.5,
    prob_to_use_box_input: float = 0.5,
    num_frames_to_correct: int = 1,
    rand_frames_to_correct: bool = True,
    prob_to_sample_from_gt: float = 0.1,
    add_all_frames_to_correct_as_cond: bool = True,
    num_correction_pt_per_frame: int = 7,
    num_init_cond_frames: int = 2,
    clip_grad_norm: Optional[float] = None,
    layer_decay: float = 1.0,
    scheduler_kwargs: Optional[Dict[str, Any]] = None,
    find_unused_parameters: bool = True,
    largest_first: bool = False,
    augment: bool = False,
    bidirectional: bool = False,
    use_focal_loss: bool = False,
    focal_weight: float = 20.0,
    use_object_score_loss: bool = False,
    average_over_frames: bool = False,
) -> None:
    """Train SAM2 for interactive segmentation across multiple GPUs with DDP.

    Must be launched via ``torchrun`` - one process per GPU, on one or more nodes.
    Example (single node): ``torchrun --nproc_per_node=4 train_sam2.py``
    Example (multi-node): ``srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=4 train_sam2.py``

    Each rank reads its identity from the ``RANK``, ``LOCAL_RANK``, and
    ``WORLD_SIZE`` environment variables set by torchrun and builds its own
    dataset independently.

    Args:
        name: Checkpoint/log folder name.
        model_type: SAM2 variant - one of "hvit_t", "hvit_s", "hvit_l".
        input_path: Root path to the generalist training data.
        batch_size: Batch size per GPU for 3D groups.
        batch_size_2d: Batch size per GPU for 2D groups (falls back to batch_size).
        z_slices: Z-slice counts for 3D data groups (default [8]).
        dataset_choice: ``"lm"``, ``"em"``, ``"hp"``, or ``"all"``.
        n_workers: DataLoader workers per GPU.
        n_epochs: Training epochs.
        n_iterations: Override n_epochs with a fixed iteration budget.
        early_stopping: Stop after this many epochs without improvement.
        max_num_objects: Max objects sampled per image/volume per step.
        checkpoint_path: SAM2 checkpoint path. Downloads default if None.
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder and apply the PEFT method.
        lr: Learning rate. The original SAM2 training uses 1e-5 for the tiny model.
        vision_lr: Separate LR for the image encoder. If None, uses lr for all parameters.
            The original SAM2 training uses 6e-6 for the tiny model.
        save_root: Root directory for checkpoints and logs.
        save_every_kth_epoch: Save a checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration. This is distinct from checkpoint_path, which supplies
            the pretrained SAM2 weights to start from.
        prob_to_use_pt_input: P(point/box prompt) vs P(mask propagation).
        prob_to_use_box_input: Conditional P(box) given point/box mode.
        num_frames_to_correct: Max frames per volume receiving correction clicks.
        rand_frames_to_correct: Randomly sample how many frames to correct.
        prob_to_sample_from_gt: P(correction click from GT vs error region).
        add_all_frames_to_correct_as_cond: Add corrected frames as cond frames.
        clip_grad_norm: Max gradient norm for clipping. Disabled by default; SAM2's own
            finetuning uses 0.1.
        find_unused_parameters: Passed to DistributedDataParallel.
    """
    if z_slices is None:
        z_slices = [8]
    if batch_size_2d is None:
        batch_size_2d = batch_size

    if "RANK" not in os.environ:
        raise RuntimeError(
            "train_sam2_multi_gpu must be launched via torchrun, not called directly. "
            "Example: torchrun --nproc_per_node=4 train_sam2.py"
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])

    _train_sam2_rank(
        rank=rank,
        local_rank=local_rank,
        name=name,
        model_type=model_type,
        input_path=input_path,
        n_epochs=n_epochs,
        n_iterations=n_iterations,
        early_stopping=early_stopping,
        max_num_objects=max_num_objects,
        checkpoint_path=checkpoint_path,
        peft_kwargs=peft_kwargs,
        lr=lr,
        save_root=save_root,
        save_every_kth_epoch=save_every_kth_epoch,
        overwrite_training=overwrite_training,
        load_from_checkpoint=load_from_checkpoint,
        prob_to_use_pt_input=prob_to_use_pt_input,
        prob_to_use_box_input=prob_to_use_box_input,
        num_frames_to_correct=num_frames_to_correct,
        rand_frames_to_correct=rand_frames_to_correct,
        prob_to_sample_from_gt=prob_to_sample_from_gt,
        add_all_frames_to_correct_as_cond=add_all_frames_to_correct_as_cond,
        num_correction_pt_per_frame=num_correction_pt_per_frame,
        num_init_cond_frames=num_init_cond_frames,
        clip_grad_norm=clip_grad_norm,
        layer_decay=layer_decay,
        scheduler_kwargs=scheduler_kwargs,
        vision_lr=vision_lr,
        batch_size=batch_size,
        batch_size_2d=batch_size_2d,
        z_slices=z_slices,
        dataset_choice=dataset_choice,
        n_workers=n_workers,
        find_unused_parameters=find_unused_parameters,
        largest_first=largest_first,
        augment=augment,
        bidirectional=bidirectional,
        use_focal_loss=use_focal_loss,
        focal_weight=focal_weight,
        use_object_score_loss=use_object_score_loss,
        average_over_frames=average_over_frames,
    )


def _get_start_sam2_model(model_type, device, checkpoint_path=None, peft_kwargs=None):
    """Build the SAM2 image model to start a training from, with the PEFT layers of the training.

    Args:
        model_type: The SAM2 model, for example "hvit_t" or "hvit_t_cells".
        device: The device to build the model on.
        checkpoint_path: The checkpoint to start from, see `micro_sam.v2.training.util.read_start_weights`.
            By default the weights of `model_type`.
        peft_kwargs: The arguments for `PEFT_Sam2`, or None. A checkpoint with PEFT layers keeps its layers.

    Returns:
        The SAM2 model. Its 'peft_config' holds the PEFT settings, if the model has PEFT layers.
    """
    from micro_sam.v2.util import get_sam2_model
    from micro_sam.v2.training.util import check_start_peft

    sam2_model = get_sam2_model(
        model_type=model_type, input_type="images", device=device, checkpoint_path=checkpoint_path,
    )
    start_peft_config = getattr(sam2_model, "peft_config", None)
    check_start_peft(peft_kwargs, start_peft_config)
    if peft_kwargs and start_peft_config is None:
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2
        from micro_sam.models.peft import serialize_peft_kwargs

        sam2_model = PEFT_Sam2(sam2_model, **peft_kwargs).sam
        sam2_model.peft_config = serialize_peft_kwargs(peft_kwargs)
    return sam2_model


def _init_start_decoder(model, model_type, checkpoint_path=None, skip_output_head=False):
    """Initialize the decoder from the start checkpoint or the registered decoder, if one of them exists."""
    if checkpoint_path is not None or has_registered_decoder(model_type):
        _init_sam2_decoder(model, model_type, skip_output_head=skip_output_head, checkpoint_path=checkpoint_path)


def _build_unisam2_model(
    model_type, device, peft_kwargs=None, output_channels=4, initial_features=32, checkpoint_path=None,
):
    """Build a UniSAM2 model and optionally apply PEFT to its encoder.

    Registered models initialize both the encoder and decoder from their pretrained weights.

    Args:
        model_type: The SAM2 encoder variant, for example, "hvit_t".
        device: The device to build the model on.
        peft_kwargs: The arguments for `PEFT_Sam2`, or None.
        output_channels: The number of UniSAM2 output channels.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        checkpoint_path: The checkpoint to start from. It replaces the weights of `model_type`. Its decoder,
            or the decoder file next to it, initializes the decoder. Without a decoder, the decoder is random.

    Returns:
        The UniSAM2 model on the given device.
    """
    from micro_sam.v2.models.util import UniSAM2

    if peft_kwargs or checkpoint_path is not None:
        sam2_model = _get_start_sam2_model(model_type, device, checkpoint_path, peft_kwargs)
        model = UniSAM2(
            encoder=sam2_model.image_encoder, output_channels=output_channels,
            initial_features=initial_features, device=device,
        )
        peft_config = getattr(sam2_model, "peft_config", None)
        if peft_config is not None:
            model.peft_config = peft_config
    else:
        model = UniSAM2(
            encoder=model_type, output_channels=output_channels, initial_features=initial_features, device=device
        )
    _init_start_decoder(model, model_type, checkpoint_path)
    return model


def train_automatic(
    name: str,
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    lr: float = 1e-5,
    save_root: Optional[Union[str, os.PathLike]] = None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    peft_kwargs: Optional[Dict] = None,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    initial_features: int = 32,
    with_boundaries: bool = True,
    boundary_dice_weight: float = 1.0,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
) -> None:
    """Train UniSAM2 for automatic instance segmentation with directed distance targets.

    Trains the UNETR3D-based UniSAM2 model using
    :class:`~micro_sam.v2.loss.directed_distance_based.DirectedDistanceLoss` on
    combined 2D + 3D data. Pass a loader built by
    :func:`~micro_sam.v2.datasets.generalist_loader.get_dataloaders` with
    ``label_trafo=GeodesicHybridDistanceTransform`` (the default). Build the loaders for your own
    data with `micro_sam.v2.training.loaders.default_sam2_loader` and ``mode="automatic"``.

    Args:
        name: Checkpoint / log folder name.
        model_type: The SAM2 model to start from, a backbone like "hvit_t" or a registered model like
            "hvit_t_cells". A registered model initializes both the encoder and the decoder.
        train_loader: DataLoader yielding (x, y) tuples with directed-distance targets.
        val_loader: Same format, used for validation.
        n_epochs: Number of training epochs (default 100). Ignored if n_iterations is set.
        n_iterations: If set, train for this many iterations instead of epochs.
        early_stopping: Stop after this many epochs without improvement (None = off).
        device: Training device. Auto-selects if None.
        lr: Learning rate.
        save_root: Root directory for checkpoints and logs.
        save_every_kth_epoch: Save a separate checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder during decoder training.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration. This is distinct from checkpoint_path, which supplies
            the pretrained SAM2 weights to start from.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        with_boundaries: The flag to add a fifth decoder output for the full object-boundary target.
            By default True, which matches the decoders of the registered models.
        boundary_dice_weight: The Dice weight for the boundary channel. One selects Dice only. Zero selects BCE only.
        checkpoint_path: The checkpoint to start from, for example the 'best.pt' of an earlier training. It
            replaces the weights of `model_type`. Its decoder, or the decoder file next to it, initializes the
            decoder. Without a decoder, the decoder starts from random weights.
    """
    import torch_em

    device = get_device(device)
    model = _build_unisam2_model(
        model_type, device, peft_kwargs=peft_kwargs, output_channels=4 + int(with_boundaries),
        initial_features=initial_features, checkpoint_path=checkpoint_path,
    )

    scheduler_kwargs = {"mode": "min", "factor": 0.9, "patience": 10}
    loss = DirectedDistanceLoss(
        mask_distances_in_bg=True, with_boundaries=with_boundaries, boundary_dice_weight=boundary_dice_weight,
    )

    trainer = torch_em.default_segmentation_trainer(
        name=name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=lr,
        loss=loss,
        metric=loss,
        logger=UniSAM2Logger,
        log_image_interval=50,
        save_root=save_root,
        compile_model=False,
        scheduler_kwargs=scheduler_kwargs,
        optimizer_kwargs={"weight_decay": 0.1},
        # The hardware decides the precision. SAM2 trains in bfloat16 only.
        mixed_precision=training_autocast_dtype(device) is not None,
        mixed_precision_dtype="bfloat16",
        device=device,
        early_stopping=early_stopping,
        trainer_class=UniSAM2Trainer,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    trainer.fit(**fit_kwargs)


def _train_automatic_rank(
    rank: int,
    local_rank: int,
    name: str,
    model_type: str,
    input_path: str,
    n_epochs: int,
    n_iterations: Optional[int],
    early_stopping: Optional[int],
    lr: float,
    save_root,
    save_every_kth_epoch: Optional[int],
    overwrite_training: bool,
    load_from_checkpoint: Optional[Union[str, os.PathLike]],
    batch_size: int,
    batch_size_2d: int,
    z_slices: List[int],
    dataset_choice: str,
    n_workers: int,
    find_unused_parameters: bool,
    initial_features: int,
    with_boundaries: bool,
    boundary_dice_weight: float,
    peft_kwargs=None,
    checkpoint_path=None,
):
    """Single-rank torchrun worker for train_automatic_multi_gpu."""
    import torch_em
    from torch_em.multi_gpu_training import DDP

    from micro_sam.v2.datasets.generalist_loader import _build_automatic_datasets, seed_worker
    from micro_sam.v2.datasets.sampler import DistributedUniBatchSampler, _build_group_map

    dist.init_process_group("nccl")
    world_size = dist.get_world_size()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    train_ds, val_ds = _build_automatic_datasets(input_path, z_slices, dataset_choice, with_boundaries=with_boundaries)

    batch_size_per_group = {2: batch_size_2d} if batch_size_2d != batch_size else None

    train_sampler = DistributedUniBatchSampler(
        group_per_index=_build_group_map(train_ds),
        batch_size=batch_size,
        batch_size_per_group=batch_size_per_group,
        shuffle=True,
        rank=rank,
        world_size=world_size,
    )
    val_sampler = DistributedUniBatchSampler(
        group_per_index=_build_group_map(val_ds),
        batch_size=batch_size,
        batch_size_per_group=batch_size_per_group,
        shuffle=False,
        rank=rank,
        world_size=world_size,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=train_sampler, num_workers=n_workers,
        pin_memory=True, persistent_workers=n_workers > 0,
    )
    train_loader.shuffle = True
    # Deterministic validation crops, matching the interactive path: the underlying datasets
    # draw random crops per __getitem__, so without this the metric changes every epoch.
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_sampler=val_sampler, num_workers=n_workers,
        pin_memory=True, persistent_workers=False, worker_init_fn=seed_worker,
    )
    val_loader.shuffle = False

    model = _build_unisam2_model(
        model_type, device, peft_kwargs=peft_kwargs, output_channels=4 + int(with_boundaries),
        initial_features=initial_features, checkpoint_path=checkpoint_path,
    )
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=find_unused_parameters)

    scheduler_kwargs = {"mode": "min", "factor": 0.9, "patience": 10}
    loss = DirectedDistanceLoss(
        mask_distances_in_bg=True, with_boundaries=with_boundaries, boundary_dice_weight=boundary_dice_weight,
    )

    trainer = torch_em.default_segmentation_trainer(
        name=name,
        model=ddp_model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=lr,
        loss=loss,
        metric=loss,
        logger=UniSAM2Logger,
        log_image_interval=50,
        save_root=save_root,
        compile_model=False,
        scheduler_kwargs=scheduler_kwargs,
        optimizer_kwargs={"weight_decay": 0.1},
        # The hardware decides the precision. SAM2 trains in bfloat16 only.
        mixed_precision=training_autocast_dtype(device) is not None,
        mixed_precision_dtype="bfloat16",
        device=device,
        early_stopping=early_stopping,
        trainer_class=UniSAM2Trainer,
        rank=rank,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    _fit_and_shut_down(trainer, fit_kwargs)


def train_automatic_multi_gpu(
    name: str,
    model_type: str,
    input_path: str,
    batch_size: int = 2,
    batch_size_2d: Optional[int] = None,
    z_slices: Optional[List[int]] = None,
    dataset_choice: str = "all",
    n_workers: int = 16,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = None,
    lr: float = 1e-5,
    save_root=None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    find_unused_parameters: bool = True,
    peft_kwargs: Optional[Dict] = None,
    initial_features: int = 32,
    with_boundaries: bool = True,
    boundary_dice_weight: float = 1.0,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
) -> None:
    """Train UniSAM2 for automatic segmentation across multiple GPUs with DDP.

    Mirrors :func:`train_automatic` but must be launched via ``torchrun`` - one
    process per GPU. Takes ``input_path`` instead of pre-built dataloaders because
    each rank must build its own dataset objects.

    Args:
        name: Checkpoint / log folder name.
        model_type: The SAM2 model to start from, a backbone like "hvit_t" or a registered model like
            "hvit_t_cells". A registered model initializes both the encoder and the decoder.
        input_path: Root path to the generalist training data.
        batch_size: Batch size per GPU for 3D groups.
        batch_size_2d: Batch size per GPU for 2D groups (falls back to batch_size).
        z_slices: Z-slice counts for 3D data groups (default [8]).
        dataset_choice: ``"lm"``, ``"em"``, ``"hp"``, or ``"all"``.
        n_workers: DataLoader workers per GPU.
        n_epochs: Number of training epochs (default 100). Ignored if n_iterations is set.
        n_iterations: If set, train for this many iterations instead of epochs.
        early_stopping: Stop after this many epochs without improvement.
        lr: Learning rate.
        save_root: Root directory for checkpoints and logs.
        save_every_kth_epoch: Save a checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration. This is distinct from checkpoint_path, which supplies
            the pretrained SAM2 weights to start from.
        find_unused_parameters: Passed to DistributedDataParallel.
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder and apply the PEFT method.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        with_boundaries: The flag to add a fifth decoder output for the full object-boundary target.
            By default True, which matches the decoders of the registered models.
        boundary_dice_weight: The Dice weight for the boundary channel. One selects Dice only. Zero selects BCE only.
        checkpoint_path: The checkpoint to start from, for example the 'best.pt' of an earlier training. It
            replaces the weights of `model_type`. Its decoder, or the decoder file next to it, initializes the
            decoder. Without a decoder, the decoder starts from random weights.
    """
    if z_slices is None:
        z_slices = [8]
    if batch_size_2d is None:
        batch_size_2d = batch_size

    if "RANK" not in os.environ:
        raise RuntimeError(
            "train_automatic_multi_gpu must be launched via torchrun, not called directly. "
            "Example: torchrun --nproc_per_node=4 train_automatic.py"
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])

    _train_automatic_rank(
        rank=rank,
        local_rank=local_rank,
        name=name,
        model_type=model_type,
        input_path=input_path,
        n_epochs=n_epochs,
        n_iterations=n_iterations,
        early_stopping=early_stopping,
        lr=lr,
        save_root=save_root,
        save_every_kth_epoch=save_every_kth_epoch,
        overwrite_training=overwrite_training,
        load_from_checkpoint=load_from_checkpoint,
        batch_size=batch_size,
        batch_size_2d=batch_size_2d,
        z_slices=z_slices,
        dataset_choice=dataset_choice,
        n_workers=n_workers,
        find_unused_parameters=find_unused_parameters,
        initial_features=initial_features,
        with_boundaries=with_boundaries,
        boundary_dice_weight=boundary_dice_weight,
        peft_kwargs=peft_kwargs,
        checkpoint_path=checkpoint_path,
    )


# The parts of the joint model that torch.compile can compile.
COMPILE_COMPONENTS = ("encoder", "decoder", "loss")

# The process-group timeout with torch.compile. Each rank compiles the 2D and the 3D graph at its first
# iteration with that shape, and the other ranks wait in their collectives until it is done.
COMPILE_PG_TIMEOUT = timedelta(minutes=60)


def _check_compile(compile):
    if isinstance(compile, str):
        compile = [compile]
    compile = [] if compile is None else list(compile)
    unknown = set(compile) - set(COMPILE_COMPONENTS)
    if unknown:
        raise ValueError(
            f"The compile components {sorted(unknown)} are unknown. Pass a subset of {COMPILE_COMPONENTS}."
        )
    return compile


def _compile_threads_per_rank():
    """Return the number of Inductor compile workers per rank.

    The ranks on one node share the CPUs of the job. With the default of one worker per core, the
    ranks compete for the CPUs and the first iterations take many minutes.
    """
    n_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    # The workers keep their memory for the whole run; 16 compile the few shapes of a run within minutes.
    return max(1, min(16, n_cpus // local_ranks))


def _configure_joint_speed(sam2_model, unetr, compile):
    """Apply the backend speed settings of the joint training functions."""
    # The convolution shapes are fixed per data group. cuDNN autotuning finds a much faster kernel for
    # the mask downsampler of the memory encoder than the heuristic choice.
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    if "encoder" in compile or "decoder" in compile:
        # The decoder blocks share one class, so torch.compile stores one specialization per block width
        # and per 2D/3D shape. With the default limit of 8, the other blocks run in eager mode.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        torch._inductor.config.compile_threads = _compile_threads_per_rank()
    if "encoder" in compile:
        # The in-place compile keeps the module and its state_dict keys. The SAM2 forward and the UNETR
        # encoder adapter both hold this module.
        sam2_model.image_encoder.compile(dynamic=False)
    if "decoder" in compile:
        # Compile the decoder blocks one by one, so the encode and decode methods stay plain Python.
        for name, module in unetr.named_children():
            if name != "encoder":
                module.compile(dynamic=False)


def _configure_semantic_speed(model, compile):
    """Apply the backend speed settings of the joint training functions to a SemanticSAM2 model.

    Args:
        model: The SemanticSAM2 model.
        compile: The parts to compile, a subset of "encoder" and "decoder".
    """
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    if not compile:
        return
    # See '_configure_joint_speed': one specialization per decoder block width, and one worker per core.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._inductor.config.compile_threads = _compile_threads_per_rank()
    if "encoder" in compile:
        # The in-place compile keeps the module and its state_dict keys.
        model.encoder.inner.compile(dynamic=False)
    if "decoder" in compile:
        for name, module in model.named_children():
            if name != "encoder":
                module.compile(dynamic=False)


def _init_sam2_decoder(model, model_type, skip_output_head=False, checkpoint_path=None):
    """Initialize the decoder from a checkpoint or from the registered UniSAM2 weights.

    Args:
        model: The UniSAM2 or SemanticSAM2 model.
        model_type: A finetuned model with a registered decoder, for example, "hvit_l_cells".
            Not used if `checkpoint_path` is given.
        skip_output_head: Whether to keep the output head for semantic segmentation.
        checkpoint_path: The checkpoint to start from. The function uses its decoder, or the decoder file next to it.
            If there is no decoder, the decoder keeps its random weights.
    """
    from micro_sam.util import load_checkpoint
    from micro_sam.v2.models.util import read_unisam2_state
    from micro_sam.v2.instance_segmentation import find_decoder_checkpoint
    from micro_sam.v2.util import FINETUNED_MODELS, has_registered_decoder, _download_finetuned_sam2_model

    def read_state(path, source):
        state = load_checkpoint(path)
        if isinstance(state, dict) and "decoder_config" in state:
            raise ValueError(
                f"The decoder of '{source}' is a Hiera-U decoder. The training supports only UNETR decoders. "
                "Start the training from a base model, for example 'hvit_t', or from a checkpoint with a UNETR decoder."
            )
        return read_unisam2_state(state)

    if checkpoint_path is not None:
        source = checkpoint_path
        state = read_state(checkpoint_path, source)
        decoder_path = find_decoder_checkpoint(checkpoint_path) if state is None else None
        if decoder_path is not None:
            source = decoder_path
            state = read_state(decoder_path, source)
        if state is None:
            print(f"'{checkpoint_path}' has no decoder, so the decoder starts from random weights.")
            return
    else:
        if model_type not in FINETUNED_MODELS or not has_registered_decoder(model_type):
            raise ValueError(f"'{model_type}' has no registered decoder to initialize the decoder from.")
        _, _, decoder_path = _download_finetuned_sam2_model(model_type)
        source = model_type
        state = read_state(decoder_path, source)
        if state is None:
            raise ValueError(f"The registered decoder of '{model_type}' holds no decoder weights.")

    head_prefixes = ("encoder.", "out_conv.") if skip_output_head else ("encoder.",)
    decoder_state = {k: v for k, v in state.items() if not k.startswith(head_prefixes)}

    model_state = model.state_dict()
    mismatched = [k for k, v in decoder_state.items() if k in model_state and model_state[k].shape != v.shape]
    if mismatched:
        settings = "'initial_features'" if skip_output_head else "'initial_features' and 'with_boundaries'"
        raise ValueError(
            f"The decoder of '{source}' does not match the model, for example at '{mismatched[0]}'. "
            f"Match {settings} to this decoder."
        )

    missing, unexpected = model.load_state_dict(decoder_state, strict=False)
    missing = [k for k in missing if not k.startswith(head_prefixes)]
    if missing or unexpected:
        raise RuntimeError(f"Could not initialize the decoder. Missing keys: {missing}, unexpected keys: {unexpected}.")


def _build_semantic_sam2_model(
    model_type, device, num_classes, peft_kwargs=None, initial_features=32, checkpoint_path=None,
):
    """Build a SemanticSAM2 model and optionally apply PEFT to its encoder.

    The encoder starts from the weights of `model_type`. For a model with a registered decoder, for example
    "hvit_t_cells", the decoder starts from it too, and only the output head for the classes is new.

    Args:
        model_type: The SAM2 encoder variant, for example, "hvit_t".
        device: The device to build the model on.
        num_classes: The number of semantic classes, the background class included.
        peft_kwargs: The arguments for `PEFT_Sam2`, or None.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        checkpoint_path: The checkpoint to start from. It replaces the weights of `model_type`. Its decoder,
            or the decoder file next to it, initializes the decoder, but not the output head.

    Returns:
        The SemanticSAM2 model on the given device.
    """
    from micro_sam.v2.models.util import SemanticSAM2

    if peft_kwargs or checkpoint_path is not None:
        sam2_model = _get_start_sam2_model(model_type, device, checkpoint_path, peft_kwargs)
        model = SemanticSAM2(
            encoder=sam2_model.image_encoder, num_classes=num_classes,
            initial_features=initial_features, device=device,
        )
        peft_config = getattr(sam2_model, "peft_config", None)
        if peft_config is not None:
            model.peft_config = peft_config
    else:
        model = SemanticSAM2(
            encoder=model_type, num_classes=num_classes, initial_features=initial_features, device=device
        )

    _init_start_decoder(model, model_type, checkpoint_path, skip_output_head=True)
    return model


def train_semantic(
    name: str,
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int = 3,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    lr: float = 1e-5,
    save_root: Optional[Union[str, os.PathLike]] = None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    peft_kwargs: Optional[Dict] = None,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    initial_features: int = 32,
    dice_weight: float = 0.5,
    mixed_precision: Optional[bool] = None,
    compile: Optional[List[str]] = None,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
) -> None:
    """Train SemanticSAM2 for semantic segmentation on 2d and 3d data.

    Trains the UNETR3D-based SemanticSAM2 model with
    :class:`~micro_sam.v2.loss.semantic_loss.CustomCombinedLoss`, a weighted sum of a
    multi-class dice loss and a cross entropy loss. The targets are class ids, one per voxel;
    :func:`~micro_sam.v2.transforms.labels.semantic_labels` derives the three class layout of
    background, object boundary and object interior from an instance segmentation.

    With 'num_classes=1' the model predicts a single foreground channel instead, trained with a
    weighted sum of a dice loss and a binary cross entropy loss on the sigmoid of the logits.
    The targets are then binary foreground masks.

    Build the loaders for your own data with `micro_sam.v2.training.loaders.default_sam2_loader`
    and ``mode="semantic"``.

    The encoder starts from the weights of `model_type`. For a model with a registered decoder, for example
    "hvit_t_cells", the decoder starts from it too, and only the output head for the classes is new.

    Args:
        name: Checkpoint / log folder name.
        model_type: The SAM2 model to start from, a backbone like "hvit_t" or a registered model like
            "hvit_t_cells".
        train_loader: DataLoader yielding (x, y) tuples, with x of shape (B, 3, Z, Y, X) and the
            class ids in y of shape (B, 1, Z, Y, X). 2d data carries a singleton z axis.
        val_loader: Same format, used for validation.
        num_classes: The number of semantic classes, the background class included.
            One selects binary foreground segmentation with the dice and binary cross entropy loss.
        n_epochs: Number of training epochs. Ignored if n_iterations is set.
        n_iterations: If set, train for this many iterations instead of epochs.
        early_stopping: Stop after this many epochs without improvement (None = off).
        device: Training device. Auto-selects if None.
        lr: Learning rate.
        save_root: Root directory for checkpoints and logs.
        save_every_kth_epoch: Save a separate checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder during decoder training.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        dice_weight: The weight of the dice loss in the combined loss. One selects dice only.
            Zero selects cross entropy only.
        mixed_precision: Whether to train with bfloat16 mixed precision. The weights and the optimizer state
            stay in float32. The hardware decides if None.
        compile: The parts to compile with ``torch.compile``, a subset of "encoder" and "decoder".
            Set 'TORCHINDUCTOR_CACHE_DIR' to a node-local folder: a cache on a shared filesystem blocks on its locks.
        checkpoint_path: The checkpoint to start from, for example the 'best.pt' of an earlier training. It
            replaces the weights of `model_type`. Its decoder, or the decoder file next to it, initializes the
            decoder, but not the output head.
    """
    import torch_em

    device = get_device(device)
    model = _build_semantic_sam2_model(
        model_type, device, num_classes=num_classes, peft_kwargs=peft_kwargs,
        initial_features=initial_features, checkpoint_path=checkpoint_path,
    )
    compile = _check_compile(compile)
    if "loss" in compile:
        raise ValueError("The semantic training compiles the 'encoder' and the 'decoder' only.")
    _configure_semantic_speed(model, compile)

    if num_classes == 1:
        from torch_em.loss.dice import BCEDiceLossWithLogits, DiceLossWithLogits

        if not 0.0 <= dice_weight <= 1.0:
            raise ValueError(f"The dice weight is '{dice_weight}'. It must lie between zero and one.")
        loss = BCEDiceLossWithLogits(alpha=dice_weight, beta=1.0 - dice_weight)
        metric = DiceLossWithLogits()
    else:
        loss = CustomCombinedLoss(num_classes=num_classes, dice_weight=dice_weight)
        metric = CustomDiceLoss(num_classes=num_classes)

    scheduler_kwargs = {"mode": "min", "factor": 0.9, "patience": 10}

    trainer = torch_em.default_segmentation_trainer(
        name=name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=lr,
        loss=loss,
        metric=metric,
        logger=UniSAM2Logger,
        log_image_interval=50,
        save_root=save_root,
        compile_model=False,
        scheduler_kwargs=scheduler_kwargs,
        optimizer_kwargs={"weight_decay": 0.1},
        # The hardware decides the precision by default. SAM2 trains in bfloat16 only.
        mixed_precision=(training_autocast_dtype(device) is not None) if mixed_precision is None else mixed_precision,
        mixed_precision_dtype="bfloat16",
        device=device,
        early_stopping=early_stopping,
        trainer_class=UniSAM2Trainer,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    trainer.fit(**fit_kwargs)


def train_joint_sam2(
    name: str,
    model_type: str,
    input_path: Optional[str] = None,
    train_loader: Optional[DataLoader] = None,
    val_loader: Optional[DataLoader] = None,
    batch_size: int = 2,
    batch_size_2d: Optional[int] = None,
    z_slices: Optional[List[int]] = None,
    dataset_choice: str = "all",
    n_workers: int = 16,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = None,
    max_num_objects: int = 20,
    checkpoint_path=None,
    freeze: Optional[List[str]] = None,
    peft_kwargs: Optional[Dict] = None,
    device: Optional[Union[str, torch.device]] = None,
    lr: float = 1e-5,
    save_root: Optional[Union[str, os.PathLike]] = None,
    scheduler_kwargs: Optional[Dict[str, Any]] = None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    prob_to_use_pt_input: float = 0.5,
    prob_to_use_box_input: float = 0.5,
    num_frames_to_correct: int = 1,
    rand_frames_to_correct: bool = True,
    prob_to_sample_from_gt: float = 0.1,
    add_all_frames_to_correct_as_cond: bool = True,
    num_correction_pt_per_frame: int = 7,
    num_init_cond_frames: int = 2,
    clip_grad_norm: Optional[float] = None,
    largest_first: bool = False,
    bidirectional: bool = False,
    use_focal_loss: bool = False,
    focal_weight: float = 20.0,
    use_object_score_loss: bool = False,
    average_over_frames: bool = False,
    automatic_metric_weight: float = 0.25,
    initial_features: int = 32,
    distance_type: str = "geodesic",
    with_boundaries: bool = True,
    boundary_dice_weight: float = 1.0,
    label_trafo_threads: int = 1,
    compile: Optional[List[str]] = None,
) -> None:
    """Train SAM2Train and UniSAM2 jointly with a shared image encoder (single GPU).

    Builds both the interactive (SAM2Train) and automatic (UniSAM2) models from
    ``model_type``, wires the shared image encoder, then interleaves the two
    losses in each training step. Both branches train on the same patches: the labels
    hold the instance ids for the interactive branch, followed by the targets of the
    automatic branch.

    Train either on the generalist training data, with `input_path`, or on your own data,
    with `train_loader` and `val_loader` from
    `micro_sam.v2.training.loaders.default_sam2_loader` with ``mode="joint"``.

    Args:
        name: Checkpoint / log folder name.
        model_type: SAM2 model to start from: a base backbone ("hvit_t", "hvit_s", "hvit_l")
            or a finetuned model, e.g. "hvit_t_cells", whose decoder initializes the automatic branch.
        input_path: Root path to the generalist training data. Pass either this or the loaders.
        train_loader: The training loader for your own data. Pass it together with `val_loader`.
        val_loader: The validation loader for your own data.
        batch_size: Batch size for 3D groups (both branches). Only used with `input_path`.
        batch_size_2d: Batch size for 2D groups (both branches). Defaults to ``batch_size``. Only used with
            `input_path`.
        z_slices: Z-slice counts for 3D groups (default [8]). Only used with `input_path`.
        dataset_choice: ``"lm"``, ``"em"``, ``"hp"``, or ``"all"``. Only used with `input_path`.
        n_workers: DataLoader workers. Only used with `input_path`.
        n_epochs: Number of training epochs. Ignored if n_iterations is set.
        n_iterations: If set, train for this many iterations instead of epochs.
        early_stopping: Stop after this many epochs without improvement (None = off).
        max_num_objects: Max objects per interactive step.
        checkpoint_path: SAM2 checkpoint path. Downloads default if None.
        freeze: Component name prefixes to freeze (e.g. ["image_encoder"]).
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder and apply the PEFT method.
        device: Training device. Auto-selects if None.
        lr: Learning rate.
        save_root: Root directory for checkpoints and logs.
        scheduler_kwargs: ReduceLROnPlateau kwargs. Defaults to patience=10.
        save_every_kth_epoch: Save a checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration. This is distinct from checkpoint_path, which supplies
            the pretrained SAM2 weights to start from.
        prob_to_use_pt_input: P(point/box prompt) vs P(mask propagation).
        prob_to_use_box_input: Conditional P(box) given point/box mode.
        num_frames_to_correct: Max frames per volume receiving correction clicks.
        rand_frames_to_correct: Randomly sample how many frames to correct.
        prob_to_sample_from_gt: P(correction click from GT vs error region).
        add_all_frames_to_correct_as_cond: Add corrected frames as cond frames.
        num_correction_pt_per_frame: Correction clicks per frame per round (SAM2 default 7).
        num_init_cond_frames: Initial conditioning frames before the first correction round.
        clip_grad_norm: Max gradient norm for clipping. Disabled by default; SAM2's own
            finetuning uses 0.1.
        bidirectional: Bidirectional propagation during training for 3D z-stacks.
        use_focal_loss: Add SAM2's focal mask loss on top of Dice in CustomSAM2Loss.
        focal_weight: Weight of the focal mask loss when enabled.
        use_object_score_loss: Supervise SAM2's object-presence score with a BCE loss.
        average_over_frames: Average the interactive loss over frames instead of summing.
        automatic_metric_weight: Weight of the automatic metric in the combined validation
            metric used for checkpointing, LR scheduling and early stopping. Defaults to 1/4,
            which puts DirectedDistanceLoss's 4 summed terms on the scale of the interactive
            Dice metric. Set to 0 to select purely on the interactive task.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        distance_type: Directed distance target for the automatic branch. "geodesic" uses the
            geodesic hybrid field around each object's center, "directed" the euclidean vector
            to the nearest boundary. Only used with `input_path`: `default_sam2_loader` uses "geodesic".
        with_boundaries: The flag to add a fifth automatic output for the full object-boundary target.
            By default True, which matches the decoders of the registered models.
            It must match the targets of the loaders, and the decoder of a finetuned `model_type`.
        boundary_dice_weight: The Dice weight for the boundary channel. One selects Dice only. Zero selects BCE only.
        label_trafo_threads: Threads per loader worker that process the objects of one patch in parallel
            in the distance transform. Only pays off when the node has more cores than loader workers.
            Only used with `input_path`.
        compile: The parts to compile with ``torch.compile``. "encoder" is the shared image encoder,
            "decoder" are the blocks of the UNETR decoder and "loss" are the Dice and focal kernels
            of the interactive loss. The default compiles nothing.
    """
    from micro_sam.v2.datasets.generalist_loader import _build_joint_datasets, _prepare_data_loader
    from micro_sam.v2.models.util import UniSAM2

    have_loaders = train_loader is not None or val_loader is not None
    if (input_path is not None) == have_loaders:
        raise ValueError("Pass either 'input_path' or both 'train_loader' and 'val_loader'.")
    if have_loaders and (train_loader is None or val_loader is None):
        raise ValueError("Pass both 'train_loader' and 'val_loader'.")

    device = get_device(device)

    if input_path is not None:
        if z_slices is None:
            z_slices = [8]
        if batch_size_2d is None:
            batch_size_2d = batch_size
        train_ds, val_ds = _build_joint_datasets(
            input_path, z_slices, dataset_choice, distance_type,
            with_boundaries=with_boundaries, label_trafo_threads=label_trafo_threads,
        )
        bpg = {2: batch_size_2d} if batch_size_2d != batch_size else None
        train_loader = _prepare_data_loader(
            train_ds, batch_size=batch_size, shuffle=True,
            batch_size_per_group=bpg, num_workers=n_workers,
        )
        val_loader = _prepare_data_loader(
            val_ds, batch_size=batch_size, shuffle=False,
            batch_size_per_group=bpg, num_workers=n_workers, deterministic=True,
        )

    sam2_model = get_sam2_train_model(
        model_type=model_type, device=device,
        checkpoint_path=checkpoint_path, freeze=freeze, peft_kwargs=peft_kwargs,
        prob_to_use_pt_input=prob_to_use_pt_input,
        prob_to_use_box_input=prob_to_use_box_input,
        num_frames_to_correct=num_frames_to_correct,
        rand_frames_to_correct=rand_frames_to_correct,
        prob_to_sample_from_gt=prob_to_sample_from_gt,
        add_all_frames_to_correct_as_cond=add_all_frames_to_correct_as_cond,
        num_correction_pt_per_frame=num_correction_pt_per_frame,
        num_init_cond_frames_for_train=num_init_cond_frames,
        bidirectional=bidirectional,
    )
    unetr = UniSAM2(
        encoder=sam2_model.image_encoder, output_channels=4 + int(with_boundaries),
        initial_features=initial_features, device=device,
        perform_range_checks=False,  # The trainer checks the input range once.
    )
    _init_start_decoder(unetr, model_type, checkpoint_path)
    compile = _check_compile(compile)
    _configure_joint_speed(sam2_model, unetr, compile)

    interactive_loss = CustomSAM2Loss(
        use_focal_loss=use_focal_loss, focal_weight=focal_weight,
        use_object_score_loss=use_object_score_loss, average_over_frames=average_over_frames,
        compile_kernels="loss" in compile,
    )
    automatic_loss = DirectedDistanceLoss(
        mask_distances_in_bg=True, with_boundaries=with_boundaries, boundary_dice_weight=boundary_dice_weight,
    )
    convert_inputs = ConvertToSam2VideoBatch(max_num_objects=max_num_objects, largest_first=largest_first)

    if scheduler_kwargs is None:
        scheduler_kwargs = {"mode": "min", "factor": 0.9, "patience": 10}
    sam2_params = list(sam2_model.parameters())
    unetr_decoder_params = [p for n, p in unetr.named_parameters() if not n.startswith("encoder")]
    # The fused AdamW kernel exists for CUDA only.
    optimizer = torch.optim.AdamW(sam2_params + unetr_decoder_params, lr=lr, fused=torch.device(device).type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, **scheduler_kwargs)

    trainer = JointSam2Trainer(
        name=name,
        model=sam2_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        lr_scheduler=scheduler,
        logger=JointSam2Logger,
        log_image_interval=100,
        compile_model=False,
        early_stopping=early_stopping,
        save_root=save_root,
        unetr=unetr,
        convert_inputs=convert_inputs,
        interactive_loss=interactive_loss,
        automatic_loss=automatic_loss,
        automatic_metric_weight=automatic_metric_weight,
        clip_grad_norm=clip_grad_norm,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    trainer.fit(**fit_kwargs)


def _train_joint_rank(
    rank: int,
    local_rank: int,
    name: str,
    model_type: str,
    input_path: str,
    n_epochs: int,
    n_iterations: Optional[int],
    early_stopping: Optional[int],
    max_num_objects: int,
    checkpoint_path,
    freeze,
    peft_kwargs,
    lr: float,
    save_root,
    scheduler_kwargs: Optional[Dict],
    save_every_kth_epoch: Optional[int],
    overwrite_training: bool,
    load_from_checkpoint: Optional[Union[str, os.PathLike]],
    prob_to_use_pt_input: float,
    prob_to_use_box_input: float,
    num_frames_to_correct: int,
    rand_frames_to_correct: bool,
    prob_to_sample_from_gt: float,
    add_all_frames_to_correct_as_cond: bool,
    num_correction_pt_per_frame: int,
    num_init_cond_frames: int,
    clip_grad_norm: Optional[float],
    batch_size: int,
    batch_size_2d: int,
    z_slices: List[int],
    dataset_choice: str,
    n_workers: int,
    find_unused_parameters: bool,
    largest_first: bool,
    bidirectional: bool = False,
    use_focal_loss: bool = False,
    focal_weight: float = 20.0,
    use_object_score_loss: bool = False,
    average_over_frames: bool = False,
    automatic_metric_weight: float = 0.25,
    initial_features: int = 32,
    distance_type: str = "geodesic",
    with_boundaries: bool = True,
    boundary_dice_weight: float = 1.0,
    label_trafo_threads: int = 1,
    compile: Optional[List[str]] = None,
):
    """Single-rank torchrun worker for train_joint_sam2_multi_gpu."""
    from torch_em.multi_gpu_training import DDP

    from micro_sam.v2.datasets.generalist_loader import _build_joint_datasets, seed_worker
    from micro_sam.v2.datasets.sampler import DistributedUniBatchSampler, _build_group_map
    from micro_sam.v2.models.util import UniSAM2

    pg_kwargs = {"timeout": COMPILE_PG_TIMEOUT} if compile else {}
    dist.init_process_group("nccl", **pg_kwargs)
    world_size = dist.get_world_size()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    batch_size_per_group = {2: batch_size_2d} if batch_size_2d != batch_size else None

    train_ds, val_ds = _build_joint_datasets(
        input_path, z_slices, dataset_choice, distance_type,
        with_boundaries=with_boundaries, label_trafo_threads=label_trafo_threads,
    )

    # The trailing partial batch would have its own shape and recompile the encoder on one rank.
    train_sampler = DistributedUniBatchSampler(
        group_per_index=_build_group_map(train_ds),
        batch_size=batch_size,
        batch_size_per_group=batch_size_per_group,
        shuffle=True, drop_last=True, rank=rank, world_size=world_size,
    )
    val_sampler = DistributedUniBatchSampler(
        group_per_index=_build_group_map(val_ds),
        batch_size=batch_size,
        batch_size_per_group=batch_size_per_group,
        shuffle=False, rank=rank, world_size=world_size,
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=train_sampler, num_workers=n_workers,
        pin_memory=True, persistent_workers=n_workers > 0,
    )
    train_loader.shuffle = True
    # Deterministic validation crops, matching the interactive path.
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_sampler=val_sampler, num_workers=n_workers,
        pin_memory=True, persistent_workers=False, worker_init_fn=seed_worker,
    )
    val_loader.shuffle = False

    sam2_model = get_sam2_train_model(
        model_type=model_type, device=device,
        checkpoint_path=checkpoint_path, freeze=freeze, peft_kwargs=peft_kwargs,
        prob_to_use_pt_input=prob_to_use_pt_input,
        prob_to_use_box_input=prob_to_use_box_input,
        num_frames_to_correct=num_frames_to_correct,
        rand_frames_to_correct=rand_frames_to_correct,
        prob_to_sample_from_gt=prob_to_sample_from_gt,
        add_all_frames_to_correct_as_cond=add_all_frames_to_correct_as_cond,
        num_correction_pt_per_frame=num_correction_pt_per_frame,
        num_init_cond_frames_for_train=num_init_cond_frames,
        bidirectional=bidirectional,
    )
    # SAM2Train seeds its prompt sampling with 42 on every rank; give each rank its own stream.
    sam2_model.rng = np.random.default_rng(42 + rank)
    unetr = UniSAM2(
        encoder=sam2_model.image_encoder, output_channels=4 + int(with_boundaries),
        initial_features=initial_features, device=device,
        perform_range_checks=False,  # The trainer checks the input range once.
    )
    _init_start_decoder(unetr, model_type, checkpoint_path)
    compile = _check_compile(compile)
    _configure_joint_speed(sam2_model, unetr, compile)

    sam2_params = list(sam2_model.parameters())
    unetr_decoder_params = [p for n, p in unetr.named_parameters() if not n.startswith("encoder")]
    # DDP does not broadcast the decoder, so every rank starts from the parameters of rank 0.
    for param in unetr_decoder_params:
        dist.broadcast(param.data, src=0)

    # Only DDP-wrap sam2_model. We sync the unetr decoder grads manually.
    ddp_model = DDP(sam2_model, device_ids=[local_rank], find_unused_parameters=find_unused_parameters)

    interactive_loss = CustomSAM2Loss(
        use_focal_loss=use_focal_loss, focal_weight=focal_weight,
        use_object_score_loss=use_object_score_loss, average_over_frames=average_over_frames,
        compile_kernels="loss" in compile,
    )
    automatic_loss = DirectedDistanceLoss(
        mask_distances_in_bg=True, with_boundaries=with_boundaries, boundary_dice_weight=boundary_dice_weight,
    )
    convert_inputs = ConvertToSam2VideoBatch(max_num_objects=max_num_objects, largest_first=largest_first)

    if scheduler_kwargs is None:
        scheduler_kwargs = {"mode": "min", "factor": 0.9, "patience": 10}
    # The fused AdamW kernel exists for CUDA only.
    optimizer = torch.optim.AdamW(sam2_params + unetr_decoder_params, lr=lr, fused=torch.device(device).type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, **scheduler_kwargs)

    trainer = JointSam2Trainer(
        name=name,
        model=ddp_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        lr_scheduler=scheduler,
        logger=JointSam2Logger,
        log_image_interval=100,
        compile_model=False,
        early_stopping=early_stopping,
        save_root=save_root,
        rank=rank,
        unetr=unetr,
        convert_inputs=convert_inputs,
        interactive_loss=interactive_loss,
        automatic_loss=automatic_loss,
        automatic_metric_weight=automatic_metric_weight,
        clip_grad_norm=clip_grad_norm,
    )

    fit_kwargs = {"epochs": n_epochs} if n_iterations is None else {"iterations": n_iterations}
    fit_kwargs["overwrite_training"] = overwrite_training
    fit_kwargs["load_from_checkpoint"] = load_from_checkpoint
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    _fit_and_shut_down(trainer, fit_kwargs)


def train_joint_sam2_multi_gpu(
    name: str,
    model_type: str,
    input_path: str,
    batch_size: int = 2,
    batch_size_2d: Optional[int] = None,
    z_slices: Optional[List[int]] = None,
    dataset_choice: str = "all",
    n_workers: int = 16,
    n_epochs: int = 100,
    n_iterations: Optional[int] = None,
    early_stopping: Optional[int] = None,
    max_num_objects: int = 20,
    checkpoint_path=None,
    freeze: Optional[List[str]] = None,
    peft_kwargs: Optional[Dict] = None,
    lr: float = 1e-5,
    save_root=None,
    scheduler_kwargs: Optional[Dict[str, Any]] = None,
    save_every_kth_epoch: Optional[int] = None,
    overwrite_training: bool = True,
    load_from_checkpoint: Optional[Union[str, os.PathLike]] = None,
    prob_to_use_pt_input: float = 0.5,
    prob_to_use_box_input: float = 0.5,
    num_frames_to_correct: int = 1,
    rand_frames_to_correct: bool = True,
    prob_to_sample_from_gt: float = 0.1,
    add_all_frames_to_correct_as_cond: bool = True,
    num_correction_pt_per_frame: int = 7,
    num_init_cond_frames: int = 2,
    clip_grad_norm: Optional[float] = None,
    find_unused_parameters: bool = True,
    largest_first: bool = False,
    bidirectional: bool = False,
    use_focal_loss: bool = False,
    focal_weight: float = 20.0,
    use_object_score_loss: bool = False,
    average_over_frames: bool = False,
    automatic_metric_weight: float = 0.25,
    initial_features: int = 32,
    distance_type: str = "geodesic",
    with_boundaries: bool = True,
    boundary_dice_weight: float = 1.0,
    label_trafo_threads: int = 1,
    compile: Optional[List[str]] = None,
) -> None:
    """Train SAM2Train and UniSAM2 jointly across multiple GPUs with DDP.

    Must be launched via ``torchrun`` - one process per GPU, on one or more nodes.
    Example (single node): ``torchrun --nproc_per_node=4 train_joint.py``
    Example (multi-node): ``srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=4 train_joint.py``

    Both the interactive and automatic datasets are constructed independently in
    each rank. Only the SAM2 model is DDP-wrapped; UniSAM2 decoder gradients are
    manually all_reduced after each backward so the shared encoder is not double-reduced.

    Args:
        name: Checkpoint / log folder name.
        model_type: SAM2 encoder variant - one of "hvit_t", "hvit_s", "hvit_l".
        input_path: Root path to the generalist training data.
        batch_size: Batch size per GPU for 3D groups (both branches).
        batch_size_2d: Batch size per GPU for 2D groups. Defaults to ``batch_size``.
        z_slices: Z-slice counts for 3D groups (default [8]).
        dataset_choice: ``"lm"``, ``"em"``, ``"hp"``, or ``"all"``.
        n_workers: DataLoader workers per GPU.
        n_epochs: Number of training epochs. Ignored if n_iterations is set.
        n_iterations: If set, train for this many iterations instead of epochs.
        early_stopping: Stop after this many epochs without improvement.
        max_num_objects: Max objects per interactive step.
        checkpoint_path: SAM2 checkpoint path. Downloads default if None.
        freeze: Component name prefixes to freeze (e.g. ["image_encoder"]).
        peft_kwargs: The arguments for `PEFT_Sam2`. These arguments freeze the encoder and apply the PEFT method.
        lr: Learning rate.
        save_root: Root directory for checkpoints and logs.
        scheduler_kwargs: ReduceLROnPlateau kwargs. Defaults to patience=10.
        save_every_kth_epoch: Save a checkpoint every k-th epoch.
        overwrite_training: Overwrite an existing checkpoint at the same path.
        load_from_checkpoint: Trainer checkpoint to resume from, restoring the model, optimizer,
            scheduler, epoch and iteration. This is distinct from checkpoint_path, which supplies
            the pretrained SAM2 weights to start from.
        prob_to_use_pt_input: P(point/box prompt) vs P(mask propagation).
        prob_to_use_box_input: Conditional P(box) given point/box mode.
        num_frames_to_correct: Max frames per volume receiving correction clicks.
        rand_frames_to_correct: Randomly sample how many frames to correct.
        prob_to_sample_from_gt: P(correction click from GT vs error region).
        add_all_frames_to_correct_as_cond: Add corrected frames as cond frames.
        num_correction_pt_per_frame: Correction clicks per frame per round (SAM2 default 7).
        num_init_cond_frames: Initial conditioning frames before the first correction round.
        clip_grad_norm: Max gradient norm for clipping. Disabled by default; SAM2's own
            finetuning uses 0.1.
        find_unused_parameters: Passed to DistributedDataParallel.
        bidirectional: Bidirectional propagation during training for 3D z-stacks.
        use_focal_loss: Add SAM2's focal mask loss on top of Dice in CustomSAM2Loss.
        focal_weight: Weight of the focal mask loss when enabled.
        use_object_score_loss: Supervise SAM2's object-presence score with a BCE loss.
        average_over_frames: Average the interactive loss over frames instead of summing.
        automatic_metric_weight: Weight of the automatic metric in the combined validation
            metric used for checkpointing, LR scheduling and early stopping. Defaults to 1/4,
            which puts DirectedDistanceLoss's 4 summed terms on the scale of the interactive
            Dice metric. Set to 0 to select purely on the interactive task.
        initial_features: Width of the convolutional decoder. The features per level are
            'initial_features * 2 ** i', so this scales the decoder parameters quadratically.
        distance_type: Directed distance target for the automatic branch. "geodesic" uses the
            geodesic hybrid field around each object's center, "directed" the euclidean vector
            to the nearest boundary.
        with_boundaries: The flag to add a fifth automatic output for the full object-boundary target.
            By default True, which matches the decoders of the registered models.
        boundary_dice_weight: The Dice weight for the boundary channel. One selects Dice only. Zero selects BCE only.
        label_trafo_threads: Threads per loader worker that process the objects of one patch in parallel
            in the distance transform. Only pays off when the node has more cores than loader workers.
        compile: The parts to compile with ``torch.compile``. "encoder" is the shared image encoder,
            "decoder" are the blocks of the UNETR decoder and "loss" are the Dice and focal kernels
            of the interactive loss. The default compiles nothing.
    """
    if z_slices is None:
        z_slices = [8]
    if batch_size_2d is None:
        batch_size_2d = batch_size

    if "RANK" not in os.environ:
        raise RuntimeError(
            "train_joint_sam2_multi_gpu must be launched via torchrun, not called directly. "
            "Example: torchrun --nproc_per_node=4 train_joint.py"
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])

    _train_joint_rank(
        rank=rank,
        local_rank=local_rank,
        name=name,
        model_type=model_type,
        input_path=input_path,
        n_epochs=n_epochs,
        n_iterations=n_iterations,
        early_stopping=early_stopping,
        max_num_objects=max_num_objects,
        checkpoint_path=checkpoint_path,
        freeze=freeze,
        peft_kwargs=peft_kwargs,
        lr=lr,
        save_root=save_root,
        scheduler_kwargs=scheduler_kwargs,
        save_every_kth_epoch=save_every_kth_epoch,
        overwrite_training=overwrite_training,
        load_from_checkpoint=load_from_checkpoint,
        prob_to_use_pt_input=prob_to_use_pt_input,
        prob_to_use_box_input=prob_to_use_box_input,
        num_frames_to_correct=num_frames_to_correct,
        rand_frames_to_correct=rand_frames_to_correct,
        prob_to_sample_from_gt=prob_to_sample_from_gt,
        add_all_frames_to_correct_as_cond=add_all_frames_to_correct_as_cond,
        num_correction_pt_per_frame=num_correction_pt_per_frame,
        num_init_cond_frames=num_init_cond_frames,
        clip_grad_norm=clip_grad_norm,
        batch_size=batch_size,
        batch_size_2d=batch_size_2d,
        z_slices=z_slices,
        dataset_choice=dataset_choice,
        n_workers=n_workers,
        find_unused_parameters=find_unused_parameters,
        largest_first=largest_first,
        bidirectional=bidirectional,
        use_focal_loss=use_focal_loss,
        focal_weight=focal_weight,
        use_object_score_loss=use_object_score_loss,
        average_over_frames=average_over_frames,
        automatic_metric_weight=automatic_metric_weight,
        initial_features=initial_features,
        distance_type=distance_type,
        with_boundaries=with_boundaries,
        boundary_dice_weight=boundary_dice_weight,
        label_trafo_threads=label_trafo_threads,
        compile=compile,
    )
