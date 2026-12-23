import os
import time
import random
from collections import defaultdict
from typing import Callable, List, Optional

import numpy as np

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from torch_em.trainer.logger_base import TorchEmLogger

from micro_sam.v2.models.segmentation_decoder import read_decoder_entries
from .sam2_trainer import (
    Sam2Trainer, _colorize_instance_map, _overlay_binary_masks, _pinned_validation_rng,
    VALIDATION_SEED,
)

# Gradients are all-reduced in flat buckets of at most this many bytes. Bigger buckets mean
# fewer collectives but a larger temporary buffer; 128 MiB matches DDP's own default order.
GRAD_SYNC_BUCKET_BYTES = 128 * 1024 * 1024


def _grad_buckets(grads: List[torch.Tensor], bucket_bytes: int = GRAD_SYNC_BUCKET_BYTES):
    """Group gradients by dtype into buckets of at most *bucket_bytes*, for flat all-reduce."""
    by_dtype = defaultdict(list)
    for grad in grads:
        by_dtype[grad.dtype].append(grad)

    for dtype_grads in by_dtype.values():
        bucket, n_bytes = [], 0
        for grad in dtype_grads:
            grad_bytes = grad.numel() * grad.element_size()
            if bucket and n_bytes + grad_bytes > bucket_bytes:
                yield bucket
                bucket, n_bytes = [], 0
            bucket.append(grad)
            n_bytes += grad_bytes
        if bucket:
            yield bucket


class JointSam2Trainer(Sam2Trainer):
    """Trainer for joint interactive + automatic segmentation with SAM2 and the Hiera-U decoder.

    Uses a single **5-channel label tensor** per batch built by
    :func:`~micro_sam.v2.datasets.generalist_loader._build_joint_datasets`:

    - Channel 0 (int64): instance IDs -> interactive branch.
    - Channels 1-4 (float32): foreground mask + directed distances -> automatic branch.

    Both branches see the **same image patch**, which halves the number of data
    loaders compared to using separate interactive and automatic datasets.

    Each branch is trained with a separate forward-backward-step cycle per
    iteration (matching micro-sam v1), so their loss scales never compete.
    In DDP, only ``model`` (sam2_train_model) is DDP-wrapped; every gradient the
    automatic backward produces - the ``hiera_u`` decoder *and* the shared image
    encoder - is manually all_reduced via :meth:`_sync_automatic_grads`.
    The shared encoder therefore takes two optimizer steps per batch, one per branch.

    Args:
        hiera_u: The `micro_sam.v2.models.hiera_u.HieraUSAM2` model, constructed with
            ``encoder=sam2_train_model.image_encoder`` so the backbone is shared with the interactive model.
        convert_inputs: Converts (x, y_instances) torch-em tuples from the
            loader into ``BatchedVideoDatapoint`` expected by SAM2Train.
        interactive_loss: Loss for the interactive branch (e.g. ``CustomSAM2Loss``).
        automatic_loss: Loss for the automatic branch
            (e.g. ``DirectedDistanceLoss``).
        automatic_metric: Validation metric for the automatic branch. Defaults to
            ``automatic_loss`` (matching train_automatic's ``metric=loss``).
        automatic_metric_weight: Weight of the automatic metric in the combined validation
            metric used for checkpointing and early stopping. Defaults to 1/4, putting
            ``DirectedDistanceLoss``'s four summed terms on the scale of the interactive Dice
            metric. Set to 0 to select purely on the interactive task.
        clip_grad_norm: Max gradient norm for clipping. Disabled by default; SAM2's own
            finetuning uses 0.1.
        kwargs: Forwarded to ``Sam2Trainer``. ``model`` should be the
            sam2_train_model (or its DDP wrapper); ``train_loader`` and
            ``val_loader`` must yield ``(x, y)`` where ``y`` has 5 channels as
            described above.
    """

    def __init__(
        self,
        hiera_u: torch.nn.Module,
        convert_inputs: Callable,
        interactive_loss: torch.nn.Module,
        automatic_loss: torch.nn.Module,
        automatic_metric: Optional[torch.nn.Module] = None,
        automatic_metric_weight: float = 0.25,
        clip_grad_norm: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(convert_inputs=convert_inputs, loss=interactive_loss, clip_grad_norm=clip_grad_norm, **kwargs)
        self.hiera_u = hiera_u
        self.automatic_loss = automatic_loss
        # Automatic metric mirrors train_automatic's metric=loss convention when not given.
        self.automatic_metric = automatic_metric if automatic_metric is not None else automatic_loss
        self.automatic_metric_weight = automatic_metric_weight

    def save_checkpoint(self, name, current_metric, best_metric, **extra_save_dict):
        # 'model_state' already holds the image encoder, which both models share.
        extra_save_dict = {**self.hiera_u.decoder_checkpoint(), **extra_save_dict}
        super().save_checkpoint(name, current_metric, best_metric, **extra_save_dict)

    def load_checkpoint(self, checkpoint="best"):
        save_dict = super().load_checkpoint(checkpoint)
        if save_dict is not None:
            decoder = read_decoder_entries(save_dict, "the checkpoint")
            if decoder is None:
                raise ValueError("The joint training cannot resume: the checkpoint holds no decoder.")
            self.hiera_u.load_decoder_state(decoder["decoder_state"])
            self.hiera_u.to(self.device)
        return save_dict

    def _skip_batch_without_objects(self, y):
        """Whether any rank holds a batch without instances, which cannot be prompted.

        Decided before the forward pass: its collectives would otherwise pair with the skip flag of a rank
        that found no objects, and every rank has to skip the same iterations.
        """
        skip = torch.tensor(int(not bool((y[:, 0] > 0).any())), device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(skip, op=dist.ReduceOp.MAX)
        return bool(skip.item())

    def _interactive_step(self, x, y):
        # Slice channel 0 (instance IDs) from the 5-channel joint label tensor.
        return super()._interactive_step(x, y[:, 0:1].to(torch.int64))

    def _automatic_step(self, x, y, retain_grad=False):
        x = x.to(self.device, non_blocking=True)
        # Channels 1-4: foreground mask + 3 directed-distance channels.
        y_dist = y[:, 1:].to(self.device, non_blocking=True)
        pred = self.hiera_u(x)
        if retain_grad:
            pred.retain_grad()
        return self.automatic_loss(pred, y_dist), y_dist, pred

    def _sync_automatic_grads(self):
        """All-reduce every gradient produced by the automatic backward pass.

        The automatic branch bypasses the DDP wrapper, so nothing here has been reduced
        already - including the encoder it shares with the interactive model. The gradients
        are flattened into buckets before the collective, so the shared encoder costs a
        handful of all-reduces per iteration instead of one per parameter tensor.

        The decoder skips its z layers for 2D batches, so these get no gradient. The ranks still reduce the
        same parameters, because `DistributedUniBatchSampler` yields the same data group on every rank.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return
        grads = [p.grad for p in self.hiera_u.parameters() if p.grad is not None]
        for bucket in _grad_buckets(grads):
            flat = _flatten_dense_tensors(bucket)
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            for grad, reduced in zip(bucket, _unflatten_dense_tensors(flat, bucket)):
                grad.copy_(reduced)

    def _clip_automatic_grads(self):
        """Clip the automatic branch to the same norm as the interactive branch."""
        if self.clip_grad_norm is None:
            return None
        grad_norm = torch.nn.utils.clip_grad_norm_(self.hiera_u.parameters(), self.clip_grad_norm)
        return grad_norm.item()

    def _backprop_automatic(self, loss):
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if self.clip_grad_norm is not None:
                self.scaler.unscale_(self.optimizer)
            self._sync_automatic_grads()
            grad_norm = self._clip_automatic_grads()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self._sync_automatic_grads()
            grad_norm = self._clip_automatic_grads()
            self.optimizer.step()
        return grad_norm

    def _train_epoch_impl(self, progress, forward_context, backprop):
        self.model.train()
        self.hiera_u.train()

        if hasattr(self.train_loader, "batch_sampler") and \
                hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(self._epoch)

        n_iter = 0
        t_per_iter = time.time()
        input_check_done = False

        for x, y in self.train_loader:
            input_check_done = self._check_input_normalization(x, input_check_done)
            if self._skip_batch_without_objects(y):
                continue

            self.optimizer.zero_grad()
            with forward_context():
                inter_loss, batch, outputs = self._interactive_step(x, y)
            self._sam2_backprop(inter_loss)

            log_imgs = (self._iteration % self.log_image_interval == 0)
            self.optimizer.zero_grad()
            with forward_context():
                auto_loss, y_dist, pred = self._automatic_step(x, y, retain_grad=log_imgs)
            self._backprop_automatic(auto_loss)

            if self.logger is not None:
                lr = self.optimizer.param_groups[0]["lr"]
                # Materialize both losses in one host sync instead of one per .item() call.
                inter_value, auto_value = torch.stack(
                    [inter_loss.detach().float(), auto_loss.detach().float()]
                ).tolist()
                self.logger.log_train(
                    self._iteration, inter_value + auto_value, lr, inter_value, auto_value,
                    x=x if log_imgs else None,
                    y=y if log_imgs else None,
                    batch=batch if log_imgs else None,
                    outputs=outputs if log_imgs else None,
                    y_dist=y_dist if log_imgs else None,
                    pred=pred if log_imgs else None,
                )

            self._iteration += 1
            n_iter += 1
            if self._iteration >= self.max_iteration:
                break
            progress.update(1)

        # All ranks skip the same batches, so they all stop here.
        if n_iter == 0:
            raise RuntimeError("The training data has no batch with objects, so the epoch ran no training step.")
        return (time.time() - t_per_iter) / n_iter

    def _validate_impl(self, forward_context):
        self.model.eval()
        self.hiera_u.eval()

        # Accumulated on the device as [inter_loss, inter_metric, auto_loss, auto_metric], so the
        # whole pass costs one host sync instead of four per iteration.
        totals = torch.zeros(4, device=self.device)
        n_iter = 0
        input_check_done = False
        log_x = log_y = log_batch = log_outputs = log_y_dist = log_pred = None

        # Pick one validation sample to log via reservoir sampling, seeded per epoch.
        log_rng = random.Random(VALIDATION_SEED + self._epoch)

        # Pin the RNGs so the sampled prompts are identical every epoch.
        with _pinned_validation_rng(self.model):
            with torch.no_grad():
                for i, (x, y) in enumerate(self.val_loader):
                    input_check_done = self._check_input_normalization(x, input_check_done)
                    if self._skip_batch_without_objects(y):
                        continue
                    with forward_context():
                        inter_loss, batch, outputs = self._interactive_step(x, y)
                        inter_metric = self.metric(outputs, batch.masks)
                        auto_loss, y_dist, pred = self._automatic_step(x, y)
                        auto_metric = self.automatic_metric(pred, y_dist)
                        totals += torch.stack([
                            inter_loss.detach().float(), inter_metric.detach().float(),
                            auto_loss.detach().float(), auto_metric.detach().float(),
                        ])
                    n_iter += 1
                    if log_rng.random() < 1.0 / (i + 1):
                        log_x, log_y, log_batch, log_outputs = x, y, batch, outputs
                        log_y_dist, log_pred = y_dist, pred

        # Without a batch the metric would be 0, which is the best value.
        if n_iter == 0:
            raise RuntimeError("The validation data has no batch with objects, so there is no validation metric.")
        totals /= n_iter
        combined = totals[1] + self.automatic_metric_weight * totals[3]
        stats = torch.cat([totals, combined.unsqueeze(0)])

        # Synchronize across DDP ranks so every rank makes the same early-stopping decision.
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)

        inter_loss_val, inter_metric_val, auto_loss_val, auto_metric_val, combined_metric = stats.tolist()

        if self.logger is not None:
            self.logger.log_validation(
                self._iteration, inter_loss_val, inter_metric_val, auto_loss_val, auto_metric_val,
                combined_metric, log_x, log_y, log_batch, log_outputs, log_y_dist, log_pred,
            )

        return combined_metric


class JointSam2Logger(TorchEmLogger):
    """TensorBoard logger for JointSam2Trainer. Only rank 0 writes in DDP."""

    def __init__(self, trainer, save_root, **unused_kwargs):
        super().__init__(trainer, save_root)
        rank = getattr(trainer, "rank", None)
        if rank is not None and rank != 0:
            self.tb = None
            return
        self.log_dir = (
            f"./logs/{trainer.name}" if save_root is None
            else os.path.join(save_root, "logs", trainer.name)
        )
        os.makedirs(self.log_dir, exist_ok=True)
        self.tb = SummaryWriter(self.log_dir)
        self.log_image_interval = trainer.log_image_interval

    def _masks_for_batch_item(self, batch, b=0, t=0):
        b_indices = batch.obj_to_frame_idx[t, :, 1]
        return batch.masks[t][b_indices == b]

    def _log_interactive_images(self, step, x, y, batch, outputs, prefix):
        is_3d = (x.ndim == 5)
        raw = x[0, :3, 0].cpu().float() if is_3d else x[0, :3].cpu().float()
        H, W = raw.shape[-2:]
        self.tb.add_image(f"{prefix}/interactive/raw", raw, step)

        gt_lbl = y[0, 0, 0].cpu().numpy() if is_3d else y[0, 0].cpu().numpy()
        self.tb.add_image(f"{prefix}/interactive/gt_all", _colorize_instance_map(gt_lbl), step)

        gt_chosen = self._masks_for_batch_item(batch, b=0, t=0)
        self.tb.add_image(f"{prefix}/interactive/gt_chosen", _overlay_binary_masks(gt_chosen, target_hw=(H, W)), step)

        b_indices = batch.obj_to_frame_idx[0, :, 1]
        pred_step0 = outputs[0]["multistep_pred_masks_high_res"][b_indices == 0, 0].detach()
        self.tb.add_image(
            f"{prefix}/interactive/predictions", _overlay_binary_masks(pred_step0 > 0, target_hw=(H, W)), step
        )

    def _log_automatic_images(self, step, x, y_dist, pred, prefix):
        from torch_em.trainer.tensorboard_logger import make_grid_image, normalize_im

        selection = np.s_[0] if x.ndim == 4 else np.s_[0, :, x.shape[2] // 2]
        image = normalize_im(x[selection].cpu())
        self.tb.add_image(f"{prefix}/automatic/input", image, step)
        gradients = pred.grad if pred.grad is not None else None
        im, im_name = make_grid_image(image, y_dist, pred, selection, gradients)
        self.tb.add_image(f"{prefix}/automatic/{im_name}", im, step)

    def log_train(
        self, step, total_loss, lr, interactive_loss, auto_loss,
        x=None, y=None, batch=None, outputs=None, y_dist=None, pred=None
    ):
        if self.tb is None:
            return
        self.tb.add_scalar("train/total_loss", total_loss, global_step=step)
        self.tb.add_scalar("train/interactive_loss", interactive_loss, global_step=step)
        self.tb.add_scalar("train/automatic_loss", auto_loss, global_step=step)
        self.tb.add_scalar("train/learning_rate", lr, global_step=step)
        if x is not None:
            self._log_interactive_images(step, x, y, batch, outputs, "train")
            self._log_automatic_images(step, x, y_dist, pred, "train")

    def log_validation(
        self, step, interactive_loss, interactive_metric, auto_loss, auto_metric, combined_metric,
        x=None, y=None, batch=None, outputs=None, y_dist=None, pred=None,
    ):
        if self.tb is None:
            return
        self.tb.add_scalar("validation/interactive_loss", interactive_loss, global_step=step)
        self.tb.add_scalar("validation/interactive_metric", interactive_metric, global_step=step)
        self.tb.add_scalar("validation/automatic_loss", auto_loss, global_step=step)
        self.tb.add_scalar("validation/automatic_metric", auto_metric, global_step=step)
        self.tb.add_scalar("validation/combined_metric", combined_metric, global_step=step)
        if x is not None:
            self._log_interactive_images(step, x, y, batch, outputs, "validation")
            self._log_automatic_images(step, x, y_dist, pred, "validation")
