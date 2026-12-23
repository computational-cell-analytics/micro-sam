"""Training of the Hiera-U segmentation decoder on top of a frozen SAM2 image encoder.

The image encoder is taken from a (finetuned) SAM2 model and is not updated; only the decoder is trained.
"""

import os
import pickle
from typing import Dict, Optional, Union

import torch
from torch.utils.data import DataLoader

from micro_sam.v2.util import get_sam2_model
from micro_sam.v2.models.util import CustomActivation
from micro_sam.v2.models.hiera_u import DECODER_PREFIX, HieraUSAM2
from .sam2_trainer import SegmentationLogger, SegmentationTrainer
from micro_sam.util import get_device, training_autocast_dtype
from micro_sam.v2.loss.directed_distance_based import DirectedDistanceLoss


class FrozenEncoderHieraU(HieraUSAM2):
    """The frozen image encoder of a SAM2 model with a trainable Hiera-U decoder.

    The model predicts the targets for directed distance based instance segmentation for images with
    shape (B, C, Y, X) and volumes with shape (B, C, Z, Y, X).

    The encoder is always in evaluation mode, its parameters do not require gradients and it is applied
    without building the autograd graph. The projections of the stride-4 and stride-8 features in the decoder
    are initialized from the SAM2 model and are trained with the decoder.

    Args:
        model_type: The SAM2 model that provides the image encoder, e.g. 'hvit_t_cells' or 'hvit_t'.
        out_channels: The number of output channels. The default corresponds to foreground,
            three directed distances and boundaries.
        checkpoint_path: Optional checkpoint with the weights of the SAM2 model.
            By default the weights that belong to `model_type` are used.
        perform_range_checks: Whether to validate the input value range on each forward pass.
    """
    def __init__(
        self,
        model_type: str = "hvit_t_cells",
        out_channels: int = 5,
        checkpoint_path: Optional[Union[str, os.PathLike]] = None,
        perform_range_checks: bool = True,
    ):
        sam2 = get_sam2_model(model_type=model_type, device="cpu", checkpoint_path=checkpoint_path, input_type="images")
        super().__init__(
            encoder=sam2.image_encoder,
            out_channels=out_channels,
            final_activation=CustomActivation(),
            model_type=model_type,
            img_size=sam2.image_size,
            max_batch_size=32,
            perform_range_checks=perform_range_checks,
        )
        self.init_skip_projections(sam2.sam_mask_decoder.conv_s0, sam2.sam_mask_decoder.conv_s1)

        # Only values that can be serialized, the trainer stores them in the checkpoints.
        self.init_kwargs = {
            "model_type": model_type, "out_channels": out_channels,
            "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
            "perform_range_checks": perform_range_checks,
        }

        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        """Set the training mode of the decoder. The encoder stays in evaluation mode."""
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, x: torch.Tensor):
        """Preprocess the input and run the frozen image encoder on all slices, see `HybridUNETR.encode`."""
        with torch.no_grad():
            return super().encode(x)


class DecoderLoss(DirectedDistanceLoss):
    """The directed distance loss for targets with or without the instance ids.

    The datasets of the joint training (`micro_sam.v2.datasets.generalist_loader._build_joint_datasets`) yield
    the instance ids as first target channel, followed by the targets for automatic segmentation.
    This loss leaves out the first channel if the target has one more channel than the prediction.
    """
    def forward(self, input_: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.shape[1] == input_.shape[1] + 1:
            target = target[:, 1:]
        return super().forward(input_, target)


class _DecoderStateView:
    """Stand-in for the model while checkpoints are saved or loaded, so that they hold only the decoder weights."""
    def __init__(self, model: FrozenEncoderHieraU):
        self.model = model

    def state_dict(self):
        return self.model.decoder_state()

    def decoder_checkpoint(self):
        return self.model.decoder_checkpoint()

    def load_state_dict(self, state):
        self.model.load_decoder_state(state)

    def to(self, device):
        self.model.to(device)
        return self


class DecoderTrainer(SegmentationTrainer):
    """Trainer for a segmentation decoder on top of a frozen image encoder.

    The checkpoints contain only the weights of the decoder, in 'model_state' and 'decoder_state' (identical),
    the 'decoder_config' to rebuild the decoder, and the 'encoder_model_type' of the SAM2 model
    that provides the frozen encoder.
    """

    def save_checkpoint(self, name, current_metric, best_metric, **extra_save_dict):
        model = self.model
        self.model = _DecoderStateView(model)
        try:
            super().save_checkpoint(name, current_metric, best_metric, **extra_save_dict)
        finally:
            self.model = model

    def load_checkpoint(self, checkpoint="best"):
        model = self.model
        self.model = _DecoderStateView(model)
        try:
            return super().load_checkpoint(checkpoint)
        finally:
            self.model = model


def get_decoder_train_model(
    model_type: str = "hvit_t_cells",
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    device: Optional[Union[str, torch.device]] = None,
    out_channels: int = 5,
) -> FrozenEncoderHieraU:
    """Get the model for training a segmentation decoder on top of a frozen SAM2 image encoder.

    Args:
        model_type: The SAM2 model that provides the image encoder, e.g. 'hvit_t_cells'.
        checkpoint_path: Optional checkpoint with the weights of the SAM2 model.
        device: The device for the model.
        out_channels: The number of output channels.

    Returns:
        The model.
    """
    model = FrozenEncoderHieraU(model_type=model_type, out_channels=out_channels, checkpoint_path=checkpoint_path)
    return model.to(get_device(device))


def get_decoder_trainer(
    name: str,
    model: FrozenEncoderHieraU,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float = 1e-4,
    device: Optional[Union[str, torch.device]] = None,
    save_root: Optional[Union[str, os.PathLike]] = None,
    boundary_dice_weight: float = 0.5,
    scheduler_kwargs: Optional[Dict] = None,
    log_image_interval: int = 500,
) -> DecoderTrainer:
    """Get the trainer for a segmentation decoder on top of a frozen SAM2 image encoder.

    The settings follow the automatic segmentation branch of the joint SAM2 training
    (`micro_sam.v2.training.train_joint_sam2`): the AdamW optimizer with its default weight decay,
    a 'ReduceLROnPlateau' scheduler on the validation loss, the directed distance loss with boundaries
    and bfloat16 autocast where the device supports it.

    Args:
        name: The name of the checkpoint and log folder.
        model: The model, see `get_decoder_train_model`.
        train_loader: The loader for training. It yields the inputs and the directed distance targets with boundaries,
            optionally with the instance ids as additional first channel, see `DecoderLoss`.
        val_loader: The loader for validation, with the same format.
        lr: The learning rate.
        device: The device for training.
        save_root: The root directory for checkpoints and logs.
        boundary_dice_weight: The Dice weight in the boundary loss.
        scheduler_kwargs: The arguments for the 'ReduceLROnPlateau' scheduler.
        log_image_interval: The interval for logging images to tensorboard, in iterations.

    Returns:
        The trainer.
    """
    device = torch.device(get_device(device))
    if scheduler_kwargs is None:
        scheduler_kwargs = {"mode": "min", "factor": 0.9, "patience": 10}

    trainable = [name_ for name_, param in model.named_parameters() if param.requires_grad]
    not_decoder = [name_ for name_ in trainable if not name_.startswith(DECODER_PREFIX)]
    if not_decoder:
        raise RuntimeError(f"Parameters outside of the decoder require gradients: {not_decoder[:5]}.")

    optimizer = torch.optim.AdamW(model.decoder_parameters(), lr=lr, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, **scheduler_kwargs)
    loss = DecoderLoss(
        mask_distances_in_bg=True, with_boundaries=model.out_channels == 5, boundary_dice_weight=boundary_dice_weight,
    )

    return DecoderTrainer(
        name=name,
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        loss=loss,
        optimizer=optimizer,
        metric=loss,
        device=device,
        lr_scheduler=scheduler,
        log_image_interval=log_image_interval,
        # The hardware decides the precision. SAM2 runs in bfloat16 only.
        mixed_precision=training_autocast_dtype(device) is not None,
        mixed_precision_dtype="bfloat16",
        early_stopping=None,
        logger=SegmentationLogger,
        save_root=None if save_root is None else str(save_root),
        compile_model=False,
    )


# The modules whose objects a training checkpoint may build. Everything else, e.g. the datasets and augmentations
# that torch_em stores with the loaders in 'init', is replaced by a stub.
CHECKPOINT_LOADABLE_MODULES = ("torch", "collections", "builtins", "__builtin__", "copyreg", "numpy", "_codecs")


class _Stub:
    """Stands in for an object of the training set-up, such as a dataset."""
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in CHECKPOINT_LOADABLE_MODULES:
            return super().find_class(module, name)
        return _Stub


class _StubPickleModule:
    """A pickle module for torch.load that does not rebuild the training datasets of a checkpoint."""
    Unpickler = _StubUnpickler

    @staticmethod
    def load(file, **kwargs):
        return _StubUnpickler(file, **kwargs).load()


def load_decoder_checkpoint(checkpoint_path: Union[str, os.PathLike]) -> Dict:
    """Load a checkpoint of the decoder training without its training set-up.

    torch_em stores the datasets of the loaders in the checkpoints ('init'). Loading them in full rebuilds all
    datasets of the training, which takes minutes and many GB. Here they are replaced by stubs. The weights,
    the optimizer, scheduler and scaler states and the counters are loaded, so the result can be passed to
    `fit(load_from_checkpoint=...)` of the trainer.

    Args:
        checkpoint_path: The path to the checkpoint.

    Returns:
        The checkpoint, with stubs in place of the training set-up.
    """
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False, pickle_module=_StubPickleModule)


def _finished_epochs(save_root, name, checkpoint):
    path = os.path.join("." if save_root is None else save_root, "checkpoints", name, f"{checkpoint}.pt")
    if not os.path.exists(path):
        return None
    # The stored value is the index of the last finished epoch.
    return torch.load(path, map_location="cpu", weights_only=False)["epoch"] + 1


def train_decoder(
    name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_type: str = "hvit_t_cells",
    n_epochs: int = 100,
    lr: float = 1e-4,
    device: Optional[Union[str, torch.device]] = None,
    save_root: Optional[Union[str, os.PathLike]] = None,
    save_every_kth_epoch: Optional[int] = None,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    resume: bool = False,
    boundary_dice_weight: float = 0.5,
    scheduler_kwargs: Optional[Dict] = None,
) -> None:
    """Train the Hiera-U segmentation decoder on top of the frozen image encoder of a SAM2 model.

    Pass loaders with the targets for directed distances with boundaries, for example for the datasets of
    `micro_sam.v2.datasets.generalist_loader._build_joint_datasets` with `with_boundaries=True`.

    Args:
        name: The name of the checkpoint and log folder.
        train_loader: The loader for training.
        val_loader: The loader for validation.
        model_type: The SAM2 model that provides the image encoder, e.g. 'hvit_t_cells'.
        n_epochs: The total number of epochs to train for.
        lr: The learning rate.
        device: The device for training.
        save_root: The root directory for checkpoints and logs.
        save_every_kth_epoch: Save a separate checkpoint every k-th epoch.
        checkpoint_path: Optional checkpoint with the weights of the SAM2 model.
        resume: Whether to continue from the latest checkpoint of this training, if it exists.
            The training then runs for the epochs that are missing to reach `n_epochs`.
        boundary_dice_weight: The Dice weight in the boundary loss.
        scheduler_kwargs: The arguments for the 'ReduceLROnPlateau' scheduler.
            By default the mode 'min', a factor of 0.9 and a patience of 10 epochs.
    """
    device = get_device(device)
    model = get_decoder_train_model(model_type=model_type, checkpoint_path=checkpoint_path, device=device)
    trainer = get_decoder_trainer(
        name=name, model=model, train_loader=train_loader, val_loader=val_loader, lr=lr, device=device,
        save_root=save_root, boundary_dice_weight=boundary_dice_weight, scheduler_kwargs=scheduler_kwargs,
    )

    fit_kwargs = {"epochs": n_epochs, "overwrite_training": True}
    finished = _finished_epochs(save_root, name, "latest") if resume else None
    if finished is not None:
        if finished >= n_epochs:
            print(f"The training '{name}' has already finished {finished} epochs.")
            return
        fit_kwargs.update(epochs=n_epochs - finished, load_from_checkpoint="latest")
    if save_every_kth_epoch is not None:
        fit_kwargs["save_every_kth_epoch"] = save_every_kth_epoch
    trainer.fit(**fit_kwargs)
