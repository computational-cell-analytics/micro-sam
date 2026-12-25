"""The trainable Hiera-U model: the SAM2 image encoder with the Hiera-U segmentation decoder."""

from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from torch_em.model.hybrid_unetr import HybridUNETR

from micro_sam.v2.util import DECODER_OUTPUT_CHANNELS
from micro_sam.v2.models.segmentation_decoder import CustomActivation
from micro_sam.v2.transforms.resize import resize_longest_side_and_pad_tensor

DECODER_PREFIX = "decoder."
# The statistics that SAM2 normalizes images in [0, 1] with.
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


class SAM2MultiScaleEncoder(nn.Module):
    """Wrap the SAM2 image encoder so that it returns the features at stride 4, 8 and 16.

    The output follows the convention of `torch_em.model.vit.ViT_Sam2`, which `torch_em.model.HybridUNETR` expects.
    All feature levels have 256 channels; the projections of the stride-4 and stride-8 levels
    (`conv_s0` and `conv_s1` of the SAM2 mask decoder) are part of the decoder.

    Args:
        sam2_image_encoder: The SAM2 image encoder.
        img_size: The input size of the image encoder.
        max_batch_size: The maximal number of images that are passed to the image encoder at once. Larger batches
            are encoded in chunks. The windowed attention of Hiera folds the windows into the batch axis
            (1024 windows per image in the first stage), and the attention kernel fails for 65536 or more
            windows, i.e. for 64 or more images ('CUDA error: invalid configuration argument').
            Chunking is only valid for an encoder that is not trained. By default the encoder gets the full batch.
    """
    def __init__(self, sam2_image_encoder: nn.Module, img_size: int = 1024, max_batch_size: Optional[int] = None):
        super().__init__()
        self.inner = sam2_image_encoder
        self.img_size = img_size
        self.max_batch_size = max_batch_size

    def _encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        levels = list(self.inner(x)["backbone_fpn"])
        if len(levels) != 3:
            raise RuntimeError(f"Expected three feature levels from the SAM2 image encoder, got {len(levels)}.")
        return levels

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encode a batch of images.

        Args:
            x: The preprocessed images with shape (N, 3, H, W).

        Returns:
            The features at stride 16.
            The list of features at stride 4, 8 and 16.
        """
        if self.max_batch_size is None or x.shape[0] <= self.max_batch_size:
            levels = self._encode(x)
        else:
            chunks = [self._encode(chunk) for chunk in torch.split(x, self.max_batch_size)]
            levels = [torch.cat(level, dim=0) for level in zip(*chunks)]
        return levels[-1], levels


class HieraUSAM2(HybridUNETR):
    """The SAM2 image encoder with the Hiera-U decoder, for automatic instance and semantic segmentation.

    The model takes images with shape (B, C, Y, X) and volumes with shape (B, C, Z, Y, X).

    Args:
        encoder: The SAM2 image encoder. The joint training shares it with the interactive SAM2 model.
        out_channels: The number of output channels. Automatic instance segmentation has the five channels foreground,
            three directed distances and boundaries. Semantic segmentation has one channel per class.
        semantic: Whether the model is for semantic segmentation. It then returns the logits. Otherwise it applies
            `micro_sam.v2.models.segmentation_decoder.CustomActivation`.
        model_type: The SAM2 model of the encoder. The checkpoints store it, see `decoder_checkpoint`.
        img_size: The input size of the image encoder.
        max_batch_size: The maximal batch size for a frozen encoder, see `SAM2MultiScaleEncoder`.
        perform_range_checks: Whether to validate the input value range on each forward pass.
    """
    def __init__(
        self,
        encoder: nn.Module,
        out_channels: int = DECODER_OUTPUT_CHANNELS,
        semantic: bool = False,
        model_type: str = "hvit_t",
        img_size: int = 1024,
        max_batch_size: Optional[int] = None,
        perform_range_checks: bool = True,
    ):
        super().__init__(
            img_size=img_size,
            backbone="sam2",
            encoder=SAM2MultiScaleEncoder(encoder, img_size=img_size, max_batch_size=max_batch_size),
            decoder="hiera_u",
            out_channels=out_channels,
            use_sam_stats=True,
            final_activation=None if semantic else CustomActivation(),
            perform_range_checks=perform_range_checks,
        )
        # The parent reads the config from its 'init_kwargs', which are replaced below.
        self._decoder_config = super().decoder_config
        # Only values, without the encoder: the trainer stores them in each checkpoint, next to the model weights.
        # So torch_em cannot rebuild the model from them alone.
        self.init_kwargs = {
            "out_channels": out_channels, "semantic": semantic, "model_type": model_type, "img_size": img_size,
            "max_batch_size": max_batch_size, "perform_range_checks": perform_range_checks,
        }
        self.semantic = semantic
        self.model_type = model_type

    @property
    def decoder_config(self) -> dict:
        """The arguments that rebuild the decoder, see `micro_sam.v2.models.segmentation_decoder.SegmentationDecoder`.
        """
        return deepcopy(self._decoder_config)

    def preprocess(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Resize and pad the images to the input size of the encoder, then normalize them.

        The image inference and the interactive training use the same order, so the padding is not zero
        after the normalization. `torch_em` normalizes first.

        Args:
            x: The images with shape (N, 3, Y, X) and values in [0, 1].

        Returns:
            The preprocessed images.
            The shape (Y, X) after resizing, without the padding.
        """
        if self.perform_range_checks:
            self._check_input_normalization_range(x, (0.0, 1.0))
        x, input_shape = resize_longest_side_and_pad_tensor(x, self.encoder.img_size)
        mean, std = self._as_stats(PIXEL_MEAN, PIXEL_STD, device=x.device, dtype=x.dtype, is_3d=False)
        return (x - mean) / std, input_shape

    def encode(self, x: torch.Tensor):
        """Preprocess the input and run the image encoder on all slices, see `HybridUNETR.encode`.

        The image for the decoder gets zero padding, as in the inference
        (`micro_sam.v2.batched_inference._PredictionTarget.decode`).
        """
        features, input_shape = super().encode(x)
        # Not in place: the backward pass of the encoder needs its input.
        image = features["image"].clone()
        image[..., input_shape[-2]:, :] = 0
        image[..., input_shape[-1]:] = 0
        features["image"] = image
        return features, input_shape

    def decoder_parameters(self) -> List[nn.Parameter]:
        """The parameters of the decoder, without the image encoder."""
        return list(self.decoder.parameters())

    def decoder_state(self) -> Dict[str, torch.Tensor]:
        """The state of the decoder, with the prefix 'decoder.' of the full model state."""
        return {DECODER_PREFIX + key: value for key, value in self.decoder.state_dict().items()}

    def load_decoder_state(self, state: Dict[str, torch.Tensor]) -> None:
        """Load the state of the decoder.

        Args:
            state: The decoder state, as returned by `decoder_state`. Other entries are not allowed.
        """
        unexpected = [key for key in state if not key.startswith(DECODER_PREFIX)]
        if unexpected:
            raise RuntimeError(f"The decoder state contains entries that do not belong to the decoder: {unexpected}.")
        self.decoder.load_state_dict({key[len(DECODER_PREFIX):]: value for key, value in state.items()})

    def decoder_checkpoint(self) -> dict:
        """The checkpoint entries of the decoder, see `micro_sam.v2.models.segmentation_decoder.read_decoder_entries`.

        `micro_sam.v2.instance_segmentation.get_decoder` rebuilds the decoder for instance segmentation from them.
        """
        return {
            "decoder_state": self.decoder_state(),
            "decoder_config": self.decoder_config,
            "encoder_model_type": self.model_type,
            "decoder_task": "semantic" if self.semantic else "instance",
        }
