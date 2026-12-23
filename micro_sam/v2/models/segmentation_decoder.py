"""The Hiera-U segmentation decoder for automatic instance segmentation with SAM2."""

import os
import warnings
from typing import Optional, Sequence, Tuple, Union

import torch

from micro_sam.v2.util import DECODER_OUTPUT_CHANNELS, strip_wrapper_prefixes

# The entries of a checkpoint that hold a Hiera-U decoder. 'decoder_task' is 'instance' or 'semantic'.
DECODER_CHECKPOINT_KEYS = ("decoder_state", "decoder_config", "encoder_model_type", "decoder_task")


class CustomActivation(torch.nn.Module):
    """Apply sigmoid to foreground and optional auxiliary channels, and tanh to distances."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # In bfloat16 the sigmoid saturates to exactly one from a logit of 6.5, which zeroes the loss gradient.
        x = x.float()
        return torch.cat([torch.sigmoid(x[:, :1]), torch.tanh(x[:, 1:4]), torch.sigmoid(x[:, 4:])], dim=1)


def read_decoder_entries(state: dict, source: Union[str, os.PathLike]) -> Optional[dict]:
    """Read the entries of a Hiera-U decoder from a loaded checkpoint.

    Args:
        state: The content of the checkpoint.
        source: The name of the checkpoint for the error message.

    Returns:
        The entries in `DECODER_CHECKPOINT_KEYS`, or None if the checkpoint holds no decoder.
        A decoder without 'decoder_task' is a decoder for instance segmentation.

    Raises:
        ValueError: If the checkpoint holds a UNETR decoder, from before the Hiera-U decoder.
    """
    if "decoder_config" in state:
        entries = {key: state[key] for key in DECODER_CHECKPOINT_KEYS[:3]}
        entries["decoder_task"] = state.get("decoder_task", "instance")
        return entries

    weights = state.get("model_state", state)
    has_unetr_weights = isinstance(weights, dict) and "out_conv.weight" in strip_wrapper_prefixes(weights)
    if "decoder_state" in state or "unetr_state" in state or has_unetr_weights:
        raise ValueError(
            f"'{source}' holds a UNETR decoder. SAM2 no longer supports UNETR decoders. "
            "Supply a checkpoint with a Hiera-U decoder."
        )
    return None


class SegmentationDecoder(torch.nn.Module):
    """The Hiera-U decoder that predicts foreground, directed distances and boundaries.

    The decoder holds no image encoder. It decodes the features of the SAM2 image encoder before the
    projections of the SAM2 mask decoder, see `decode`.

    Args:
        model_type: The name of the SAM2 model that supplies the features.
        encoder_model_type: The name of the SAM2 model that the decoder was trained with.
        decoder_config: The arguments of the decoder, see `torch_em.model.hybrid_unetr.HybridUNETR.decoder_config`.
    """

    def __init__(self, model_type: str, encoder_model_type: str, decoder_config: dict):
        from torch_em.model.hybrid_unetr import HYBRID_DECODERS

        super().__init__()
        if model_type[:6] != encoder_model_type[:6]:
            raise ValueError(f"Decoder backbone mismatch for {model_type}. Expected {encoder_model_type}.")
        if model_type != encoder_model_type:
            warnings.warn(f"Using {model_type} with a decoder trained for {encoder_model_type}.", stacklevel=2)
        if decoder_config["decoder"] != "hiera_u" or decoder_config["out_channels"] != DECODER_OUTPUT_CHANNELS:
            raise ValueError(f"Expected a five-channel Hiera-U decoder. Got {decoder_config}.")
        self.model_type = model_type
        self.encoder_model_type = encoder_model_type
        self.decoder_config = decoder_config
        self.decoder = HYBRID_DECODERS["hiera_u"](
            out_channels=decoder_config["out_channels"], **(decoder_config.get("decoder_kwargs") or {})
        )
        self.final_activation = CustomActivation()

    def decode(
        self,
        levels: Sequence[torch.Tensor],
        image: torch.Tensor,
        n_z: int,
        input_size: Tuple[int, int],
        original_size: Tuple[int, ...],
    ) -> torch.Tensor:
        """Run the decoder on the features of the SAM2 image encoder.

        Args:
            levels: The 'backbone_fpn' output of the image encoder at stride 4, 8 and 16,
                each with shape (B * Z, 256, h, w).
            image: The preprocessed image that the encoder received, with shape (B * Z, 3, H, W).
            n_z: The number of slices Z.
            input_size: The shape (Y, X) of the resized slices before the padding.
            original_size: The shape of the input, (Y, X) for an image or (Z, Y, X) for a volume.

        Returns:
            The prediction with shape (B, 5, Y, X) for an image or (B, 5, Z, Y, X) for a volume.
        """
        from torch_em.model.hybrid_unetr import decode_features

        return decode_features(
            self.decoder, levels, image, n_z, tuple(input_size), tuple(original_size), self.final_activation,
        )
