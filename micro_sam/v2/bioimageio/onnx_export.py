"""Export the automatic instance segmentation (AIS) of micro-sam2 models to ONNX.

The ONNX model holds the image encoder and the segmentation decoder. ONNX has no operators for the
post-processing (flow following and seeded watershed, or multicut). It runs on the output of the ONNX model.
"""
import os
import warnings
from typing import Optional, Union

import torch
import torch.nn.functional as F

from ..util import get_sam2_model
from ..instance_segmentation import get_decoder
from ..models.segmentation_decoder import SegmentationDecoder


# The decoder crops its input to multiples of this stride, see `torch_em.model.hybrid_unetr.decode_features`.
DECODER_STRIDE = 32


class AISOnnxModel(torch.nn.Module):
    """The image encoder and the segmentation decoder of a micro-sam2 model.

    The model for 2D processes one image. The model for 3D processes one Z block of a volume.
    The module gives the same prediction as `micro_sam.v2.instance_segmentation.InstanceSegmentationWithDecoder`.

    Args:
        model: The SAM2 model.
        decoder: The segmentation decoder.
        ndim: The number of spatial dimensions, 2 or 3.
    """
    def __init__(self, model: torch.nn.Module, decoder: SegmentationDecoder, ndim: int = 2) -> None:
        super().__init__()
        if ndim not in (2, 3):
            raise ValueError(f"The number of dimensions must be 2 or 3, got {ndim}.")
        self.ndim = ndim
        self.image_encoder = model.image_encoder
        self.decoder = decoder.decoder
        self.final_activation = decoder.final_activation
        self.image_size = int(model.image_size)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, image: torch.Tensor, original_size: torch.Tensor) -> torch.Tensor:
        """Predict the foreground, the distances to the object centers and the boundaries.

        Args:
            image: The image with shape (1, 3, H, W), or the Z block with shape (Z, 3, H, W) and at least two slices.
                The values are in [0, 1]. The length of the longest side is `image_size`,
                see `micro_sam.v2.transforms.resize.get_preprocess_shape`.
            original_size: The shape (Y, X) of the image or the slices before the resize, with shape (2,).

        Returns:
            The prediction with shape (1, 5, Y, X) or (1, 5, Z, Y, X).
            The channels are the foreground, the distances (z, y, x) and the boundaries.
        """
        n_z = 1 if self.ndim == 2 else image.shape[0]
        height, width = image.shape[-2:]
        size = self.image_size
        padded = F.pad(image, (0, size - width, 0, size - height))
        # The constant shape removes the dynamic shapes from the graph of the encoder.
        padded = ((padded - self.mean) / self.std).reshape(1 if self.ndim == 2 else -1, 3, size, size)
        levels = self.image_encoder(padded)["backbone_fpn"]

        grid_h = (height + DECODER_STRIDE - 1) // DECODER_STRIDE
        grid_w = (width + DECODER_STRIDE - 1) // DECODER_STRIDE
        levels = [
            level[..., :grid_h * (DECODER_STRIDE // stride), :grid_w * (DECODER_STRIDE // stride)]
            for level, stride in zip(levels, (4, 8, 16))
        ]
        # As in the training, the encoder normalizes the padding and the decoder pads with zeros.
        stem_input = F.pad(
            (image - self.mean) / self.std, (0, grid_w * DECODER_STRIDE - width, 0, grid_h * DECODER_STRIDE - height)
        )
        prediction = self.final_activation(self.decoder(levels, stem_input, n_z)[..., :height, :width])
        output_size = (original_size[0], original_size[1])
        prediction = F.interpolate(prediction, output_size, mode="bilinear", align_corners=False)
        return prediction if self.ndim == 2 else prediction.transpose(0, 1)[None]


def export_ais_to_onnx(
    model_type: str,
    output_path: Union[str, os.PathLike],
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    decoder_path: Optional[Union[str, os.PathLike]] = None,
    opset: int = 17,
    ndim: int = 2,
) -> None:
    """Export the image encoder and the segmentation decoder of a micro-sam2 model to one ONNX file.

    The ONNX model has the inputs 'image' and 'original_size' and the output 'prediction', see `AISOnnxModel`.
    With `ndim=2` it processes one image or tile per call. With `ndim=3` it processes one Z block per call.
    The script 'examples/bioimageio/export_ais_to_onnx.py' shows the pre-processing, the Z blocks and
    the post-processing.

    Args:
        model_type: The name of the model, for example 'hvit_t_cells'.
        output_path: The path of the exported ONNX file.
        checkpoint_path: The checkpoint of your own model. By default the function exports the registered model.
        decoder_path: The checkpoint of the decoder. By default the function reads the decoder from
            `checkpoint_path`. Without a `checkpoint_path` it uses the registered decoder.
        opset: The ONNX opset version.
        ndim: The number of spatial dimensions, 2 for images or 3 for volumes.
    """
    model = get_sam2_model(model_type, device="cpu", checkpoint_path=checkpoint_path)
    decoder = get_decoder(
        model.model_type, checkpoint=checkpoint_path if decoder_path is None else decoder_path, device="cpu"
    )
    onnx_model = AISOnnxModel(model, decoder, ndim).eval()

    # The image is not square, so that the graph contains the crop of the padding.
    size = onnx_model.image_size
    inputs = (torch.rand(1 if ndim == 2 else 2, 3, size - 250, size), torch.tensor([400, 531], dtype=torch.int64))
    if ndim == 2:
        image_axes, output_axes = {}, {2: "original_height", 3: "original_width"}
    else:
        image_axes, output_axes = {0: "depth"}, {2: "depth", 3: "original_height", 4: "original_width"}
    with warnings.catch_warnings(), torch.no_grad():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            onnx_model, inputs, output_path, opset_version=opset, dynamo=False,
            input_names=["image", "original_size"], output_names=["prediction"],
            dynamic_axes={"image": {**image_axes, 2: "height", 3: "width"}, "prediction": output_axes},
        )
