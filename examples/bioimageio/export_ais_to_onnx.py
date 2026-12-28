"""Export the automatic instance segmentation (AIS) of a micro-sam2 model to ONNX and run it with ONNX Runtime.

The ONNX model holds the image encoder and the segmentation decoder. It does not hold the watershed,
which runs on the prediction of the ONNX model. Images and volumes need separate ONNX models.
The example needs the packages 'onnx' and 'onnxruntime'.
"""

import numpy as np
import onnxruntime
import imageio.v3 as imageio

import torch
import torch.nn.functional as F

from micro_sam.v2.normalization import normalize_raw, to_image
from micro_sam.v2.transforms.resize import get_preprocess_shape
from micro_sam.v2.postprocessing import flow_instance_segmentation
from micro_sam.v2.bioimageio.onnx_export import export_ais_to_onnx
from micro_sam.v2.util import clamp_z_blocking, default_norm_percentiles
from micro_sam.sample_data import fetch_livecell_example_data, fetch_nucleus_3d_example_data


MODEL_TYPE = "hvit_t_cells"


def run_onnx(session, image):
    """Resize the normalized image or Z block with shape (N, 3, Y, X) and predict it with the ONNX model."""
    original_size = image.shape[-2:]
    # The image encoder expects images with a longest side of 1024 pixels.
    shape = get_preprocess_shape(*original_size, 1024)
    resized = F.interpolate(torch.from_numpy(image), shape, mode="bilinear", align_corners=False, antialias=True)
    inputs = {"image": resized.numpy(), "original_size": np.array(original_size, dtype="int64")}
    return session.run(["prediction"], inputs)[0][0]


def segment_image(image, onnx_path):
    """Segment a 2D image with the ONNX model for images."""
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    normalized = to_image(image, default_norm_percentiles(MODEL_TYPE)).astype("float32") / 255
    prediction = run_onnx(session, normalized.transpose(2, 0, 1)[None])
    # For the EM models, use 'multicut_segmentation'.
    return flow_instance_segmentation(prediction, model_type=MODEL_TYPE)


def segment_volume(volume, onnx_path, z_block=4, z_halo=2):
    """Segment a volume with the ONNX model for volumes, in Z blocks that overlap by the halo.

    The defaults save memory. PyTorch uses a Z block of 10 slices if the memory is large enough.
    """
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    lower, upper = default_norm_percentiles(MODEL_TYPE)
    normalized = normalize_raw(volume, lower_percentile=lower, upper_percentile=upper)
    normalized = np.repeat(normalized[:, None], 3, axis=1)

    n_slices = len(volume)
    z_block, z_halo = clamp_z_blocking(n_slices, z_block, z_halo)
    prediction = np.zeros((5, *volume.shape), dtype="float32")
    for begin in range(0, n_slices, z_block):
        end = min(begin + z_block, n_slices)
        context_begin, context_end = max(0, begin - z_halo), min(n_slices, end + z_halo)
        block = run_onnx(session, normalized[context_begin:context_end])
        prediction[:, begin:end] = block[:, begin - context_begin:end - context_begin]
    return flow_instance_segmentation(prediction, model_type=MODEL_TYPE)


def export_and_segment_image():
    """Export the model for images and segment an image of the LIVECell dataset."""
    onnx_path = f"./{MODEL_TYPE}_ais_2d.onnx"
    export_ais_to_onnx(MODEL_TYPE, onnx_path, ndim=2)
    segmentation = segment_image(imageio.imread(fetch_livecell_example_data("./data")), onnx_path)
    print(f"Found {len(np.unique(segmentation[segmentation != 0]))} objects in the image.")
    imageio.imwrite("./segmentation_2d.tif", segmentation)


def export_and_segment_volume():
    """Export the model for volumes and segment a crop of a volume with nuclei."""
    onnx_path = f"./{MODEL_TYPE}_ais_3d.onnx"
    export_ais_to_onnx(MODEL_TYPE, onnx_path, ndim=3)
    volume = imageio.imread(fetch_nucleus_3d_example_data("./data"))[:10, 300:556, 300:812]
    segmentation = segment_volume(volume, onnx_path)
    print(f"Found {len(np.unique(segmentation[segmentation != 0]))} objects in the volume.")
    imageio.imwrite("./segmentation_3d.tif", segmentation)


def main():
    export_and_segment_image()
    export_and_segment_volume()


if __name__ == "__main__":
    main()
