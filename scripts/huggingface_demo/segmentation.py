"""The model code of the demo: automatic (AIS) and interactive segmentation of a volume with micro-sam2."""

import os
from unittest import mock
from functools import lru_cache

import numpy as np
import imageio.v3 as imageio

from skimage.draw import disk
from skimage.segmentation import find_boundaries

from micro_sam.util import get_cache_directory, get_device
from micro_sam.sample_data import fetch_3d_example_data, fetch_nucleus_3d_example_data

from micro_sam.v2.normalization import normalize_raw
from micro_sam.v2.util import get_sam2_model, precompute_image_embeddings
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
from micro_sam.v2.instance_segmentation import get_decoder, get_instance_segmentation_generator


MODELS = {
    "Cells and nuclei (large, most accurate)": "hvit_l_cells",
    "Cells and nuclei (tiny, fastest)": "hvit_t_cells",
    "Mitochondria in EM": "hvit_s_em_mito",
    "Nuclei in EM": "hvit_s_em_nuclei",
}

# The function that downloads the volume, the part of it that the demo shows and the model for it.
EXAMPLES = {
    "Nuclei (fluorescence)": (fetch_nucleus_3d_example_data, np.s_[:, 400:912, 400:912], "hvit_l_cells"),
    "Mitochondria (EM)": (fetch_3d_example_data, np.s_[:32, :512, :512], "hvit_s_em_mito"),
}

# Volumes are not tiled up to this in-plane size, see 'micro_sam.v2.util.DEFAULT_TILING_THRESHOLD'.
MAX_SHAPE = (64, 768, 768)

# The number of empty slices that stop the propagation, as in the annotation tool.
EARLY_STOP_PATIENCE = 2

OBJECT_COLOR = np.array([255, 220, 0], dtype="float32")
PROMPT_COLORS = {1: (0, 220, 0), 0: (230, 0, 0)}


@lru_cache(maxsize=None)
def load_model(model_type):
    """Load the predictor and the AIS segmenter, which share the image encoder."""
    device = get_device()
    if device == "cuda":
        # SAM2 creates tensors on the GPU while it builds a model. ZeroGPU has no GPU yet when the demo starts.
        with mock.patch("torch.cuda.is_available", return_value=False):
            predictor = get_sam2_model(model_type, device="cpu", input_type="videos")
        predictor.to(device)
    else:
        predictor = get_sam2_model(model_type, device=device, input_type="videos")
    decoder = get_decoder(model_type, device=device)
    segmenter = get_instance_segmentation_generator(
        model=predictor, decoder=decoder, segmentation_mode="ais", device=device, ndim=3
    )
    return predictor, segmenter


def load_example(name):
    """Load an example volume and the model type for it."""
    fetch, crop, model_type = EXAMPLES[name]
    volume = imageio.imread(fetch(os.path.join(get_cache_directory(), "sample_data")))
    return volume[crop], model_type


def load_volume(path):
    """Load an uploaded volume and crop it to the maximal shape.

    Args:
        path: The path to a tif file with a single channel volume.

    Returns:
        The volume with shape (Z, Y, X).
        The shape of the full volume.
    """
    volume = np.squeeze(imageio.imread(path))
    if volume.ndim != 3 or volume.shape[-1] in (3, 4):
        raise ValueError(f"The demo needs a volume (Z, Y, X) with a single channel, got the shape {volume.shape}.")
    full_shape = volume.shape
    starts = [max(0, (size - limit) // 2) for size, limit in zip(full_shape, MAX_SHAPE)]
    crop = tuple(slice(start, start + limit) for start, limit in zip(starts, MAX_SHAPE))
    return volume[crop], full_shape


def segment_automatic(volume, model_type):
    """Segment all objects in the volume with AIS."""
    predictor, segmenter = load_model(model_type)
    return automatic_instance_segmentation(predictor, segmenter, volume, ndim=3, batch_size=None, verbose=False)


def get_interactive_segmenter(volume, model_type, embedding_path):
    """Get the segmenter for prompts. The first call for a volume writes the embeddings to 'embedding_path'."""
    predictor, _ = load_model(model_type)
    embeddings = precompute_image_embeddings(
        predictor, volume, save_path=embedding_path, lazy_loading=True, ndim=3, verbose=False
    )
    return PromptableSegmentation3D(predictor, volume, embeddings, device=get_device())


def segment_slice(volume, model_type, embedding_path, z, prompts):
    """Segment the object in one slice.

    Args:
        volume: The volume with shape (Z, Y, X).
        model_type: The name of the model.
        embedding_path: The path to the zarr for the embeddings.
        z: The slice.
        prompts: The point prompts, a list of (z, y, x, label). The label is 1 (positive) or 0 (negative).

    Returns:
        The boolean mask of the slice, or None if the slice has no positive prompt.
    """
    in_slice = np.array([prompt[1:] for prompt in prompts if prompt[0] == z]).reshape(-1, 3)
    points, labels = in_slice[:, :2], in_slice[:, 2]
    if not np.any(labels == 1):
        return None
    segmenter = get_interactive_segmenter(volume, model_type, embedding_path)
    # This function takes the points in (x, y) order.
    mask = segmenter.segment_slice(frame_idx=z, points=points[:, ::-1].copy(), labels=labels)
    return mask.astype(bool)


def segment_object(volume, model_type, embedding_path, prompts):
    """Propagate the prompts of one object through the volume. Returns the boolean mask of the volume."""
    segmenter = get_interactive_segmenter(volume, model_type, embedding_path)
    prompts = np.array(prompts)
    segmenter.add_point_prompts(frame_ids=prompts[:, 0], points=prompts[:, 1:3], point_labels=prompts[:, 3])
    return segmenter.predict(early_stop_patience=EARLY_STOP_PATIENCE) == 1


def to_display(volume):
    """Normalize the volume to uint8 for the display."""
    return normalize_raw(volume, output_dtype="uint8", lower_percentile=0.5, upper_percentile=99.5)


def get_colors(ids):
    """Get a fixed color per object id."""
    hues = (ids[..., None] * 0.618034 + np.array([0.0, 1 / 3, 2 / 3])) % 1
    return 255 * (0.35 + 0.65 * np.abs(2 * hues - 1))


def render_slice(display, z, segmentation=None, object_mask=None, prompts=()):
    """Draw the segmentation, the current object and its prompts on a slice.

    Args:
        display: The volume from `to_display`.
        z: The slice.
        segmentation: The label volume.
        object_mask: The boolean mask volume of the current object.
        prompts: The point prompts of the current object, see `segment_slice`.

    Returns:
        The RGB image in uint8.
    """
    image = np.repeat(display[z][..., None], 3, axis=-1).astype("float32")

    if segmentation is not None:
        labels = segmentation[z]
        colors = get_colors(labels)
        foreground, boundaries = labels > 0, find_boundaries(labels, mode="inner")
        image[foreground] = 0.65 * image[foreground] + 0.35 * colors[foreground]
        image[boundaries] = colors[boundaries]

    if object_mask is not None:
        mask = object_mask[z]
        image[mask] = 0.5 * image[mask] + 0.5 * OBJECT_COLOR
        image[find_boundaries(mask, mode="inner")] = OBJECT_COLOR

    radius = max(3, max(display.shape[1:]) // 120)
    for prompt_z, y, x, label in prompts:
        if prompt_z == z:
            image[disk((y, x), radius + 2, shape=image.shape[:2])] = 255
            image[disk((y, x), radius, shape=image.shape[:2])] = PROMPT_COLORS[label]

    return image.astype("uint8")
