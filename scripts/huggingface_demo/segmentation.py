"""The model code of the demo: segmentation, tracking and classification with micro-sam2."""

import os
from unittest import mock
from functools import lru_cache

import numpy as np
import imageio.v3 as imageio

from filelock import FileLock
from skimage.draw import disk, rectangle_perimeter
from skimage.measure import label
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries
from sklearn.ensemble import RandomForestClassifier

from micro_sam.util import get_cache_directory, get_device, get_model_cache_directory, load_image_data
from micro_sam.object_classification import compute_object_features, project_prediction_to_segmentation
from micro_sam.sample_data import (
    fetch_3d_example_data, fetch_nucleus_3d_example_data, fetch_tracking_example_data
)
from micro_sam.pixel_classification import (
    accumulate_pixel_labels, compute_pixel_features, predict_pixel_classifier, train_pixel_classifier
)

from micro_sam.v2.normalization import normalize_raw
from micro_sam.v2.util import DECODER_OUTPUT_CHANNELS, get_sam2_model, precompute_image_embeddings
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D
from micro_sam.v2.automatic_segmentation import automatic_tracking, segment_from_prediction
from micro_sam.v2.instance_segmentation import get_decoder, get_instance_segmentation_generator


MODELS = {
    "Cells and Nuclei (Large, Most Accurate)": "hvit_l_cells",
    "Cells and Nuclei (Tiny, Fastest)": "hvit_t_cells",
    "Mitochondria in EM": "hvit_s_em_mito",
    "Nuclei in EM": "hvit_s_em_nuclei",
}

# The function that downloads the data, the part of it that the demo shows and the model for it.
VOLUMES = {
    "Nuclei (Fluorescence)": (fetch_nucleus_3d_example_data, np.s_[:, 400:912, 400:912], "hvit_l_cells"),
    "Mitochondria (EM)": (fetch_3d_example_data, np.s_[:32, :512, :512], "hvit_s_em_mito"),
}
TIMESERIES = {"HeLa Cells (DIC)": (fetch_tracking_example_data, np.s_[:20], "hvit_l_cells")}
EXAMPLES = {**VOLUMES, **TIMESERIES}

# Volumes are not tiled up to this in-plane size, see 'micro_sam.v2.util.DEFAULT_TILING_THRESHOLD'.
MAX_SHAPE = (64, 768, 768)

# The number of empty slices that stop the propagation, as in the annotation tool.
EARLY_STOP_PATIENCE = 2

# The sampling of points from scribbles, as in the annotation tool. The spacing is for images with 1024 pixels.
SCRIBBLE_SPACING, MAX_SCRIBBLE_POINTS = 32, 64

# The size of the feature grid for the pixel classification. The default of 256 needs 4x more memory.
FEATURE_GRID_SIZE = 128

# The colors of the classes 1, 2 and 3. They are easy to distinguish for people with color blindness.
CLASS_COLORS = [(230, 159, 0), (86, 180, 233), (204, 121, 167)]

OBJECT_COLOR = np.array([255, 220, 0], dtype="float32")
PROMPT_COLORS = {1: (0, 220, 0), 0: (230, 0, 0)}


@lru_cache(maxsize=None)
def load_model(model_type):
    """Load the predictor, the decoder and the AIS segmenter."""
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
    return predictor, decoder, segmenter


def download_tracking_model():
    """Download the Trackastra model that `track_automatic` uses."""
    from trackastra.model import Trackastra
    Trackastra.from_pretrained("general_2d", device="cpu", download_dir=get_model_cache_directory("trackastra"))


def load_example(name):
    """Load an example volume or timeseries and the model type for it."""
    fetch, crop, model_type = EXAMPLES[name]
    path = fetch(os.path.join(get_cache_directory(), "sample_data"))
    data = load_image_data(path, "*.tif") if os.path.isdir(path) else imageio.imread(path)
    return data[crop], model_type


def load_volume(path):
    """Load an uploaded volume or timeseries and crop it to the maximal shape.

    Args:
        path: The path to a tif file with a single channel.

    Returns:
        The data with shape (Z, Y, X) or (T, Y, X).
        The shape of the full data.
    """
    volume = np.squeeze(imageio.imread(path))
    if volume.ndim != 3 or volume.shape[-1] in (3, 4):
        raise ValueError(f"The demo needs 3D data with a single channel, got the shape {volume.shape}.")
    full_shape = volume.shape
    starts = [max(0, (size - limit) // 2) for size, limit in zip(full_shape, MAX_SHAPE)]
    crop = tuple(slice(start, start + limit) for start, limit in zip(starts, MAX_SHAPE))
    return volume[crop], full_shape


def segment_automatic(volume, model_type, embedding_path):
    """Segment all objects in the volume with AIS. This also writes the embeddings for the prompts."""
    predictor, decoder, segmenter = load_model(model_type)
    prediction = np.zeros((DECODER_OUTPUT_CHANNELS, *volume.shape), dtype="float32")
    with FileLock(f"{embedding_path}.lock"):
        precompute_image_embeddings(
            predictor, volume, save_path=embedding_path, lazy_loading=True, ndim=3, verbose=False,
            decoder=decoder, prediction=prediction
        )
    return segment_from_prediction(segmenter, prediction, mode="sparse", verbose=False)


def track_automatic(timeseries, model_type):
    """Segment all objects in each frame with AIS and link them with Trackastra. Returns the tracks and lineages."""
    predictor, _, segmenter = load_model(model_type)
    return automatic_tracking(predictor, segmenter, timeseries, device=get_device(), verbose=False)


def get_embeddings(volume, model_type, embedding_path):
    """Get the image embeddings. The first call for a volume writes them to 'embedding_path'."""
    predictor, _, _ = load_model(model_type)
    # The user can start two steps at the same time. The second one waits for the embeddings of the first one.
    with FileLock(f"{embedding_path}.lock"):
        return precompute_image_embeddings(
            predictor, volume, save_path=embedding_path, lazy_loading=True, ndim=3, verbose=False
        )


def get_interactive_segmenter(volume, model_type, embedding_path):
    """Get the segmenter for prompts."""
    predictor, _, _ = load_model(model_type)
    embeddings = get_embeddings(volume, model_type, embedding_path)
    return PromptableSegmentation3D(predictor, volume, embeddings, device=get_device())


def segment_slice(volume, model_type, embedding_path, z, prompts, boxes):
    """Segment the object in one slice.

    Args:
        volume: The volume with shape (Z, Y, X).
        model_type: The name of the model.
        embedding_path: The path to the zarr for the embeddings.
        z: The slice.
        prompts: The point prompts, a list of (z, y, x, label). The label is 1 (positive) or 0 (negative).
        boxes: The box prompts, a dictionary that maps a slice to its box (y0, x0, y1, x1).

    Returns:
        The boolean mask of the slice, or None if the slice has no box and no positive point.
    """
    in_slice = np.array([prompt[1:] for prompt in prompts if prompt[0] == z]).reshape(-1, 3)
    points, labels = in_slice[:, :2], in_slice[:, 2]
    if z not in boxes and not np.any(labels == 1):
        return None
    segmenter = get_interactive_segmenter(volume, model_type, embedding_path)
    # This function takes the points and boxes in (x, y) order.
    slice_boxes = [np.array(boxes[z])[[1, 0, 3, 2]]] if z in boxes else None
    mask = segmenter.segment_slice(frame_idx=z, points=points[:, ::-1].copy(), labels=labels, boxes=slice_boxes)
    return mask.astype(bool)


def segment_object(volume, model_type, embedding_path, prompts, boxes, is_tracking=False):
    """Propagate the prompts of one object through the data. Returns the boolean mask of the data.

    Tracking only goes forward in time, as in the annotation tool.
    """
    segmenter = get_interactive_segmenter(volume, model_type, embedding_path)
    prompts = np.array(prompts, dtype="int64").reshape(-1, 4)
    segmenter.add_box_prompts(frame_ids=list(boxes), boxes=list(boxes.values()))
    segmenter.add_point_prompts(frame_ids=prompts[:, 0], points=prompts[:, 1:3], point_labels=prompts[:, 3])
    z_range = (int(min([*prompts[:, 0], *boxes])), len(volume) - 1) if is_tracking else None
    return segmenter.predict(early_stop_patience=EARLY_STOP_PATIENCE, z_range=z_range) == 1


def get_pixel_features(volume, model_type, embedding_path, feature_path):
    """Compute the features for the pixel classification and write them to 'feature_path'. Returns the grid shape."""
    embeddings = get_embeddings(volume, model_type, embedding_path)
    features, grid_shape = compute_pixel_features(
        embeddings, volume.shape, grid_size=FEATURE_GRID_SIZE, verbose=False
    )
    np.save(feature_path, features)
    return grid_shape


def classify_pixels(feature_path, grid_shape, annotations):
    """Train a random forest on the annotated pixels. Returns the class of each pixel."""
    features = np.load(feature_path)
    classifier = train_pixel_classifier(features, accumulate_pixel_labels(annotations, grid_shape))
    return predict_pixel_classifier(classifier, features, grid_shape, annotations.shape).astype("uint8")


def get_object_features(volume, model_type, embedding_path, segmentation):
    """Compute the features for the object classification. Returns the object ids and their features."""
    embeddings = get_embeddings(volume, model_type, embedding_path)
    return compute_object_features(embeddings, segmentation, verbose=False)


def classify_objects(segmentation, object_ids, features, object_classes):
    """Train a random forest on the annotated objects. Returns the class of each pixel.

    Args:
        segmentation: The label volume.
        object_ids: The object ids from `get_object_features`.
        features: The features from `get_object_features`.
        object_classes: The annotations, a dictionary that maps object ids to classes.

    Returns:
        The class of each pixel, 0 is the background.
    """
    labels = np.array([object_classes.get(int(object_id), 0) for object_id in object_ids])
    classifier = RandomForestClassifier(random_state=0).fit(features[labels > 0], labels[labels > 0])
    # The objects with an annotation keep their class.
    prediction = np.where(labels > 0, labels, classifier.predict(features))
    return project_prediction_to_segmentation(segmentation, prediction, object_ids).astype("uint8")


def sample_points(mask):
    """Sample points on the center lines of the scribbles, as far from each other as possible."""
    strokes, n_strokes = label(skeletonize(mask), connectivity=2, return_num=True)
    spacing = SCRIBBLE_SPACING * max(mask.shape) / 1024
    points = []
    for stroke_id in range(1, n_strokes + 1):
        candidates = np.argwhere(strokes == stroke_id)
        n_points = int(np.clip(len(candidates) / spacing, 1, max(1, MAX_SCRIBBLE_POINTS // n_strokes)))
        center = candidates.mean(axis=0)
        selected = [candidates[np.argmin(np.linalg.norm(candidates - center, axis=1))]]
        distances = np.full(len(candidates), np.inf)
        while len(selected) < n_points:
            distances = np.minimum(distances, np.linalg.norm(candidates - selected[-1], axis=1))
            selected.append(candidates[np.argmax(distances)])
        points.extend(selected)
    return np.array(points).reshape(-1, 2)


def scribbles_to_prompts(layers, z, shape):
    """Convert the layers of the drawing canvas to point prompts.

    Args:
        layers: The RGBA images with the scribbles. Green is positive and red is negative.
        z: The slice of the scribbles.
        shape: The shape of the slice.

    Returns:
        The point prompts, see `segment_slice`.
    """
    prompts = []
    for layer in layers:
        layer = np.asarray(layer).astype("int32")
        scale = np.array(shape) / layer.shape[:2]
        is_drawn, is_positive = layer[..., 3] > 127, layer[..., 1] > layer[..., 0]
        for prompt_label, mask in ((1, is_drawn & is_positive), (0, is_drawn & ~is_positive)):
            prompts.extend((z, int(y), int(x), prompt_label) for y, x in sample_points(mask) * scale)
    return prompts


def scribbles_to_classes(layers, shape):
    """Convert the layers of the drawing canvas to a label image with the class of each annotated pixel."""
    annotations = np.zeros(shape, dtype="uint8")
    for layer in layers:
        layer = np.asarray(layer).astype("int32")
        distances = [np.abs(layer[..., :3] - np.array(color)).sum(axis=-1) for color in CLASS_COLORS]
        classes = np.where(layer[..., 3] > 127, np.argmin(distances, axis=0) + 1, 0).astype("uint8")
        # The canvas can have another size than the slice.
        ys, xs = np.nonzero(classes)
        rows, columns = ys * shape[0] // classes.shape[0], xs * shape[1] // classes.shape[1]
        annotations[rows, columns] = classes[ys, xs]
    return annotations


def to_display(volume):
    """Normalize the volume to uint8 for the display."""
    return normalize_raw(volume, output_dtype="uint8", lower_percentile=0.5, upper_percentile=99.5)


def get_colors(ids):
    """Get a fixed color per object id."""
    hues = (ids[..., None] * 0.618034 + np.array([0.0, 1 / 3, 2 / 3])) % 1
    return 255 * (0.35 + 0.65 * np.abs(2 * hues - 1))


def draw_labels(image, labels, colors, alpha):
    """Draw a label image with its boundaries on the image."""
    foreground, boundaries = labels > 0, find_boundaries(labels, mode="inner")
    image[foreground] = (1 - alpha) * image[foreground] + alpha * colors[foreground]
    image[boundaries] = colors[boundaries]


def get_class_colors(classes):
    return np.array([(0, 0, 0), *CLASS_COLORS], dtype="float32")[classes]


def to_rgb(display, z):
    return np.repeat(display[z][..., None], 3, axis=-1).astype("float32")


def render_slice(display, z, segmentation, object_mask=None, prompts=(), box=None):
    """Draw the segmentation, the current object and its prompts on a slice.

    Args:
        display: The volume from `to_display`.
        z: The slice.
        segmentation: The label volume.
        object_mask: The boolean mask volume of the current object.
        prompts: The point prompts of the current object, see `segment_slice`.
        box: The box prompt of the slice (y0, x0, y1, x1).

    Returns:
        The RGB image in uint8.
    """
    image = to_rgb(display, z)
    draw_labels(image, segmentation[z], get_colors(segmentation[z]), alpha=0.35)

    if object_mask is not None:
        mask = object_mask[z]
        image[mask] = 0.5 * image[mask] + 0.5 * OBJECT_COLOR
        image[find_boundaries(mask, mode="inner")] = OBJECT_COLOR

    if box is not None:
        for offset in range(2):
            start, end = np.array(box[:2]) + offset, np.array(box[2:]) - offset
            image[rectangle_perimeter(start, end, shape=image.shape[:2], clip=True)] = PROMPT_COLORS[1]

    radius = max(3, max(display.shape[1:]) // 120)
    for prompt_z, y, x, prompt_label in prompts:
        if prompt_z == z:
            image[disk((y, x), radius + 2, shape=image.shape[:2])] = 255
            image[disk((y, x), radius, shape=image.shape[:2])] = PROMPT_COLORS[prompt_label]

    return image.astype("uint8")


def render_pixel_classes(display, z, prediction, annotations):
    """Draw the predicted class of each pixel and the scribbles on a slice. Returns the RGB image in uint8."""
    image = to_rgb(display, z)
    if prediction is not None:
        draw_labels(image, prediction[z], get_class_colors(prediction[z]), alpha=0.35)
    is_annotated = annotations[z] > 0
    image[is_annotated] = get_class_colors(annotations[z])[is_annotated]
    return image.astype("uint8")


def render_object_classes(display, z, segmentation, prediction, object_classes):
    """Draw the outlines of the objects, their predicted classes and the annotated objects on a slice.

    The annotated objects have a stronger color and a white outline. Returns the RGB image in uint8.
    """
    image, labels = to_rgb(display, z), segmentation[z]
    boundaries = find_boundaries(labels, mode="inner")
    image[boundaries] = 160
    if prediction is not None:
        draw_labels(image, prediction[z], get_class_colors(prediction[z]), alpha=0.35)
    for object_id, class_id in object_classes.items():
        mask = labels == object_id
        image[mask] = 0.4 * image[mask] + 0.6 * np.array(CLASS_COLORS[class_id - 1])
        image[mask & boundaries] = 255
    return image.astype("uint8")
