"""The model code of the demo: segmentation, tracking and classification with micro-sam2."""

import os
from unittest import mock
from functools import lru_cache

import pooch
import numpy as np
import imageio.v3 as imageio

from filelock import FileLock
from PIL import Image, ImageDraw
from skimage.draw import disk, rectangle_perimeter
from skimage.measure import label
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries, relabel_sequential
from sklearn.ensemble import RandomForestClassifier

from micro_sam.util import get_cache_directory, get_device, get_model_cache_directory, load_image_data
from micro_sam.object_classification import compute_object_features, project_prediction_to_segmentation
from micro_sam.sample_data import (
    fetch_3d_example_data, fetch_hela_2d_example_data, fetch_livecell_example_data,
    fetch_nucleus_3d_example_data, fetch_tracking_example_data
)
from micro_sam.pixel_classification import (
    accumulate_pixel_labels, compute_pixel_features, predict_pixel_classifier, train_pixel_classifier
)

from micro_sam.v2.normalization import normalize_raw
from micro_sam.v2.util import DECODER_OUTPUT_CHANNELS, get_sam2_model, precompute_image_embeddings
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D, assign_negative_points
from micro_sam.v2.automatic_segmentation import (
    automatic_instance_segmentation, automatic_tracking, segment_from_prediction
)
from micro_sam.v2.instance_segmentation import get_decoder, get_instance_segmentation_generator


MODELS = {
    "Cells and Nuclei (Large, Most Accurate)": "hvit_l_cells",
    "Cells and Nuclei (Tiny, Fastest)": "hvit_t_cells",
    "Mitochondria in EM": "hvit_s_em_mito",
    "Nuclei in EM": "hvit_s_em_nuclei",
}

# The function that downloads the data, the part of it that the demo shows and the model for it.
IMAGES = {
    "Cells (Phase Contrast)": (fetch_livecell_example_data, np.s_[:], "hvit_l_cells"),
    "HeLa Cells": (fetch_hela_2d_example_data, np.s_[:], "hvit_l_cells"),
}
VOLUMES = {
    "Nuclei (Fluorescence)": (fetch_nucleus_3d_example_data, np.s_[:, 400:912, 400:912], "hvit_l_cells"),
    "Mitochondria (EM)": (fetch_3d_example_data, np.s_[:32, :512, :512], "hvit_s_em_mito"),
}
TIMESERIES = {"HeLa Cells (DIC)": (fetch_tracking_example_data, np.s_[:20], "hvit_l_cells")}
EXAMPLES = {**IMAGES, **VOLUMES, **TIMESERIES}

# The segmentations of the examples from the sample data, with their checksums.
LABELS_URL = "https://huggingface.co/datasets/computational-cell-analytics/micro-samples/resolve/2026.12.2"
LABELS = {
    "Cells (Phase Contrast)": (
        "light_microscopy/livecell-2d-labels.tif", "52ae1e2c908925663d4dbe063fb134e8161f0bce0091163c0da0cff0c62346a0"
    ),
    "HeLa Cells": (
        "light_microscopy/hela-2d-labels.tif", "51b97367eea3a416f108ca149d3fd7abe896f10d9320bb08e2d696286dcdb771"
    ),
    "Nuclei (Fluorescence)": (
        "light_microscopy/3d-nucleus-segmentation.tif",
        "a3de3afa4b8d4c03744f01ccf38b39516662c4b0bfc1869af3bb5c39df6f8165"
    ),
    "Mitochondria (EM)": (
        "electron_microscopy/lucchi-test-labels.tif", "739d41899dc529bf78771ff6a25dd9519887966202743603bba1f654b80abe84"
    ),
}

# Volumes are not tiled up to this in-plane size, see 'micro_sam.v2.util.DEFAULT_TILING_THRESHOLD'.
MAX_SHAPE = (64, 768, 768)

# The number of empty slices that stop the propagation, as in the annotation tool.
EARLY_STOP_PATIENCE = 2

# The sampling of points from scribbles, as in the annotation tool. The spacing is for images with 1024 pixels.
SCRIBBLE_SPACING, MAX_SCRIBBLE_POINTS = 32, 64

# The size of the feature grid for the pixel classification. The default of 256 needs 4x more memory.
FEATURE_GRID_SIZE = 128

# The colors of the micro-sam2 logo.
PURPLE, GREEN, CORAL, CREAM = (91, 76, 153), (75, 158, 128), (234, 123, 90), (251, 243, 233)
# The colors of the classes. The other colors are also different from the logo for people with color blindness.
CLASS_COLORS = [PURPLE, GREEN, CORAL, (86, 180, 233), (240, 228, 66), (204, 121, 167), (140, 60, 20)]

OBJECT_COLOR = np.array(PURPLE, dtype="float32")
# The color of the objects without a class.
UNCLASSIFIED_COLOR = np.array(CREAM)
PROMPT_COLORS = {1: GREEN, 0: CORAL}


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


@lru_cache(maxsize=None)
def load_cpu_predictor(model_type):
    """Load the predictor on the CPU. It is fast enough for a click if the image embeddings exist already."""
    with mock.patch("torch.cuda.is_available", return_value=False):
        return get_sam2_model(model_type, device="cpu", input_type="videos")


def download_tracking_model():
    """Download the Trackastra model that `track_automatic` uses."""
    from trackastra.model import Trackastra
    Trackastra.from_pretrained("general_2d", device="cpu", download_dir=get_model_cache_directory("trackastra"))


def load_example(name):
    """Load an example and the model type for it. An image has the shape (1, Y, X)."""
    fetch, crop, model_type = EXAMPLES[name]
    path = fetch(os.path.join(get_cache_directory(), "sample_data"))
    data = load_image_data(path, "*.tif") if os.path.isdir(path) else imageio.imread(path)
    return (data[None] if data.ndim == 2 else data[crop]), model_type


def load_example_segmentation(name):
    """Load the instance segmentation of an example image or volume."""
    fname, checksum = LABELS[name]
    path = pooch.retrieve(
        f"{LABELS_URL}/{fname}", known_hash=checksum, fname=os.path.basename(fname),
        path=os.path.join(get_cache_directory(), "sample_data")
    )
    labels = imageio.imread(path)
    labels = labels[None] if labels.ndim == 2 else labels[EXAMPLES[name][1]]
    # The labels of the mitochondria are binary.
    return (label(labels) if labels.max() == 1 else labels).astype("uint32")


def get_crop(shape):
    """Get the central part of the data that fits into the maximal shape."""
    starts = [max(0, (size - limit) // 2) for size, limit in zip(shape, MAX_SHAPE)]
    return tuple(slice(start, start + limit) for start, limit in zip(starts, MAX_SHAPE))


def load_volume(path, allow_image=False):
    """Load an uploaded volume or timeseries and crop it to the maximal shape.

    Args:
        path: The path to a tif file with a single channel.
        allow_image: Whether the file can also be an image (Y, X).

    Returns:
        The data with shape (Z, Y, X) or (T, Y, X). An image has the shape (1, Y, X).
        The shape of the full data.
    """
    volume = np.squeeze(imageio.imread(path))
    has_channels = volume.ndim > 2 and volume.shape[-1] in (3, 4)
    if has_channels or volume.ndim not in ((2, 3) if allow_image else (3,)):
        n_axes = "2 or 3" if allow_image else "3"
        raise ValueError(f"It needs {n_axes} axes and a single channel, but it has the shape {volume.shape}.")
    volume = volume[None] if volume.ndim == 2 else volume
    return volume[get_crop(volume.shape)], volume.shape


def load_segmentation(path, full_shape):
    """Load the instance segmentation of an uploaded image or volume and crop it in the same way.

    Args:
        path: The path to a tif file with one id per object. The background is 0.
        full_shape: The shape of the full data, see `load_volume`.

    Returns:
        The segmentation with the consecutive object ids 1, 2, ...
    """
    labels = np.squeeze(imageio.imread(path))
    labels = labels[None] if labels.ndim == 2 else labels
    if labels.shape != tuple(full_shape):
        raise ValueError(f"It has the shape {labels.shape}, but your data has the shape {tuple(full_shape)}.")
    labels = labels[get_crop(full_shape)]
    if not np.array_equal(labels, labels.astype("int64")):
        raise ValueError("The object ids must be integers.")
    labels = labels.astype("int64")
    if len(np.unique(labels[labels != 0])) < 2:
        raise ValueError("It needs at least two objects. Each object must have its own id.")
    return relabel_sequential(labels)[0].astype("uint32")


def segment_automatic(volume, model_type, embedding_path):
    """Segment all objects with AIS. For a volume, this also writes the embeddings for the prompts."""
    predictor, decoder, segmenter = load_model(model_type)
    if len(volume) == 1:
        return automatic_instance_segmentation(
            predictor, segmenter, volume[0], ndim=2, device=get_device(), verbose=False
        )[None]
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


def get_embeddings(predictor, volume, embedding_path):
    """Get the image embeddings. The first call for a volume writes them to 'embedding_path'."""
    # The user can start two steps at the same time. The second one waits for the embeddings of the first one.
    with FileLock(f"{embedding_path}.lock"):
        return precompute_image_embeddings(
            predictor, volume, save_path=embedding_path, lazy_loading=True, ndim=3, verbose=False
        )


def compute_embeddings(volume, model_type, embedding_path):
    """Compute the image embeddings on the GPU. Clicks and the classification only need the CPU after this step."""
    get_embeddings(load_model(model_type)[0], volume, embedding_path)


def split_objects(prompts, boxes, shape):
    """Split the prompts of the batched mode, as in the annotation tool. Each positive point and each box is an object.

    Args:
        prompts: The point prompts, a list of (z, y, x, label).
        boxes: The box prompts, a list of (z, (y0, x0, y1, x1)).
        shape: The shape of a slice.

    Returns:
        The prompts and the boxes of each object, see `segment_slice`. A negative point belongs to the near objects.
    """
    objects = []
    for z in sorted({prompt[0] for prompt in prompts} | {box[0] for box in boxes}):
        positives, negatives = [[p for p in prompts if p[0] == z and p[-1] == label] for label in (1, 0)]
        slice_boxes = [box for box_z, box in boxes if box_z == z]
        assigned = assign_negative_points(
            [p[1:3] for p in negatives], [p[1:3] for p in positives], slice_boxes, shape
        )
        for i, points in enumerate(assigned):
            points = [(z, int(y), int(x), 0) for y, x in points]
            is_point = i < len(positives)
            objects.append(
                ([positives[i], *points], {}) if is_point else (points, {z: slice_boxes[i - len(positives)]})
            )
    return objects


def segment_slice(volume, model_type, embedding_path, z, prompts, boxes):
    """Segment the object in one slice on the CPU. This needs the result of `compute_embeddings`.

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
    predictor = load_cpu_predictor(model_type)
    embeddings = get_embeddings(predictor, volume, embedding_path)
    segmenter = PromptableSegmentation3D(predictor, volume, embeddings, device="cpu")
    # This function takes the points and boxes in (x, y) order.
    slice_boxes = [np.array(boxes[z])[[1, 0, 3, 2]]] if z in boxes else None
    mask = segmenter.segment_slice(frame_idx=z, points=points[:, ::-1].copy(), labels=labels, boxes=slice_boxes)
    return mask.astype(bool)


def segment_objects(volume, model_type, embedding_path, objects, is_tracking=False):
    """Propagate the prompts of one or more objects through the data. Returns the labels, in the order of the objects.

    Each object has prompts and boxes, see `segment_slice`. Tracking only goes forward in time, as in the annotation
    tool.
    """
    predictor, _, _ = load_model(model_type)
    embeddings = get_embeddings(predictor, volume, embedding_path)
    segmenter = PromptableSegmentation3D(predictor, volume, embeddings, device=get_device())
    first = len(volume) - 1
    for object_id, (prompts, boxes) in enumerate(objects, 1):
        prompts = np.array(prompts, dtype="int64").reshape(-1, 4)
        segmenter.add_box_prompts(frame_ids=list(boxes), boxes=list(boxes.values()), object_id=object_id)
        segmenter.add_point_prompts(
            frame_ids=prompts[:, 0], points=prompts[:, 1:3], point_labels=prompts[:, 3], object_id=object_id
        )
        first = int(min([first, *prompts[:, 0], *boxes]))
    z_range = (first, len(volume) - 1) if is_tracking else None
    return segmenter.predict(early_stop_patience=EARLY_STOP_PATIENCE, z_range=z_range).astype("uint32")


def get_pixel_features(volume, model_type, embedding_path, feature_path):
    """Compute the features for the pixel classification and write them to 'feature_path'. Returns the grid shape."""
    embeddings = get_embeddings(load_cpu_predictor(model_type), volume, embedding_path)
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
    embeddings = get_embeddings(load_cpu_predictor(model_type), volume, embedding_path)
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


def draw_stroke(points, shape, width):
    """Draw a stroke with the points (x, y). Returns the boolean mask."""
    mask = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(mask)
    draw.line([tuple(point) for point in points], fill=1, width=width, joint="curve")
    radius = width / 2
    for x, y in (points[0], points[-1]):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=1)
    return np.asarray(mask) > 0


def stroke_to_prompts(points, z, shape, prompt_label):
    """Convert a stroke with the points (x, y) to point prompts, see `segment_slice`."""
    return [(z, int(y), int(x), prompt_label) for y, x in sample_points(draw_stroke(points, shape, width=3))]


def get_stroke_objects(labels, points):
    """Get the ids of the objects under the center line of a stroke."""
    object_ids = np.unique(labels[draw_stroke(points, labels.shape, width=1)])
    return [int(object_id) for object_id in object_ids if object_id > 0]


def annotate_stroke(annotations, points, class_id):
    """Write the class of a stroke to the annotations of a slice."""
    annotations[draw_stroke(points, annotations.shape, width=max(3, max(annotations.shape) // 100))] = class_id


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


def render_slice(display, z, segmentation, objects=None, prompts=(), boxes=()):
    """Draw the segmentation, the current objects and their prompts on a slice.

    Args:
        display: The volume from `to_display`.
        z: The slice.
        segmentation: The label volume.
        objects: The label volume of the current objects. In the batched mode, there can be more than one.
        prompts: The point prompts of the current objects, see `segment_slice`.
        boxes: The box prompts of the slice, a list of (y0, x0, y1, x1).

    Returns:
        The RGB image in uint8.
    """
    image = to_rgb(display, z)
    draw_labels(image, segmentation[z], get_colors(segmentation[z]), alpha=0.35)

    if objects is not None:
        mask = objects[z] > 0
        image[mask] = 0.4 * image[mask] + 0.6 * OBJECT_COLOR
        image[find_boundaries(objects[z], mode="inner")] = CREAM

    for box in boxes:
        for offset in range(-1, 3):
            start, end = np.array(box[:2]) + offset, np.array(box[2:]) - offset
            color = PROMPT_COLORS[1] if offset in (0, 1) else CREAM
            image[rectangle_perimeter(start, end, shape=image.shape[:2], clip=True)] = color

    radius = max(3, max(display.shape[1:]) // 120)
    for prompt_z, y, x, prompt_label in prompts:
        if prompt_z == z:
            image[disk((y, x), radius + 2, shape=image.shape[:2])] = CREAM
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
    """Draw the objects, their predicted classes and the annotated objects on a slice.

    The annotated objects have a stronger color and a white outline. Returns the RGB image in uint8.
    """
    image, labels = to_rgb(display, z), segmentation[z]
    boundaries = find_boundaries(labels, mode="inner")
    if prediction is None:
        image[labels > 0] = 0.8 * image[labels > 0] + 0.2 * UNCLASSIFIED_COLOR
        image[boundaries] = UNCLASSIFIED_COLOR
    else:
        draw_labels(image, prediction[z], get_class_colors(prediction[z]), alpha=0.35)
    for object_id, class_id in object_classes.items():
        mask = labels == object_id
        image[mask] = 0.4 * image[mask] + 0.6 * np.array(CLASS_COLORS[class_id - 1])
        image[mask & boundaries] = 255
    return image.astype("uint8")
