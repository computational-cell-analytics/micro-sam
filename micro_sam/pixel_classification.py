import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from joblib import dump, load

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

try:
    from napari.utils import progress as tqdm
except ImportError:
    from tqdm import tqdm

import torch

from bioimage_cpp.utils import Blocking
from bioimage_cpp.transformation import resample

from . import util
from .v2.util import DEFAULT_MODEL
from .classical_features import compute_classical_pixel_features

# Default in-plane grid size (longest side) for the per-pixel feature grid.
# Non-tiled images use 'grid_size'. Tiled images use the larger 'max_grid_size', since tiling
# yields more genuine embedding detail (n_tiles x the per-tile resolution).
DEFAULT_GRID_SIZE = 256
DEFAULT_MAX_GRID_SIZE = 512


def _grid_shape(image_hw: Tuple[int, int], target_long: int) -> Tuple[Tuple[int, int], float]:
    """Downsample an in-plane shape so the longest side equals 'target_long', preserving aspect."""
    height, width = image_hw
    scale = target_long / max(height, width)
    grid = (max(1, int(round(height * scale))), max(1, int(round(width * scale))))
    return grid, scale


def _aspect_crop(embeddings: np.ndarray, block_hw: Tuple[int, int]) -> np.ndarray:
    """Crop a square (C, H, W) embedding to the aspect ratio of the (non-square) block it covers.

    SAM pads the input to a square before encoding, so the embedding is square even for
    non-square images. We crop away the padded region to recover the image-aligned part.
    """
    emb_h, emb_w = embeddings.shape[-2:]
    block_h, block_w = block_hw
    if block_h == block_w:
        return embeddings
    # Keep at least one pixel: a very oblong block can round the crop length down to zero.
    if block_h > block_w:
        return embeddings[:, :, :max(1, int(round((block_w / block_h) * emb_w)))]
    return embeddings[:, :max(1, int(round((block_h / block_w) * emb_h))), :]


def _resize_to_grid(embeddings: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a (C, H, W) embedding to a (target_h, target_w, C) feature image."""
    n_channels = embeddings.shape[0]
    # An empty target band (a sub-pixel-thin edge strip) has nothing to fill, and a degenerate
    # zero-size source cannot be interpolated. In both cases return a zero-filled band so the caller's
    # slice assignment does nothing instead of resizing to or from a zero-size shape (which raises a NaN).
    if min(target_hw) == 0 or min(embeddings.shape[-2:]) == 0:
        return np.zeros((target_hw[0], target_hw[1], n_channels), dtype="float32")
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")
    if all(t >= s for t, s in zip(target_hw, embeddings.shape[1:])):
        # Upsampling (the usual case): torch is much faster than skimage and matches it, except at the edge.
        # The channels last format is faster and gives the output layout without a copy.
        resized = torch.nn.functional.interpolate(
            torch.from_numpy(embeddings)[None].contiguous(memory_format=torch.channels_last),
            size=tuple(target_hw), mode="bilinear", align_corners=False,
        )
        return np.ascontiguousarray(resized[0].permute(1, 2, 0).numpy())
    # Downsampling (large tiled images, tiny images): bioimage-cpp matches the skimage anti-aliasing, torch does not.
    scale = [s / t for s, t in zip(embeddings.shape[1:], target_hw)]
    matrix = np.array([
        [1.0, 0.0, 0.0, 0.0], [0.0, scale[0], 0.0, (scale[0] - 1) / 2], [0.0, 0.0, scale[1], (scale[1] - 1) / 2]
    ])
    bounding_box = (slice(0, n_channels), slice(0, target_hw[0]), slice(0, target_hw[1]))
    return np.ascontiguousarray(resample(embeddings, matrix, bounding_box=bounding_box).transpose(1, 2, 0))


def _block_to_grid(embeddings, block_hw, target_hw, image_region=None, upsampler=None, pbar_update=None):
    """Crop a block embedding to its aspect ratio and map it to the target grid shape.

    The encoders pad the image to a square, so the square embedding has content in a sub-rectangle
    that we crop out. With `upsampler`, the embedding is upsampled using `image_region` as
    guidance; otherwise it is plainly interpolated.
    """
    block = _aspect_crop(embeddings, block_hw)
    if upsampler is not None:
        result = upsampler(block, image_region, target_hw)
        if pbar_update is not None:
            pbar_update(1)
        return result
    return _resize_to_grid(block, target_hw)


def _blend_weights(n, ramp, at_start, at_end):
    """1d weights of a tile over its 'n' grid cells: a linear ramp over each overlap with a neighbour tile."""
    weights = np.ones(n, dtype="float32")
    if ramp <= 0:
        return weights
    pos = np.arange(n, dtype="float32") + 0.5
    if not at_start:
        weights = np.minimum(weights, pos / ramp)
    if not at_end:
        weights = np.minimum(weights, (n - pos) / ramp)
    # Keep the weights positive, so that a cell covered by a single tile still gets its features.
    return np.clip(weights, 1e-3, 1.0)


def _compute_tiled_feature_image(
    features, image_hw, max_grid_size, z=None, image=None, upsampler=None, pbar_update=None
):
    """Assemble a downsampled (GH, GW, C) feature image for a single 2d (tiled) plane.

    The features of each full (outer) tile are blended with the features of its neighbours over the
    overlap. Placing only the inner blocks causes jumps in the features, and so seams in the prediction.

    For 3d data 'z' selects the slice of each tile's embedding. For 2d data 'z' is None.
    With `upsampler`, each tile is upsampled using the matching image crop.
    """
    from micro_sam.v2.util import tile_features_in_image, tile_size

    tile_shape, halo, shape = features.attrs["tile_shape"], features.attrs["halo"], features.attrs["shape"]
    # A 3d volume stores (z, y, x), but the tiling is in-plane.
    tiling = Blocking([0, 0], list(shape)[-2:], list(tile_shape))
    grid, scale = _grid_shape(image_hw, max_grid_size)
    # Neighbouring outer blocks overlap by twice the halo.
    ramp_y, ramp_x = 2 * halo[0] * scale, 2 * halo[1] * scale

    feature_image, weight_image = None, np.zeros(grid, dtype="float32")
    for block_id in range(tiling.number_of_blocks):
        tile_embeds = features[str(block_id)]
        embeds = np.asarray(tile_embeds[:] if z is None else tile_embeds[z]).squeeze()
        # The embeddings cover the padded tile, so the part inside of the image is selected.
        embeds = tile_features_in_image(embeds, tile_size(tile_embeds))
        if feature_image is None:
            feature_image = np.zeros(grid + (embeds.shape[0],), dtype="float32")

        outer = tiling.get_block_with_halo(block_id, list(halo)).outer_block
        oy0, ox0, oy1, ox1 = outer.begin[0], outer.begin[1], outer.end[0], outer.end[1]
        by0, by1 = int(round(oy0 * scale)), int(round(oy1 * scale))
        bx0, bx1 = int(round(ox0 * scale)), int(round(ox1 * scale))
        target_hw = (by1 - by0, bx1 - bx0)
        if min(target_hw) == 0:
            continue

        image_crop = None
        if upsampler is not None:
            image_crop = image[oy0:oy1, ox0:ox1] if z is None else image[z, oy0:oy1, ox0:ox1]
        tile_features = _block_to_grid(
            embeds, (oy1 - oy0, ox1 - ox0), target_hw, image_region=image_crop,
            upsampler=upsampler, pbar_update=pbar_update,
        )

        weights_y = _blend_weights(target_hw[0], ramp_y, oy0 == 0, oy1 == shape[-2])
        weights_x = _blend_weights(target_hw[1], ramp_x, ox0 == 0, ox1 == shape[-1])
        weights = weights_y[:, None] * weights_x[None, :]
        feature_image[by0:by1, bx0:bx1] += tile_features * weights[..., None]
        weight_image[by0:by1, bx0:bx1] += weights

    feature_image /= weight_image[..., None]
    return feature_image, grid


def compute_pixel_features(
    image_embeddings: util.ImageEmbeddings,
    image_shape: Tuple[int, ...],
    grid_size: int = DEFAULT_GRID_SIZE,
    max_grid_size: int = DEFAULT_MAX_GRID_SIZE,
    image: Optional[np.ndarray] = None,
    upsampler=None,
    verbose: bool = True,
    classical_features: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Compute per-pixel features from SAM embeddings for pixel classification.

    Each spatial location of the SAM embedding becomes a feature vector. The features are
    computed on a downsampled in-plane grid (preserving the image aspect ratio) to keep them
    tractable, and the grid prediction is later projected back to the full image resolution.

    Args:
        image_embeddings: The precomputed image embeddings.
        image_shape: The spatial shape of the image, (H, W) for 2d or (Z, H, W) for 3d.
        grid_size: In-plane grid size (longest side) for non-tiled images.
        max_grid_size: In-plane grid size (longest side) for tiled images.
        image: The original image, required when `upsampler` or `classical_features` is given.
        upsampler: An optional upsampler (see `upsampling.get_upsampler`). When given, the embedding
            is upsampled using the image as guidance instead of plain interpolation.
        verbose: Whether to print a progressbar for the computation.
        classical_features: The classical filter features to append to the embedding features, a subset
            of `classical_features.PIXEL_FEATURES`. By default no classical features are used.

    Returns:
        The per-pixel features, of shape (N, C) flattened over the grid in row-major order.
        The grid shape, (gh, gw) for 2d or (Z, gh, gw) for 3d.
    """
    if upsampler is not None and image is None:
        raise ValueError("An 'image' is required when an 'upsampler' is given.")
    if classical_features is not None and image is None:
        raise ValueError("An 'image' is required when 'classical_features' are given.")

    is_tiled = image_embeddings["input_size"] is None
    is_3d = len(image_shape) == 3
    features = image_embeddings["features"]

    # The upsampling is the slow part, so when it is used we show a dedicated progress bar (which also
    # drives napari's activity indicator) ticking once per upsampling call, and silence the per-slice bar.
    depth = image_shape[0] if is_3d else 1
    upsampling_pbar, pbar_update = None, None
    if upsampler is not None:
        if is_tiled:
            n_blocks = Blocking(
                [0, 0], list(features.attrs["shape"])[-2:], list(features.attrs["tile_shape"])
            ).number_of_blocks
        else:
            n_blocks = 1
        upsampling_pbar = util._progress_bar(
            total=n_blocks * depth, desc=f"Upsampling with {upsampler.name}", disable=not verbose
        )
        pbar_update = upsampling_pbar.update
    slice_disable = (not verbose) or (upsampler is not None)

    if is_3d:
        image_hw = (image_shape[1], image_shape[2])
        planes = []
        for z in util._progress_bar(range(depth), total=depth, disable=slice_disable, desc="Compute pixel features"):
            if is_tiled:
                plane, grid = _compute_tiled_feature_image(
                    features, image_hw, max_grid_size, z=z, image=image, upsampler=upsampler, pbar_update=pbar_update
                )
            else:
                embeds = np.asarray(features[z]).squeeze()
                grid, _ = _grid_shape(image_hw, grid_size)
                plane = _block_to_grid(
                    embeds, image_hw, grid, image_region=None if image is None else image[z],
                    upsampler=upsampler, pbar_update=pbar_update,
                )
            planes.append(plane)
        feature_image = np.stack(planes)
        grid_shape = (depth,) + grid
    else:
        image_hw = (image_shape[0], image_shape[1])
        if is_tiled:
            feature_image, grid = _compute_tiled_feature_image(
                features, image_hw, max_grid_size, image=image, upsampler=upsampler, pbar_update=pbar_update
            )
        else:
            embeds = np.asarray(features).squeeze()
            grid, _ = _grid_shape(image_hw, grid_size)
            feature_image = _block_to_grid(
                embeds, image_hw, grid, image_region=image, upsampler=upsampler, pbar_update=pbar_update,
            )
        grid_shape = grid

    if upsampling_pbar is not None:
        upsampling_pbar.close()

    features = feature_image.reshape(-1, feature_image.shape[-1])
    if classical_features is not None:
        classical = compute_classical_pixel_features(image, grid_shape, classical_features)
        features = np.concatenate([features, classical], axis=1)
    return features, grid_shape


def accumulate_pixel_labels(annotation: np.ndarray, grid_shape: Tuple[int, ...]) -> np.ndarray:
    """Resize a full-resolution annotation onto the feature grid and flatten it.

    Args:
        annotation: The pixel annotations (scribbles), of shape (H, W) or (Z, H, W).
        grid_shape: The feature grid shape returned by `compute_pixel_features`.

    Returns:
        The labels flattened over the grid, aligned row-wise with the features.
    """
    def resize_plane(plane, target_hw):
        # A grid cell takes the class that most of its annotated pixels have. A nearest-neighbour resize
        # samples one pixel per cell, so it loses most thin scribbles.
        grid_h, grid_w = target_hw
        out = np.zeros(target_hw, dtype=annotation.dtype)
        ys, xs = np.nonzero(plane)
        if len(ys) == 0:
            return out
        cells = (ys * grid_h // plane.shape[0]) * grid_w + xs * grid_w // plane.shape[1]
        values = plane[ys, xs].astype("int64")
        n_classes = int(values.max()) + 1
        counts = np.bincount(cells * n_classes + values, minlength=grid_h * grid_w * n_classes)
        counts = counts.reshape(grid_h * grid_w, n_classes)
        annotated = counts.sum(axis=1) > 0
        out.reshape(-1)[annotated] = counts[annotated].argmax(axis=1)
        return out

    if len(grid_shape) == 2:
        return resize_plane(annotation, grid_shape).reshape(-1)

    depth, grid_h, grid_w = grid_shape
    labels = np.empty((depth, grid_h, grid_w), dtype=annotation.dtype)
    for z in range(depth):
        labels[z] = resize_plane(annotation[z], (grid_h, grid_w))
    return labels.reshape(-1)


def _linear_interpolation(n_out, n_in):
    """The source indices and weights to linearly interpolate 'n_in' pixel centers to 'n_out' pixel centers."""
    coords = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
    low = np.floor(coords).astype("int64")
    high = np.minimum(low + 1, n_in - 1)
    return low, high, (coords - low).astype("float32")


def project_prediction_to_image(
    probabilities: np.ndarray,
    classes: np.ndarray,
    grid_shape: Tuple[int, ...],
    image_shape: Tuple[int, ...],
) -> np.ndarray:
    """Project the per-grid-pixel class probabilities to a prediction at the full image resolution.

    The probabilities are linearly interpolated to the image resolution and each pixel gets the most likely
    class. This gives smooth class borders, instead of the blocky borders of the upsampled grid labels.

    The interpolation of a pixel is a convex combination of the four grid cells around it. If these cells have
    the same most likely class, then the pixel has this class too. So the probabilities are interpolated only
    where the four grid cells disagree, which is a small part of the image for a typical prediction.

    Args:
        probabilities: The class probabilities over the grid, of shape (N, K), from `predict_proba`.
        classes: The class ids that match the K columns of the probabilities, `classes_` of the classifier.
        grid_shape: The feature grid shape returned by `compute_pixel_features`.
        image_shape: The full image spatial shape, (H, W) or (Z, H, W).

    Returns:
        The pixel level prediction at the image resolution, a semantic segmentation.
    """
    classes = np.asarray(classes)
    probabilities = np.asarray(probabilities, dtype="float32").reshape(tuple(grid_shape) + (-1,))
    if probabilities.ndim == 3:
        probabilities = probabilities[None]
    planes_shape = (1,) + tuple(image_shape) if len(image_shape) == 2 else tuple(image_shape)
    _, height, width = planes_shape
    grid_h = probabilities.shape[1]

    low_y, high_y, frac_y = _linear_interpolation(height, grid_h)
    low_x, high_x, frac_x = _linear_interpolation(width, probabilities.shape[2])
    # The image rows 'row_starts[gy]:row_starts[gy + 1]' interpolate between the grid rows 'gy' and 'gy + 1'.
    row_starts = np.searchsorted(low_y, np.arange(grid_h + 1))

    prediction = np.empty(planes_shape, dtype=classes.dtype)
    for z, plane in enumerate(probabilities):
        winner = plane.argmax(axis=-1)
        # Marks a grid cell if its right, lower or lower right neighbour has another most likely class.
        padded = np.pad(winner, ((0, 1), (0, 1)), mode="edge")
        mixed = (winner != padded[1:, :-1]) | (winner != padded[:-1, 1:]) | (winner != padded[1:, 1:])

        np.take(classes[winner][low_y], low_x, axis=1, out=prediction[z])
        for gy in np.flatnonzero(mixed.any(axis=1)):
            y0, y1 = row_starts[gy], row_starts[gy + 1]
            if y0 == y1:
                continue
            xs = np.flatnonzero(mixed[gy][low_x])
            lx, hx, fx = low_x[xs], high_x[xs], frac_x[xs, None]
            fy = frac_y[y0:y1, None, None]
            top, bottom = plane[gy], plane[high_y[y0]]
            left = top[lx] * (1 - fy) + bottom[lx] * fy
            right = top[hx] * (1 - fy) + bottom[hx] * fy
            block = left * (1 - fx) + right * fx
            prediction[z, y0:y1][:, xs] = classes[block.argmax(axis=-1)]
    return prediction.reshape(image_shape)


def predict_pixel_classifier(
    rf, features: np.ndarray, grid_shape: Tuple[int, ...], image_shape: Tuple[int, ...]
) -> np.ndarray:
    """Predict the classes of all pixels with a trained pixel classifier.

    Args:
        rf: The trained classifier, from `train_pixel_classifier`.
        features: The per-pixel features, from `compute_pixel_features`.
        grid_shape: The feature grid shape, from `compute_pixel_features`.
        image_shape: The full image spatial shape, (H, W) or (Z, H, W).

    Returns:
        The pixel level prediction at the image resolution, a semantic segmentation.
    """
    return project_prediction_to_image(rf.predict_proba(features), rf.classes_, grid_shape, image_shape)


def train_pixel_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    previous_features: Optional[np.ndarray] = None,
    previous_labels: Optional[np.ndarray] = None,
    n_estimators: int = 200,
    max_depth: int = 10,
    n_jobs: int = -1,
    n_components: Optional[int] = None,
    random_state: Optional[int] = 0,
    **rf_kwargs,
):
    """Train a random forest on per-pixel features and labels.

    Pixels with label 0 are treated as unlabeled and excluded from training. This is the
    shared training core used by both the interactive annotator and the batch training
    function `run_training_with_pixel_classifier`.

    Args:
        features: The per-pixel features, of shape (N, C).
        labels: The per-pixel labels, of shape (N,). Label 0 is treated as unlabeled.
        previous_features: Features accumulated from previously annotated images, to train on jointly.
        previous_labels: Labels matching `previous_features`.
        n_estimators: The number of trees in the random forest.
        max_depth: The maximum depth of each tree.
        n_jobs: The number of parallel jobs for training and prediction. By default uses all cores that are
            available to the process, e.g. the cores allocated to a SLURM job.
        n_components: If given and smaller than the feature dimension, reduce the features to this
            many PCA components before training. If `None`, `0` or `>=` the feature dimension, all
            features are used. The fitted PCA is part of the returned model, so prediction transforms
            the features automatically.
        random_state: Seed for the random forest (and PCA) so training is reproducible. Pass `None`
            to leave it unseeded, in which case predictions vary slightly between runs.
        rf_kwargs: Additional keyword arguments for the `RandomForestClassifier`.

    Returns:
        The trained classifier. A `RandomForestClassifier`, or a `Pipeline` of PCA and the random
        forest when `n_components` triggers dimensionality reduction.
    """
    assert len(features) == len(labels)
    valid = labels != 0
    X, y = features[valid], labels[valid]

    if previous_features is not None:
        assert previous_labels is not None and len(previous_features) == len(previous_labels)
        X = np.concatenate([previous_features, X], axis=0)
        y = np.concatenate([previous_labels, y], axis=0)

    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, n_jobs=n_jobs, random_state=random_state, **rf_kwargs
    )

    # Optionally reduce the features to the top-n PCA components. We clamp n_components to the
    # number of features and samples. If it covers all features, we skip PCA and use the plain RF.
    n_features = X.shape[1]
    k = min(int(n_components), n_features, len(X)) if n_components else 0
    if 0 < k < n_features:
        model = Pipeline([("pca", PCA(n_components=k, random_state=random_state)), ("rf", rf)])
    else:
        model = rf

    model.fit(X, y)
    return model


# TODO think about the function signature, specially how exactly we pass model and optional embedding path.
def run_training_with_pixel_classifier(
    images: Sequence[Union[str, os.PathLike, np.ndarray]],
    annotations: Sequence[Union[str, os.PathLike, np.ndarray]],
    predictor,
    rf_path: Union[str, os.PathLike],
    image_key: Optional[str] = None,
    annotation_key: Optional[str] = None,
    ndim: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    n_estimators: int = 200,
    max_depth: int = 10,
    n_jobs: int = -1,
    n_components: Optional[int] = None,
    random_state: Optional[int] = 0,
    upsampler=None,
    classical_features: Optional[Sequence[str]] = None,
    model_type: str = DEFAULT_MODEL,
    **rf_kwargs,
):
    """Train a pixel classifier on a series of images and (sparse) annotations.

    Object features are computed from the SAM embeddings for each image, the annotations
    are mapped onto the corresponding feature grid, and a random forest is trained on all
    annotated pixels (pixels with label 0 are treated as unlabeled and ignored).

    Args:
        images: The images, either given as a list of numpy arrays or filepaths.
        annotations: The pixel annotations (scribbles), either as numpy arrays or filepaths.
            Pixels with value 0 are treated as unlabeled. Must match the order of `images`.
        predictor: The Segment Anything predictor used to compute the embeddings.
        rf_path: The filepath where the trained random forest will be saved.
        image_key: The key for the image data, for filepath inputs (e.g. an internal dataset path).
        annotation_key: The key for the annotation data, for filepath inputs.
        ndim: The dimensionality of the data. If not given will be derived from the data.
        tile_shape: The in-plane tile shape for computing the embeddings. By default, the tiling of the annotation
            tools is used: images larger than `DEFAULT_TILING_THRESHOLD` in-plane are tiled. Pass (0, 0) to turn
            tiling off.
        halo: The in-plane overlap of the tiles. By default, the overlap of the annotation tools is used.
        n_estimators: The number of trees in the random forest.
        max_depth: The maximum depth of each tree.
        n_jobs: The number of parallel jobs for training and prediction. By default uses all cores that are
            available to the process, e.g. the cores allocated to a SLURM job.
        n_components: If given, reduce the features to this many PCA components before training.
            If `None`, `0` or `>=` the feature dimension, all embedding channels are used.
        random_state: Seed for the random forest (and PCA) so training is reproducible. Pass `None`
            to leave it unseeded, in which case predictions vary slightly between runs.
        upsampler: An optional upsampler (see `upsampling.get_upsampler`) to upsample the embeddings
            with the image as guidance instead of plain interpolation.
        classical_features: The classical filter features to append to the embedding features, a subset
            of `classical_features.PIXEL_FEATURES`. By default no classical features are used.
        model_type: The model family of `predictor`, used to pick the matching embedding function
            (SAM1 / SAM2 / VFM). By default, the function uses the SAM2 model `DEFAULT_MODEL`.
        rf_kwargs: Additional keyword arguments for the `RandomForestClassifier`.

    Returns:
        The trained classifier.
    """
    if len(images) != len(annotations):
        raise ValueError(
            f"Expect the same number of images and annotations, got {len(images)}, {len(annotations)}."
        )

    all_features, all_labels = [], []
    for image, annotation in tqdm(
        zip(images, annotations), total=len(images), desc="Compute features for pixel classifier training"
    ):
        if isinstance(image, (str, os.PathLike)):
            image = util.load_image_data(image, key=image_key)
        if isinstance(annotation, (str, os.PathLike)):
            annotation = util.load_image_data(annotation, key=annotation_key, is_segmentation=True)

        # Prepared in the same way as in the annotator, so the features match those of the GUI.
        image, this_ndim, _ = util.prepare_annotation_image(image, ndim=ndim)
        image_shape = image.shape[:this_ndim]
        annotation = util.match_image_shape(annotation, image_shape)
        embeddings = util.compute_embeddings_with_default_tiling(
            predictor, image, this_ndim, model_type, tile_shape=tile_shape, halo=halo
        )
        use_image = upsampler is not None or classical_features is not None
        features, grid_shape = compute_pixel_features(
            embeddings, image_shape, image=image if use_image else None,
            upsampler=upsampler, verbose=False, classical_features=classical_features,
        )
        labels = accumulate_pixel_labels(annotation, grid_shape)

        valid = labels != 0
        if valid.any():
            all_features.append(features[valid])
            all_labels.append(labels[valid])

    if not all_features:
        raise ValueError("None of the provided annotations contain labeled pixels.")

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    rf = train_pixel_classifier(
        features, labels, n_estimators=n_estimators, max_depth=max_depth, n_jobs=n_jobs,
        n_components=n_components, random_state=random_state, **rf_kwargs,
    )

    dump(rf, rf_path)
    return rf


# TODO handle images as file paths.
# TODO think about the function signature, specially how exactly we pass model and optional embedding path.
# TODO add heuristic for ndim.
def run_prediction_with_pixel_classifier(
    images: Sequence[Union[str, os.PathLike, np.ndarray]],
    predictor,
    rf_path: Union[str, os.PathLike],
    image_key: Optional[str] = None,
    ndim: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    upsampler=None,
    model_type: str = DEFAULT_MODEL,
    classical_features: Optional[Sequence[str]] = None,
    selection: Optional[Dict[str, Any]] = None,
) -> List[np.ndarray]:
    """Run prediction with a pretrained pixel classifier on a series of images.

    Args:
        images: The images, either given as a list of numpy arrays or filepaths.
        predictor: The Segment Anything predictor used to compute the embeddings.
        rf_path: The filepath to the trained random forest.
        image_key: The key for the image data, for filepath inputs (e.g. an internal dataset path).
        ndim: The dimensionality of the data. If not given will be derived from the data.
        tile_shape: The in-plane tile shape for computing the embeddings. By default, the tiling of the annotation
            tools is used: images larger than `DEFAULT_TILING_THRESHOLD` in-plane are tiled. Pass (0, 0) to turn
            tiling off.
        halo: The in-plane overlap of the tiles. By default, the overlap of the annotation tools is used.
        upsampler: An optional upsampler (see `upsampling.get_upsampler`) to upsample the embeddings
            with the image as guidance instead of plain interpolation. Use the same setting that
            the classifier was trained with.
        model_type: The model family of `predictor`, used to pick the matching embedding function
            (SAM1 / SAM2 / VFM). By default, the function uses the SAM2 model `DEFAULT_MODEL`.
        classical_features: The classical filter features to append to the embedding features.
            Use the same features that the classifier was trained with.
        selection: The part of each ome-zarr image to use, see `micro_sam.util.load_image_data`.
            It must give one time point.

    Returns:
        The pixel level predictions.
    """
    # Stored as {'rf': ..., 'model_spec': ...} by the GUI. Older or backend files are a bare classifier.
    obj = load(rf_path)
    rf = obj["rf"] if isinstance(obj, dict) and "rf" in obj else obj
    predictions = []
    for image in tqdm(images, total=len(images), desc="Run prediction with pixel classifier"):
        # Prepared in the same way as in the annotator, so the features match those of the GUI.
        image, this_ndim, _, _ = util.load_input(image, image_key, selection, ndim)
        image_shape = image.shape[:this_ndim]
        embeddings = util.compute_embeddings_with_default_tiling(
            predictor, image, this_ndim, model_type, tile_shape=tile_shape, halo=halo
        )
        use_image = upsampler is not None or classical_features is not None
        features, grid_shape = compute_pixel_features(
            embeddings, image_shape, image=image if use_image else None,
            upsampler=upsampler, verbose=False, classical_features=classical_features,
        )
        predictions.append(predict_pixel_classifier(rf, features, grid_shape, image_shape))
    return predictions
