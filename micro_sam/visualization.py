"""Visualization of the image embeddings and the decoder predictions."""

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from sklearn.decomposition import PCA

from . import util
from .pixel_classification import compute_pixel_features

if TYPE_CHECKING:
    import napari


def compute_feature_pca(
    image_embeddings: util.ImageEmbeddings,
    image_shape: Tuple[int, ...],
    image: Optional[np.ndarray] = None,
    upsampler=None,
    n_components: int = 3,
    as_rgb: bool = True,
    max_samples: int = 100_000,
    random_state: Optional[int] = 0,
    verbose: bool = True,
) -> np.ndarray:
    """Project the image embeddings onto their top principal components to visualize them.

    The embeddings are mapped to a downsampled in-plane grid, as for the pixel classification. A single
    PCA is fit over all grid pixels, so the colors are consistent across the slices of a volume.

    Args:
        image_embeddings: The precomputed image embeddings, of a 2d image or a 3d volume, with or without tiling.
        image_shape: The spatial shape of the image, (H, W) for 2d or (Z, H, W) for 3d.
        image: The image, required when `upsampler` is given.
        upsampler: An optional upsampler (see `upsampling.get_upsampler`), to upsample the embeddings
            with the image as guidance instead of plain interpolation.
        n_components: The number of principal components.
        as_rgb: Whether to scale each component to [0, 1] by its 1st and 99th percentiles, so that the three
            default components can be shown as an RGB image. Otherwise the raw projections are returned.
        max_samples: The maximal number of grid pixels the PCA is fit on. Larger inputs, such as volumes,
            are subsampled for the fit. All grid pixels are projected.
        random_state: Seed for the subsampling and the PCA.
        verbose: Whether to show a progress bar for the feature computation.

    Returns:
        The projected embeddings, of shape (*grid_shape, n_components). The grid shape is (gh, gw) for 2d
            or (Z, gh, gw) for 3d. Divide the image shape by the grid shape for the scale to the image.
    """
    features, grid_shape = compute_pixel_features(
        image_embeddings, image_shape, image=image, upsampler=upsampler, verbose=verbose
    )
    fit_features = features
    if len(features) > max_samples:
        rng = np.random.default_rng(random_state)
        fit_features = features[rng.choice(len(features), max_samples, replace=False)]

    projected = PCA(n_components=n_components, random_state=random_state).fit(fit_features).transform(features)
    if as_rgb:
        low, high = np.percentile(projected, [1, 99], axis=0)
        projected = np.clip((projected - low) / np.maximum(high - low, 1e-8), 0, 1)
    return projected.reshape(tuple(grid_shape) + (n_components,)).astype("float32")


DECODER_PREDICTION_NAMES = ("foreground", "distance_z", "distance_y", "distance_x", "boundary")


def add_decoder_predictions(viewer: "napari.viewer.Viewer", prediction) -> List["napari.layers.Image"]:
    """Add the decoder predictions to a napari viewer, one image layer per channel.

    The layers read the predictions lazily, so an on-disk prediction stays on disk until napari shows it.

    Args:
        viewer: The napari viewer.
        prediction: The decoder predictions, shape (5, *spatial), for example the on-disk dataset from
            `precompute_state.open_decoder_predictions`. The channels are the foreground probability,
            the directed distances (z, y, x) and the boundary.

    Returns:
        The added image layers.
    """
    import dask.array as da

    if prediction.shape[0] != len(DECODER_PREDICTION_NAMES):
        raise ValueError(
            f"The decoder predictions have {prediction.shape[0]} channels, but they must have "
            f"{len(DECODER_PREDICTION_NAMES)} channels. Pass the predictions with the shape (5, *spatial)."
        )
    lazy_prediction = da.from_array(prediction, chunks=getattr(prediction, "chunks", "auto"))
    return [
        viewer.add_image(lazy_prediction[channel], name=f"decoder_{name}", visible=channel == 0)
        for channel, name in enumerate(DECODER_PREDICTION_NAMES)
    ]
