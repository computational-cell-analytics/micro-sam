from typing import List, Optional, Tuple, Union

import numpy as np

import napari

import torch

from .. import util
from . import _widgets as widgets
from ._state import AnnotatorState
from ._titles import get_dock_title
from ._annotator import _ClassifierBase
from ._batch import load_batch_image, run_batch
from ..classical_features import PIXEL_FEATURES
from .util import _add_image_layer, _sync_widgets_after_embeddings
from ._batch_classification import ClassificationBatchTask
from ..v2.util import DEFAULT_MODEL, resolve_default_tiling
from ..pixel_classification import (
    accumulate_pixel_labels, compute_pixel_features, predict_pixel_classifier, train_pixel_classifier,
)

# The SAM and SAM2 image encoders project every model size down to a fixed 256-channel image
# embedding (prompt_embed_dim), so the per-pixel feature dimension is always 256.
EMBEDDING_CHANNELS = 256


class PixelClassifier(_ClassifierBase):
    """GUI for the pixel classifier: trains a random forest on per-pixel SAM/SAM2 embedding features."""

    rf_attr = "pixel_rf"
    features_attr = "pixel_features"
    aux_attr = "pixel_grid_shape"
    label_widget_title = "Pixel Label Names"
    max_components = EMBEDDING_CHANNELS
    tool_key = "pixel"
    classical_feature_choices = PIXEL_FEATURES

    def _prepare_features(self):
        # The aux of the pixel features is the shape of their grid.
        if widgets._validate_embeddings(self._viewer):
            return None
        state = AnnotatorState()
        if state.pixel_features is not None:
            features, grid_shape = state.pixel_features, state.pixel_grid_shape
            return lambda: (features, grid_shape)
        image, upsampler, classical_features, ok = self._resolve_feature_inputs()
        if not ok:
            return None

        # Another annotator can reset the state while the background job runs, so read it here.
        image_embeddings, image_shape = state.image_embeddings, state.image_shape

        def compute():
            return compute_pixel_features(
                image_embeddings, image_shape, image=image, upsampler=upsampler,
                classical_features=classical_features, verbose=False,
            )
        return compute

    def _prepare_training_labels(self):
        annotations = self._viewer.layers["annotations"].data.copy()
        return lambda grid_shape: accumulate_pixel_labels(annotations, grid_shape)

    def _train(self, features, labels, previous_features, previous_labels, n_components, random_state):
        return train_pixel_classifier(
            features, labels, previous_features=previous_features, previous_labels=previous_labels,
            n_components=n_components, random_state=random_state,
        )

    def _predict(self, rf, features, aux, z=None):
        return self._prepare_predict()(rf, features, aux, z)

    def _prepare_predict(self):
        # Another annotator can reset the state while the background job runs, so read it here.
        image_shape = AnnotatorState().image_shape

        def predict(rf, features, aux, z=None):
            if z is None:
                return predict_pixel_classifier(rf, features, aux, image_shape)
            # The rows of the features follow the grid, which has one plane per slice.
            features = features.reshape(aux[0], -1, features.shape[1])[z]
            return predict_pixel_classifier(rf, features, aux[1:], image_shape[1:])
        return predict


def pixel_classifier(
    image: np.ndarray,
    embedding_path: Optional[Union[str, util.ImageEmbeddings]] = None,
    model_type: str = DEFAULT_MODEL,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    return_viewer: bool = False,
    viewer: Optional["napari.viewer.Viewer"] = None,
    checkpoint_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    ndim: Optional[int] = None,
) -> Optional["napari.viewer.Viewer"]:
    """Start the pixel classifier for a given image.

    Args:
        image: The image data.
        embedding_path: Filepath where to save the embeddings
            or the precompted image embeddings computed by `precompute_image_embeddings`.
        model_type: The Segment Anything model to use. For details on the available models check out
            https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models.
        tile_shape: Shape of tiles for tiled embedding prediction. If `None`, reuse the tiling of
            already cached embeddings, else use the default tiling for images exceeding the in-plane
            size threshold, and pass smaller images to Segment Anything without tiling.
        halo: Shape of the overlap between tiles, which is needed to segment objects on tile borders.
            If `None`, use the default overlap whenever tiling is active.
        return_viewer: Whether to return the napari viewer to further modify it before starting the tool.
            By default, does not return the napari viewer.
        viewer: The viewer to which the Segment Anything functionality should be added.
            This enables using a pre-initialized viewer.
        checkpoint_path: Path to a custom checkpoint from which to load the SAM model.
        device: The computational device to use for the SAM model.
            By default, automatically chooses the best available device.
        ndim: The dimensionality of the data. If not given will be derived from the data.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    # Prepare the image in the same way as the annotator: squeeze singletons and map the channels to RGB.
    image, ndim, rgb = util.prepare_annotation_image(image, ndim=ndim)

    state = AnnotatorState()
    widgets._reset_state_before_start()
    state.image_shape = image.shape[:ndim]
    state.ndim = ndim

    # The API / CLI computes embeddings before creating the widget, so apply the same size
    # heuristic here. Reuse these resolved settings when syncing the widget below.
    tile_shape, halo = resolve_default_tiling(state.image_shape, tile_shape, halo, embedding_path)

    state.initialize_predictor(
        image, model_type=model_type, save_path=embedding_path,
        halo=halo, tile_shape=tile_shape, precompute_autoseg_state=False,
        ndim=ndim, checkpoint_path=checkpoint_path, device=device,
        use_cli=True,
    )

    if viewer is None:
        viewer = napari.Viewer()

    image_layer = _add_image_layer(viewer, image, rgb)

    annotator = PixelClassifier(viewer)
    annotator._embedding_widget.select_image_layer(viewer, image_layer)

    # Trigger layer update of the annotator so that layers have the correct shape.
    annotator._update_image()

    # Add the annotator widget to the viewer and sync widgets.
    viewer.window.add_dock_widget(annotator, name=get_dock_title("pixel_classification"))
    _sync_widgets_after_embeddings(
        state, model_type, save_path=embedding_path, checkpoint_path=checkpoint_path, device=device,
        tile_shape=tile_shape, halo=halo,
    )

    if return_viewer:
        return viewer

    napari.run()


class PixelClassificationBatchTask(ClassificationBatchTask):
    """Batch task for the pixel classifier."""

    dock_name = get_dock_title("batch_pixel_classification")
    classifier_class = PixelClassifier
    features_attr = "pixel_features"
    aux_attr = "pixel_grid_shape"
    rf_attr = "pixel_rf"

    def _compute_legacy_samples(self, index, image, annotations, embeddings, upsampler, classical_features):
        use_image = upsampler is not None or classical_features is not None
        features, grid_shape = compute_pixel_features(
            embeddings, annotations.shape, image=image if use_image else None, upsampler=upsampler,
            classical_features=classical_features, verbose=False,
        )
        return features, accumulate_pixel_labels(annotations, grid_shape)


def batch_pixel_classifier(
    images: List[np.ndarray],
    output_folder: str,
    embedding_paths: Optional[List[Union[str, util.ImageEmbeddings]]] = None,
    model_type: str = DEFAULT_MODEL,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    checkpoint_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    ndim: Optional[int] = None,
    viewer: Optional["napari.viewer.Viewer"] = None,
    return_viewer: bool = False,
    skip_done: bool = False,
    batch_size: Optional[int] = None,
    precompute_all: Optional[bool] = None,
    key: Optional[str] = None,
) -> Optional["napari.viewer.Viewer"]:
    """Start the pixel classifier for a list of images.

    This function saves the features and labels of the annotated pixels of each image, so that a random
    forest trains on multiple images. It also saves the prediction of each image and the trained classifier.
    A later session with the same output folder continues to train on the saved features and labels.

    Args:
        images: The input images.
        output_folder: The folder for the predictions, the trained random forest and the training data.
        embedding_paths: Filepaths where to save/load the embeddings, one per image.
        model_type: The Segment Anything model to use. For details on the available models check out
            https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models.
        tile_shape: Shape of tiles for tiled embedding prediction. If `None`, reuse the tiling of
            already cached embeddings, else use the default tiling for images exceeding the in-plane
            size threshold, and pass smaller images to Segment Anything without tiling.
        halo: Shape of the overlap between tiles, which is needed to segment objects on tile borders.
            If `None`, use the default overlap whenever tiling is active.
        checkpoint_path: Path to a custom checkpoint from which to load the SAM model.
        device: The computational device to use for the SAM model.
            By default, automatically chooses the best available device.
        ndim: The dimensionality of the data. If not given will be derived from the data.
        viewer: The viewer to which the functionality should be added.
        return_viewer: Whether to return the napari viewer instead of starting the event loop.
        batch_size: The number of tiles / slices per model call when computing the embeddings.
            Only has an effect on a GPU. By default, it is selected per device from the free VRAM
            (SAM2 only). Other models use a single tile / slice.
        skip_done: Whether to skip images whose prediction already exists in `output_folder`.
        precompute_all: Whether to compute the embeddings of all images before the annotation starts.
            Otherwise the tool computes the embeddings of an image when it loads the image. This needs
            embedding paths. By default the embeddings are computed at the start if there are embedding paths.
        key: The key for loading the images from files, see `micro_sam.util.load_image_data`.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    have_inputs_as_arrays = isinstance(images[0], np.ndarray)
    if ndim is None:
        ndim = load_batch_image(images[0], key=key)[1]

    task = PixelClassificationBatchTask(
        ndim=ndim, model_type=model_type, embedding_paths=embedding_paths,
        tile_shape=tile_shape, halo=halo, checkpoint_path=checkpoint_path, device=device,
        batch_size=batch_size, image_key=key,
    )
    return run_batch(
        images, output_folder, task, have_inputs_as_arrays=have_inputs_as_arrays,
        viewer=viewer, return_viewer=return_viewer, skip_done=skip_done, precompute_all=precompute_all, key=key,
    )
