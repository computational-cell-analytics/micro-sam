from typing import List, Optional, Tuple, Union

import numpy as np

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

import napari
from qtpy import QtWidgets
from magicgui.widgets import ComboBox

import torch

from .. import util
from . import _widgets as widgets
from ._state import AnnotatorState
from ._tooltips import get_tooltip
from ._titles import get_dock_title
from ._annotator import _ClassifierBase
from ._batch import load_batch_image, run_batch
from .util import _add_image_layer, _sync_widgets_after_embeddings
from ._batch_classification import ClassificationBatchTask
from ..v2.util import DEFAULT_MODEL, resolve_default_tiling
from ..classical_features import INTENSITY_FEATURES, OBJECT_FEATURES
from ..object_classification import compute_object_features, project_prediction_to_segmentation

# Object features are the object area plus the per-channel mean of the 256-channel SAM/SAM2 image
# embedding, i.e. 257 features. PCA can reduce to at most this many components.
N_OBJECT_FEATURES = 257
INTERNAL_LABEL_LAYER_NAMES = {"annotations", "prediction"}


def _accumulate_labels(segmentation, annotations, seg_ids):
    """Assign each object the class that most of its annotated pixels have.

    For a tie the object gets the class with the lowest id.

    Args:
        segmentation: The segmentation.
        annotations: The class annotations. The id 0 marks pixels without annotation.
        seg_ids: The object ids that match the rows of the features.

    Returns:
        The class of each object in `seg_ids`. It is 0 for an object without annotation.
    """
    seg_ids = np.asarray(seg_ids)
    labels = np.zeros(len(seg_ids), dtype="int")

    # Only the annotated pixels count, which are few compared to the image.
    annotated = (annotations != 0) & (segmentation != 0)
    pairs = np.stack([segmentation[annotated], annotations[annotated]], axis=1).astype("int64")
    if len(pairs) == 0 or len(seg_ids) == 0:
        return labels
    pairs, counts = np.unique(pairs, axis=0, return_counts=True)

    # Sort by object, then by decreasing count, then by class. Then the first row of each object has its class.
    pairs = pairs[np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))]
    first = np.concatenate([[True], pairs[1:, 0] != pairs[:-1, 0]])
    object_ids, object_labels = pairs[first, 0], pairs[first, 1]

    # Match the rows of the features, which leave out the objects that vanish in the embedding resize.
    sorter = np.argsort(seg_ids)
    position = np.searchsorted(seg_ids, object_ids, sorter=sorter).clip(max=len(seg_ids) - 1)
    rows = sorter[position]
    found = seg_ids[rows] == object_ids
    labels[rows[found]] = object_labels[found]
    return labels


def _train_rf(
    features, labels, previous_features=None, previous_labels=None, n_components=None, random_state=0, **rf_kwargs
):
    assert len(features) == len(labels)
    valid = labels != 0
    X, y = features[valid], labels[valid]

    if previous_features is not None:
        assert previous_labels is not None and len(previous_features) == len(previous_labels)
        X = np.concatenate([previous_features, X], axis=0)
        y = np.concatenate([previous_labels, y], axis=0)

    rf = RandomForestClassifier(random_state=random_state, **rf_kwargs)

    # Optionally reduce the features to the top-n PCA components. We clamp n_components to the
    # number of features and samples. If it covers all features, we skip PCA and use the plain RF.
    # Object features mix area (large magnitude) with embedding means (small), so we standardize
    # them before PCA to keep area from dominating the components.
    n_features = X.shape[1]
    k = min(int(n_components), n_features, len(X)) if n_components else 0
    if 0 < k < n_features:
        model = Pipeline(
            [("scaler", StandardScaler()), ("pca", PCA(n_components=k, random_state=random_state)), ("rf", rf)]
        )
    else:
        model = rf

    model.fit(X, y)
    return model


class ObjectClassifier(_ClassifierBase):
    """GUI for the object classifier: trains a random forest on per-object SAM/SAM2 embedding features."""

    rf_attr = "object_rf"
    features_attr = "object_features"
    aux_attr = "seg_ids"
    label_widget_title = "Object Label Names"
    max_components = N_OBJECT_FEATURES
    tool_key = "object"
    classical_feature_choices = OBJECT_FEATURES
    supports_apply_to_volume = False  # object classification always runs over the full image/volume

    @staticmethod
    def _classical_features_use_channels(features):
        return any(feature in INTENSITY_FEATURES for feature in features or ())

    def _get_selected_segmentation(self):
        state = AnnotatorState()
        segmentation_layer = None if state.segmentation_selection is None else state.segmentation_selection.get_value()
        if segmentation_layer is None:
            widgets._generate_message("error", "You have to select a segmentation labels layer.")
            return None
        if state.image_shape is None:
            return segmentation_layer.data
        # The image does not have singleton axes, but the segmentation layer can have them.
        try:
            return util.match_image_shape(segmentation_layer.data, state.image_shape)
        except ValueError as e:
            widgets._generate_message("error", str(e))
            return None

    def _prepare_features(self):
        # The aux of the object features is the id of each object.
        if widgets._validate_embeddings(self._viewer):
            return None
        state = AnnotatorState()
        if state.object_features is not None:
            features, seg_ids = state.object_features, state.seg_ids
            return lambda: (features, seg_ids)
        segmentation = self._get_selected_segmentation()
        if segmentation is None:
            return None
        image, upsampler, classical_features, ok = self._resolve_feature_inputs()
        if not ok:
            return None

        # Another annotator can reset the state while the background job runs, so read it here.
        image_embeddings = state.image_embeddings

        def compute():
            seg_ids, features = compute_object_features(
                image_embeddings, segmentation, image=image, upsampler=upsampler,
                classical_features=classical_features, verbose=False,
            )
            return features, seg_ids
        return compute

    def _prepare_training_labels(self):
        segmentation = self._get_selected_segmentation()
        if segmentation is None:
            return None
        annotations = self._viewer.layers["annotations"].data.copy()
        return lambda seg_ids: _accumulate_labels(segmentation, annotations, seg_ids)

    def _train(self, features, labels, previous_features, previous_labels, n_components, random_state):
        return _train_rf(
            features, labels, previous_features=previous_features, previous_labels=previous_labels,
            n_estimators=200, max_depth=10, n_jobs=-1, n_components=n_components, random_state=random_state,
        )

    def _predict(self, rf, features, aux):
        predict = self._prepare_predict()
        return None if predict is None else predict(rf, features, aux)

    def _prepare_predict(self):
        # The background job must not read the segmentation-layer selector, so read it here.
        segmentation = self._get_selected_segmentation()
        if segmentation is None:
            return None
        return lambda rf, features, aux: project_prediction_to_segmentation(segmentation, rf.predict(features), aux)

    #
    # The segmentation-layer selector (object classifier only).
    #

    def _is_segmentation_layer(self, layer):
        return isinstance(layer, napari.layers.Labels) and layer.name.lower() not in INTERNAL_LABEL_LAYER_NAMES

    def _find_default_segmentation_layer(self):
        candidates = [layer for layer in self._viewer.layers if self._is_segmentation_layer(layer)]
        if not candidates:
            return None

        for layer in candidates:
            if layer.name == "segmentation":
                return layer

        for layer in candidates:
            if "seg" in layer.name.lower():
                return layer

        return candidates[0]

    def _select_default_segmentation_layer(self):
        default_layer = self._find_default_segmentation_layer()
        if default_layer is not None:
            self.segmentation_selection.value = default_layer

    def _segmentation_layer_choices(self):
        return [(layer.name, layer) for layer in self._viewer.layers if self._is_segmentation_layer(layer)]

    def _connect_segmentation_layer(self, *args):
        # The features belong to the objects of the selected segmentation, so an edit of it clears them.
        # napari emits 'paint' for the brush, the eraser and the fill bucket, and 'data' for new data.
        layer = self.segmentation_selection.value
        previous = self._connected_segmentation
        if layer is previous:
            return
        if previous is not None:
            previous.events.paint.disconnect(self._invalidate_features)
            previous.events.data.disconnect(self._invalidate_features)
        if layer is not None:
            layer.events.paint.connect(self._invalidate_features)
            layer.events.data.connect(self._invalidate_features)
        self._connected_segmentation = layer

    def _reset_segmentation_layer_choices(self, *args):
        previous_selection = self.segmentation_selection.value
        self.segmentation_selection.reset_choices()
        choices = self.segmentation_selection.choices
        if any(layer is previous_selection for layer in choices):
            self.segmentation_selection.value = previous_selection
        else:
            self._select_default_segmentation_layer()
        if self.segmentation_selection.value is not previous_selection:
            self._invalidate_features()
        self._connect_segmentation_layer()

    def _create_segmentation_layer_section(self):
        segmentation_selection = QtWidgets.QHBoxLayout()
        seg_label = QtWidgets.QLabel("Segmentation")
        seg_label.setToolTip(get_tooltip("classification", "segmentation"))
        segmentation_selection.addWidget(seg_label)
        self.segmentation_selection = ComboBox(choices=lambda _: self._segmentation_layer_choices())
        self.segmentation_selection.native.setToolTip(get_tooltip("classification", "segmentation"))
        self._select_default_segmentation_layer()
        self.segmentation_selection.changed.connect(self._invalidate_features)
        self._connected_segmentation = None
        self.segmentation_selection.changed.connect(self._connect_segmentation_layer)
        self._connect_segmentation_layer()
        AnnotatorState().segmentation_selection = self.segmentation_selection
        segmentation_selection.addWidget(self.segmentation_selection.native)
        # Keep the choices in sync as layers are added, removed or reordered.
        self._viewer.layers.events.inserted.connect(self._reset_segmentation_layer_choices)
        self._viewer.layers.events.removed.connect(self._reset_segmentation_layer_choices)
        self._viewer.layers.events.reordered.connect(self._reset_segmentation_layer_choices)

        @self._viewer.bind_key("Shift-S", overwrite=True)
        def _toggle_segmentation(event=None):
            layer = self.segmentation_selection.value
            if layer is not None:
                layer.visible = not layer.visible

        return segmentation_selection

    def _extra_classification_sections(self):
        return [self._create_segmentation_layer_section()]


def object_classifier(
    image: np.ndarray,
    segmentation: np.ndarray,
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
    """Start the object classifier for a given image and segmentation.

    Args:
        image: The image data.
        segmentation: The segmentation data.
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
    segmentation_layer = viewer.add_labels(util.match_image_shape(segmentation, state.image_shape), name="segmentation")

    annotator = ObjectClassifier(viewer)
    annotator._embedding_widget.select_image_layer(viewer, image_layer)
    annotator.segmentation_selection.value = segmentation_layer

    # Trigger layer update of the annotator so that layers have the correct shape.
    annotator._update_image()

    # Add the annotator widget to the viewer and sync widgets.
    viewer.window.add_dock_widget(annotator, name=get_dock_title("object_classification"))
    _sync_widgets_after_embeddings(
        state, model_type, save_path=embedding_path, checkpoint_path=checkpoint_path, device=device,
        tile_shape=tile_shape, halo=halo,
    )

    if return_viewer:
        return viewer

    napari.run()


class ObjectClassificationBatchTask(ClassificationBatchTask):
    """Batch task for the object classifier: per-item segmentation layer + projected prediction."""

    dock_name = get_dock_title("batch_object_classification")
    classifier_class = ObjectClassifier
    features_attr = "object_features"
    aux_attr = "seg_ids"
    rf_attr = "object_rf"

    def __init__(self, *, segmentations, segmentation_key=None, **kwargs):
        super().__init__(**kwargs)
        self.segmentations = segmentations
        self.segmentation_key = segmentation_key
        self.segmentation_layer = None
        self.visited_segmentations = {}

    def on_leave_item(self, viewer, entry, index):
        # Keep the segmentation, which may be edited or produced in-tool, for going back to this item.
        # The user can also select another layer with the segmentation of this item.
        layer = AnnotatorState().segmentation_selection.value
        if layer is None or layer.data.shape != self.segmentation_layer.data.shape:
            layer = self.segmentation_layer
        self.visited_segmentations[index] = np.array(layer.data)
        super().on_leave_item(viewer, entry, index)

    def _load_segmentation(self, index, shape):
        seg = None if self.segmentations is None else self.segmentations[index]
        seg = self.visited_segmentations.get(index, seg)
        if seg is not None and not isinstance(seg, np.ndarray):
            seg = util.load_image_data(seg, key=self.segmentation_key, is_segmentation=True)
        return None if seg is None else util.match_image_shape(seg, shape)

    def _compute_legacy_samples(self, index, image, annotations, embeddings, upsampler, classical_features):
        segmentation = self._load_segmentation(index, annotations.shape)
        if segmentation is None or not segmentation.any():
            return None
        use_image = upsampler is not None or classical_features is not None
        seg_ids, features = compute_object_features(
            embeddings, segmentation, image=image if use_image else None, upsampler=upsampler,
            classical_features=classical_features, verbose=False,
        )
        return features, _accumulate_labels(segmentation, annotations, seg_ids)

    def _set_layers(self, viewer, index):
        shape = AnnotatorState().image_shape
        seg = self._load_segmentation(index, shape)
        # Without a segmentation, an empty one, so the objects of the previous item are not carried over.
        if seg is None:
            seg = np.zeros(shape, dtype="uint32")
        if self.segmentation_layer in viewer.layers:
            self.segmentation_layer.data = seg
        else:
            self.segmentation_layer = viewer.add_labels(seg, name="segmentation")
        self.segmentation_layer.scale = AnnotatorState().image_scale

    def _has_targets(self, annotator):
        segmentation_layer = annotator.segmentation_selection.value
        return segmentation_layer is not None and bool(segmentation_layer.data.any())

    def _select_layers(self, annotator):
        super()._select_layers(annotator)
        annotator.segmentation_selection.value = self.segmentation_layer


def batch_object_classifier(
    images: List[np.ndarray],
    segmentations: List[np.ndarray],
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
    segmentation_key: Optional[str] = None,
) -> Optional["napari.viewer.Viewer"]:
    """Start the object classifier for a list of images and segmentations.

    This function saves the features and labels of the annotated objects of each image, so that a random
    forest trains on multiple images. It also saves the prediction of each image and the trained classifier.
    A later session with the same output folder continues to train on the saved features and labels.

    Args:
        images: The input images.
        segmentations: The input segmentations, one per image.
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
        segmentation_key: The key for loading the segmentations from files.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    if segmentations is not None and len(images) != len(segmentations):
        raise ValueError(
            f"Expect the same number of images and segmentations, got {len(images)}, {len(segmentations)}."
        )

    have_inputs_as_arrays = isinstance(images[0], np.ndarray)
    if ndim is None:
        ndim = load_batch_image(images[0], key=key)[1]

    task = ObjectClassificationBatchTask(
        segmentations=segmentations, segmentation_key=segmentation_key, ndim=ndim, model_type=model_type,
        embedding_paths=embedding_paths, tile_shape=tile_shape, halo=halo, checkpoint_path=checkpoint_path,
        device=device, batch_size=batch_size, image_key=key,
    )
    return run_batch(
        images, output_folder, task, have_inputs_as_arrays=have_inputs_as_arrays,
        viewer=viewer, return_viewer=return_viewer, skip_done=skip_done, precompute_all=precompute_all, key=key,
    )
