import os
import warnings
from typing import List, Optional, Union, Tuple

import numpy as np
import imageio.v3 as imageio

import napari

from qtpy import QtWidgets
from qtpy.QtCore import QTimer

import torch

from .annotator import Annotator
from . import _widgets as widgets
from ._state import AnnotatorState
from ._tooltips import get_tooltip
from ._titles import get_dock_title
from ..util import load_image_data, prepare_annotation_image
from ..v2.util import DEFAULT_MODEL, resolve_default_tiling
from .._io import get_image_shape, get_input_paths
from .util import _sync_embedding_widget, _sync_tiling_widget, _validate_sam2_model_type
from ._batch import (
    BatchAnnotatorTask, BatchLayer, get_entry_name, load_batch_image, run_batch, write_label_image,
)

# The tasks supported by the unified batch annotator.
TASKS = ["Segmentation", "Tracking", "Object Classification", "Pixel Classification"]
# The inputs of the unified batch annotator.
INPUTS = ["Folder", "Selected Layers"]
# The tasks that load one segmentation per image from the segmentation folder.
SEGMENTATION_FOLDER_TASKS = ["Segmentation", "Object Classification"]


class SegmentationBatchTask(BatchAnnotatorTask):
    """Batch task for 2d/3d interactive segmentation."""

    empty_item_message = "Nothing is segmented yet. Do you wish to continue to the next image?"
    supports_previous = True

    def __init__(
        self, *, ndim, model_type, embedding_path, tile_shape, halo,
        precompute_autoseg_state, checkpoint_path, device, prefer_decoder,
        initial_segmentations, segmentation_key=None, batch_size=1,
    ):
        _validate_sam2_model_type(model_type, "segmentation")
        self.ndim = ndim
        self.model_type = model_type
        self.embedding_path = embedding_path
        self.tile_shape = tile_shape
        self.halo = halo
        self.precompute_autoseg_state = precompute_autoseg_state
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.prefer_decoder = prefer_decoder
        self.initial_segmentations = initial_segmentations
        self.segmentation_key = segmentation_key
        self.batch_size = batch_size
        self.predictor = None
        self.decoder = None

    def result_filename(self, entry, index):
        if self.have_inputs_as_arrays:
            return f"seg_{index:05}.tif"
        return get_entry_name(entry) + ".tif"

    def precompute(self, images):
        # The tool computes embeddings lazily per item in start and advance (via 'initialize_predictor',
        # which loads the model once, then reuses it across items). Here we only
        # build the per-item embedding paths. Each item is 'None' when no embedding folder is given.
        if self.embedding_path is None:
            return [None] * len(images)
        os.makedirs(self.embedding_path, exist_ok=True)
        if self.have_inputs_as_arrays:
            return [os.path.join(self.embedding_path, f"embedding_{i:05}.zarr") for i in range(len(images))]
        return [os.path.join(self.embedding_path, get_entry_name(entry) + ".zarr") for entry in images]

    def _resolve_initial_result(self, entry, index):
        # Load an existing saved result if present, otherwise an initial segmentation if provided.
        save_path = os.path.join(self.output_folder, self.result_filename(entry, index))
        if os.path.exists(save_path):
            return imageio.imread(save_path)
        if self.initial_segmentations is not None:
            initial = self.initial_segmentations[index]
            if isinstance(initial, np.ndarray):
                return initial
            return load_image_data(initial, key=self.segmentation_key, is_segmentation=True)
        return None

    def prepare(self, image, embedding_path, pbar_init=None, pbar_update=None):
        state = AnnotatorState()
        # Only the first item loads the model and its decoder. The later items reuse them.
        if self.predictor is not None:
            kwargs = dict(predictor=self.predictor, decoder=self.decoder, prefer_decoder=False)
        else:
            kwargs = dict(prefer_decoder=self.prefer_decoder)
        # The image is prepared by 'load_batch_image', so a channel axis is always the last one.
        state.image_shape = image.shape[:self.ndim]
        # Resolve the tiling per image, since the shapes can differ across the batch.
        tile_shape, halo = resolve_default_tiling(state.image_shape, self.tile_shape, self.halo, embedding_path)
        # The default is the rule of the annotator: a slice and the full volume use different predictions,
        # so the automatic segmentation computes the predictions of a volume when it needs them.
        precompute_autoseg_state = self.precompute_autoseg_state
        if precompute_autoseg_state is None:
            precompute_autoseg_state = self.ndim == 2
        state.initialize_predictor(
            image, model_type=self.model_type, save_path=embedding_path, halo=halo, tile_shape=tile_shape,
            ndim=self.ndim,
            precompute_autoseg_state=precompute_autoseg_state,
            checkpoint_path=self.checkpoint_path, batch_size=self.batch_size,
            device=self.device, use_cli=True, pbar_init=pbar_init, pbar_update=pbar_update, **kwargs,
        )
        # Capture the loaded model so subsequent items reuse it instead of reloading.
        self.predictor, self.decoder = state.predictor, state.decoder
        return tile_shape, halo

    def start(self, viewer, entry, image, embedding_path, index):
        self._add_image_layer(viewer, image)
        tile_shape, halo = self.prepare(image, embedding_path)
        self._set_image_scale(entry)

        annotator = Annotator(viewer, ndim=self.ndim, reset_state=False, image_layer=self.image_layer)
        annotator._embedding_widget.fix_image_layer(self.image_layer)
        annotator._update_image(segmentation_result=self._resolve_initial_result(entry, index))

        state = AnnotatorState()
        viewer.window.add_dock_widget(annotator, name=get_dock_title("batch_segmentation"))
        _sync_embedding_widget(
            widget=state.widgets["embeddings"],
            model_type=self.model_type if self.checkpoint_path is None else state.predictor.model_type,
            save_path=self.embedding_path, checkpoint_path=self.checkpoint_path,
            device=self.device, tile_shape=tile_shape, halo=halo,
        )
        return annotator

    def advance(self, viewer, annotator, entry, image, index, prepared):
        tile_shape, halo = prepared
        # Clear the committed segmentation first to avoid laggy removal of the previous result.
        viewer.layers["committed_objects"].data = np.zeros_like(viewer.layers["committed_objects"].data)
        segmentation_result = self._resolve_initial_result(entry, index)
        self.image_layer.rgb = image.ndim > self.ndim
        self.image_layer.data = image
        self._set_image_scale(entry)
        _sync_tiling_widget(AnnotatorState().widgets["embeddings"], tile_shape, halo)
        annotator._update_image(segmentation_result=segmentation_result)

    def has_unsaved_content(self, viewer):
        return viewer.layers["committed_objects"].data.sum() != 0

    def save_item(self, viewer, entry, index):
        save_path = os.path.join(self.output_folder, self.result_filename(entry, index))
        write_label_image(save_path, viewer.layers["committed_objects"].data)


def batch_annotator(
    images: Union[List[Union[os.PathLike, str]], List[np.ndarray]],
    output_folder: str,
    *,
    ndim: Optional[int] = None,
    model_type: str = DEFAULT_MODEL,
    embedding_path: Optional[str] = None,
    initial_segmentations: Optional[Union[List[Union[os.PathLike, str]], List[np.ndarray]]] = None,
    key: Optional[str] = None,
    segmentation_key: Optional[str] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    viewer: Optional["napari.viewer.Viewer"] = None,
    return_viewer: bool = False,
    precompute_autoseg_state: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    prefer_decoder: bool = True,
    skip_segmented: bool = True,
    batch_size: Optional[int] = 1,
    precompute_all: Optional[bool] = None,
) -> Optional["napari.viewer.Viewer"]:
    """Run the segmentation annotation tool for a batch of images (2d or 3d).

    Args:
        images: List of the file paths or list of (set of) slices for the images to be annotated.
        output_folder: The folder where the segmentation results are saved.
        ndim: The number of spatial dimensions (2 or 3). If None, auto-detected from image shape.
        model_type: The Segment Anything 2 model to use. The name must start with 'hvit_'. For the available
            models, see https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models.
        embedding_path: Filepath where to save the embeddings.
        initial_segmentations: Initial segmentations to be corrected.
            By default no initial segmentations are loaded.
            If given, the initial segmentations will be loaded into 'committed_objects'.
        key: The key for loading the images from files, see `micro_sam.util.load_image_data`.
        segmentation_key: The key for loading the initial segmentations from files.
        tile_shape: Shape of tiles for tiled embedding prediction. If `None`, reuse the tiling of
            already cached embeddings, else use the default tiling for images exceeding the in-plane
            size threshold, and pass smaller images to Segment Anything without tiling.
        halo: Shape of the overlap between tiles, which is needed to segment objects on tile borders.
            If `None`, use the default overlap whenever tiling is active.
        viewer: The viewer to which the Segment Anything functionality should be added.
            This enables using a pre-initialized viewer.
        return_viewer: Whether to return the napari viewer to further modify it before starting the tool.
            By default, does not return the napari viewer.
        precompute_autoseg_state: Whether to compute the automatic segmentation state (the decoder
            predictions) together with the embeddings. The automatic segmentation then does not run
            the image encoder again. It is ignored for a model without a decoder. By default, the
            state is computed for a 2d image and not for a volume, as in the annotator.
        checkpoint_path: Path to a custom checkpoint from which to load the SAM model.
        prefer_decoder: Whether to use decoder based instance segmentation if
            the model used has an additional decoder for instance segmentation.
            By default, set to 'True'.
        batch_size: The number of tiles / slices per model call when computing the embeddings.
            Only has an effect on a GPU. Pass None to select it per device from the free VRAM
            (SAM2 only). By default a single tile / slice is used.
        skip_segmented: Whether existing output files mark images as completed. If True, resume at
            the first image without an output and skip any later completed images. If False, start
            at the first image and load existing segmentations into the 'committed_objects' layer.
        precompute_all: Whether to compute the embeddings of all images before the annotation starts.
            Otherwise the tool computes the embeddings of an image when it loads the image. This needs
            an embedding path. By default the embeddings are computed at the start if there is an embedding path.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    if initial_segmentations is not None and len(initial_segmentations) != len(images):
        raise ValueError(
            "You passed initial segmentations, but the number of images and segmentations is not the same: "
            f"{len(images)} != {len(initial_segmentations)}."
        )

    have_inputs_as_arrays = isinstance(images[0], np.ndarray)

    # Derive the dimensionality from the first image if not given, and load every image with it.
    if ndim is None:
        ndim = load_batch_image(images[0], key=key)[1]

    task = SegmentationBatchTask(
        ndim=ndim, model_type=model_type, embedding_path=embedding_path,
        tile_shape=tile_shape, halo=halo,
        precompute_autoseg_state=precompute_autoseg_state,
        checkpoint_path=checkpoint_path, device=device, prefer_decoder=prefer_decoder,
        initial_segmentations=initial_segmentations, segmentation_key=segmentation_key, batch_size=batch_size,
    )
    return run_batch(
        images, output_folder, task, have_inputs_as_arrays=have_inputs_as_arrays,
        viewer=viewer, return_viewer=return_viewer, skip_done=skip_segmented, precompute_all=precompute_all, key=key,
    )


def image_folder_annotator(
    input_folder: str,
    output_folder: str,
    *,
    ndim: Optional[int] = None,
    pattern: str = "*",
    initial_segmentation_folder: Optional[str] = None,
    initial_segmentation_pattern: str = "*",
    viewer: Optional["napari.viewer.Viewer"] = None,
    return_viewer: bool = False,
    **kwargs
) -> Optional["napari.viewer.Viewer"]:
    """Run the segmentation annotation tool for a batch of images (2d or 3d) in a folder.

    Args:
        input_folder: The folder with the images to be annotated.
        output_folder: The folder where the segmentation results are saved.
        ndim: The number of spatial dimensions (2 or 3). If None, auto-detected from image shape.
        pattern: The glob pattern for loading files from `input_folder`.
            By default all files and zarr / n5 containers will be loaded.
        initial_segmentation_folder: A folder with initial segmentation results.
            By default no initial segmentations are loaded.
        initial_segmentation_pattern: The glob pattern for loading files from `initial_segmentation_folder`.
        viewer: The viewer to which the Segment Anything functionality should be added.
            This enables using a pre-initialized viewer.
        return_viewer: Whether to return the napari viewer to further modify it before starting the tool.
            By default, does not return the napari viewer.
        kwargs: The keyword arguments for `micro_sam.sam_annotator.batch_annotator.batch_annotator`,
            e.g. `key` and `segmentation_key` for loading container files.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    image_files = get_input_paths(input_folder, pattern)
    if initial_segmentation_folder is None:
        initial_segmentations = None
    else:
        initial_segmentations = get_input_paths(initial_segmentation_folder, initial_segmentation_pattern)

    return batch_annotator(
        image_files, output_folder, ndim=ndim,
        initial_segmentations=initial_segmentations,
        viewer=viewer, return_viewer=return_viewer, **kwargs
    )


def _hide_layout_widgets(item):
    """Recursively hide every widget held by a layout item.

    Used to hide the embedding widget's top image / model row once its model dropdown has been
    relocated next to the launcher's Task dropdown.
    """
    if item is None:
        return
    layout = item.layout()
    if layout is None:
        widget = item.widget()
        if widget is not None:
            widget.hide()
        return
    for i in range(layout.count()):
        _hide_layout_widgets(layout.itemAt(i))


def _get_entry_ndim(entry, ndim):
    """Get the spatial dimensionality of a `BatchLayer` from its shape. This does not load the data."""
    image = np.broadcast_to(np.zeros(1, dtype="uint8"), entry.data.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prepare_annotation_image(image, ndim=ndim)[1]


class BatchAnnotator(widgets._WidgetBase):
    def __init__(self, viewer: napari.Viewer, parent=None):
        super().__init__(parent=parent)
        self._viewer = viewer

        # Compose all of the console's menus inside a single scrollable, bordered container (a
        # QGroupBox, matching the bordered boxes the annotators wrap their sections in), so it reads
        # as one panel and scrolls when the (expanded) embedding settings make it taller than the dock.
        self._content = QtWidgets.QGroupBox()
        self._content.setLayout(QtWidgets.QVBoxLayout())

        # Create the UI: options + the embedded model / embedding settings.
        self._create_options()

        # Add the run button to trigger the embedding computation.
        self.run_button = QtWidgets.QPushButton("Annotate Images")
        self.run_button.clicked.connect(self.__call__)
        self._content.layout().addWidget(self.run_button)

        # Pack the menus to the top: the dock's extra vertical space collapses below the button
        # instead of being distributed as fixed gaps between the rows.
        self._content.layout().addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._content)
        self.layout().addWidget(scroll)

        self._rebuilt_on_show = False

    def showEvent(self, event):
        # napari 0.9 caps the height of dock widget content at its size hint (napari/napari#9393).
        size_policy = self.sizePolicy()
        size_policy_enum = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
        size_policy.setVerticalPolicy(size_policy_enum.Expanding)
        self.setSizePolicy(size_policy)

        # The first embedding widget is built before napari styles the console, so its path fields keep
        # the wider default font and the console opens wider than it is after any task change. Build it
        # once more here, under the same conditions as a task change, so the width stays the same.
        super().showEvent(event)
        if not self._rebuilt_on_show:
            self._rebuilt_on_show = True
            self._rebuild_embedding_widget()

    def _create_options(self):
        self.input = "Folder"
        self.input_dropdown, layout = self._add_choice_param(
            "input", self.input, INPUTS, title="Input", tooltip=get_tooltip("batch_annotator", "input"),
        )
        # The dropdown takes the extra width of the row.
        size_policy = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
        self.input_dropdown.setSizePolicy(size_policy.Expanding, size_policy.Fixed)
        self._content.layout().addLayout(layout)

        # The input selector shows either this summary of the selected layers or the folder options.
        self._layers_label = QtWidgets.QLabel()
        self._layers_label.setToolTip(get_tooltip("batch_annotator", "layers"))
        self._layers_label.setWordWrap(True)
        self._layers_label.setVisible(False)
        self._content.layout().addWidget(self._layers_label)

        self._folder_container = QtWidgets.QWidget()
        folder_layout = QtWidgets.QVBoxLayout()
        folder_layout.setContentsMargins(0, 0, 0, 0)
        self._folder_container.setLayout(folder_layout)
        self._content.layout().addWidget(self._folder_container)

        self.folder = None
        self._folder_textbox, layout = self._add_path_param(
            "folder", self.folder, "directory",
            title="Input Folder", placeholder="Folder with images ...",
            tooltip=get_tooltip("batch_annotator", "folder")
        )
        folder_layout.addLayout(layout)
        self._folder_label = layout.itemAt(0).widget()

        # File pattern qualifying the input folder: which files form the batch.
        self.pattern = "*"
        self._pattern_param, layout = self._add_string_param(
            "pattern", self.pattern, tooltip=get_tooltip("batch_annotator", "pattern")
        )
        folder_layout.addLayout(layout)
        self._pattern_label = layout.itemAt(0).widget()

        # Key for container files (zarr, n5, ome-zarr, hdf5). Empty: select the image automatically.
        self.key = ""
        self._key_param, layout = self._add_string_param(
            "key", self.key, tooltip=get_tooltip("batch_annotator", "key")
        )
        folder_layout.addLayout(layout)

        # The task selector shows or hides the segmentation folder. The default task uses it, so it starts visible.
        self.segmentation_folder = None
        self.segmentation_pattern = "*"
        self._seg_folder_container = QtWidgets.QWidget()
        seg_layout = QtWidgets.QVBoxLayout()
        seg_layout.setContentsMargins(0, 0, 0, 0)
        _, path_layout = self._add_path_param(
            "segmentation_folder", self.segmentation_folder, "directory",
            title="Segmentation Folder", placeholder="Folder with segmentations (optional) ...",
            tooltip=get_tooltip("batch_annotator", "segmentation_folder"),
        )
        seg_layout.addLayout(path_layout)
        self._seg_folder_label = path_layout.itemAt(0).widget()
        self.segmentation_key = ""
        _, key_layout = self._add_string_param(
            "segmentation_key", self.segmentation_key, title="segmentation key",
            tooltip=get_tooltip("batch_annotator", "segmentation_key"),
        )
        seg_layout.addLayout(key_layout)
        self._seg_folder_container.setLayout(seg_layout)
        self._seg_folder_container.setVisible(True)
        self._content.layout().addWidget(self._seg_folder_container)

        self.output_folder = None
        _, layout = self._add_path_param(
            "output_folder", self.output_folder, "directory",
            title="Output Folder", placeholder="Folder to save the results ...",
            tooltip=get_tooltip("batch_annotator", "output_folder")
        )
        self._content.layout().addLayout(layout)
        self._output_label = layout.itemAt(0).widget()

        # 'Continue Annotation' (segmentation only) gets its own row. Inside the output folder row its
        # width would widen the whole console whenever the segmentation task is selected.
        self.continue_annotation = True
        self.continue_annotation_checkbox = self._add_boolean_param(
            "continue_annotation", self.continue_annotation, title="Continue Annotation",
            tooltip=get_tooltip("batch_annotator", "continue_annotation"),
        )
        self._content.layout().addWidget(self.continue_annotation_checkbox)

        # Model dropdown on top, then the Task dropdown below it (stacked). The model dropdown is owned
        # by the embedded embedding widget and relocated into '_model_row' in '_rebuild_embedding_widget'.
        self._model_row = QtWidgets.QHBoxLayout()
        self._content.layout().addLayout(self._model_row)
        self._model_label = None
        self._relocated_model_dropdown = None

        self.task = "Segmentation"
        self.task_dropdown, task_layout = self._add_choice_param(
            "task", self.task, TASKS, title="Task", tooltip=get_tooltip("batch_annotator", "task"),
        )
        self.task_dropdown.setSizePolicy(size_policy.Expanding, size_policy.Fixed)
        self._content.layout().addLayout(task_layout)
        self._task_label = task_layout.itemAt(0).widget()

        # Embedded model / embedding settings, reusing the annotator's embedding widget so the model
        # family/size, image-dimensions and tiling controls (and, for the classifier tasks, the
        # 'Advanced Models' selector) are not duplicated. Swapped to match the selected task.
        self._embedding_container = QtWidgets.QWidget()
        self._embedding_container.setLayout(QtWidgets.QVBoxLayout())
        self._embedding_container.layout().setContentsMargins(0, 0, 0, 0)
        self._content.layout().addWidget(self._embedding_container)
        self._embedding_widget = None
        self._rebuild_embedding_widget()

        # Swap the embedding widget + toggle the segmentation folder on task change, and re-judge the
        # default tiling from the first image when the input folder or pattern changes.
        self.task_dropdown.currentTextChanged.connect(self._on_task_changed)
        self._folder_textbox.textChanged.connect(self._update_default_tiling)
        self._pattern_param.textChanged.connect(self._update_default_tiling)
        self._key_param.textChanged.connect(self._update_default_tiling)
        self.input_dropdown.currentTextChanged.connect(self._on_input_changed)
        self._viewer.layers.selection.events.changed.connect(self._on_layer_selection_changed)

    def _build_embedding_widget(self):
        # The classifier tasks use the classification embedding widget. Its 'Advanced Models' selector also
        # offers SAM1. Tracking uses the timeseries widget. Segmentation uses the default widget.
        if self.task in ("Object Classification", "Pixel Classification"):
            ew = widgets.ClassificationEmbeddingWidget(ndim_choice=True, precompute_all_choice=True)
        elif self.task == "Tracking":
            ew = widgets.EmbeddingWidget(is_timeseries=True, precompute_all_choice=True)
        else:
            ew = widgets.EmbeddingWidget(ndim_choice=True, precompute_all_choice=True)
        # The launcher works on a folder and the harness computes embeddings itself, so the
        # 'Compute Embeddings' button is not needed. The rebuild hides the image and model row,
        # after it moves the model dropdown next to the Task dropdown.
        ew.run_button.hide()
        return ew

    def _rebuild_embedding_widget(self, *args):
        # Drop the previous embedding widget and the model row relocated from it.
        if self._model_label is not None:
            self._model_label.setParent(None)
            self._model_label.deleteLater()
            self._model_label = None
        if self._relocated_model_dropdown is not None:
            self._relocated_model_dropdown.setParent(None)
            self._relocated_model_dropdown.deleteLater()
            self._relocated_model_dropdown = None
        if self._embedding_widget is not None:
            self._embedding_widget.setParent(None)
            self._embedding_widget.deleteLater()

        self._embedding_widget = self._build_embedding_widget()
        self._embedding_container.layout().addWidget(self._embedding_widget)

        # Relocate the model-family dropdown into the model row (above Task), then hide the now-empty
        # image / model row at the top of the embedding widget.
        self._model_label = QtWidgets.QLabel("Model")
        self._relocated_model_dropdown = self._embedding_widget.model_family_dropdown
        # The dropdown takes the extra width of the row, as in the Task row.
        size_policy = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
        self._relocated_model_dropdown.setSizePolicy(size_policy.Expanding, size_policy.Fixed)
        self._model_row.addWidget(self._model_label)
        self._model_row.addWidget(self._relocated_model_dropdown)
        _hide_layout_widgets(self._embedding_widget.layout().itemAt(0))

        # One label column for the launcher rows and the embedded embedding settings.
        widgets._make_panel(self._content)

        self._update_default_tiling()

    def _use_layers(self):
        return self.input == "Selected Layers"

    def _get_selected_layers(self):
        # The selection has no order, so use the order of the layer list.
        selection = self._viewer.layers.selection
        return [layer for layer in self._viewer.layers if isinstance(layer, napari.layers.Image) and layer in selection]

    def _update_segmentation_folder_visibility(self):
        # The tool cannot match the layers to the segmentations in a folder.
        self._seg_folder_container.setVisible(self.task in SEGMENTATION_FOLDER_TASKS and not self._use_layers())

    def _on_input_changed(self, *args):
        self.input = self.input_dropdown.currentText()
        self._folder_container.setVisible(not self._use_layers())
        self._layers_label.setVisible(self._use_layers())
        self._update_segmentation_folder_visibility()
        self._on_layer_selection_changed()

    def _on_layer_selection_changed(self, *args):
        # The viewer still sends events after the user closes the launcher. Then Qt raises a RuntimeError.
        try:
            if not self._use_layers():
                return
            n_layers = len(self._get_selected_layers())
            self._layers_label.setText(
                f"{n_layers} image layer{'s' if n_layers > 1 else ''} selected." if n_layers
                else "Select the images in the layer list."
            )
            self._update_default_tiling()
        except RuntimeError:
            return

    def _on_task_changed(self, *args):
        self.task = self.task_dropdown.currentText()
        self._update_segmentation_folder_visibility()
        self.continue_annotation_checkbox.setVisible(self.task == "Segmentation")
        self._rebuild_embedding_widget()

    def _update_default_tiling(self, *args):
        # Judge default tiling from the first image in the batch, mirroring the embedding widget's
        # per-image auto-tiling (which keys off a selected layer that the launcher does not have).
        ew = self._embedding_widget
        if ew is None:
            return
        if self._use_layers():
            layers = self._get_selected_layers()
            if layers:
                shape = BatchLayer.from_layer(layers[0]).data.shape
                ew._apply_default_tiling_for_shape(shape[:-1] if layers[0].rgb else shape)
            return
        if not self.folder:
            return
        files = self._image_files()
        if not files:
            return
        try:
            shape = get_image_shape(files[0], key=self.key or None)
        except Exception:
            return
        # Drop a trailing channel axis (RGB/RGBA) for the in-plane size judgement.
        spatial = shape[:-1] if (len(shape) >= 3 and shape[-1] in (3, 4)) else shape
        ew._apply_default_tiling_for_shape(spatial)

    def _validate_layers(self):
        layers = self._get_selected_layers()
        msg = ""
        if not layers:
            msg += "No image layer is selected. Select the images in the layer list. "
        if self.output_folder is None:
            msg += "The output folder is missing."
        if msg:
            return widgets._generate_message("error", msg)

        # The result files use the names of the layers. Some file systems ignore the case.
        entries = [BatchLayer.from_layer(layer) for layer in layers]
        names = [entry.name.lower() for entry in entries]
        duplicates = [layer.name for layer, name in zip(layers, names) if names.count(name) > 1]
        if duplicates:
            return widgets._generate_message(
                "error", f"The layers {', '.join(duplicates)} have the same result file. Rename these layers."
            )

        # A batch uses one dimensionality for all images.
        ndim = 3 if self.task == "Tracking" else self._embedding_widget._ndim_override()
        ndims = {}
        for layer, entry in zip(layers, entries):
            try:
                ndims[layer.name] = _get_entry_ndim(entry, ndim)
            except ValueError as e:
                return widgets._generate_message("error", f"The layer '{layer.name}' is not supported. {e}")
        if len(set(ndims.values())) > 1:
            description = ", ".join(f"{name} ({value}d)" for name, value in ndims.items())
            return widgets._generate_message(
                "error", f"The layers have different dimensions: {description}. Select only 2d or only 3d images."
            )
        return False

    def _validate_inputs(self):
        if self._use_layers():
            return self._validate_layers()

        missing_data = self.folder is None or len(self._image_files()) == 0
        missing_output = self.output_folder is None
        if missing_data or missing_output:
            msg = ""
            if missing_data:
                msg += "The input folder is missing or empty. "
            if missing_output:
                msg += "The output folder is missing."
            return widgets._generate_message("error", msg)

        # With a segmentation folder, the number of images and segmentations must match.
        if self.task in SEGMENTATION_FOLDER_TASKS and self.segmentation_folder:
            n_img = len(self._image_files())
            n_seg = len(self._segmentation_files())
            if n_img != n_seg:
                return widgets._generate_message(
                    "error", f"The number of images ({n_img}) and segmentations ({n_seg}) does not match."
                )
        return False

    def _image_files(self):
        return get_input_paths(self.folder, self.pattern or "*")

    def _segmentation_files(self):
        return get_input_paths(self.segmentation_folder, self.segmentation_pattern)

    def _embedding_paths_for(self, images):
        # Per-item embedding zarr paths under the chosen folder (the batch classification functions
        # take an explicit list); 'None' when no embedding folder is set.
        save_path = self._embedding_widget.embeddings_save_path
        if not save_path:
            return None
        os.makedirs(save_path, exist_ok=True)
        return [os.path.join(save_path, get_entry_name(entry) + ".zarr") for entry in images]

    def __call__(self, skip_validate=False):
        ew = self._embedding_widget
        ew._validate_model_type_and_custom_weights()

        if not skip_validate and self._validate_inputs():
            return

        ew._maybe_warn_cpu()

        # The progress bars process the Qt events, so a second click could start a nested batch.
        self.run_button.setEnabled(False)
        launched = False
        try:
            launched = self._launch()
        except widgets.JobCancelled:
            pass
        finally:
            if not launched:
                self._enable_run_button()

    def _enable_run_button(self):
        try:
            self.run_button.setEnabled(True)
        except RuntimeError:  # Qt already deleted the launcher, because the user closed napari.
            pass

    def _launch(self):
        """Start the batch with the current settings. Returns whether the batch opened."""
        ew = self._embedding_widget

        # Only forward tiling params when tiling is enabled (the tile/halo defaults are nonzero even
        # when tiling is 'no'). 'ndim' comes from the image-dimensions dropdown (None = auto-detect).
        if ew.tiling == "yes":
            tile_shape, halo = widgets._process_tiling_inputs(ew.tile_x, ew.tile_y, ew.halo_x, ew.halo_y)
        else:
            tile_shape, halo = None, None
        ndim = ew._ndim_override()

        common = dict(
            model_type=ew.model_type, tile_shape=tile_shape, halo=halo,
            checkpoint_path=ew.custom_weights, device=ew.device, batch_size=ew._effective_batch_size(),
            precompute_all=bool(ew.precompute_all and ew.embeddings_save_path),
            viewer=self._viewer, return_viewer=True,
        )
        # None selects the default of the segmentation task.
        precompute_autoseg_state = None if ew.cache_state else False

        layers = self._get_selected_layers() if self._use_layers() else []
        if layers:
            images = [BatchLayer.from_layer(layer) for layer in layers]
        else:
            images = self._image_files()
            common["key"] = self.key or None

        if self.task == "Segmentation" and layers:
            launched_viewer = batch_annotator(
                images, self.output_folder, ndim=ndim, embedding_path=ew.embeddings_save_path,
                skip_segmented=bool(self.continue_annotation),
                precompute_autoseg_state=precompute_autoseg_state, **common,
            )
        elif self.task == "Segmentation":
            launched_viewer = image_folder_annotator(
                input_folder=self.folder, output_folder=self.output_folder, ndim=ndim,
                pattern=self.pattern or "*", embedding_path=ew.embeddings_save_path,
                initial_segmentation_folder=self.segmentation_folder or None,
                initial_segmentation_pattern=self.segmentation_pattern,
                segmentation_key=self.segmentation_key or None,
                skip_segmented=bool(self.continue_annotation),
                precompute_autoseg_state=precompute_autoseg_state, **common,
            )
        else:
            if self.task == "Tracking":
                from .annotator_tracking import batch_tracking_annotator
                launched_viewer = batch_tracking_annotator(
                    images, self.output_folder, embedding_path=ew.embeddings_save_path, **common,
                )
            else:
                embedding_paths = self._embedding_paths_for(images)
                if self.task == "Pixel Classification":
                    from .pixel_classifier import batch_pixel_classifier
                    launched_viewer = batch_pixel_classifier(
                        images, self.output_folder, embedding_paths=embedding_paths, ndim=ndim, **common,
                    )
                else:
                    # Object Classification: load the per-image segmentations if a folder is given.
                    from .object_classifier import batch_object_classifier
                    seg_files = None
                    if self.segmentation_folder and not layers:
                        seg_files = self._segmentation_files()
                    launched_viewer = batch_object_classifier(
                        images, seg_files, self.output_folder, embedding_paths=embedding_paths, ndim=ndim,
                        segmentation_key=self.segmentation_key or None, **common,
                    )

        # A batch function returns None when all results already exist and continuing is enabled.
        # Keep this launcher available so the user can restart for review or choose another output.
        if launched_viewer is None:
            message = "All images have already been annotated. "
            if self.task == "Segmentation":
                message += (
                    "To review or edit them, uncheck 'Continue Annotation' and start the batch annotator again, "
                    "or choose a different output folder."
                )
            else:
                message += "Choose a different output folder to start another batch."
            widgets._generate_message("info", message)
            return False

        # The batch shows the images in its own layer, so hide the selected layers.
        for layer in layers:
            layer.visible = False

        # The console has done its job (task + settings are locked in for this session); remove it so
        # the annotator has the screen to itself.
        self._dismiss()
        return True

    def _dismiss(self):
        # Remove the console dock after a successful launch. Deferred so it runs after this click
        # handler returns (deleting the widget mid-handler is unsafe); a no-op if the console was not
        # added as a dock (e.g. in tests that construct it directly).
        def _remove():
            try:
                self._viewer.window.remove_dock_widget(self)
            except Exception:
                pass
        QTimer.singleShot(0, _remove)
