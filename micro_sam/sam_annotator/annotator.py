from typing import Optional, Tuple, Union

import numpy as np

import napari
from qtpy import QtCore
from napari.utils.notifications import show_info

import torch

from .. import util
from . import util as vutil
from . import _widgets as widgets
from ._state import AnnotatorState
from ._titles import get_dock_title
from ._annotator import _AnnotatorBase
from ..v2.util import DEFAULT_MODEL, resolve_default_tiling
from .util import _sync_embedding_widget, _validate_sam2_model_type


def detect_ndim_from_viewer(viewer: "napari.viewer.Viewer") -> int:
    """Detect the dimensionality from image layers already loaded in the viewer.

    Used when the annotator is launched as a napari plugin widget without an explicit
    ndim. Falls back to 2 when no image has been loaded yet, e.g. when the widget is
    opened from the napari Plugins menu before any image is added.

    Args:
        viewer: The napari viewer.

    Returns:
        The detected number of spatial dimensions (2 or 3).
    """
    image_layers = [layer for layer in viewer.layers if isinstance(layer, napari.layers.Image)]
    if image_layers:
        # Use the normalizer so it handles singletons and channels. Unsupported inputs
        # default to 2D here so the widget can open. Then '_on_image_selection_changed'
        # reports the issue to the user instead of crashing construction.
        try:
            return vutil.prepare_annotation_image(image_layers[0].data)[1]
        except ValueError:
            return 2
    return 2


class Annotator(_AnnotatorBase):
    """Unified annotator for 2D and 3D images.

    This class handles both 2D and 3D annotation, with dimensionality
    controlled by the `ndim` parameter or auto-detected from the image.
    """

    def _create_embedding_widget(self):
        # Expose the 'image dimensions' (ndim) override here: the segmentation annotator is the only
        # one that wires it into image normalization (it handles both 2d and 3d data).
        return widgets.EmbeddingWidget(ndim_choice=True)

    def _get_widgets(self):
        """Create the widgets for the segmentation annotator.

        The interactive segmentation widget merges the prompt menu, the segment and the
        clear controls into a single ndim-aware widget placed right after the embeddings.
        """
        # Automatic segmentation needs a segmentation decoder. At startup the decoder is not loaded yet
        # (only on 'Compute Embeddings'), so also treat the default model as decoder-capable when it
        # has a registered decoder - otherwise the widget would start disabled for the Microscopy
        # default. This is re-synced after compute via '_sync_autosegment_widget' once the actual
        # decoder is known.
        from ..v2.util import DEFAULT_MODEL, has_registered_decoder
        with_decoder = AnnotatorState().decoder is not None or has_registered_decoder(DEFAULT_MODEL)
        return {
            "interactive": widgets.InteractiveSegmentationWidget(
                self._viewer, ndim=self._ndim, prompt_widget=self._prompt_widget,
            ),
            "autosegment": widgets.AutoSegmentWidget(
                self._viewer, with_decoder=with_decoder, volumetric=(self._ndim == 3),
            ),
            "commit": widgets.commit(),
        }

    def _create_keybindings(self):
        """Bind the keys to the merged interactive segmentation widget."""
        interactive = self._widgets["interactive"]

        @self._viewer.bind_key("s", overwrite=True)
        def _segment(viewer):
            interactive.segment(viewer)

        # We also need to over-write the keybindings for the prompt layers.
        # See https://github.com/napari/napari/issues/7302 for details.
        prompt_layer = self._viewer.layers["prompts"]
        point_prompt_layer = self._viewer.layers["point_prompts"]

        @prompt_layer.bind_key("s", overwrite=True)
        def _segment_prompts(event):
            interactive.segment(self._viewer)

        @point_prompt_layer.bind_key("s", overwrite=True)
        def _segment_point_prompts(event):
            interactive.segment(self._viewer)

        # The layer the key reached is the active one, so it goes first: only it relabels a selected
        # scribble. The viewer-level fallback below has no active prompt layer, so it relabels none.
        @prompt_layer.bind_key("t", overwrite=True)
        def _toggle_shape_prompt_label(event=None):
            vutil.toggle_label(self._shape_prompt_layer, self._point_prompt_layer)

        @point_prompt_layer.bind_key("t", overwrite=True)
        def _toggle_point_prompt_label(event=None):
            vutil.toggle_label(self._point_prompt_layer, self._shape_prompt_layer)

        @self._viewer.bind_key("c", overwrite=True)
        def _commit(viewer):
            if not widgets._job_running():
                self._widgets["commit"](viewer)

        @self._viewer.bind_key("t", overwrite=True)
        def _toggle_label(event=None):
            vutil.toggle_label(self._point_prompt_layer, self._shape_prompt_layer)

        @self._viewer.bind_key("Shift-C", overwrite=True)
        def _clear_annotations(viewer):
            interactive.clear(viewer)

    def __init__(
        self,
        viewer: "napari.viewer.Viewer",
        ndim: Optional[int] = None,
        reset_state: bool = True,
        image_layer: Optional["napari.layers.Image"] = None,
    ) -> None:
        """Create the annotator GUI.

        Args:
            viewer: The napari viewer.
            ndim: The number of spatial dimensions (2 or 3). If None, auto-detected from the image.
            reset_state: Whether to reset the annotator state.
            image_layer: The image layer to select. If None, the widget selects the first image layer of the viewer.

        Raises:
            ValueError: If ndim is invalid or doesn't match the image shape.
        """
        # Auto-detect ndim when launched as a napari widget without an explicit ndim.
        # Detect from an already-loaded image layer, defaulting to 2D when none is present
        # (e.g. when the widget is opened from the napari Plugins menu before loading an image).
        if ndim is None:
            ndim = detect_ndim_from_viewer(viewer)

        # Validate ndim
        if ndim not in (2, 3):
            raise ValueError(f"Invalid ndim: {ndim}. Expected 2 or 3.")

        super().__init__(viewer=viewer, ndim=ndim)

        # Set the expected annotator class to the state.
        state = AnnotatorState()

        # Reset the state.
        if reset_state:
            state.reset_state()

        state.annotator = self

        # The names of the image handlers that wait for the running background job.
        self._deferred_image_handlers = set()

        if image_layer is not None:
            self._embedding_widget.select_image_layer(viewer, image_layer)

        # Rebuild the annotator if an image with a different dimensionality is selected as input.
        # This handles loading e.g. a 3D image after the widget was opened from the Plugins menu.
        self._embedding_widget.image_selection.changed.connect(self._on_image_selection_changed)

        # Re-normalize when the user changes the 'image dimensions' (ndim) override.
        if getattr(self._embedding_widget, "ndim_choice", False):
            self._embedding_widget.image_ndim_dropdown.currentTextChanged.connect(self._on_ndim_mode_changed)

        # Normalize and align to any image that is already selected (e.g. opened from the
        # Plugins menu after an image was loaded, so no selection-changed event will fire).
        self._on_image_selection_changed()

    def _defer_during_job(self, handler):
        """Run an image handler after the running background job.

        The image handlers reset the state and rebuild the layers, which the job still uses.

        Args:
            handler: The image handler, a method of this class without arguments.

        Returns:
            Whether a job runs. If no job runs, the function does not call the handler.
        """
        name = handler.__name__

        def run():
            self._deferred_image_handlers.discard(name)
            # Qt raises a RuntimeError if the user closed the annotator while the job ran.
            try:
                self.isVisible()
            except RuntimeError:
                return
            handler()

        if name in self._deferred_image_handlers:
            return True
        if not widgets._run_after_job(run):
            return False
        # The user sees one message, also if both image handlers wait.
        if not self._deferred_image_handlers:
            show_info("The annotator changes the image when the running computation finishes.")
        self._deferred_image_handlers.add(name)
        return True

    def _on_image_selection_changed(self, *args):
        """Normalize the selected image and rebuild the annotator if its dimensionality changed."""
        # Skip while we replace the image layer ourselves during normalization.
        if self._suppress_selection_rebuild:
            return
        if self._defer_during_job(self._on_image_selection_changed):
            return
        image_layer = self._embedding_widget.image_selection.get_value()
        if image_layer is None:
            return
        # Squeeze singletons and map channels to RGB, replacing the image layer if needed,
        # so the image, segmentation and prompt layers all stay aligned. The 'image dimensions'
        # override (auto/2d/3d) disambiguates multi-channel inputs. Unsupported inputs (e.g. 3D
        # volumes with a channel axis) are reported instead of crashing the widget.
        ndim = self._embedding_widget._ndim_override()
        try:
            # The viewer fails if the layer is replaced while it is inserted.
            if self._inserting_layer and self._normalize_image(image_layer, ndim=ndim)[-1]:
                QtCore.QTimer.singleShot(0, self._on_image_selection_changed)
                return
            image_layer, ndim = self._maybe_normalize_image_layer(image_layer, ndim=ndim)
        except ValueError as e:
            show_info(str(e))
            return

        # Detect an actual change of the selected image, tracked by layer identity (the state's
        # 'image_name' is not reliably set on every code path, so we don't depend on it). The first
        # call (during setup) just records the image and does not reset. A later switch to a
        # different image layer triggers the reset below.
        previous_layer = getattr(self, "_last_image_layer", None)
        image_changed = previous_layer is not None and image_layer is not previous_layer
        self._last_image_layer = image_layer

        # When the selected image changes, reset everything so the tool behaves as if it was just
        # opened on the new image: the precomputed embeddings, the model and everything derived from
        # them belong to the previous image and must not be reused (they can even differ in
        # dimensionality, e.g. 3D volume -> 2D image). 'reset_state' clears the state. Resetting the
        # (shared, kept) embedding widget inputs restores the default model, tiling and save path. The
        # forced rebuild recreates the dimension-specific widgets and napari layers, so all
        # checkboxes are back to defaults, the autosegment cache is gone and the prompt / segmentation
        # layers are cleared. The user recomputes embeddings for the new image via 'Compute Embeddings'.
        if image_changed:
            AnnotatorState().reset_state()
            self._embedding_widget._reset_inputs_to_defaults()
            self._rebuild_for_ndim(ndim, force=True)
            return

        if ndim != self._ndim:
            self._rebuild_for_ndim(ndim)

    def _on_ndim_mode_changed(self, *args):
        """Re-interpret the current image when the 'image dimensions' override changes.

        Unlike selecting a different image, this keeps the embedding-widget inputs (model, tiling and
        the override itself); it only re-normalizes, clears the now-invalid embeddings / prompts and
        rebuilds the layers for the resulting dimensionality.
        """
        if self._suppress_selection_rebuild:
            return
        if self._defer_during_job(self._on_ndim_mode_changed):
            return
        image_layer = self._embedding_widget.image_selection.get_value()
        if image_layer is None:
            return
        try:
            image_layer, ndim = self._maybe_normalize_image_layer(
                image_layer, ndim=self._embedding_widget._ndim_override()
            )
        except ValueError as e:
            # The chosen override (e.g. '3d' on a 2D image) cannot be applied: warn in a modal dialog,
            # recommend 'auto', and revert the dropdown to 'auto' so the tool is not stuck on the
            # invalid choice.
            from qtpy import QtWidgets
            QtWidgets.QMessageBox.warning(
                self, "Invalid image dimensions",
                f"{e}\n\nThis dimensionality cannot be applied to the selected image. "
                "Switching back to 'auto', which is recommended for automatic dimensionality detection.",
                QtWidgets.QMessageBox.Ok,
            )
            dropdown = self._embedding_widget.image_ndim_dropdown
            dropdown.blockSignals(True)
            dropdown.setCurrentText("auto")
            self._embedding_widget.image_ndim_mode = "auto"
            dropdown.blockSignals(False)
            return

        # No effective change (same layer and dimensionality): keep the current work.
        if image_layer is getattr(self, "_last_image_layer", None) and ndim == self._ndim:
            return

        self._last_image_layer = image_layer
        AnnotatorState().reset_state()
        self._rebuild_for_ndim(ndim, force=True)


def _store_decoder_predictions(state, image, ndim, model_type):
    """Store the decoder predictions on disk and open them lazily."""
    from ..precompute_state import get_decoder_predictions
    from ..v2.util import load_normalization_bounds

    if ndim not in (2, 3):
        raise ValueError("The annotator can show the decoder predictions only for an image or a volume.")
    if state.decoder is None:
        name = getattr(state.predictor, "model_type", model_type)
        raise ValueError(
            f"There is no decoder for the model '{name}', so the annotator cannot show the decoder predictions. "
            "Use a model that has a decoder, with 'prefer_decoder=True'."
        )

    # The automatic segmentation widget reads the predictions from the same Zarr.
    tile_shape, halo = state.embedding_tiling()
    prediction, _ = get_decoder_predictions(
        state.predictor, state.decoder, image, ndim, state.decoder_prediction_path(cache=True, on_disk=True),
        tile_shape=tile_shape, halo=halo, data_signature=state.data_signature, devices=state.inference_devices,
        norm_bounds=load_normalization_bounds(state.embedding_path) if ndim == 3 else None,
    )
    return prediction


def annotator(
    image: np.ndarray,
    *,
    ndim: Optional[int] = None,
    embedding_path: Optional[Union[str, util.ImageEmbeddings]] = None,
    segmentation_result: Optional[np.ndarray] = None,
    model_type: str = DEFAULT_MODEL,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    return_viewer: bool = False,
    viewer: Optional["napari.viewer.Viewer"] = None,
    precompute_autoseg_state: bool = False,
    checkpoint_path: Optional[str] = None,
    decoder_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    prefer_decoder: bool = True,
    view_decoder_predictions: bool = False,
) -> Optional["napari.viewer.Viewer"]:
    """Start the annotation tool for a given image.

    Args:
        image: The image data (2D or 3D).
        ndim: The number of spatial dimensions (2 or 3). If None, auto-detected from image shape.
        embedding_path: Filepath where to save the embeddings
            or the precompted image embeddings computed by `precompute_image_embeddings`.
        segmentation_result: An initial segmentation to load.
            This can be used to correct segmentations with Segment Anything or to save and load progress.
            The segmentation will be loaded as the 'committed_objects' layer.
        model_type: The Segment Anything 2 model to use. The name must start with 'hvit_'. For the available
            models, see https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models.
        tile_shape: Shape of tiles for tiled embedding prediction. If `None`, reuse the tiling of
            already cached embeddings, else use the default tiling for images exceeding the in-plane
            size threshold, and pass smaller images to Segment Anything without tiling.
        halo: Shape of the overlap between tiles, which is needed to segment objects on tile borders.
            If `None`, use the default overlap whenever tiling is active.
        return_viewer: Whether to return the napari viewer to further modify it before starting the tool.
            By default, does not return the napari viewer.
        viewer: The viewer to which the Segment Anything functionality should be added.
            This enables using a pre-initialized viewer.
        precompute_autoseg_state: Whether to precompute the automatic segmentation state (the decoder
            predictions). It is ignored for a model without a decoder. Without an embedding path, the
            state is kept in a temporary file. This will take more time when precomputing embeddings, but will then
            make automatic segmentation much faster. By default, set to 'False'.
        checkpoint_path: Path to a custom checkpoint from which to load the SAM model.
        decoder_path: Path to a custom decoder checkpoint from which to load the `micro-sam` decoder.
        device: The computational device to use for the SAM model.
            By default, automatically chooses the best available device.
        prefer_decoder: Whether to use decoder based instance segmentation if
            the model used has an additional decoder for instance segmentation.
            By default, set to 'True'.
        view_decoder_predictions: Whether to add the decoder predictions as image layers. You must use a model
            with a decoder. The annotator stores the predictions in the embedding Zarr. If there is no embedding
            path, it uses a temporary Zarr. Napari reads the predictions lazily from disk. By default, set to 'False'.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.

    Raises:
        ValueError: If the model is not a Segment Anything 2 model. Also if ndim is not valid or does not
            match the image shape.
    """
    # Normalize the image: squeeze singletons and map the channel axis to RGB. The optional 'ndim'
    # override disambiguates multi-channel inputs (e.g. reads a channels-first (C, H, W) array as a
    # 2d image), consistent with the GUI's 'image dimensions' control. With ndim=None it is
    # auto-detected. 'prepare_annotation_image' raises if the override cannot be applied to the shape.
    _validate_sam2_model_type(model_type, "segmentation")
    image, ndim, rgb = vutil.prepare_annotation_image(image, ndim=ndim)

    # Extract image shape (strip RGB channel if present)
    state = AnnotatorState()
    state.image_shape = image.shape[:-1] if rgb else image.shape

    # The API / CLI computes embeddings before creating the widget, so apply the same
    # size heuristic here. Reuse these resolved settings when syncing the widget below.
    tile_shape, halo = resolve_default_tiling(state.image_shape, tile_shape, halo, embedding_path)

    # Initialize the predictor state
    state.initialize_predictor(
        image,
        model_type=model_type,
        save_path=embedding_path,
        halo=halo,
        tile_shape=tile_shape,
        precompute_autoseg_state=precompute_autoseg_state,
        ndim=ndim,
        checkpoint_path=checkpoint_path,
        decoder_path=decoder_path,
        device=device,
        prefer_decoder=prefer_decoder,
        use_cli=True,
    )
    decoder_predictions = None
    if view_decoder_predictions:
        decoder_predictions = _store_decoder_predictions(state, image, ndim, model_type)

    # Create or get viewer
    if viewer is None:
        viewer = napari.Viewer()

    image_layer = vutil._add_image_layer(viewer, image, rgb)
    annotator_instance = Annotator(viewer, ndim=ndim, reset_state=False, image_layer=image_layer)

    # Trigger layer update of the annotator so that layers have the correct shape.
    # And initialize the 'committed_objects' with the segmentation result if it was given.
    annotator_instance._update_image(segmentation_result=segmentation_result)

    # Add the annotator widget to the viewer and sync widgets.
    viewer.window.add_dock_widget(annotator_instance, name=get_dock_title("segmentation"))
    _sync_embedding_widget(
        widget=state.widgets["embeddings"],
        model_type=(
            model_type
            if checkpoint_path is None
            else state.predictor.model_type
        ),
        save_path=embedding_path,
        checkpoint_path=checkpoint_path,
        device=device,
        tile_shape=tile_shape,
        halo=halo,
    )

    # Add the layers last, so that the annotator does not use them as its image. Move them under the annotation layers.
    if decoder_predictions is not None:
        from ..visualization import add_decoder_predictions
        layers = add_decoder_predictions(viewer, decoder_predictions)
        sources = [viewer.layers.index(layer) for layer in layers]
        viewer.layers.move_multiple(sources, viewer.layers.index(image_layer.name) + 1)

    if return_viewer:
        return viewer

    napari.run()
