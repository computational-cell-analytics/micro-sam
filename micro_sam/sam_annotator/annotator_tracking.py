import os
import json
from typing import List, Optional, Tuple, Union

import numpy as np
import imageio.v3 as imageio

import napari
from napari.utils.notifications import show_warning
from magicgui.widgets import ComboBox, Container

import torch

from . import util as vutil
from . import _widgets as widgets
from ._state import AnnotatorState
from ._tooltips import get_tooltip
from ._titles import get_dock_title
from .._io import write_label_image
from ._annotator import _AnnotatorBase
from ..util import prepare_annotation_image
from ._batch import BatchAnnotatorTask, get_entry_name, run_batch
from ..v2.util import DEFAULT_MODEL, resolve_default_tiling, tiling_is_turned_off

# Cyan (track) and Magenta (division)
STATE_COLOR_CYCLE = [
    "#00FFFF",
    "#FF00FF",
]
"""@private"""

# Transparent (track) and translucent magenta (division), for the fill of the shape prompts
STATE_FILL_CYCLE = [
    "#00000000",
    "#FF00FF70",
]
"""@private"""


# This solution is a bit hacky, so I won't move it to _widgets.py yet.
def create_tracking_menu(
    points_layer, box_layer, states, track_ids, point_labels=None, tracking_widget=None, viewer=None
):
    """@private"""
    state = AnnotatorState()

    def _get_widget_menu(container, label):
        for w in container:
            if isinstance(w, ComboBox) and w.label == label:
                return w
        raise ValueError(f"ComboBox with label '{label}' not found.")

    if tracking_widget is None:
        # The prompt label menu (positive / negative point prompts) shares this container with the
        # track id / track state menus so that all three dropdowns align in a single label column.
        label_menu = ComboBox(label="prompt", choices=point_labels, tooltip=get_tooltip("prompt_menu", "labels"))
        state_menu = ComboBox(
            label="track_state",
            choices=states,
            tooltip=get_tooltip("annotator_tracking", "track_state"),
        )
        track_id_menu = ComboBox(
            label="track_id",
            choices=list(map(str, track_ids)),
            tooltip=get_tooltip("annotator_tracking", "track_id"),
        )
        tracking_widget = Container(widgets=[label_menu, state_menu, track_id_menu])
        state_menu.set_choice("track")
    else:
        label_menu = _get_widget_menu(tracking_widget, "prompt")
        state_menu = _get_widget_menu(tracking_widget, "track_state")
        track_id_menu = _get_widget_menu(tracking_widget, "track_id")

    # Keep the prompt label menu in sync with the point layer's current label.
    def update_label_menu(event):
        new_label = str(points_layer.current_properties["label"][0])
        if new_label != label_menu.value:
            label_menu.value = new_label

    def label_changed(new_label):
        # Keep both prompt layers on the selected label so the next scribble also uses it. Only the
        # layer in use relabels its selected scribbles, see 'relabels_selection'.
        for layer in (points_layer, box_layer):
            vutil.set_prompt_label(layer, new_label, relabel_selected=vutil.relabels_selection(layer, viewer))

    points_layer.events.current_properties.connect(update_label_menu)
    label_menu.changed.connect(label_changed)

    def update_state(event):
        if "state" in points_layer.current_properties:
            new_state = str(points_layer.current_properties["state"][0])
            if new_state != state_menu.value:
                state_menu.value = new_state

    def update_track_id(event):
        if "track_id" in points_layer.current_properties:
            new_id = str(points_layer.current_properties["track_id"][0])
            if new_id != track_id_menu.value:
                track_id_menu.value = new_id
                state.current_track_id = int(new_id)

    # napari 0.9 no longer syncs 'current_properties' with the selection on shape layers (napari/napari#9221).
    def update_menus_boxes(*args):
        selected = list(box_layer.selected_data)
        for name, menu in (("track_id", track_id_menu), ("state", state_menu)):
            if name not in box_layer.properties:
                continue
            values = set(box_layer.properties[name][selected])
            if len(values) != 1:  # A mixed selection would relabel every selected box.
                continue
            new_value = str(values.pop())
            if new_value != menu.value:
                menu.value = new_value

    points_layer.events.current_properties.connect(update_state)
    points_layer.events.current_properties.connect(update_track_id)
    box_layer.selected_data.events.items_changed.connect(update_menus_boxes)

    def state_changed(new_state):
        for layer in (points_layer, box_layer):
            vutil.set_track_property(layer, "state", new_state, viewer)

    def track_id_changed(new_track_id):
        for layer in (points_layer, box_layer):
            vutil.set_track_property(layer, "track_id", new_track_id, viewer)
        state.current_track_id = int(new_track_id)

    state_menu.changed.connect(state_changed)
    track_id_menu.changed.connect(track_id_changed)

    return tracking_widget


class AnnotatorTracking(_AnnotatorBase):

    def _create_embedding_widget(self):
        return widgets.EmbeddingWidget(is_timeseries=True)

    # The tracking annotator needs different settings for the prompt layers
    # to support the additional tracking state.
    # That's why we over-ride this function.
    def _require_layers(self, layer_choices: Optional[List[str]] = None):

        # Check whether the image is initialized already. And use the image shape and scale for the layers.
        state = AnnotatorState()
        shape = self._shape if state.image_shape is None else state.image_shape

        # Add the label layers for the current object, the automatic segmentation and the committed segmentation.
        dummy_data = np.zeros(shape, dtype="uint32")
        image_scale = state.image_scale

        # Before adding new layers, we always check whether a layer with this name already exists or not.
        if "current_object" not in self._viewer.layers:
            if (
                layer_choices and "current_object" in layer_choices
            ):  # Check at 'commit' call button.
                widgets._validation_window_for_missing_layer("current_object")
            self._viewer.add_labels(data=dummy_data, name="current_object")
            if image_scale is not None:
                self._viewer.layers["current_object"].scale = image_scale

        if "auto_segmentation" not in self._viewer.layers:
            if (
                layer_choices and "auto_segmentation" in layer_choices
            ):  # Check at 'commit' call button.
                widgets._validation_window_for_missing_layer("auto_segmentation")
            self._viewer.add_labels(data=dummy_data, name="auto_segmentation")
            if image_scale is not None:
                self._viewer.layers["auto_segmentation"].scale = image_scale

        if "committed_objects" not in self._viewer.layers:
            if (
                layer_choices and "committed_objects" in layer_choices
            ):  # Check at 'commit' call button.
                widgets._validation_window_for_missing_layer("committed_objects")
            self._viewer.add_labels(data=dummy_data, name="committed_objects")
            # Randomize colors so it is easy to see when object committed.
            self._viewer.layers["committed_objects"].new_colormap()
            if image_scale is not None:
                self._viewer.layers["committed_objects"].scale = image_scale

        # Add the point prompts layer.
        self._point_labels = ["positive", "negative"]
        self._track_state_labels = ["track", "division"]
        _point_prompt_property_choices = {
            "label": self._point_labels,
            "state": self._track_state_labels,
            "track_id": ["1"],  # we use string to avoid pandas warning
        }

        point_layer_mismatch = True
        if "point_prompts" in self._viewer.layers:
            # Check whether the 'property_choices' match or not.
            curr_property_choices = self._viewer.layers[
                "point_prompts"
            ].property_choices
            point_layer_mismatch = set(curr_property_choices.keys()) != set(
                _point_prompt_property_choices.keys()
            )

        if point_layer_mismatch and "point_prompts" not in self._viewer.layers:
            self._point_prompt_layer = self._viewer.add_points(
                name="point_prompts",
                property_choices=_point_prompt_property_choices,
                border_color="label",
                border_color_cycle=vutil.LABEL_COLOR_CYCLE,
                symbol="o",
                face_color="state",
                face_color_cycle=STATE_COLOR_CYCLE,
                border_width=0.4,
                size=12,
                ndim=self._ndim,
            )
            self._point_prompt_layer.border_color_mode = "cycle"
            self._point_prompt_layer.face_color_mode = "cycle"
            _new_point_layer = True
        else:
            self._point_prompt_layer = self._viewer.layers["point_prompts"]
            _new_point_layer = False

        # Add the layer for the box and scribble prompts. It carries a positive or negative 'label'
        # (for open scribbles) next to the 'track_id', so one layer supports boxes and scribbles.
        _box_prompt_property_choices = {
            "track_id": ["1"], "label": self._point_labels, "state": self._track_state_labels,
        }

        box_layer_mismatch = True
        if "prompts" in self._viewer.layers:
            # Check whether the 'property_choices' match or not.
            curr_property_choices = self._viewer.layers[
                "prompts"
            ].property_choices
            box_layer_mismatch = set(curr_property_choices.keys()) != set(
                _box_prompt_property_choices.keys()
            )

        if box_layer_mismatch and "prompts" not in self._viewer.layers:
            # Boxes stay green (positive). The 'label' color cycle shows open scribbles as green or red.
            # The fill shows the boxes that mark a division.
            self._box_prompt_layer = self._viewer.add_shapes(
                shape_type="rectangle",
                edge_width=4,
                ndim=self._ndim,
                face_color="state",
                face_color_cycle=STATE_FILL_CYCLE,
                name="prompts",
                edge_color="label",
                edge_color_cycle=vutil.LABEL_COLOR_CYCLE,
                property_choices=_box_prompt_property_choices,
            )
            self._box_prompt_layer.edge_color_mode = "cycle"
            self._box_prompt_layer.face_color_mode = "cycle"
            _new_box_layer = True
        else:
            self._box_prompt_layer = self._viewer.layers["prompts"]
            _new_box_layer = False

        # Add missing tracking properties if prompt layers from another annotator are reused.
        point_defaults = {"label": "positive", "state": "track", "track_id": "1"}
        point_missing = {
            name: value for name, value in point_defaults.items()
            if name not in self._point_prompt_layer.properties
        }
        if point_missing:
            properties = dict(self._point_prompt_layer.properties)
            current_properties = self._point_prompt_layer.current_properties
            for name, value in point_missing.items():
                properties[name] = np.full(len(self._point_prompt_layer.data), value, dtype=object)
                current_properties[name] = np.array([value])
            self._point_prompt_layer.properties = properties
            self._point_prompt_layer.current_properties = current_properties
        if "state" in point_missing:
            self._point_prompt_layer.face_color_cycle = STATE_COLOR_CYCLE
            self._point_prompt_layer.face_color = "state"
            self._point_prompt_layer.face_color_mode = "cycle"

        defaults = {"label": "positive", "state": "track", "track_id": "1"}
        missing = {name: value for name, value in defaults.items() if name not in self._box_prompt_layer.properties}
        if missing:
            properties = dict(self._box_prompt_layer.properties)
            current_properties = self._box_prompt_layer.current_properties
            for name, value in missing.items():
                properties[name] = np.full(len(self._box_prompt_layer.data), value, dtype=object)
                current_properties[name] = np.array([value])
            self._box_prompt_layer.properties = properties
            self._box_prompt_layer.current_properties = current_properties
        if "label" in missing:
            self._box_prompt_layer.edge_color_cycle = vutil.LABEL_COLOR_CYCLE
            self._box_prompt_layer.edge_color = "label"
            self._box_prompt_layer.edge_color_mode = "cycle"
        if "state" in missing:
            self._box_prompt_layer.face_color_cycle = STATE_FILL_CYCLE
            self._box_prompt_layer.face_color = "state"
            self._box_prompt_layer.face_color_mode = "cycle"
        if not self._box_prompt_layer.metadata.get("micro_sam_prompt_labels_configured", False):
            self._box_prompt_layer.events.data.connect(vutil.normalize_prompt_shape_labels)
            self._box_prompt_layer.events.mode.connect(vutil.sync_prompt_shape_current_color)
            self._box_prompt_layer.events.current_properties.connect(vutil.sync_prompt_shape_current_color)
            self._box_prompt_layer.metadata["micro_sam_prompt_labels_configured"] = True
        vutil.normalize_prompt_shape_labels(self._box_prompt_layer)
        vutil.sync_prompt_shape_current_color(self._box_prompt_layer)

        # Trigger a new connection for the tracking state menu only when a new layer is (re)created.
        if _new_point_layer or _new_box_layer:
            menu = getattr(self, "_tracking_widget", None)
            if menu is not None:
                # Restore drawing defaults before the layer can update the menus.
                for created, layer in (
                    (_new_point_layer, self._point_prompt_layer), (_new_box_layer, self._box_prompt_layer)
                ):
                    if created:
                        layer.current_properties = {
                            "label": np.array([menu[0].value]),
                            "state": np.array([menu[1].value]),
                            "track_id": np.array([menu[2].value]),
                        }
            self._tracking_widget = create_tracking_menu(
                points_layer=self._point_prompt_layer,
                box_layer=self._box_prompt_layer,
                states=self._track_state_labels,
                track_ids=list(state.lineage.keys()),
                point_labels=self._point_labels,
                tracking_widget=menu,
                viewer=self._viewer,
            )

    def _get_widgets(self):
        self._require_layers()

        # Ensure the tracking state menu exists. '_require_layers' creates it when it recreates the
        # layers. Create it here as a fallback otherwise.
        if getattr(self, "_tracking_widget", None) is None:
            self._tracking_widget = create_tracking_menu(
                points_layer=self._point_prompt_layer,
                box_layer=self._box_prompt_layer,
                states=self._track_state_labels,
                track_ids=list(AnnotatorState().lineage.keys()),
                point_labels=self._point_labels,
                viewer=self._viewer,
            )

        # The prompt menu, the track id / track state menus and the segment / clear controls all
        # live in a single merged container, mirroring the segmentation annotator.
        interactive = widgets.InteractiveTrackingWidget(self._viewer, tracking_widget=self._tracking_widget)
        autotrack = widgets.AutoTrackWidget(self._viewer, with_decoder=self._with_decoder, volumetric=True)
        return {
            "interactive": interactive,
            "autosegment": autotrack,
            "commit": widgets.commit_track(),
            "export": widgets.export_track(),
        }

    def _create_keybindings(self):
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
            vutil.toggle_label(self._box_prompt_layer, self._point_prompt_layer)

        @point_prompt_layer.bind_key("t", overwrite=True)
        def _toggle_point_prompt_label(event=None):
            vutil.toggle_label(self._point_prompt_layer, self._box_prompt_layer)

        @self._viewer.bind_key("c", overwrite=True)
        def _commit(viewer):
            if not widgets._job_running():
                self._widgets["commit"](viewer)

        @self._viewer.bind_key("t", overwrite=True)
        def _toggle_label(event=None):
            vutil.toggle_label(self._point_prompt_layer, self._box_prompt_layer)

        @self._viewer.bind_key("Shift-C", overwrite=True)
        def _clear_annotations(viewer):
            interactive.clear(viewer)

    def __init__(
        self, viewer: "napari.viewer.Viewer", reset_state: bool = True, ndim: int = 3
    ) -> None:
        # ndim is 3 for a 2d timeseries, (T, Y, X), and 4 for a 3d timeseries, (T, Z, Y, X).
        # Initialize the state for tracking.
        self._init_track_state()
        # At startup the decoder is not loaded yet. Also treat the default model as decoder-capable
        # when it has a registered decoder, so the default mode is correct before 'Compute Embeddings'.
        from ..v2.util import has_registered_decoder
        self._with_decoder = AnnotatorState().decoder is not None or has_registered_decoder(DEFAULT_MODEL)
        super().__init__(viewer=viewer, ndim=ndim)
        # Go to t=0.
        self._viewer.dims.current_step = (0,) + tuple(sh // 2 for sh in self._shape[1:])

        # Set the expected annotator class to the state.
        state = AnnotatorState()

        # Reset the state.
        if reset_state:
            self._reset_state()

        state.annotator = self

    def _init_track_state(self):
        state = AnnotatorState()
        state.current_track_id = 1
        state.lineage = {1: []}
        state.committed_lineages = []
        state.auto_lineages = None

    def _update_image(self):
        # The image can change between a 2d and a 3d timeseries.
        state = AnnotatorState()
        if state.image_shape is not None and len(state.image_shape) != self._ndim:
            # The new prompt layers read the lineage.
            self._init_track_state()
            self._rebuild_for_ndim(len(state.image_shape))
        super()._update_image()
        self._init_track_state()
        if getattr(self, "_tracking_widget", None) is not None:
            self._viewer.layers["point_prompts"].property_choices["track_id"] = ["1"]
            self._viewer.layers["prompts"].property_choices["track_id"] = ["1"]
            self._tracking_widget[1].value = "track"
            self._tracking_widget[2].choices = ["1"]
            self._tracking_widget[2].value = "1"
        widgets._update_tracks_layer(self._viewer)


def annotator_tracking(
    image: np.ndarray,
    embedding_path: Optional[str] = None,
    # tracking_result: Optional[str] = None,
    model_type: str = DEFAULT_MODEL,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    return_viewer: bool = False,
    viewer: Optional["napari.viewer.Viewer"] = None,
    precompute_autoseg_state: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
    decoder_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    volumetric: Optional[bool] = None,
) -> Optional["napari.viewer.Viewer"]:
    """Start the tracking annotation tool fora given timeseries.

    Args:
        image: The image data: a 2d timeseries, (T, Y, X), or a 3d timeseries, (T, Z, Y, X).
        embedding_path: Filepath for saving the precomputed embeddings.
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
        precompute_autoseg_state: Whether to precompute the automatic segmentation state (the decoder
            predictions). Requires an embedding path and a model with a decoder; it is ignored for a
            model without one. This will take more time when precomputing embeddings, but will then
            make automatic segmentation much faster. By default, the state is not computed for a
            timeseries, as in the napari plugin.
        checkpoint_path: Path to a custom checkpoint from which to load the SAM model.
        decoder_path: Path to a custom decoder checkpoint from which to load the 'micro-sam` decoder.
        device: The computational device to use for the SAM model.
            By default, automatically chooses the best available device.
        volumetric: Whether the image is a 3d timeseries, (T, Z, Y, X). By default, a 4d image is a
            3d timeseries unless its last axis is a channel axis of size 2 to 4. Pass False for a 2d
            timeseries with a channel axis in another position. Tiling and the automatic tracking
            are not available for a 3d timeseries.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    vutil._validate_sam2_model_type(model_type, "tracking")

    if volumetric is None:
        volumetric = image.ndim == 4 and image.shape[-1] not in (2, 3, 4)
    if volumetric and image.ndim != 4:
        raise ValueError(
            f"The image has the shape {image.shape}. A 3d timeseries must have the shape (T, Z, Y, X)."
        )

    # Initialize the predictor state.
    state = AnnotatorState()
    widgets._reset_state_before_start()
    if volumetric:
        ndim, rgb = 4, False
        state.image_shape = image.shape
        if tiling_is_turned_off(tile_shape):
            tile_shape, halo = None, None
    else:
        # Prepare the image in the same way as the annotator. A timeseries is read as a volume (T, H, W).
        ndim = 3
        image, _, rgb = prepare_annotation_image(image, ndim=3)
        state.image_shape = image.shape[:3]

        # The API / CLI computes embeddings before creating the widget, so apply the same size
        # heuristic here. Reuse these resolved settings when syncing the widget below.
        tile_shape, halo = resolve_default_tiling(state.image_shape, tile_shape, halo, embedding_path)

    state.initialize_predictor(
        image,
        model_type=model_type,
        save_path=embedding_path,
        halo=halo,
        tile_shape=tile_shape,
        prefer_decoder=True,
        ndim=ndim,
        checkpoint_path=checkpoint_path,
        decoder_path=decoder_path,
        device=device,
        precompute_autoseg_state=precompute_autoseg_state,
        slice_wise_autoseg=True,
        use_cli=True,
    )

    if viewer is None:
        viewer = napari.Viewer()

    image_layer = vutil._add_image_layer(viewer, image, rgb)
    annotator = AnnotatorTracking(viewer, reset_state=False, ndim=ndim)
    annotator._embedding_widget.select_image_layer(viewer, image_layer)

    # Trigger layer update of the annotator so that layers have the correct shape.
    annotator._update_image()

    # Add the annotator widget to the viewer and sync widgets.
    viewer.window.add_dock_widget(annotator, name=get_dock_title("tracking"))
    vutil._sync_widgets_after_embeddings(
        state, model_type, save_path=embedding_path, checkpoint_path=checkpoint_path, device=device,
        tile_shape=tile_shape, halo=halo, cache_state=False if precompute_autoseg_state is False else None,
    )

    if return_viewer:
        return viewer

    napari.run()


class TrackingBatchTask(BatchAnnotatorTask):
    """Batch task for tracking: each item is a TYX timeseries tracked independently."""

    empty_item_message = "Nothing is tracked yet. Do you wish to continue to the next timeseries?"

    # A timeseries is loaded as a volume (T, H, W).
    ndim = 3
    supports_previous = True

    def __init__(
        self, *, model_type, embedding_path=None, tile_shape=None, halo=None,
        checkpoint_path=None, decoder_path=None, device=None,
        precompute_autoseg_state=None, batch_size=None,
    ):
        vutil._validate_sam2_model_type(model_type, "tracking")
        self.model_type = model_type
        self.embedding_path = embedding_path
        self.tile_shape = tile_shape
        self.halo = halo
        self.checkpoint_path = checkpoint_path
        self.decoder_path = decoder_path
        self.device = device
        self.precompute_autoseg_state = precompute_autoseg_state
        self.batch_size = batch_size
        self.predictor = None
        self.decoder = None

    def result_filename(self, entry, index):
        if self.have_inputs_as_arrays:
            return f"tracks_{index:05}.tif"
        return get_entry_name(entry) + "_tracks.tif"

    def _result_paths(self, entry, index):
        # The tif file contains only the label map. The json file next to it contains the lineages.
        save_path = os.path.join(self.output_folder, self.result_filename(entry, index))
        return save_path, os.path.splitext(save_path)[0] + ".json"

    def _restore_result(self, viewer, entry, index):
        """Load the saved tracks and lineages of a video, from this session or from an earlier one."""
        save_path, lineage_path = self._result_paths(entry, index)
        if not os.path.exists(save_path):
            return
        tracks = imageio.imread(save_path)
        layer = viewer.layers["committed_objects"]
        if tracks.shape != layer.data.shape:
            raise ValueError(
                f"The saved tracks in '{save_path}' have the shape {tracks.shape}, but the timeseries has the "
                f"shape {layer.data.shape}. Use another output folder for this data."
            )
        layer.data = tracks.astype("uint32", copy=False)
        if os.path.exists(lineage_path):
            with open(lineage_path) as f:
                lineages = json.load(f)["lineages"]
            lineages = [{int(parent): children for parent, children in lineage.items()} for lineage in lineages]
        else:
            # A result from an older version has no lineage file. Each object becomes a track without division.
            lineages = [{int(track_id): []} for track_id in np.unique(tracks) if track_id != 0]
            show_warning(f"There is no lineage file for '{save_path}'. The divisions of its tracks are not available.")
        AnnotatorState().committed_lineages = lineages

    def precompute(self, images):
        # The SAM2 video embeddings are computed lazily per video in start/advance. When an embedding
        # folder is given, derive one per-video zarr path inside it. Otherwise keep them in memory.
        if self.embedding_path is None:
            return [None] * len(images)
        os.makedirs(self.embedding_path, exist_ok=True)
        if self.have_inputs_as_arrays:
            return [os.path.join(self.embedding_path, f"tracking_{i:05}.zarr") for i in range(len(images))]
        return [os.path.join(self.embedding_path, get_entry_name(entry) + ".zarr") for entry in images]

    def prepare(self, image, embedding_path, pbar_init=None, pbar_update=None):
        # Reuse the loaded model and decoder on subsequent videos (only the embeddings and the
        # interactive segmenter are rebuilt per video).
        if self.predictor is not None:
            kwargs = dict(predictor=self.predictor, decoder=self.decoder, prefer_decoder=False)
        else:
            kwargs = dict(prefer_decoder=True)
        # The image is prepared by 'load_batch_image', so a channel axis is always the last one.
        image_shape = image.shape[:3]
        # Resolve the tiling per timeseries, since the shapes can differ across the batch.
        tile_shape, halo = resolve_default_tiling(image_shape, self.tile_shape, self.halo, embedding_path)
        staged = AnnotatorState.prepare_state(
            image_shape=image_shape,
            image_data=image, model_type=self.model_type, save_path=embedding_path, halo=halo,
            tile_shape=tile_shape, ndim=3, checkpoint_path=self.checkpoint_path,
            decoder_path=self.decoder_path, device=self.device, batch_size=self.batch_size,
            precompute_autoseg_state=self.precompute_autoseg_state, slice_wise_autoseg=True,
            use_cli=True, pbar_init=pbar_init, pbar_update=pbar_update, **kwargs,
        )
        self.predictor, self.decoder = staged.predictor, staged.decoder
        return tile_shape, halo, staged

    def start(self, viewer, entry, image, embedding_path, index):
        tile_shape, halo, staged = self.prepare(image, embedding_path)
        AnnotatorState().apply_prepared_state(staged)
        self._add_image_layer(viewer, image)
        self._set_image_scale(entry)

        annotator = AnnotatorTracking(viewer, reset_state=False)
        annotator._embedding_widget.fix_image_layer(self.image_layer)
        annotator._update_image()
        self._restore_result(viewer, entry, index)
        widgets._update_tracks_layer(viewer)

        state = AnnotatorState()
        viewer.window.add_dock_widget(annotator, name=get_dock_title("batch_tracking"))
        vutil._sync_widgets_after_embeddings(
            state, self.model_type, save_path=embedding_path, checkpoint_path=self.checkpoint_path,
            device=self.device, tile_shape=tile_shape, halo=halo,
            cache_state=False if self.precompute_autoseg_state is False else None,
        )
        return annotator

    def advance(self, viewer, annotator, entry, image, index, prepared):
        tile_shape, halo, staged = prepared
        AnnotatorState().apply_prepared_state(staged)
        self.image_layer.rgb = image.ndim > self.ndim
        self.image_layer.data = image
        vutil._sync_tiling_widget(AnnotatorState().widgets["embeddings"], tile_shape, halo)
        self._set_image_scale(entry)
        annotator._update_image()
        self._restore_result(viewer, entry, index)
        widgets._update_tracks_layer(viewer)

    def has_unsaved_content(self, viewer):
        return viewer.layers["committed_objects"].data.sum() != 0

    def save_item(self, viewer, entry, index):
        save_path, lineage_path = self._result_paths(entry, index)
        write_label_image(save_path, viewer.layers["committed_objects"].data)
        lineages = [
            {str(int(parent)): [int(child) for child in children] for parent, children in lineage.items()}
            for lineage in AnnotatorState().committed_lineages
        ]
        with open(lineage_path, "w") as f:
            json.dump({"lineages": lineages}, f)


def batch_tracking_annotator(
    images: Union[List[Union[os.PathLike, str]], List[np.ndarray]],
    output_folder: str,
    *,
    model_type: str = DEFAULT_MODEL,
    embedding_path: Optional[str] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    checkpoint_path: Optional[str] = None,
    decoder_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    precompute_autoseg_state: Optional[bool] = None,
    viewer: Optional["napari.viewer.Viewer"] = None,
    return_viewer: bool = False,
    skip_done: bool = True,
    batch_size: Optional[int] = None,
    precompute_all: Optional[bool] = None,
    key: Optional[str] = None,
) -> Optional["napari.viewer.Viewer"]:
    """Run the tracking annotation tool for a batch of timeseries (each item is one TYX video).

    Args:
        images: List of timeseries (TYX arrays) or file paths, each tracked independently.
        output_folder: The folder where the per-video tracking results are saved.
        model_type: The Segment Anything 2 model to use. The name must start with 'hvit_'.
        embedding_path: Folder where to save/load the per-video embeddings.
        tile_shape: Shape of tiles for tiled embedding prediction. If `None`, reuse the tiling of
            already cached embeddings, else use the default tiling for images exceeding the in-plane
            size threshold, and pass smaller images to Segment Anything without tiling.
        halo: Shape of the overlap between tiles, which is needed to segment objects on tile borders.
            If `None`, use the default overlap whenever tiling is active.
        checkpoint_path: Path to a custom checkpoint from which to load the SAM model.
        decoder_path: Path to a custom decoder checkpoint from which to load the `micro-sam` decoder.
        device: The computational device to use for the SAM model.
            By default, automatically chooses the best available device.
        precompute_autoseg_state: Whether to precompute the automatic segmentation state (the decoder
            predictions). Requires an embedding path and a model with a decoder.
            By default, the state is not computed for a timeseries.
        viewer: The viewer to which the functionality should be added.
        return_viewer: Whether to return the napari viewer instead of starting the event loop.
        skip_done: Whether to skip videos whose tracking result already exists in `output_folder`.
        batch_size: The number of tiles / slices per model call when computing the embeddings.
            Only has an effect on a GPU. By default, it is selected per device from the free VRAM.
        precompute_all: Whether to compute the embeddings of all videos before the annotation starts.
            Otherwise the tool computes the embeddings of a video when it loads the video. This needs
            an embedding path. By default the embeddings are computed at the start if there is an embedding path.
        key: The key for loading the images from files, see `micro_sam.util.load_image_data`.

    Returns:
        The napari viewer, only returned if `return_viewer=True`.
    """
    have_inputs_as_arrays = isinstance(images[0], np.ndarray)
    task = TrackingBatchTask(
        model_type=model_type, embedding_path=embedding_path, tile_shape=tile_shape, halo=halo,
        checkpoint_path=checkpoint_path, decoder_path=decoder_path, device=device,
        precompute_autoseg_state=precompute_autoseg_state, batch_size=batch_size,
    )
    return run_batch(
        images, output_folder, task, have_inputs_as_arrays=have_inputs_as_arrays,
        viewer=viewer, return_viewer=return_viewer, skip_done=skip_done, precompute_all=precompute_all, key=key,
    )
