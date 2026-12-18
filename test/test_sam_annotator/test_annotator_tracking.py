import platform
from types import SimpleNamespace

import pytest
import numpy as np
from skimage.data import binary_blobs

from napari.layers import Points, Shapes

from micro_sam.v2.util import DEFAULT_MODEL
from micro_sam.sam_annotator import annotator_tracking
from micro_sam.sam_annotator._tooltips import get_tooltip
from micro_sam._test_util import check_layer_initialization
from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking
from micro_sam.sam_annotator._widgets import AutoTrackWidget, EmbeddingWidget


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_annotator_tracking(make_napari_viewer_proxy):
    """Integration test for annotator_tracking.
    """

    image = np.stack(2 * [binary_blobs(512)])

    viewer = make_napari_viewer_proxy()
    # test generating image embedding, then adding micro-sam dock widgets to the GUI
    viewer = annotator_tracking(image, model_type=DEFAULT_MODEL, viewer=viewer, return_viewer=True)

    check_layer_initialization(viewer, image.shape)
    viewer.close()  # must close the viewer at the end of tests


def test_tracking_uses_timeseries_layer_label(qtbot):
    tracking_widget = AnnotatorTracking._create_embedding_widget(None)
    image_widget = EmbeddingWidget()
    qtbot.addWidget(tracking_widget)
    qtbot.addWidget(image_widget)

    assert tracking_widget.image_layer_label.text() == "Timeseries Layer"
    assert image_widget.image_layer_label.text() == "Image Layer"


def test_box_selection_updates_current_track_id(qtbot):
    from micro_sam.sam_annotator._state import AnnotatorState
    from micro_sam.sam_annotator.annotator_tracking import create_tracking_menu

    property_choices = {
        "label": ["positive", "negative"],
        "state": ["track", "division"],
        "track_id": ["1", "2"],
    }
    points = Points(ndim=2, property_choices=property_choices)
    boxes = Shapes(
        data=[np.array([[0, 0], [8, 8]]), np.array([[16, 16], [24, 24]])],
        shape_type="rectangle",
        properties={"track_id": np.array(["1", "2"])},
        ndim=2,
    )
    tracking_widget = create_tracking_menu(
        points_layer=points,
        box_layer=boxes,
        states=property_choices["state"],
        track_ids=property_choices["track_id"],
        point_labels=property_choices["label"],
    )
    qtbot.addWidget(tracking_widget.native)

    boxes.selected_data = {1}

    assert tracking_widget[2].value == "2"
    assert AnnotatorState().current_track_id == 2


def test_division_frame_detection():
    # A point tagged with the 'division' track-state marks the frame where the track divides. Build
    # the points layer directly (no viewer) so the test does not need a GL context on any platform.
    from micro_sam.sam_annotator._widgets import _division_frame_for_track

    data = np.array([[1, 10, 10], [3, 20, 20], [2, 5, 5]])
    properties = {
        "state": np.array(["track", "division", "track"]),
        "track_id": np.array(["1", "1", "2"]),
    }
    layer = Points(data, properties=properties, ndim=3)

    assert _division_frame_for_track(layer, Shapes(ndim=3), 1) == 3  # track 1 divides at frame 3
    assert _division_frame_for_track(layer, Shapes(ndim=3), 2) is None  # track 2 has no division
    assert _division_frame_for_track(layer, Shapes(ndim=3), 3) is None  # unknown track


def test_mother_division_frame():
    # A daughter's mask must start the frame after its mother divides. This resolves the bound.
    from micro_sam.sam_annotator._widgets import _mother_division_frame

    data = np.array([[10, 10, 10]])
    properties = {"state": np.array(["division"]), "track_id": np.array(["1"])}
    layer = Points(data, properties=properties, ndim=3)

    lineage = {1: [2, 3], 2: [], 3: []}
    assert _mother_division_frame(layer, Shapes(ndim=3), lineage, 2) == 10  # daughter of track 1 (divides at 10)
    assert _mother_division_frame(layer, Shapes(ndim=3), lineage, 3) == 10
    assert _mother_division_frame(layer, Shapes(ndim=3), lineage, 1) is None  # the mother itself is not a daughter
    assert _mother_division_frame(layer, Shapes(ndim=3), lineage, 4) is None  # unknown track


def test_division_marker_excluded_from_prompts():
    # A 'division' point bounds propagation but must not be fed to the predictor as a prompt,
    # otherwise it adds a second conditioning frame that wipes the mother track's earlier frames.
    from micro_sam.sam_annotator.util import point_layer_to_prompts

    data = np.array([[0, 10, 10], [3, 20, 20], [3, 21, 21]])
    properties = {
        "label": np.array(["positive", "positive", "positive"]),
        "state": np.array(["track", "division", "track"]),
        "track_id": np.array(["1", "1", "1"]),
    }
    layer = Points(data, properties=properties, ndim=3)

    # Frame 3 has one division point and one regular point: only the regular one is a prompt.
    points, labels = point_layer_to_prompts(layer, i=3, track_id=1, exclude_states=("division",))
    assert len(points) == 1
    np.testing.assert_array_equal(points[0], [21, 21])

    # Without the filter both points come through (the buggy behavior).
    points_all, _ = point_layer_to_prompts(layer, i=3, track_id=1)
    assert len(points_all) == 2


def _box(frame, start=0, stop=8):
    corners = [[start, start], [start, stop], [stop, stop], [stop, start]]
    return np.array([[frame, y, x] for y, x in corners], dtype="float64")


def _division_shapes():
    properties = {
        "label": np.array(["positive"] * 3),
        "state": np.array(["track", "division", "division"]),
        "track_id": np.array(["1", "1", "1"]),
    }
    path = np.array([[3, 1, 1], [3, 4, 4], [3, 8, 4]], dtype="float64")
    shape_types = ["rectangle", "rectangle", "path"]
    return Shapes([_box(0), _box(3), path], shape_type=shape_types, properties=properties, ndim=3)


def test_division_frame_detection_from_shapes():
    from micro_sam.sam_annotator._widgets import _division_frame_for_track, _mother_division_frame

    shapes, points = _division_shapes(), Points(ndim=3)
    assert _division_frame_for_track(points, shapes, 1) == 3
    assert _division_frame_for_track(points, shapes, 2) is None
    assert _mother_division_frame(points, shapes, {1: [2, 3], 2: [], 3: []}, 2) == 3

    # The earliest division of both layers bounds the track.
    properties = {"state": np.array(["division"]), "track_id": np.array(["1"])}
    points = Points(np.array([[2, 10, 10]]), properties=properties, ndim=3)
    assert _division_frame_for_track(points, shapes, 1) == 2


def test_division_shapes_excluded_from_prompts():
    from micro_sam.sam_annotator._widgets import _track_propagation
    from micro_sam.sam_annotator.util import collect_frame_prompts

    choices = {"label": ["positive", "negative"], "state": ["track", "division"], "track_id": ["1"]}
    shapes, points = _division_shapes(), Points(ndim=3, property_choices=choices)

    prompts = collect_frame_prompts(points, shapes, (16, 16), i=3, track_id=1, exclude_states=("division",))
    assert len(prompts.boxes) == len(prompts.points) == 0
    prompts = collect_frame_prompts(points, shapes, (16, 16), i=3, track_id=1)
    assert len(prompts.boxes) == 1 and len(prompts.points) > 0

    state = SimpleNamespace(image_shape=(6, 16, 16))
    point_prompts, box_prompts, z_range = _track_propagation(state, 1, 3, points, shapes)
    assert point_prompts == []
    assert [frame for frame, _ in box_prompts] == [0]
    assert z_range == (0, 3)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("layer_name", ["point_prompts", "prompts"])
def test_track_menus_set_the_prompt_properties(make_napari_viewer_proxy, layer_name):
    from micro_sam.sam_annotator._state import AnnotatorState

    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((6, 32, 32), dtype="uint8"))
    annotator = AnnotatorTracking(viewer)
    state = AnnotatorState()
    state.lineage, state.current_track_id = {1: []}, 1
    _, state_menu, track_id_menu = annotator._tracking_widget
    layer = viewer.layers[layer_name]
    viewer.layers.selection.active = layer
    interactive = annotator._widgets["interactive"]
    interactive._segment_widget = lambda viewer: None  # The test does not need the segmentation.
    layer.mode = "add" if layer_name == "point_prompts" else "add_rectangle"

    def add_prompt(frame):
        viewer.dims.set_current_step(0, frame)
        if layer_name == "point_prompts":
            layer.add(np.array([[frame, 4, 4]]))
        else:
            layer.add(_box(frame), shape_type="rectangle")
            layer.selected_data = {len(layer.data) - 1}  # Napari selects a shape that the user draws.

    def properties():
        return list(zip(layer.properties["track_id"], layer.properties["state"]))

    # The menu changes the last prompt of the user.
    add_prompt(0)
    add_prompt(2)
    state_menu.value = "division"
    assert properties() == [("1", "track"), ("1", "division")]

    # The menus do not change a prompt in another frame.
    viewer.dims.set_current_step(0, 3)
    state_menu.value = "track"
    track_id_menu.choices = ["1", "2", "3"]
    track_id_menu.value = "2"
    assert properties() == [("1", "track"), ("1", "division")]

    # The menus do not change a prompt after its segmentation.
    add_prompt(3)
    interactive.segment()
    track_id_menu.value = "3"
    assert properties() == [("1", "track"), ("1", "division"), ("2", "track")]

    # The menus follow the selection. This does not change the selected prompt.
    viewer.dims.set_current_step(0, 2)
    layer.mode = "select"
    layer.selected_data = {1}
    assert (track_id_menu.value, state_menu.value) == ("1", "division")
    assert state.current_track_id == 1
    assert properties() == [("1", "track"), ("1", "division"), ("2", "track")]
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_division_box_is_filled(make_napari_viewer_proxy):
    viewer = make_napari_viewer_proxy()
    annotator = AnnotatorTracking(viewer)
    layer = viewer.layers["prompts"]

    annotator._tracking_widget[1].value = "division"
    layer.add(_box(0), shape_type="rectangle")
    annotator._tracking_widget[1].value = "track"
    layer.add(_box(1), shape_type="rectangle")

    np.testing.assert_allclose(layer.face_color[0, :3], [1, 0, 1])
    assert layer.face_color[0, 3] > 0
    assert layer.face_color[1, 3] == 0
    np.testing.assert_allclose(layer.edge_color[0], layer.edge_color[1])
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_update_lineage_seeds_daughters(make_napari_viewer_proxy):
    # Recording a division seeds two daughter tracks and refreshes the track-id menu.
    from micro_sam.sam_annotator._state import AnnotatorState
    from micro_sam.sam_annotator._widgets import _update_lineage
    from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking

    viewer = make_napari_viewer_proxy()
    AnnotatorTracking(viewer)
    state = AnnotatorState()
    state.lineage = {1: []}
    state.current_track_id = 1

    _update_lineage(viewer, mother=1)
    assert state.lineage == {1: [2, 3], 2: [], 3: []}
    assert set(state.annotator._tracking_widget[2].choices) == {"1", "2", "3"}

    # Re-dividing the same mother is a no-op.
    _update_lineage(viewer, mother=1)
    assert state.lineage == {1: [2, 3], 2: [], 3: []}

    # Dividing a daughter allocates fresh, non-colliding ids.
    _update_lineage(viewer, mother=2)
    assert state.lineage[2] == [4, 5]
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("layer_name", ["point_prompts", "prompts"])
@pytest.mark.parametrize("track_id, track_state", [("1", "division"), ("2", "track"), ("2", "division")])
def test_clear_all_frames_resets_the_track_menus(make_napari_viewer_proxy, layer_name, track_id, track_state):
    from micro_sam.sam_annotator._state import AnnotatorState
    from micro_sam.sam_annotator._widgets import _update_lineage

    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((6, 32, 32), dtype="uint8"))
    annotator = AnnotatorTracking(viewer)
    state = AnnotatorState()
    state.lineage, state.current_track_id = {1: []}, 1
    _update_lineage(viewer, mother=1)
    _, state_menu, track_id_menu = annotator._tracking_widget
    state_menu.value, track_id_menu.value = track_state, track_id

    layer = viewer.layers[layer_name]
    viewer.layers.selection.active = layer

    def add_prompt(frame):
        if layer_name == "point_prompts":
            layer.add(np.array([[frame, 4, 4]]))
        else:
            layer.add(_box(frame), shape_type="rectangle")

    # All prompts have the same properties, so the menus follow their selection.
    add_prompt(0)
    add_prompt(1)
    interactive = annotator._widgets["interactive"]
    interactive._on_apply_to_volume_changed(True)
    interactive.clear()

    assert len(layer.data) == 0
    assert (state_menu.value, track_id_menu.value, track_id_menu.choices) == ("track", "1", ("1",))
    assert (state.current_track_id, state.lineage) == (1, {1: []})

    add_prompt(0)
    assert (layer.properties["state"][0], layer.properties["track_id"][0]) == ("track", "1")
    viewer.close()


def _divided_track_widget(monkeypatch, current_frame=0):
    from micro_sam.sam_annotator import _widgets

    properties = {
        "label": np.array(["positive"] * 2), "state": np.array(["division", "track"]), "track_id": np.array(["1"] * 2),
    }
    points = Points(np.array([[2, 8, 8], [4, 8, 8]]), properties=properties, ndim=3)
    layer = SimpleNamespace(data=np.zeros((6, 16, 16), dtype="uint32"), refresh=lambda: None)
    layer.data[:3, 4:8, 4:8] = 1
    viewer = SimpleNamespace(layers={"current_object": layer, "point_prompts": points, "prompts": Shapes(ndim=3)})
    state = SimpleNamespace(image_shape=layer.data.shape, current_track_id=1, lineage={1: [2, 3], 2: [], 3: []})
    messages = []
    monkeypatch.setattr(_widgets, "AnnotatorState", lambda: state)
    monkeypatch.setattr(_widgets, "show_info", messages.append)
    monkeypatch.setattr(_widgets, "_update_lineage", lambda viewer, mother: None)
    monkeypatch.setattr(_widgets.vutil, "current_slice", lambda viewer, layer: current_frame)
    mask = np.ones((16, 16), dtype=bool)
    widget = SimpleNamespace(_viewer=viewer, _segment_track_on_frame=lambda *args: mask)
    return widget, layer, messages


@pytest.mark.parametrize("frame, is_segmented", [(1, True), (2, True), (4, False)])
def test_frame_segmentation_stops_after_the_division(monkeypatch, frame, is_segmented):
    from micro_sam.sam_annotator._widgets import UnifiedSegmentWidget

    widget, layer, messages = _divided_track_widget(monkeypatch, current_frame=frame)
    before = layer.data.copy()
    UnifiedSegmentWidget._run_frame_segmentation(widget)

    if is_segmented:
        assert (layer.data[frame] == 1).all()
        assert messages == []
    else:
        np.testing.assert_array_equal(layer.data, before)
        assert len(messages) == 1 and "division in frame 2" in messages[0]


def test_tracking_of_a_divided_track_shows_a_message(monkeypatch):
    from micro_sam.sam_annotator._widgets import UnifiedSegmentWidget

    widget, layer, messages = _divided_track_widget(monkeypatch)
    before = layer.data.copy()
    UnifiedSegmentWidget._run_tracking(widget)

    np.testing.assert_array_equal(layer.data, before)
    assert len(messages) == 1 and "division in frame 2" in messages[0]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_commit_layer_follows_last_tracking(make_napari_viewer_proxy):
    viewer = make_napari_viewer_proxy()
    widget = AnnotatorTracking(viewer)
    commit = widget._widgets["commit"]
    assert commit.layer.value == "current_object"

    widget._widgets["autosegment"].segmentation_finished.emit()
    assert commit.layer.value == "auto_segmentation"

    widget._widgets["interactive"].segment_requested.emit()
    assert commit.layer.value == "current_object"
    viewer.close()


# Tracking always segments per frame in 2d, so APG stays on offer on every device. Only the order
# changes: APG is the default on an accelerator, the (much cheaper) sparse mode the CPU default.
@pytest.mark.parametrize("device, expected", [("cpu", "sparse"), ("cuda", "apg"), ("mps", "apg")])
def test_auto_tracking_default_mode(qtbot, monkeypatch, device, expected):
    from micro_sam.sam_annotator import _widgets
    monkeypatch.setattr(_widgets.util, "get_device", lambda requested=None: requested or device)

    widget = AutoTrackWidget(viewer=None, with_decoder=True, volumetric=True)
    qtbot.addWidget(widget)

    choices = [widget.mode_dropdown.itemText(i) for i in range(widget.mode_dropdown.count())]
    assert choices == (["sparse", "apg", "dense"] if device == "cpu" else ["apg", "sparse", "dense"])
    assert widget.mode == expected
    assert widget.mode_dropdown.currentText() == expected
    assert hasattr(widget, "density_threshold_param" if expected == "sparse" else "candidate_threshold_param")
    # Tracking segments per frame in 2d, so the volumetric-only APG controls are not built.
    assert not hasattr(widget, "candidate_threshold_high_param")
    assert not hasattr(widget, "n_objects_per_pass_param")

    other = "apg" if expected == "sparse" else "sparse"
    widget.mode_dropdown.setCurrentText(other)
    assert widget.mode == other


def test_auto_tracking_uses_the_defaults_of_the_model_family(qtbot, monkeypatch):
    # An EM organelle model has no dense defaults, so the dense mode is not offered for it.
    from micro_sam.sam_annotator import _widgets
    from micro_sam.v2.postprocessing import default_postprocessing
    monkeypatch.setattr(_widgets.util, "get_device", lambda requested=None: requested or "cpu")

    widget = AutoTrackWidget(viewer=None, with_decoder=True, volumetric=True)
    qtbot.addWidget(widget)
    widget._reset_segmentation_mode(True, model_type="hvit_s_em_mito")

    choices = [widget.mode_dropdown.itemText(i) for i in range(widget.mode_dropdown.count())]
    assert choices == ["sparse", "apg"]
    assert widget.min_object_size_param.value() == default_postprocessing("hvit_s_em_mito", "sparse")["min_size"]

    widget._reset_segmentation_mode(True, model_type="hvit_s_cells")
    choices = [widget.mode_dropdown.itemText(i) for i in range(widget.mode_dropdown.count())]
    assert choices == ["sparse", "apg", "dense"]
    assert widget.min_object_size_param.value() == default_postprocessing("hvit_s_cells", "sparse")["min_size"]


def test_auto_tracking_does_not_offer_amg(qtbot, monkeypatch):
    # AMG is gone from the annotator: without a decoder the modes stay the same and the run button
    # is disabled, rather than falling back to grid-based mask generation.
    from micro_sam.sam_annotator import _widgets
    monkeypatch.setattr(_widgets.util, "get_device", lambda requested=None: requested or "cpu")

    widget = AutoTrackWidget(viewer=None, with_decoder=False, volumetric=True)
    qtbot.addWidget(widget)

    choices = [widget.mode_dropdown.itemText(i) for i in range(widget.mode_dropdown.count())]
    assert sorted(choices) == ["apg", "dense", "sparse"]
    assert widget.run_button.isEnabled() is False

    widget._reset_segmentation_mode(True)
    assert widget.run_button.isEnabled() is True
    # The enabled button keeps the tracking tooltip, not the segmentation one.
    assert widget.run_button.toolTip() == get_tooltip("autotrack", "run_button")


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_tracking_reports_missing_trackastra_before_segmenting(make_napari_viewer_proxy, monkeypatch):
    from micro_sam.sam_annotator import _widgets
    from micro_sam.sam_annotator._state import AnnotatorState

    viewer = make_napari_viewer_proxy()
    widget = AnnotatorTracking(viewer)._widgets["autosegment"]
    widget.with_decoder, widget.mode, widget.apply_to_volume = True, "sparse", True
    monkeypatch.setattr(AnnotatorState(), "decoder", object())

    def missing_trackastra():
        raise RuntimeError("Automatic tracking requires trackastra.")

    messages = []
    monkeypatch.setattr(_widgets, "_require_trackastra", missing_trackastra)
    monkeypatch.setattr(_widgets, "_generate_message", lambda kind, text: messages.append((kind, text)))
    monkeypatch.setattr(
        _widgets.AutoTrackWidget, "_segment_timeseries", lambda *args: pytest.fail("The frames were segmented.")
    )

    widget()
    assert messages == [("error", "Automatic tracking requires trackastra.")]
    viewer.close()


@pytest.fixture
def tracking_viewer(make_napari_viewer_proxy, monkeypatch):
    from micro_sam.sam_annotator import _widgets
    from micro_sam.sam_annotator._state import AnnotatorState

    state = AnnotatorState()
    state.reset_state()
    state.image_shape = (3, 32, 32)
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros(state.image_shape, dtype="uint8"), name="image")
    annotator = AnnotatorTracking(viewer, reset_state=False)
    annotator._update_image()
    widget = annotator._widgets["autosegment"]
    widget._reset_segmentation_mode(True)
    widget.mode_dropdown.setCurrentText("sparse")
    monkeypatch.setattr(state, "decoder", object())
    monkeypatch.setattr(_widgets, "_validate_embeddings", lambda viewer: False)

    frame = np.zeros((32, 32), dtype="uint32")
    frame[2:6, 2:6] = 1
    frame[10:14, 10:14] = 2
    monkeypatch.setattr(widget, "_get_prediction", lambda *args, **kwargs: None)
    monkeypatch.setattr(widget, "_run_unisam2", lambda *args, **kwargs: frame.copy())
    yield viewer, widget, frame
    viewer.close()
    state.reset_state()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_segmentation_of_all_frames_without_tracking(tracking_viewer, monkeypatch, wait_for_job):
    from micro_sam.sam_annotator import _widgets
    from micro_sam.sam_annotator._state import AnnotatorState

    viewer, widget, frame = tracking_viewer
    monkeypatch.setattr(_widgets, "_require_trackastra", lambda: pytest.fail("Tracking was required."))
    monkeypatch.setattr(_widgets, "track_across_frames", lambda *args, **kwargs: pytest.fail("Frames were tracked."))
    widget.all_frames_checkbox.setChecked(True)
    widget()
    wait_for_job()

    segmentation = viewer.layers["auto_segmentation"].data
    assert [sorted(np.unique(seg[seg != 0])) for seg in segmentation] == [[1, 2], [3, 4], [5, 6]]
    assert AnnotatorState().auto_lineages is None
    assert widget.commit_settings()["all_frames"] is True

    # Tracking includes all frames, so the switch is disabled while it is on.
    widget.apply_to_volume_checkbox.setChecked(True)
    assert not widget.all_frames_checkbox.isEnabled()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_segmentation_of_single_frames_keeps_ids_unique(tracking_viewer, wait_for_job):
    viewer, widget, frame = tracking_viewer
    for z in (0, 2, 2):
        viewer.dims.set_point(0, z)
        widget()
        wait_for_job()

    segmentation = viewer.layers["auto_segmentation"].data
    assert sorted(np.unique(segmentation[0][segmentation[0] != 0])) == [1, 2]
    assert sorted(np.unique(segmentation[2][segmentation[2] != 0])) == [3, 4]
    assert not segmentation[1].any()
