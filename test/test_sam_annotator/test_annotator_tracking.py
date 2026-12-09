import platform

import pytest
import numpy as np
from skimage.data import binary_blobs
from napari.layers import Points, Shapes

from micro_sam.v2.util import DEFAULT_MODEL
from micro_sam.sam_annotator import annotator_tracking
from micro_sam.sam_annotator._tooltips import get_tooltip
from micro_sam._test_util import check_layer_initialization
from micro_sam.sam_annotator.util import _validate_sam2_model_type
from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking
from micro_sam.sam_annotator._widgets import (
    AutoSegmentWidget,
    AutoTrackWidget,
    EmbeddingWidget,
)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_annotator_tracking(make_napari_viewer_proxy):
    """Integration test for annotator_tracking.
    """

    image = np.stack(4 * [binary_blobs(512)])

    viewer = make_napari_viewer_proxy()
    # test generating image embedding, then adding micro-sam dock widgets to the GUI
    viewer = annotator_tracking(
        image,
        model_type=DEFAULT_MODEL,
        viewer=viewer,
        return_viewer=True
    )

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

    assert _division_frame_for_track(layer, 1) == 3  # track 1 divides at frame 3
    assert _division_frame_for_track(layer, 2) is None  # track 2 has no division
    assert _division_frame_for_track(layer, 3) is None  # unknown track


def test_mother_division_frame():
    # A daughter's mask must start the frame after its mother divides. This resolves the bound.
    from micro_sam.sam_annotator._widgets import _mother_division_frame

    data = np.array([[10, 10, 10]])
    properties = {"state": np.array(["division"]), "track_id": np.array(["1"])}
    layer = Points(data, properties=properties, ndim=3)

    lineage = {1: [2, 3], 2: [], 3: []}
    assert _mother_division_frame(layer, lineage, 2) == 10  # daughter of track 1 (divides at 10)
    assert _mother_division_frame(layer, lineage, 3) == 10
    assert _mother_division_frame(layer, lineage, 1) is None  # the mother itself is not a daughter
    assert _mother_division_frame(layer, lineage, 4) is None  # unknown track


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


def test_tracking_rejects_sam1_models():
    with pytest.raises(ValueError, match="tracking annotator does not support the model 'vit_b_lm'"):
        _validate_sam2_model_type("vit_b_lm", "tracking")


def test_auto_tracking_uses_sam2_widget():
    import micro_sam.sam_annotator._widgets as widgets

    assert issubclass(AutoTrackWidget, AutoSegmentWidget)
    # The SAM (v1) auto-seg widget is gone; nothing may bring it back as the tracking base.
    assert not hasattr(widgets, "AutoSegmentV1Widget")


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


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_auto_tracking_does_not_offer_amg(qtbot, monkeypatch, device):
    # AMG is gone from the annotator: without a decoder the modes stay the same and the run button
    # is disabled, rather than falling back to grid-based mask generation.
    from micro_sam.sam_annotator import _widgets
    monkeypatch.setattr(_widgets.util, "get_device", lambda requested=None: requested or device)

    widget = AutoTrackWidget(viewer=None, with_decoder=False, volumetric=True)
    qtbot.addWidget(widget)

    choices = [widget.mode_dropdown.itemText(i) for i in range(widget.mode_dropdown.count())]
    assert sorted(choices) == ["apg", "dense", "sparse"]
    assert widget.run_button.isEnabled() is False
    assert not hasattr(widget, "_run_amg")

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
