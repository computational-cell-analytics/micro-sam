"""Tests for the tracking annotator on a 3d timeseries, (T, Z, Y, X), without a model."""

import platform
from types import SimpleNamespace
from importlib import import_module

import pytest
import numpy as np

from napari.layers import Points, Shapes

SHAPE = (5, 4, 32, 32)


class Tracker:
    """Records the prompts routed to the 3d tracker and returns a full mask for each timepoint."""

    def __init__(self, found=True):
        self.found = found
        self.point_calls, self.box_calls, self.predict_calls, self.timepoint_calls = [], [], [], []

    def clear_prompts(self):
        self.point_calls, self.box_calls = [], []

    def add_point_prompts(self, t, z, points, point_labels):
        self.point_calls.append((t, z, np.asarray(points).tolist(), np.asarray(point_labels).tolist()))

    def add_box_prompts(self, t, z, boxes):
        self.box_calls.append((t, z, [np.asarray(box).tolist() for box in boxes]))

    def get_progress_total(self, t_range):
        return t_range[1] - t_range[0] + 1

    def propagate(self, t_range):
        self.predict_calls.append(t_range)
        for t in range(t_range[0], t_range[1] + 1):
            yield t, np.full(SHAPE[1:], self.found)

    def segment_timepoint(self, t):
        self.timepoint_calls.append(t)
        return np.full(SHAPE[1:], self.found)


def point_layer(data, labels=None, states=None, track_ids=None):
    n = len(data)
    properties = {
        "label": np.array(labels or ["positive"] * n), "state": np.array(states or ["track"] * n),
        "track_id": np.array(track_ids or ["1"] * n),
    }
    return Points(data=np.array(data, dtype="float64").reshape(n, 4), properties=properties, ndim=4)


def box_layer(boxes=(), states=None):
    """Build the shape layer from boxes given as (t, z, y0, x0, y1, x1)."""
    data = [
        np.array([[t, z, y0, x0], [t, z, y0, x1], [t, z, y1, x1], [t, z, y1, x0]], dtype="float64")
        for t, z, y0, x0, y1, x1 in boxes
    ]
    properties = {
        "label": np.array(["positive"] * len(data)), "state": np.array(states or ["track"] * len(data)),
        "track_id": np.array(["1"] * len(data)),
    }
    return Shapes(data=data or None, shape_type="rectangle", properties=properties, ndim=4)


def make_widget(monkeypatch, points, shapes, track_id=1, lineage=None, current_t=0, found=True):
    from micro_sam.sam_annotator import _widgets

    current_object = SimpleNamespace(data=np.zeros(SHAPE, dtype="uint32"), refresh=lambda: None)
    viewer = SimpleNamespace(layers={"current_object": current_object, "point_prompts": points, "prompts": shapes})
    tracker = Tracker(found=found)
    state = SimpleNamespace(
        image_shape=SHAPE, current_track_id=track_id, lineage=lineage or {1: []}, interactive_segmenter=tracker,
        image_embeddings=None,
    )
    signal = SimpleNamespace(emit=lambda *args: None)
    signals = SimpleNamespace(pbar_total=signal, pbar_description=signal, pbar_update=signal, pbar_stop=signal)
    mothers, messages = [], []
    monkeypatch.setattr(_widgets, "AnnotatorState", lambda: state)
    monkeypatch.setattr(_widgets, "_create_pbar_for_threadworker", lambda *args: (None, signals))
    # Run the background job in the calling thread.
    monkeypatch.setattr(_widgets, "_start_job", lambda widget, work, on_done=None, viewer=None: on_done(work()))
    monkeypatch.setattr(_widgets, "show_info", messages.append)
    monkeypatch.setattr(_widgets, "_update_lineage", lambda viewer, mother: mothers.append(mother))
    monkeypatch.setattr(_widgets.vutil, "current_slice", lambda viewer, layer: current_t)

    widget = SimpleNamespace(_viewer=viewer, _push_prompts_3d=_widgets.UnifiedSegmentWidget._push_prompts_3d)
    for name in ("_collect_prompts_3d", "_run_tracking_3d", "_run_timepoint_segmentation", "_run_frame_segmentation"):
        method = getattr(_widgets.UnifiedSegmentWidget, name)
        setattr(widget, name, lambda *args, method=method, **kwargs: method(widget, *args, **kwargs))
    return widget, tracker, current_object, mothers, messages


def test_tiling_can_be_turned_off_for_a_3d_timeseries(monkeypatch):
    from micro_sam.sam_annotator._state import AnnotatorState

    class Started(Exception):
        pass

    calls = []

    def initialize_predictor(self, image, **kwargs):
        calls.append(kwargs)
        raise Started

    tracking_module = import_module("micro_sam.sam_annotator.annotator_tracking")
    monkeypatch.setattr(AnnotatorState, "initialize_predictor", initialize_predictor)
    with pytest.raises(Started):
        tracking_module.annotator_tracking(np.zeros(SHAPE, dtype="uint8"), tile_shape=(0, 0), halo=(0, 0))
    assert (calls[0]["ndim"], calls[0]["tile_shape"], calls[0]["halo"]) == (4, None, None)


def test_tracking_cli_requests_lazy_zarr_loading(monkeypatch):
    from click.testing import CliRunner

    from micro_sam._cli import cli
    from micro_sam import util

    tracking_module = import_module("micro_sam.sam_annotator.annotator_tracking")
    movie, load_calls = object(), []
    images = []

    def load_image_data(path, key, lazy_loading):
        load_calls.append((path, key, lazy_loading))
        return movie

    monkeypatch.setattr(util, "load_image_data", load_image_data)
    monkeypatch.setattr(tracking_module, "annotator_tracking", lambda image, **kwargs: images.append(image))
    result = CliRunner().invoke(cli, ["annotator", "tracking", "-i", "movie.zarr", "-k", "raw"])

    assert result.exit_code == 0, result.exception
    assert load_calls == [("movie.zarr", "raw", True)]
    assert images == [movie]


def test_prompt_readers_select_a_plane():
    from micro_sam.sam_annotator import util as vutil

    points = point_layer([[1, 2, 10, 12], [1, 3, 20, 22], [2, 2, 5, 6]], labels=["positive", "negative", "positive"])
    shapes = box_layer([(1, 2, 4, 5, 14, 15), (3, 0, 1, 2, 3, 4)])

    assert vutil.prompted_planes(points, shapes) == [(1, 2), (1, 3), (2, 2), (3, 0)]
    prompts = vutil.collect_frame_prompts(points, shapes, SHAPE[2:], i=(1, 2), track_id=1, with_stop_annotation=False)
    assert prompts.points.tolist() == [[10, 12]]
    assert prompts.labels.tolist() == [1]
    assert [box.tolist() for box in prompts.boxes] == [[4, 5, 14, 15]]


def test_tracking_routes_the_prompts_of_each_plane(monkeypatch):
    points = point_layer([[1, 3, 20, 22]], labels=["negative"])
    shapes = box_layer([(1, 2, 4, 5, 14, 15)])
    widget, tracker, current_object, _, _ = make_widget(monkeypatch, points, shapes)

    widget._run_tracking_3d()

    assert tracker.box_calls == [(1, 2, [[4, 5, 14, 15]])]
    # The negative point lies on a timepoint with a box, so it is a correction and not a stop.
    assert tracker.point_calls == [(1, 3, [[20, 22]], [0])]
    assert tracker.predict_calls == [(1, SHAPE[0] - 1)]
    assert not current_object.data[0].any()
    assert (current_object.data[1:] == 1).all()


def test_tracking_stops_at_a_lone_negative_point(monkeypatch):
    points = point_layer([[0, 1, 10, 12], [2, 1, 10, 12], [3, 1, 5, 5]], labels=["positive", "positive", "negative"])
    widget, tracker, _, _, _ = make_widget(monkeypatch, points, box_layer())

    widget._run_tracking_3d()

    assert tracker.predict_calls == [(0, 2)]
    assert [call[0] for call in tracker.point_calls] == [0, 2]


def test_tracking_needs_a_positive_prompt(monkeypatch):
    points = point_layer([[0, 1, 10, 12], [0, 2, 10, 12]], labels=["negative", "negative"])
    widget, tracker, _, _, messages = make_widget(monkeypatch, points, box_layer())

    widget._run_tracking_3d()

    assert tracker.predict_calls == []
    assert len(messages) == 1


def test_division_bounds_the_mother_and_seeds_the_daughters(monkeypatch):
    points = point_layer([[0, 1, 10, 12], [2, 1, 10, 12]], states=["track", "division"])
    widget, tracker, current_object, mothers, _ = make_widget(monkeypatch, points, box_layer())

    widget._run_tracking_3d()

    # The division marker is not a prompt.
    assert [call[0] for call in tracker.point_calls] == [0]
    assert tracker.predict_calls == [(0, 2)]
    assert mothers == [1]
    assert not current_object.data[3:].any()


def test_division_box_bounds_the_mother(monkeypatch):
    shapes = box_layer([(0, 1, 4, 5, 14, 15), (2, 1, 4, 5, 14, 15)], states=["track", "division"])
    widget, tracker, current_object, mothers, _ = make_widget(monkeypatch, point_layer([]), shapes)

    widget._run_tracking_3d()

    assert [call[0] for call in tracker.box_calls] == [0]
    assert tracker.predict_calls == [(0, 2)]
    assert mothers == [1]
    assert not current_object.data[3:].any()


def test_division_of_a_segmented_mother_only_truncates_it(monkeypatch):
    points = point_layer([[0, 1, 10, 12], [2, 1, 10, 12]], states=["track", "division"])
    widget, tracker, current_object, mothers, messages = make_widget(monkeypatch, points, box_layer())
    current_object.data[:] = 1

    widget._run_tracking_3d()

    assert tracker.predict_calls == []
    assert mothers == [1]
    assert messages == []
    assert (current_object.data[:3] == 1).all()
    assert not current_object.data[3:].any()


def test_tracking_of_a_divided_track_shows_a_message(monkeypatch):
    points = point_layer([[2, 1, 10, 12], [3, 1, 10, 12]], states=["division", "track"])
    widget, tracker, current_object, _, messages = make_widget(
        monkeypatch, points, box_layer(), lineage={1: [2, 3], 2: [], 3: []},
    )
    current_object.data[:3] = 1

    widget._run_tracking_3d()

    assert tracker.predict_calls == []
    assert len(messages) == 1 and "division in frame 2" in messages[0]
    assert not current_object.data[3:].any()


@pytest.mark.parametrize("current_t, is_segmented", [(1, True), (2, True), (3, False)])
def test_timepoint_segmentation_stops_after_the_division(monkeypatch, current_t, is_segmented):
    data = [[2, 1, 5, 5], [1, 1, 10, 12], [2, 1, 10, 12], [3, 1, 10, 12]]
    points = point_layer(data, states=["division", "track", "track", "track"])
    widget, tracker, current_object, _, messages = make_widget(
        monkeypatch, points, box_layer(), lineage={1: [2, 3], 2: [], 3: []}, current_t=current_t,
    )

    widget._run_frame_segmentation()

    assert tracker.timepoint_calls == ([current_t] if is_segmented else [])
    assert bool(current_object.data[current_t].any()) is is_segmented
    assert len(messages) == (0 if is_segmented else 1)


def test_daughter_starts_after_the_division_of_its_mother(monkeypatch):
    points = point_layer([[2, 1, 10, 12], [1, 1, 10, 12]], states=["division", "track"], track_ids=["1", "2"])
    widget, _, current_object, _, _ = make_widget(
        monkeypatch, points, box_layer(), track_id=2, lineage={1: [2, 3], 2: [], 3: []},
    )

    widget._run_tracking_3d()

    assert not current_object.data[:3].any()
    assert (current_object.data[3:] == 2).all()


def test_timepoint_segmentation_only_changes_the_current_timepoint(monkeypatch):
    points = point_layer([[1, 2, 10, 12], [3, 2, 10, 12]])
    widget, tracker, current_object, _, _ = make_widget(monkeypatch, points, box_layer(), current_t=3)

    widget._run_timepoint_segmentation()

    assert tracker.timepoint_calls == [3]
    assert [call[0] for call in tracker.point_calls] == [3]
    assert (current_object.data[3] == 1).all()
    assert not current_object.data[:3].any() and not current_object.data[4:].any()


def test_tracking_without_an_object_keeps_the_old_track(monkeypatch):
    points = point_layer([[1, 2, 10, 12]])
    widget, tracker, current_object, _, messages = make_widget(monkeypatch, points, box_layer(), found=False)
    current_object.data[:] = 1

    widget._run_tracking_3d()

    assert tracker.predict_calls == [(1, SHAPE[0] - 1)]
    assert (current_object.data == 1).all()
    assert len(messages) == 1


def test_timepoint_segmentation_without_an_object_keeps_the_old_mask(monkeypatch):
    points = point_layer([[3, 2, 10, 12]])
    widget, _, current_object, _, messages = make_widget(monkeypatch, points, box_layer(), current_t=3, found=False)
    current_object.data[3] = 1

    widget._run_timepoint_segmentation()

    assert (current_object.data[3] == 1).all()
    assert len(messages) == 1


def test_encoding_report_names_the_timepoint_and_resets():
    from micro_sam.sam_annotator._widgets import _report_plane_encoding

    descriptions = []
    signals = SimpleNamespace(pbar_description=SimpleNamespace(emit=descriptions.append))
    embeddings = SimpleNamespace(on_compute=None, group_size=4)
    with _report_plane_encoding(embeddings, signals, "Track object 1"):
        embeddings.on_compute([9, 10])
    assert descriptions == ["Track object 1: encode timepoint 2"]
    assert embeddings.on_compute is None


@pytest.fixture
def auto_tracking(make_napari_viewer_proxy, monkeypatch, tmp_path):
    from micro_sam.sam_annotator import _widgets
    from micro_sam.sam_annotator._state import AnnotatorState
    from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking

    state = AnnotatorState()
    state.reset_state()
    state.image_shape = SHAPE

    class Embeddings(dict):
        bounds = ("lower", "upper")

    state.image_embeddings = Embeddings(input_size=1024)
    viewer = make_napari_viewer_proxy()
    image = np.zeros(SHAPE, dtype="uint8")
    image += np.arange(SHAPE[0], dtype="uint8")[:, None, None, None]
    viewer.add_image(image, name="image")
    annotator = AnnotatorTracking(viewer, reset_state=False, ndim=4)
    annotator._update_image()
    widget = annotator._widgets["autosegment"]
    widget._reset_segmentation_mode(True)
    monkeypatch.setattr(state, "decoder", object())
    monkeypatch.setattr(_widgets, "_validate_embeddings", lambda viewer: False)
    monkeypatch.setattr(type(state), "decoder_prediction_path", lambda *args, **kwargs: str(tmp_path))

    volume = np.zeros(SHAPE[1:], dtype="uint32")
    volume[1:3, 2:6, 2:6] = 1
    volume[1:3, 10:14, 10:14] = 2
    runs = []

    def get_prediction(state, raw, ndim, z, settings, **kwargs):
        runs.append((int(raw.max()), raw.shape, ndim, z, settings["save_path"], settings["norm_bounds"]))

    monkeypatch.setattr(widget, "_get_prediction", get_prediction)
    monkeypatch.setattr(widget, "_postprocess", lambda *args, **kwargs: volume.copy())
    yield viewer, widget, runs
    viewer.close()
    state.reset_state()


def expected_run(t, tmp_path):
    return t, SHAPE[1:], 3, None, str(tmp_path / "timepoints" / f"{t}.zarr"), ("lower", "upper")


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_tracking_segments_volumes_and_links_them_with_the_ctc_model(
    auto_tracking, monkeypatch, wait_for_job, tmp_path
):
    from micro_sam.sam_annotator import _widgets
    from micro_sam.sam_annotator._state import AnnotatorState

    viewer, widget, runs = auto_tracking
    calls = []

    def track(timeseries, segmentation, **kwargs):
        calls.append((timeseries.shape, [np.unique(seg[seg != 0]).tolist() for seg in segmentation], kwargs))
        return np.where(segmentation > 0, (segmentation - 1) % 2 + 1, 0).astype("uint32"), [{1: []}, {2: []}]

    monkeypatch.setattr(_widgets, "_require_trackastra", lambda: None)
    monkeypatch.setattr(_widgets, "track_across_frames", track)
    widget.apply_to_volume_checkbox.setChecked(True)
    widget()
    wait_for_job()

    assert runs == [expected_run(t, tmp_path) for t in range(SHAPE[0])]
    (shape, ids, kwargs), = calls
    assert shape == SHAPE
    assert ids == [[2 * t + 1, 2 * t + 2] for t in range(SHAPE[0])]
    assert kwargs["tracking_model"] == "ctc"
    assert kwargs.get("mode", "greedy") == "greedy"

    # The commit shows the tracks with a z coordinate: track id, t, z, y, x.
    _widgets.commit_track()(viewer, layer="auto_segmentation")
    assert viewer.layers["tracks"].data.shape == (2 * SHAPE[0], 5)
    assert AnnotatorState().committed_lineages == [{1: []}, {2: []}]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_segmentation_of_one_timepoint(auto_tracking, wait_for_job, tmp_path):
    viewer, widget, runs = auto_tracking
    viewer.dims.set_point(0, 3)
    widget()
    wait_for_job()

    assert runs == [expected_run(3, tmp_path)]
    segmentation = viewer.layers["auto_segmentation"].data
    assert np.unique(np.nonzero(segmentation)[0]).tolist() == [3]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_tracking_uses_the_defaults_of_a_volume(auto_tracking):
    _, widget, _ = auto_tracking
    defaults = widget._sparse_default_values(is_volume=True)
    assert defaults != widget._sparse_default_values(is_volume=False)
    assert {name: getattr(widget, name) for name in defaults} == defaults


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_automatic_tracking_selects_the_model_for_each_timeseries(auto_tracking, monkeypatch, wait_for_job):
    from micro_sam.sam_annotator import _widgets
    from micro_sam.sam_annotator._state import AnnotatorState

    viewer, _, _ = auto_tracking
    state = AnnotatorState()
    models = []

    def track(timeseries, segmentation, tracking_model, **kwargs):
        models.append((timeseries.ndim, tracking_model))
        return segmentation, []

    monkeypatch.setattr(_widgets, "_require_trackastra", lambda: None)
    monkeypatch.setattr(_widgets, "track_across_frames", track)
    for shape in (SHAPE, SHAPE[1:], SHAPE):
        viewer.layers["image"].data = np.zeros(shape, dtype="uint8")
        state.image_shape = shape
        state.annotator._update_image()
        widget = state.annotator._widgets["autosegment"]
        widget._reset_segmentation_mode(True)
        monkeypatch.setattr(widget, "_get_prediction", lambda *args, **kwargs: dict.fromkeys(range(shape[0])))
        monkeypatch.setattr(widget, "_postprocess", lambda *args, **kwargs: np.ones(shape[1:], dtype="uint32"))
        widget.apply_to_volume_checkbox.setChecked(True)
        widget()
        wait_for_job()

    assert models == [(4, "ctc"), (3, "general_2d"), (4, "ctc")]
