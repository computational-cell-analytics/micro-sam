"""Clicking 'Compute embeddings' must only reset the annotation layers for a new image."""

import sys
import platform
from types import SimpleNamespace

import pytest
import numpy as np

from micro_sam import util
from micro_sam.sam_annotator import _widgets
from micro_sam.sam_annotator.annotator import Annotator
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.pixel_classifier import PixelClassifier
from micro_sam.sam_annotator.object_classifier import ObjectClassifier
from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows."),
]
annotation_layers = ["prompts", "point_prompts", "current_object", "auto_segmentation", "committed_objects"]


def _fake_initialize_predictor(self, image_data, model_type, ndim, **kwargs):
    """Set what the annotators read from the state without loading a model."""
    self.image_embeddings = {"features": None}
    self.predictor = SimpleNamespace(model_type=model_type)
    self.data_signature = util._compute_data_signature(image_data)


@pytest.fixture
def fake_compute(monkeypatch):
    monkeypatch.setattr(AnnotatorState, "initialize_predictor", _fake_initialize_predictor)
    monkeypatch.setattr(_widgets.EmbeddingWidget, "warn_on_cpu", False)
    # Answer OK to the 'embeddings have already been precomputed' dialog.
    monkeypatch.setattr(_widgets, "_generate_message", lambda kind, msg: None)


def _image(shape=(64, 64), seed=0):
    return np.random.default_rng(seed).integers(0, 255, size=shape, dtype="uint8")


def _annotate(viewer):
    committed = np.zeros(viewer.layers["committed_objects"].data.shape, dtype="uint32")
    committed[..., 10:20, 10:20] = 1
    viewer.layers["committed_objects"].data = committed
    viewer.layers["point_prompts"].add([[0] * (committed.ndim - 2) + [30, 30]])


def _is_annotated(viewer):
    return viewer.layers["committed_objects"].data.max() == 1 and len(viewer.layers["point_prompts"].data) == 1


def _segmentation_annotator(viewer, wait_for_job, shape=(64, 64)):
    viewer.add_image(_image(shape), name="image")
    annotator = Annotator(viewer)
    embeddings = annotator._embedding_widget
    embeddings()
    wait_for_job()
    _annotate(viewer)
    return annotator, embeddings


def test_recompute_same_image_keeps_annotations(make_napari_viewer_proxy, fake_compute, wait_for_job):
    viewer = make_napari_viewer_proxy()
    _, embeddings = _segmentation_annotator(viewer, wait_for_job)

    embeddings.run_button.click()
    wait_for_job()
    assert _is_annotated(viewer)
    viewer.close()


@pytest.mark.parametrize("shape", [(64, 64), (4, 64, 64)])
@pytest.mark.parametrize("missing", annotation_layers)
def test_restore_layer(make_napari_viewer_proxy, fake_compute, wait_for_job, missing, shape):
    viewer = make_napari_viewer_proxy()
    annotator, embeddings = _segmentation_annotator(viewer, wait_for_job, shape)
    viewer.layers["current_object"].data[..., 22:26, 22:26] = 1
    viewer.layers["auto_segmentation"].data[..., 40:48, 40:48] = 1
    names = ("committed_objects", "current_object", "auto_segmentation", "point_prompts")
    saved = {name: viewer.layers[name].data.copy() for name in names if name != missing}
    del viewer.layers[missing]
    embeddings()
    wait_for_job()
    assert missing in viewer.layers
    for name, data in saved.items():
        np.testing.assert_array_equal(viewer.layers[name].data, data)
    if missing in ("prompts", "point_prompts"):
        layer = viewer.layers[missing]
        keys = {str(key): callback for key, callback in layer.keymap.items()}
        assert "S" in keys
        keys["T"](layer)
        assert annotator._prompt_widget[0].value == "negative"
        annotator._prompt_widget[0].value = "positive"
        assert layer.current_properties["label"][0] == "positive"
        prefix = [0] * (len(shape) - 2)
        viewer.layers["point_prompts"].add([prefix + [25, 25]])
        viewer.layers["prompts"].add_paths(np.array([prefix + [22, 22], prefix + [25, 25]]))
        assert not annotator._widgets["interactive"].batched_checkbox.isEnabled()
        annotator._widgets["commit"](viewer)
        committed = viewer.layers["committed_objects"].data
        assert (committed[..., 10:20, 10:20] == 1).all()
        assert (committed[..., 22:26, 22:26] == 2).all()
    viewer.close()


def test_missing_prompt_new_image_resets_annotations(make_napari_viewer_proxy, fake_compute, wait_for_job):
    viewer = make_napari_viewer_proxy()
    _, embeddings = _segmentation_annotator(viewer, wait_for_job)
    del viewer.layers["prompts"]
    viewer.layers["image"].data = _image(seed=1)
    embeddings()
    wait_for_job()
    assert "prompts" in viewer.layers
    assert not viewer.layers["committed_objects"].data.any()
    assert len(viewer.layers["point_prompts"].data) == 0
    viewer.close()


def test_cancelled_recompute_keeps_annotations(make_napari_viewer_proxy, fake_compute, monkeypatch, wait_for_job):
    viewer = make_napari_viewer_proxy()
    _, embeddings = _segmentation_annotator(viewer, wait_for_job)

    monkeypatch.setattr(_widgets, "_generate_message", lambda kind, msg: True)
    embeddings.run_button.click()
    wait_for_job()
    assert _is_annotated(viewer)
    viewer.close()


def test_failed_validation_keeps_annotations(make_napari_viewer_proxy, fake_compute, monkeypatch, wait_for_job):
    viewer = make_napari_viewer_proxy()
    _, embeddings = _segmentation_annotator(viewer, wait_for_job)

    monkeypatch.setattr(_widgets.EmbeddingWidget, "_validate_inputs", lambda self: True)
    embeddings.run_button.click()
    wait_for_job()
    assert _is_annotated(viewer)
    viewer.close()


def test_failed_computation_keeps_annotations(make_napari_viewer_proxy, fake_compute, monkeypatch, wait_for_job, qtbot):
    viewer = make_napari_viewer_proxy()
    _, embeddings = _segmentation_annotator(viewer, wait_for_job)

    def fail(self, *args, **kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(AnnotatorState, "initialize_predictor", fail)
    with qtbot.capture_exceptions() as exceptions:
        embeddings()
        wait_for_job()
    assert [type(error) for _, error, _ in exceptions] == [RuntimeError]
    # The error refers to the viewer. Clear it, so that pytest can free the viewer after the test.
    exceptions.clear()
    sys.last_type = sys.last_value = sys.last_traceback = None
    # Python 3.12 and newer also keep the error in 'sys.last_exc'.
    sys.last_exc = None
    assert _is_annotated(viewer)

    # The next successful computation for the same image keeps them as well.
    monkeypatch.setattr(AnnotatorState, "initialize_predictor", _fake_initialize_predictor)
    embeddings()
    wait_for_job()
    assert _is_annotated(viewer)
    viewer.close()


def test_recompute_drops_cached_volume_segmentation(make_napari_viewer_proxy, fake_compute, wait_for_job):
    viewer = make_napari_viewer_proxy()
    annotator, embeddings = _segmentation_annotator(viewer, wait_for_job, shape=(4, 64, 64))
    segment_widget = annotator._widgets["interactive"]._segment_widget
    segment_widget._last_volume_run = ("key", np.zeros((1,)))

    embeddings()
    wait_for_job()
    assert segment_widget._last_volume_run is None
    viewer.close()


@pytest.mark.parametrize("missing", [None, *annotation_layers])
def test_tracking_recompute_keeps_lineage(make_napari_viewer_proxy, fake_compute, wait_for_job, missing):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(_image((4, 64, 64)), name="timeseries")
    annotator = AnnotatorTracking(viewer)
    embeddings = annotator._embedding_widget
    embeddings()
    wait_for_job()
    _annotate(viewer)

    state = AnnotatorState()
    state.lineage = {1: [2, 3], 2: [], 3: []}
    _, state_menu, track_menu = annotator._tracking_widget
    track_menu.choices = ["1", "2", "3"]
    track_menu.value = "2"
    state_menu.value = "division"
    state.committed_lineages = [{1: []}]
    if missing:
        del viewer.layers[missing]

    embeddings()
    wait_for_job()
    if missing:
        assert missing in viewer.layers
    if missing != "committed_objects":
        assert viewer.layers["committed_objects"].data.max() == 1
    if missing != "point_prompts":
        assert len(viewer.layers["point_prompts"].data) == 1
    assert state.current_track_id == 2
    assert state.lineage == {1: [2, 3], 2: [], 3: []}
    assert state.committed_lineages == [{1: []}]
    if missing in ("prompts", "point_prompts"):
        layer = viewer.layers[missing]
        assert layer.current_properties["track_id"][0] == "2"
        assert layer.current_properties["state"][0] == "division"
        keys = {str(key): callback for key, callback in layer.keymap.items()}
        assert "S" in keys
        keys["T"](layer)
        assert layer.current_properties["label"][0] == "negative"
        annotator._tracking_widget[0].value = "positive"
        assert layer.current_properties["label"][0] == "positive"
    viewer.close()


@pytest.mark.parametrize("remove_prediction", [False, True])
def test_classifier_recompute_keeps_scribbles(make_napari_viewer_proxy, fake_compute, wait_for_job, remove_prediction):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(_image(), name="image")
    annotator = PixelClassifier(viewer)
    embeddings = annotator._embedding_widget
    embeddings()
    wait_for_job()

    scribbles = np.zeros((64, 64), dtype="uint32")
    scribbles[5:10, 5:10] = 1
    viewer.layers["annotations"].data = scribbles
    state = AnnotatorState()
    state.pixel_features = np.zeros((1,))
    state.pixel_rf = SimpleNamespace(classes_=np.array([1]))
    annotator._trained_annotations = (scribbles.copy(), annotator._training_settings())
    if remove_prediction:
        del viewer.layers["prediction"]

    embeddings()
    wait_for_job()
    assert "prediction" in viewer.layers
    np.testing.assert_array_equal(viewer.layers["annotations"].data, scribbles)
    # The features and the classifier come from the old embeddings, so they are discarded.
    assert state.pixel_features is None
    assert state.pixel_rf is None
    assert annotator.is_prediction_stale()
    viewer.close()


@pytest.mark.parametrize("tool", [PixelClassifier, ObjectClassifier])
@pytest.mark.parametrize("shape", [(64, 64), (4, 64, 64)])
@pytest.mark.parametrize("missing", ["annotations", "prediction"])
def test_restore_classifier_layer(make_napari_viewer_proxy, fake_compute, wait_for_job, tool, shape, missing):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(_image(shape), name="image")
    annotator = tool(viewer)
    embeddings = annotator._embedding_widget
    embeddings()
    wait_for_job()
    kept = "prediction" if missing == "annotations" else "annotations"
    expected = np.zeros(shape, dtype="uint32")
    expected[..., 10:15, 10:15] = 1
    viewer.layers[kept].data = expected.copy()
    del viewer.layers[missing]
    embeddings()
    wait_for_job()
    np.testing.assert_array_equal(viewer.layers[kept].data, expected)
    assert viewer.layers[missing].data.shape == shape
    annotator._select_class(2)
    assert viewer.layers["annotations"].selected_label == 2
    viewer.close()


def test_classifier_new_image_resets_scribbles(make_napari_viewer_proxy, fake_compute, wait_for_job):
    viewer = make_napari_viewer_proxy()
    first = viewer.add_image(_image(seed=0), name="first")
    annotator = PixelClassifier(viewer)
    embeddings = annotator._embedding_widget
    embeddings.image_selection.value = first
    embeddings()
    wait_for_job()

    scribbles = np.zeros((64, 64), dtype="uint32")
    scribbles[5:10, 5:10] = 1
    viewer.layers["annotations"].data = scribbles

    second = viewer.add_image(_image(seed=1), name="second")
    embeddings.image_selection.reset_choices()
    embeddings.image_selection.value = second
    embeddings()
    wait_for_job()
    assert viewer.layers["annotations"].data.max() == 0
    viewer.close()
