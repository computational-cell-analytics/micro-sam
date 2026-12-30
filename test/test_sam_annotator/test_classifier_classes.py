import platform
from types import SimpleNamespace

import pytest
import numpy as np
from joblib import dump

from qtpy import QtWidgets

from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator import _annotator, _widgets as widgets
from micro_sam.sam_annotator.pixel_classifier import PixelClassifier
from micro_sam.sam_annotator.object_classifier import (
    ObjectClassifier, ObjectClassificationBatchTask, _accumulate_labels,
)


pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(platform.system() == "Windows", reason="GUI tests require working OpenGL."),
]


@pytest.fixture
def annotator(make_napari_viewer_proxy, request):
    state = AnnotatorState()
    state.batch_training_data, state.batch_item = {}, None
    viewer = make_napari_viewer_proxy()
    annotator = getattr(request, "param", PixelClassifier)(viewer)
    # The classifier is kept in the state, so a classifier of an earlier test must not leak into this one.
    annotator._set_rf(None)
    yield annotator, viewer
    annotator._set_rf(None)
    state.batch_training_data, state.batch_item = {}, None
    viewer.close()


def _row_ids(annotator):
    layout = annotator._class_layout
    rows = [layout.itemAt(i).widget() for i in range(layout.count())]
    return [int(row.layout().itemAt(0).widget().text()) for row in rows]


# The code for the classes is the same for both classifiers, so most tests use only the pixel classifier.
both = pytest.mark.parametrize("annotator", [PixelClassifier, ObjectClassifier], indirect=True)


@both
def test_class_rows_and_selection(annotator):
    annotator, viewer = annotator
    layer = viewer.layers["annotations"]

    # The selected label has a row from the start: id, radio button, swatch, remove button and name.
    assert _row_ids(annotator) == [1]
    row_layout = annotator._class_rows[1][0].layout()
    row_widgets = [row_layout.itemAt(i).widget() for i in range(row_layout.count())]
    types = [type(widget) for widget in row_widgets if widget is not None]
    assert types == [
        QtWidgets.QLabel, QtWidgets.QRadioButton, QtWidgets.QPushButton, QtWidgets.QToolButton, QtWidgets.QLineEdit
    ]
    assert annotator._class_group.button(1).isChecked()

    # 'Add Class' paints with the next free id.
    add_button = [
        b for b in annotator._label_widget.parentWidget().findChildren(QtWidgets.QPushButton) if b.text() == "Add Class"
    ][0]
    add_button.click()
    assert layer.selected_label == 2 and layer.mode == "paint"
    assert annotator._class_group.button(2).isChecked()

    # A label id selected in the napari layer controls gets a row, sorted by id.
    layer.selected_label = 5
    layer.selected_label = 3
    assert _row_ids(annotator) == [1, 2, 3, 5]
    assert annotator._class_group.button(3).isChecked()

    # Clicking a radio button selects its class.
    annotator._class_group.button(5).click()
    assert layer.selected_label == 5

    # A new color applies to the annotations and the prediction.
    annotator._set_class_color(2, "#ff0000")
    for name in ("annotations", "prediction"):
        np.testing.assert_allclose(viewer.layers[name].colormap.map(2)[:3], [1, 0, 0])

    # Annotations that are set as layer data (e.g. restored for a revisited image) get rows.
    data = np.zeros_like(layer.data)
    data[:4, :4] = 7
    layer.data = data
    assert 7 in _row_ids(annotator)


def test_remove_class(annotator, monkeypatch):
    annotator, viewer = annotator
    layer = viewer.layers["annotations"]
    annotator._select_class(2)
    data = np.zeros_like(layer.data)
    data[:4, :4], data[4:8, 4:8] = 1, 2
    layer.data = data

    # Removing a class removes its row and its annotations, and selects the remaining class with the lowest id.
    annotator._remove_class(2, confirm=False)
    assert _row_ids(annotator) == [1]
    assert not (layer.data == 2).any() and (layer.data == 1).sum() == 16
    assert layer.selected_label == 1

    # Removing the last class creates class 1 again, so there is always a class to paint with.
    annotator._remove_class(1, confirm=False)
    assert _row_ids(annotator) == [1] and not layer.data.any()

    # A class that is annotated in another image of a batch is not removed.
    messages = []
    monkeypatch.setattr(widgets, "_generate_message", lambda kind, msg: messages.append(kind))
    state = AnnotatorState()
    state.batch_item = "00001"
    state.batch_training_data = {"00000": (np.zeros((2, 3)), np.array([1, 4]), annotator._feature_settings())}
    annotator._refresh_label_widget()
    annotator._remove_class(4)
    assert messages == ["error"] and 4 in _row_ids(annotator)


def test_remove_class_updates_prediction_mode(annotator, tmp_path, monkeypatch):
    annotator, viewer = annotator
    layer = viewer.layers["annotations"]
    state = AnnotatorState()
    actions = []
    monkeypatch.setattr(annotator, "_run_predict", lambda *args: actions.append("predict"))
    monkeypatch.setattr(annotator, "_run_train_and_predict", lambda *args: actions.append("train"))
    monkeypatch.setattr(widgets, "_generate_message", lambda *args: False)
    classifier_path = tmp_path / "classifier.joblib"
    dump({"rf": SimpleNamespace(classes_=np.array([1, 2]))}, classifier_path)

    for remaining_labels in ("current", "batch", "none"):
        data = np.zeros_like(layer.data)
        data[:4, :4] = 2
        if remaining_labels == "current":
            data[4:8, 4:8] = 1
        layer.data = data
        state.batch_item, state.batch_training_data = None, {}
        if remaining_labels == "batch":
            state.batch_item = "00001"
            state.batch_training_data = {"00000": (np.zeros((1, 4)), np.array([1]), annotator._feature_settings())}
        actions.clear()
        annotator._load_rf(classifier_path)
        assert annotator._train_button.text == "Predict [Shift + T]"

        annotator._class_rows[2][0].findChild(QtWidgets.QToolButton).click()
        assert not (layer.data == 2).any()
        action = "predict" if remaining_labels == "none" else "train"
        text = "Predict [Shift + T]" if action == "predict" else "Train and Predict [Shift + T]"
        assert annotator._train_button.text == text, remaining_labels
        annotator._train_button.native.click()
        assert actions == ["predict", action]


def test_other_training_data(annotator, monkeypatch):
    """The classifier uses the training data of the other images only for the same feature settings."""
    annotator, viewer = annotator
    warnings = []
    monkeypatch.setattr(_annotator, "show_warning", warnings.append)
    state = AnnotatorState()
    settings = annotator._feature_settings()
    other_settings = {**settings, "classical_features": ["gaussian"], "n_channels": 3}
    state.batch_item = "c"
    state.batch_training_data = {
        "a": (np.zeros((2, 4), dtype="float32"), np.array([1, 2]), settings),
        "b": (np.zeros((3, 7), dtype="float32"), np.array([1, 3, 3]), other_settings),
        "c": (np.zeros((5, 4), dtype="float32"), np.array([1, 2, 2, 2, 2]), settings),
        "d": (np.ones((1, 4), dtype="float32"), np.array([2]), settings),
    }

    # The current image and the image with other feature settings are not used. The two feature widths do not raise.
    usable, skipped = annotator._other_training_data()
    assert sorted(usable) == ["a", "d"] and skipped == {"b": other_settings}
    features, labels = annotator.batch_training_set()
    assert features.shape == (3, 4) and labels.tolist() == [1, 2, 2]
    assert len(warnings) == 1 and "classical_features" in warnings[0] and "model_type" not in warnings[0]

    # The warning for the same skipped images shows only once.
    annotator.batch_training_set()
    assert len(warnings) == 1

    # Without 'Keep Classifier' the classifier does not use the other images. Their data stays in the state.
    state.batch_use_other_images = False
    assert annotator._other_training_data() == ({}, {})
    assert annotator.batch_training_set() == (None, None)
    assert sorted(state.batch_training_data) == ["a", "b", "c", "d"]
    state.batch_use_other_images = True
    assert sorted(annotator._other_training_data()[0]) == ["a", "d"]

    # The training data of an image without annotations is removed, without a feature computation.
    monkeypatch.setattr(annotator, "_compute_features", lambda: pytest.fail("The features must not be computed."))
    annotator.store_batch_training_data("c")
    assert sorted(state.batch_training_data) == ["a", "b", "d"]


@pytest.mark.parametrize("annotator", [ObjectClassifier], indirect=True)
def test_object_training_data_checks_channels_for_intensity_only(annotator, tmp_path):
    annotator, viewer = annotator
    gray = np.zeros((16, 16), dtype="uint8")
    rgb = np.zeros((16, 16, 3), dtype="uint8")

    annotator._set_options(False, None, "interpolation", classical_features_val=["size", "solidity"])
    morphology_settings = annotator._feature_settings(gray)
    assert morphology_settings == annotator._feature_settings(rgb)
    assert morphology_settings["n_channels"] is None

    annotator._set_options(False, None, "interpolation", classical_features_val=["size", "intensity_mean"])
    intensity_settings = annotator._feature_settings(gray)
    assert intensity_settings["n_channels"] == 1
    assert annotator._feature_settings(rgb)["n_channels"] == 3

    features, labels = np.zeros((2, 4), dtype="float32"), np.array([1, 2])
    dump(
        {
            "morphology": (features, labels, {**morphology_settings, "n_channels": 1}),
            "intensity": (features, labels, intensity_settings),
        },
        tmp_path / "training_data.joblib",
    )
    task = ObjectClassificationBatchTask(segmentations=None, ndim=2, model_type="hvit_t")
    task.output_folder = tmp_path
    task.precompute([rgb])
    viewer.add_image(rgb, rgb=True)

    usable, skipped = annotator._other_training_data()
    assert not usable and skipped["intensity"]["n_channels"] == 1
    annotator._set_options(False, None, "interpolation", classical_features_val=["size", "solidity"])
    assert sorted(annotator._other_training_data()[0]) == ["morphology"]


@both
def test_loaded_classifier_keeps_batch_checkpoint(annotator, tmp_path, monkeypatch):
    annotator, viewer = annotator
    state = AnnotatorState()
    state.batch_item = "current"
    state.predictor = SimpleNamespace(model_type="hvit_t", _hash="checkpoint-a")
    widget = state.widgets["embeddings"]
    widget.custom_weights_param.setText(str(tmp_path / "weights-a.pt"))
    features, labels = np.zeros((2, 4), dtype="float32"), np.array([1, 2])
    settings = annotator._feature_settings()
    state.batch_training_data = {
        "a": (features, labels, settings),
        "b": (features, labels, {**settings, "model_weights": "checkpoint-b"}),
    }

    path = tmp_path / "classifier.joblib"
    weights_b = str(tmp_path / "weights-b.pt")
    dump(
        {"rf": SimpleNamespace(classes_=labels), "model_spec": {"model_type": "hvit_t", "custom_weights": weights_b}},
        path,
    )
    monkeypatch.setattr(annotator, "_run_predict", lambda: None)
    annotator._load_rf(path)
    assert widget.custom_weights == weights_b
    assert annotator._feature_settings()["model_weights"] == "checkpoint-a"
    assert sorted(annotator._other_training_data()[0]) == ["a"]

    layer = viewer.layers["annotations"]
    layer.data = np.ones_like(layer.data)
    monkeypatch.setattr(annotator, "_compute_features", lambda: (features, None))
    monkeypatch.setattr(annotator, "_compute_training_labels", lambda aux: labels)
    annotator.store_batch_training_data("current")
    assert state.batch_training_data["current"][2] == settings


def test_classifier_classes(annotator, monkeypatch):
    annotator, viewer = annotator
    annotator._set_rf(SimpleNamespace(classes_=np.array([1, 2, 6])))

    # The classes of the classifier get rows, so that the prediction shows them in their class colors.
    annotator._refresh_label_widget()
    assert _row_ids(annotator) == [1, 2, 6]
    np.testing.assert_allclose(
        viewer.layers["prediction"].colormap.map(6)[:3], viewer.layers["annotations"].colormap.map(6)[:3]
    )

    # For a class of the classifier only the annotations are removed. The row stays until the classifier is retrained.
    infos = []
    monkeypatch.setattr(_annotator, "show_info", infos.append)
    layer = viewer.layers["annotations"]
    data = np.zeros_like(layer.data)
    data[:4, :4], data[4:8, 4:8] = 1, 6
    layer.data = data
    annotator._remove_class(6, confirm=False)
    assert not (layer.data == 6).any() and (layer.data == 1).sum() == 16
    assert 6 in _row_ids(annotator) and len(infos) == 1

    # After retraining without the class it is removed. A class that the classifier does not know is removed directly.
    annotator._set_rf(SimpleNamespace(classes_=np.array([1, 2])))
    annotator._remove_class(6, confirm=False)
    annotator._select_class(3)
    annotator._remove_class(3, confirm=False)
    assert _row_ids(annotator) == [1, 2] and len(infos) == 1


def test_class_names(annotator):
    annotator, viewer = annotator
    annotator._select_class(2)
    annotator._set_class_name(2, "tumor")
    rf = SimpleNamespace(classes_=np.array([1, 2]))
    assert annotator._gather_class_names(rf) == {2: "tumor"}

    # Names stored with a classifier are restored, including the names of classes without a row.
    annotator._restore_from_spec({"class_names": {"3": "stroma"}})
    assert annotator._classes[3]["name"] == "stroma"
    assert annotator._class_rows[3][2].text() == "stroma"


@both
def test_resolve_feature_inputs_uses_selected_image_layer(annotator, monkeypatch):
    annotator, viewer = annotator
    target = np.full((32, 32), 7, dtype="uint8")
    viewer.add_image(np.zeros((32, 32), dtype="uint8"), name="other")
    viewer.add_image(target, name="T33")
    monkeypatch.setattr(AnnotatorState(), "image_name", "T33")

    upsampler = object()
    cached = {"interpolation": None, "anyup": upsampler}
    monkeypatch.setattr(AnnotatorState(), "get_upsampler", cached.get)
    annotator._set_options(False, None, "anyup", "fixed", None)
    image, resolved_upsampler, classical, ok = annotator._resolve_feature_inputs()
    assert ok and resolved_upsampler is upsampler and classical is None
    np.testing.assert_array_equal(image, target)

    choices = list(annotator.classical_feature_choices)[:1]
    annotator._set_options(False, None, "interpolation", "fixed", choices)
    image, resolved_upsampler, classical, ok = annotator._resolve_feature_inputs()
    assert ok and resolved_upsampler is None and classical == choices
    np.testing.assert_array_equal(image, target)


def test_accumulate_labels():
    """Each object gets the class that most of its annotated pixels have."""
    segmentation = np.zeros((8, 32), dtype="uint32")
    for object_id in range(1, 5):
        segmentation[:, 8 * (object_id - 1):8 * object_id] = object_id
    annotations = np.zeros((8, 32), dtype="uint32")
    annotations[0, 0:2], annotations[1, 0:3] = 1, 2  # Object 1: the class 2 has more pixels.
    annotations[0, 8:10], annotations[1, 8:10] = 3, 2  # Object 2: a tie, so the class with the lower id.
    annotations[0, 24:26] = 1  # Object 4. Object 3 has no annotations.

    np.testing.assert_array_equal(_accumulate_labels(segmentation, annotations, np.array([1, 2, 3, 4])), [2, 2, 0, 1])
    # The labels follow the order of the ids. An id without object has no annotations.
    np.testing.assert_array_equal(_accumulate_labels(segmentation, annotations, np.array([4, 7, 1])), [1, 0, 2])
