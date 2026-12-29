import os
import platform
import tempfile
import threading
from types import SimpleNamespace

import pytest
import numpy as np
from joblib import dump
from skimage.data import binary_blobs
from sklearn.ensemble import RandomForestClassifier

from napari.utils.key_bindings import coerce_keybinding

from micro_sam import util
from micro_sam._test_util import DEFAULT_TEST_MODEL
from micro_sam.sam_annotator import _widgets as widgets
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.object_classifier import ObjectClassifier
from micro_sam.sam_annotator.pixel_classifier import PixelClassifier, pixel_classifier

TRAIN_TEXT = "Train and Predict [Shift + T]"
PREDICT_TEXT = "Predict [Shift + T]"


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_train_button_follows_predict_flag(make_napari_viewer_proxy, monkeypatch):
    """The train button shows 'Predict' for a classifier without new annotations. This test needs no model."""
    state = AnnotatorState()
    monkeypatch.setattr(state, "image_shape", (64, 64))
    monkeypatch.setattr(state, "image_scale", None)
    monkeypatch.setattr(state, "ndim", 2)

    viewer = make_napari_viewer_proxy()
    annotator = PixelClassifier(viewer)
    annotator._set_rf(None)
    calls = []
    monkeypatch.setattr(annotator, "_run_predict", lambda *args: calls.append("predict"))
    monkeypatch.setattr(annotator, "_run_train_and_predict", lambda *args: calls.append("train"))
    button = annotator._train_button
    classifier = SimpleNamespace(classes_=np.array([1, 2]))

    def pressed():
        calls.clear()
        annotator._on_train_button()
        return calls

    # The flag needs a classifier.
    annotator._set_predict_only(True)
    assert button.text == TRAIN_TEXT and pressed() == ["train"]

    # A new classifier alone does not set the flag. Clearing the annotations does.
    annotator._set_rf(classifier)
    assert button.text == TRAIN_TEXT
    annotator._clear_annotations()
    assert button.text == PREDICT_TEXT and pressed() == ["predict"]

    # Changes from code and a refresh keep the flag. A paint action clears it, and undo does not set it again.
    layer = viewer.layers["annotations"]
    layer.data = np.ones_like(layer.data)
    layer.data = np.zeros_like(layer.data)
    layer.refresh()
    assert button.text == PREDICT_TEXT
    layer.paint((30, 30), 1)
    assert button.text == TRAIN_TEXT and pressed() == ["train"]
    layer.undo()
    assert not layer.data.any()
    assert button.text == TRAIN_TEXT

    # A new image sets the flag when the classifier is kept. The fill bucket clears it.
    annotator._update_image()
    assert button.text == PREDICT_TEXT
    viewer.layers["annotations"].fill((5, 5), 2)
    assert button.text == TRAIN_TEXT

    # Without a classifier the button trains, also for a new image.
    annotator._clear_annotations()
    assert button.text == PREDICT_TEXT
    annotator._set_rf(None)
    assert button.text == TRAIN_TEXT
    annotator._update_image()
    assert button.text == TRAIN_TEXT

    # Loading a classifier sets the flag and predicts.
    with tempfile.TemporaryDirectory() as tmpdir:
        rf_path = os.path.join(tmpdir, "rf.joblib")
        rf = RandomForestClassifier(n_estimators=2).fit(np.random.rand(8, 4), np.array(4 * [1, 2]))
        dump({"rf": rf}, rf_path)
        calls.clear()
        annotator._load_rf(rf_path)
    assert button.text == PREDICT_TEXT and calls == ["predict"]

    annotator._set_rf(None)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_clearing_last_annotated_slice_allows_prediction(make_napari_viewer_proxy, monkeypatch):
    state = AnnotatorState()
    state.image_shape, state.ndim = (3, 16, 16), 3
    viewer = make_napari_viewer_proxy()
    annotator = PixelClassifier(viewer)
    annotator._update_image()
    annotator._set_rf(SimpleNamespace(classes_=np.array([1, 2])))
    prediction_calls = []
    monkeypatch.setattr(annotator, "_run_predict", prediction_calls.append)

    annotations = viewer.layers["annotations"]
    data = np.zeros_like(annotations.data)
    data[0, :4, :4] = 1
    data[1, :4, :4] = 2
    annotations.data = data
    clear = viewer.keymap[coerce_keybinding("Shift-C")]
    assert annotator._apply_to_volume.value is False

    viewer.dims.set_current_step(0, 0)
    clear(viewer)
    assert not annotations.data[0].any()
    assert annotations.data[1].any()
    assert annotator._train_button.text == TRAIN_TEXT

    viewer.dims.set_current_step(0, 1)
    clear(viewer)
    assert not annotations.data.any()
    assert annotator._train_button.text == PREDICT_TEXT
    annotator._train_button.native.click()
    assert prediction_calls == [False]
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_trained_classifier_predicts_other_slices(make_napari_viewer_proxy, wait_for_job, monkeypatch):
    """After training on a volume the button only predicts, until the annotations or the settings change."""
    shape = (3, 64, 64)
    state = AnnotatorState()
    state.image_shape, state.ndim = shape, 3
    state.image_embeddings = {
        "features": np.random.default_rng(0).random((3, 1, 8, 8, 8), dtype="float32"),
        "input_size": (64, 64), "original_size": (64, 64),
    }
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros(shape, dtype="float32"), name="image")
    annotator = PixelClassifier(viewer)
    annotator._update_image()
    button, annotations = annotator._train_button, viewer.layers["annotations"]

    def press(z):
        """Press the button in the slice and return whether it trained a new classifier."""
        viewer.dims.set_current_step(0, z)
        rf = annotator._get_rf()
        button.native.click()
        wait_for_job()
        assert viewer.layers["prediction"].data[z].all()
        return annotator._get_rf() is not rf

    annotations.paint((0, 10, 10), 1)
    annotations.paint((0, 50, 50), 2)
    assert button.text == TRAIN_TEXT and press(0)

    # The other slices use the same classifier.
    assert button.text == PREDICT_TEXT
    assert not viewer.layers["prediction"].data[1:].any()
    assert not press(1) and not press(2)
    assert button.text == PREDICT_TEXT

    # New annotations train again. Undo changes the annotations without a paint event.
    annotations.paint((1, 30, 30), 1)
    assert button.text == TRAIN_TEXT and press(1)
    assert button.text == PREDICT_TEXT
    annotations.undo()
    assert press(1)

    # Other training settings train again, also if the features stay the same.
    annotator._set_options(True, 4, "interpolation")
    assert button.text == TRAIN_TEXT and press(1)
    assert button.text == PREDICT_TEXT

    # Annotations that change while the job runs are not part of the classifier.
    annotations.paint((1, 30, 30), 1)
    button.native.click()
    annotations.paint((2, 30, 30), 2)
    wait_for_job()
    assert button.text == TRAIN_TEXT and press(2)

    # Clearing one of the annotated slices trains again on the others.
    assert button.text == PREDICT_TEXT
    annotator._clear_annotations(apply_to_volume=False)
    assert button.text == TRAIN_TEXT and press(2)

    # Without the annotations layer there is nothing to compare to.
    del viewer.layers["annotations"]
    assert not annotator._should_predict_only()

    annotator._set_rf(None)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_train_button_follows_feature_settings(make_napari_viewer_proxy, monkeypatch):
    """A classifier predicts only on the features that it was trained with. This test needs no model."""
    state = AnnotatorState()
    monkeypatch.setattr(state, "image_shape", (64, 64))
    monkeypatch.setattr(state, "image_scale", None)
    monkeypatch.setattr(state, "ndim", 2)

    viewer = make_napari_viewer_proxy()
    annotator = PixelClassifier(viewer)
    annotator._update_image()
    annotator._set_rf(SimpleNamespace(classes_=np.array([1, 2])), annotator._training_settings())
    annotator._clear_annotations()
    button = annotator._train_button
    assert button.text == PREDICT_TEXT

    # The number of top features does not change the features: the classifier still predicts.
    annotator._set_options(True, 8, "interpolation")
    assert button.text == PREDICT_TEXT

    # Other upsampling changes the features, so the classifier must be trained again.
    annotator._set_options(False, None, "anyup")
    assert button.text == TRAIN_TEXT
    annotator._set_options(False, None, "interpolation")
    assert button.text == PREDICT_TEXT

    annotator._set_rf(None)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_job_does_not_cache_outdated_features(make_napari_viewer_proxy, wait_for_job, monkeypatch):
    """A job stores its features only if the feature settings did not change while it ran."""
    state = AnnotatorState()
    monkeypatch.setattr(state, "image_shape", (64, 64))
    monkeypatch.setattr(state, "image_scale", None)
    monkeypatch.setattr(state, "ndim", 2)
    monkeypatch.setattr(widgets, "_generate_message", lambda kind, message: None)

    viewer = make_napari_viewer_proxy()
    annotator = PixelClassifier(viewer)
    annotator._update_image()
    annotator._set_rf(SimpleNamespace(classes_=np.array([1, 2])))
    # A job without pixels stops before the prediction, but it still stores the features.
    features = np.zeros((0, 4), dtype="float32")

    for change_settings in (False, True):
        state.pixel_features = None
        started, release = threading.Event(), threading.Event()

        def compute():
            started.set()
            release.wait(10)
            return features, (8, 8)

        monkeypatch.setattr(annotator, "_prepare_features", lambda: compute)
        annotator._run_predict()
        started.wait(10)
        if change_settings:
            annotator._set_options(False, None, "anyup")
        release.set()
        wait_for_job()
        assert state.pixel_features is (None if change_settings else features)
    annotator._set_rf(None)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("shape", [(64, 64), (3, 64, 64)])
def test_job_finishes_after_state_reset(make_napari_viewer_proxy, wait_for_job, monkeypatch, shape):
    """Another annotator can reset the state while the classifier trains. This test needs no model."""
    state = AnnotatorState()
    state.image_shape, state.ndim = shape, len(shape)
    planes = shape[:-2]
    state.image_embeddings = {
        "features": np.random.default_rng(0).random((*planes, 1, 8, 8, 8), dtype="float32"),
        "input_size": (64, 64), "original_size": (64, 64),
    }
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros(shape, dtype="float32"), name="image")
    annotator = PixelClassifier(viewer)
    annotator._update_image()
    first_slice = (0,) * len(planes)
    viewer.layers["annotations"].paint((*first_slice, 10, 10), 1)
    viewer.layers["annotations"].paint((*first_slice, 50, 50), 2)

    started, release = threading.Event(), threading.Event()
    train = annotator._train

    def blocking_train(*args):
        started.set()
        release.wait(10)
        return train(*args)

    monkeypatch.setattr(annotator, "_train", blocking_train)
    annotator._run_train_and_predict()
    assert started.wait(10)
    state.reset_state()
    release.set()
    wait_for_job()
    assert viewer.layers["prediction"].data.all()

    annotator._set_rf(None)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_object_prediction_reports_no_objects(make_napari_viewer_proxy, wait_for_job, tmp_path, monkeypatch):
    shape = (512, 512)
    state = AnnotatorState()
    state.image_shape, state.ndim = shape, 2
    state.image_embeddings = {
        "features": np.zeros((1, 3, 8, 8), dtype="float32"), "input_size": shape, "original_size": shape,
    }
    viewer = make_napari_viewer_proxy()
    layer = viewer.add_labels(np.zeros(shape, dtype="uint32"), name="segmentation")
    annotator = ObjectClassifier(viewer)
    annotator._update_image()

    model_path = tmp_path / "classifier.joblib"
    rf = RandomForestClassifier(n_estimators=2, random_state=0).fit(np.zeros((2, 4)), [1, 2])
    dump({"rf": rf}, model_path)
    messages = []
    monkeypatch.setattr(widgets, "_generate_message", lambda kind, message: messages.append((kind, message)))

    # The object with one pixel disappears when the segmentation is resized.
    tiny_object = np.zeros(shape, dtype="uint32")
    tiny_object[0, 0] = 1
    for segmentation in (np.zeros_like(tiny_object), tiny_object):
        layer.data = segmentation
        state.object_features = None
        messages.clear()
        annotator._load_rf(model_path)
        wait_for_job()

        assert state.object_features.shape == (0, rf.n_features_in_)
        assert messages == [("error", "There are no objects to classify.")]
        assert not viewer.layers["prediction"].data.any()
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("classifier_cls", [ObjectClassifier, PixelClassifier])
def test_job_creates_no_progress_bar_in_its_thread(make_napari_viewer_proxy, wait_for_job, monkeypatch, classifier_cls):
    """A napari progress bar is a Qt widget. Creating it in the thread of the job crashes on macOS."""
    shape = (3, 64, 64)
    segmentation = np.zeros(shape, dtype="uint32")
    segmentation[:, 8:24, 8:24], segmentation[:, 32:56, 32:56] = 1, 2

    state = AnnotatorState()
    state.image_shape, state.ndim = shape, 3
    state.image_embeddings = {
        "features": np.zeros((3, 1, 3, 8, 8), dtype="float32"), "input_size": (64, 64), "original_size": (64, 64),
    }
    viewer = make_napari_viewer_proxy()
    viewer.add_labels(segmentation, name="segmentation")
    annotator = classifier_cls(viewer)
    annotator._update_image()

    # Use a plain bar, so that a failure does not crash the test session.
    threads = []

    def create_bar(*args, **kwargs):
        threads.append(threading.current_thread())
        return util._std_tqdm(*args, **kwargs)

    monkeypatch.setattr(util, "tqdm", create_bar)
    # The object features contain the area in addition to the embedding channels.
    n_features = 4 if classifier_cls is ObjectClassifier else 3
    annotator._set_rf(RandomForestClassifier(n_estimators=2, random_state=0).fit(np.zeros((2, n_features)), [1, 2]))
    annotator._run_predict()
    wait_for_job()

    assert viewer.layers["prediction"].data.any()
    assert all(thread is threading.main_thread() for thread in threads)
    annotator._set_rf(None)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_classifier_predicts_without_annotations(make_napari_viewer_proxy, wait_for_job):
    """The train button only predicts with a loaded classifier, until the user adds annotations."""
    image = binary_blobs(256).astype("float32")
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        viewer = pixel_classifier(image, model_type=DEFAULT_TEST_MODEL, viewer=viewer, return_viewer=True)
        annotator = AnnotatorState().annotator
        button = annotator._train_button
        assert button.text == TRAIN_TEXT

        viewer.layers["annotations"].data = ann
        annotator._on_train_button()
        wait_for_job()
        annotator._save_rf(tmpdir)
        (rf_path,) = [os.path.join(tmpdir, name) for name in os.listdir(tmpdir) if name.endswith(".joblib")]

        # Start again without a classifier. The loaded classifier predicts on the image.
        annotator._clear_annotations()
        assert button.text == PREDICT_TEXT
        annotator._set_rf(None)
        assert button.text == TRAIN_TEXT
        assert not viewer.layers["prediction"].data.any()
        annotator._load_rf(rf_path)
        wait_for_job()
        assert viewer.layers["prediction"].data.any()
        assert button.text == PREDICT_TEXT

        # The train button predicts again, and does not train a new classifier.
        rf = annotator._get_rf()
        viewer.layers["prediction"].data = np.zeros_like(viewer.layers["prediction"].data)
        annotator._on_train_button()
        wait_for_job()
        assert viewer.layers["prediction"].data.any()
        assert annotator._get_rf() is rf

        # A brush stroke changes the button to train again. The button trains a new classifier.
        viewer.layers["annotations"].data = ann
        viewer.layers["annotations"].paint((200, 30), 1)
        assert button.text == TRAIN_TEXT
        annotator._on_train_button()
        wait_for_job()
        assert annotator._get_rf() is not rf
        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("new_model, train, is_kept", [
    ("hvit_s", False, True), ("hvit_b", False, False), ("hvit_s", True, False), ("hvit_b", True, False),
])
def test_loaded_classifier_needs_the_embeddings_of_its_model(
    make_napari_viewer_proxy, tmp_path, new_model, train, is_kept
):
    """Only a loaded classifier stays for new embeddings, and only if they come from the model of the classifier."""
    def set_embeddings(model_type):
        state.image_shape, state.ndim, state.data_signature = (64, 64), 2, "image"
        state.predictor = SimpleNamespace(model_type=model_type)

    state = AnnotatorState()
    set_embeddings("hvit_t")
    viewer = make_napari_viewer_proxy()
    annotator = PixelClassifier(viewer)
    annotator._update_image()

    rf = RandomForestClassifier(n_estimators=2, random_state=0).fit(np.zeros((2, 4)), [1, 2])
    path = tmp_path / "classifier.joblib"
    dump({"rf": rf, "model_spec": {"model_type": "hvit_s"}}, path)
    annotator._load_rf(path)
    assert annotator._get_rf() is not None
    assert not annotator._should_predict_only()  # the current embeddings are from another model
    if train:
        annotator._set_rf(rf, annotator._training_settings())

    # 'Compute Embeddings' resets the state before it computes the new embeddings.
    state.reset_state(keep_annotations=True)
    set_embeddings(new_model)
    annotator._on_embeddings_computed()
    assert (annotator._get_rf() is not None) == is_kept
    assert annotator._should_predict_only() == is_kept

    # The next embeddings are not the ones that the classifier waited for.
    annotator._on_embeddings_computed()
    assert annotator._get_rf() is None
    viewer.close()
