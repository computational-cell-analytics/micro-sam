import os
import platform
import tempfile

import pytest
import numpy as np
from joblib import dump, load
import imageio.v3 as imageio
from bioimage_cpp.segmentation import label
from skimage.data import binary_blobs

from micro_sam.v2.util import DEFAULT_MODEL
from micro_sam.sam_annotator import _annotator
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.pixel_classifier import batch_pixel_classifier
from micro_sam.sam_annotator.object_classifier import batch_object_classifier

MODEL_TYPE = DEFAULT_MODEL


def _images(n, size=256):
    return [binary_blobs(size).astype("float32") for _ in range(n)]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_object_classifier_navigation(make_napari_viewer_proxy, wait_for_job):
    """Drive the object-classifier batch harness: train, then advance to save the prediction, the
    classifier and the accumulated features/labels, and load the next image.
    """
    images = _images(2)
    segmentations = [label(binary_blobs(256)).astype("uint32") for _ in range(2)]
    # Annotate two objects with two classes so the random forest has something to train on.
    ann = np.zeros((256, 256), dtype="uint32")
    object_ids = np.unique(segmentations[0])[1:3]
    ann[segmentations[0] == object_ids[0]] = 1
    ann[segmentations[0] == object_ids[1]] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        output_folder = os.path.join(tmpdir, "results")
        viewer = make_napari_viewer_proxy()
        viewer = batch_object_classifier(
            images, segmentations, output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )

        state = AnnotatorState()
        # The batch starts on the first image with image, segmentation, annotations and prediction layers.
        for name in ("image", "segmentation", "annotations", "prediction"):
            assert name in viewer.layers

        # Paint the annotations and train+predict, then advance.
        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()
        assert state.object_rf is not None
        assert viewer.layers["prediction"].data.sum() > 0

        state.widgets["batch_next"]()
        wait_for_job()

        # The prediction, the classifier and the training data are saved.
        assert os.path.exists(os.path.join(output_folder, "prediction_00000.tif"))
        rf_path = os.path.join(output_folder, "rf.joblib")
        assert os.path.exists(rf_path)
        stored = load(rf_path)
        assert "rf" in stored and "model_spec" in stored
        # The training data has the two labeled objects of image 0.
        assert load(os.path.join(output_folder, "training_data.joblib"))["00000"][1].shape[0] == 2

        # We advanced to the second image. With state forwarding on (the default), the carried-forward
        # classifier auto-predicts on it without any new annotations.
        np.testing.assert_array_equal(viewer.layers["image"].data, images[1])
        assert viewer.layers["prediction"].data.sum() > 0

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_pixel_classifier_navigation(make_napari_viewer_proxy, wait_for_job):
    """Drive the pixel-classifier batch harness through one train + advance cycle."""
    images = _images(2)
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        output_folder = os.path.join(tmpdir, "results")
        viewer = make_napari_viewer_proxy()
        viewer = batch_pixel_classifier(
            images, output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )

        state = AnnotatorState()
        assert "segmentation" not in viewer.layers  # pixel classification needs no segmentation layer
        for name in ("image", "annotations", "prediction"):
            assert name in viewer.layers

        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()
        assert state.pixel_rf is not None
        assert viewer.layers["prediction"].data.sum() > 0

        state.widgets["batch_next"]()
        wait_for_job()

        assert os.path.exists(os.path.join(output_folder, "prediction_00000.tif"))
        assert os.path.exists(os.path.join(output_folder, "rf.joblib"))
        assert os.path.exists(os.path.join(output_folder, "training_data.joblib"))
        # With state forwarding on (the default), advancing auto-predicts on the second image.
        np.testing.assert_array_equal(viewer.layers["image"].data, images[1])
        assert viewer.layers["prediction"].data.sum() > 0

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_object_classifier_forwards_state_by_default(make_napari_viewer_proxy, wait_for_job):
    """The object classifier carries morphology features from grayscale to RGB by default."""
    images = _images(2)
    images[1] = np.repeat(images[1][..., None], 3, axis=-1)
    segmentations = [label(binary_blobs(256)).astype("uint32") for _ in range(2)]
    ann = np.zeros((256, 256), dtype="uint32")
    object_ids = np.unique(segmentations[0])[1:3]
    ann[segmentations[0] == object_ids[0]] = 1
    ann[segmentations[0] == object_ids[1]] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        embedding_paths = [os.path.join(tmpdir, f"{i}.zarr") for i in range(len(images))]
        viewer = make_napari_viewer_proxy()
        viewer = batch_object_classifier(
            images, segmentations, os.path.join(tmpdir, "results"),
            model_type=MODEL_TYPE, viewer=viewer, return_viewer=True, embedding_paths=embedding_paths,
        )
        state = AnnotatorState()
        assert state.widgets["batch_forward_state"].value is True  # on by default

        state.annotator._set_options(False, None, "interpolation", classical_features_val=["size", "solidity"])
        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()

        # Advance without annotating image 1: the forwarded classifier predicts on it.
        state.widgets["batch_next"]()
        wait_for_job()
        assert viewer.layers["image"].rgb
        assert viewer.layers["image"].ndim == 2
        assert viewer.layers["annotations"].data.sum() == 0  # no annotations on image 1
        assert viewer.layers["prediction"].data.sum() > 0  # ...but it is predicted
        assert state.batch_training_data["00000"][1].shape[0] == 2
        assert state.batch_training_data["00000"][2]["n_channels"] is None

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_object_classifier_independent_when_forward_off(make_napari_viewer_proxy, wait_for_job):
    """With 'Keep Classifier' off, advancing resets the classifier, so the next image is classified
    independently (no carried-over RF, no auto-prediction). The saved training data is kept.
    """
    images = _images(3)
    segmentations = [label(binary_blobs(256)).astype("uint32") for _ in range(3)]
    ann = np.zeros((256, 256), dtype="uint32")
    object_ids = np.unique(segmentations[0])[1:3]
    ann[segmentations[0] == object_ids[0]] = 1
    ann[segmentations[0] == object_ids[1]] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        viewer = batch_object_classifier(
            images, segmentations, os.path.join(tmpdir, "results"),
            model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        state = AnnotatorState()
        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()

        # Turn off forwarding, then advance.
        state.widgets["batch_forward_state"].value = False
        state.widgets["batch_next"]()
        wait_for_job()

        # The classifier is reset and image 1 is not auto-predicted. The training data of image 0 is kept.
        training_data_path = os.path.join(tmpdir, "results", "training_data.joblib")
        assert state.object_rf is None
        assert viewer.layers["prediction"].data.sum() == 0
        assert sorted(load(training_data_path)) == ["00000"]

        # Turn on forwarding again, then advance. Image 2 is predicted with the training data of image 0.
        state.widgets["batch_forward_state"].value = True
        state.widgets["batch_next"]()
        wait_for_job()
        np.testing.assert_array_equal(viewer.layers["image"].data, images[2])
        assert viewer.layers["prediction"].data.sum() > 0
        assert sorted(load(training_data_path)) == ["00000"]

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_kept_classifier_follows_settings(make_napari_viewer_proxy, wait_for_job):
    """A kept classifier predicts on the next image only with its feature settings and with 'Keep Classifier'."""
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        viewer = batch_pixel_classifier(
            _images(2), os.path.join(tmpdir, "results"), model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        state = AnnotatorState()
        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()
        state.widgets["batch_next"]()
        wait_for_job()
        button = state.annotator._train_button
        assert button.text == "Predict [Shift + T]"
        assert viewer.layers["prediction"].data.sum() > 0

        # The training data of image 0 has the old upsampling, so the classifier cannot be used or retrained.
        state.annotator._set_options(False, None, "anyup")
        assert button.text == "Train and Predict [Shift + T]"
        state.annotator._set_options(False, None, "interpolation")
        assert button.text == "Predict [Shift + T]"

        # Without 'Keep Classifier' the classifier of image 0 and its prediction are dropped.
        state.widgets["batch_forward_state"].value = False
        assert state.pixel_rf is None
        assert viewer.layers["prediction"].data.sum() == 0
        assert button.text == "Train and Predict [Shift + T]"

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_pixel_classifier_forwards_state_by_default(make_napari_viewer_proxy, wait_for_job):
    """Auto-predict and retune an unlabeled image using the earlier image's annotations."""
    images = _images(2)
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        embedding_paths = [os.path.join(tmpdir, f"{i}.zarr") for i in range(len(images))]
        viewer = make_napari_viewer_proxy()
        viewer = batch_pixel_classifier(
            images, os.path.join(tmpdir, "results"), model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
            embedding_paths=embedding_paths,
        )
        state = AnnotatorState()
        assert state.widgets["batch_forward_state"].value is True

        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()

        state.widgets["batch_next"]()
        wait_for_job()
        assert viewer.layers["annotations"].data.sum() == 0
        assert viewer.layers["prediction"].data.sum() > 0

        annotator = state.annotator
        button = annotator._train_button
        assert button.text == "Predict [Shift + T]"

        annotator._set_options(True, 8, "interpolation")
        assert button.text == "Train and Predict [Shift + T]"
        annotator._set_options(False, None, "interpolation")
        assert button.text == "Predict [Shift + T]"
        annotator._set_options(True, 8, "interpolation")

        # Without 'Keep Classifier' the classifier of the earlier image is dropped. It is retrained after that.
        state.widgets["batch_forward_state"].value = False
        assert annotator._get_rf() is None
        assert button.text == "Train and Predict [Shift + T]"
        state.widgets["batch_forward_state"].value = True
        assert button.text == "Train and Predict [Shift + T]"

        button.clicked.emit()
        wait_for_job()
        assert annotator._get_rf().named_steps["pca"].n_components == 8
        assert not viewer.layers["annotations"].data.any()
        assert not annotator.is_prediction_stale()
        assert button.text == "Predict [Shift + T]"

        viewer.close()


def _object_annotations(segmentation, n_objects=2):
    ann = np.zeros(segmentation.shape, dtype="uint32")
    object_ids = np.unique(segmentation)[1:n_objects + 1]
    for i, object_id in enumerate(object_ids):
        ann[segmentation == object_id] = i % 2 + 1
    return ann


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_object_classifier_go_back(make_napari_viewer_proxy, wait_for_job):
    """Going back restores the annotations and segmentation of an image. Leaving it again replaces its
    training data instead of adding it twice, so the classifier is trained once on each image's latest annotations.
    """
    images = _images(3)
    segmentations = [label(binary_blobs(256)).astype("uint32") for _ in range(3)]
    ann0, ann1 = _object_annotations(segmentations[0], 4), _object_annotations(segmentations[1], 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_folder = os.path.join(tmpdir, "results")
        viewer = make_napari_viewer_proxy()
        viewer = batch_object_classifier(
            images, segmentations, output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        state = AnnotatorState()
        assert "batch_previous" in state.widgets

        # Going back from the first image does nothing.
        state.widgets["batch_previous"]()
        wait_for_job()
        assert state.batch_item == "00000"

        # Annotate image 0 without training: leaving it retrains, so the saved classifier includes it.
        viewer.layers["annotations"].data = ann0
        state.widgets["batch_next"]()
        wait_for_job()
        assert os.path.exists(os.path.join(output_folder, "annotations_00000.tif"))
        assert load(os.path.join(output_folder, "rf.joblib"))["rf"] is not None
        assert imageio.imread(os.path.join(output_folder, "prediction_00000.tif")).any()
        assert state.batch_training_data["00000"][1].shape[0] == 4

        viewer.layers["annotations"].data = ann1
        state.widgets["batch_next"]()
        wait_for_job()
        assert state.batch_item == "00002"

        # Go back twice: image 0 shows its own annotations and segmentation again.
        state.widgets["batch_previous"]()
        wait_for_job()
        state.widgets["batch_previous"]()
        wait_for_job()
        assert state.batch_item == "00000"
        np.testing.assert_array_equal(viewer.layers["image"].data, images[0])
        np.testing.assert_array_equal(viewer.layers["segmentation"].data, segmentations[0])
        np.testing.assert_array_equal(viewer.layers["annotations"].data, ann0)
        assert viewer.layers["prediction"].data.any()

        # Erase two of the four objects. Leaving replaces the entry of image 0 (no duplicates).
        viewer.layers["annotations"].data = _object_annotations(segmentations[0], 2)
        state.widgets["batch_next"]()
        wait_for_job()
        assert state.batch_item == "00001"  # visited items are not skipped
        assert sorted(state.batch_training_data) == ["00000", "00001"]
        assert state.batch_training_data["00000"][1].shape[0] == 2
        saved = load(os.path.join(output_folder, "training_data.joblib"))
        assert sum(labels.shape[0] for _, labels, _ in saved.values()) == 4
        np.testing.assert_array_equal(viewer.layers["annotations"].data, ann1)

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_pixel_classifier_go_back(make_napari_viewer_proxy, wait_for_job):
    """Going back in the pixel classifier restores the annotations and predicts on the image again."""
    images = _images(2)
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        viewer = batch_pixel_classifier(
            images, os.path.join(tmpdir, "results"), model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        state = AnnotatorState()
        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()

        state.widgets["batch_next"]()
        wait_for_job()
        n_rows = state.batch_training_data["00000"][1].shape[0]
        state.widgets["batch_previous"]()
        wait_for_job()
        np.testing.assert_array_equal(viewer.layers["image"].data, images[0])
        np.testing.assert_array_equal(viewer.layers["annotations"].data, ann)
        assert viewer.layers["prediction"].data.any()

        # Leaving again without changes keeps the same training data.
        state.widgets["batch_next"]()
        wait_for_job()
        assert state.batch_training_data["00000"][1].shape[0] == n_rows

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_classifier_saves_on_close(make_napari_viewer_proxy):
    """Closing the viewer saves the untrained annotations and a classifier trained on them, but not the
    prediction, so a resumed session starts on this image and restores its annotations.
    """
    images = _images(2)
    segmentations = [label(binary_blobs(256)).astype("uint32") for _ in range(2)]
    ann = _object_annotations(segmentations[0], 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_folder = os.path.join(tmpdir, "results")
        viewer = make_napari_viewer_proxy()
        viewer = batch_object_classifier(
            images, segmentations, output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        viewer.layers["annotations"].data = ann
        # Close the main window like the user does. 'viewer.close()' removes the layers first.
        AnnotatorState().annotator.window().close()
        viewer.close()

        assert os.path.exists(os.path.join(output_folder, "rf.joblib"))
        assert not os.path.exists(os.path.join(output_folder, "prediction_00000.tif"))
        np.testing.assert_array_equal(imageio.imread(os.path.join(output_folder, "annotations_00000.tif")), ann)

        viewer = make_napari_viewer_proxy()
        viewer = batch_object_classifier(
            images, segmentations, output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        np.testing.assert_array_equal(viewer.layers["annotations"].data, ann)
        assert viewer.layers["prediction"].data.any()
        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_classifier_retrains_on_changed_settings(make_napari_viewer_proxy, wait_for_job):
    """Changing a training setting after the last training run retrains the classifier when leaving the image."""
    images = _images(2)
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        viewer = batch_pixel_classifier(
            images, os.path.join(tmpdir, "results"), model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
        )
        state = AnnotatorState()
        viewer.layers["annotations"].data = ann
        state.annotator._run_train_and_predict(True)
        wait_for_job()
        assert not state.annotator.is_prediction_stale()

        # Reduce the features to 8 PCA components without retraining.
        state.annotator._set_options(True, 8, "interpolation")
        assert state.annotator.is_prediction_stale()
        state.widgets["batch_next"]()
        wait_for_job()
        assert load(os.path.join(tmpdir, "results", "rf.joblib"))["rf"].named_steps["pca"].n_components == 8

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("classifier, old_cache", [("pixel", None), ("pixel", "incomplete"), ("object", "widget_path")])
def test_classifier_resumes_training_data(make_napari_viewer_proxy, wait_for_job, classifier, old_cache):
    """A later session with the same output folder trains on the training data of the earlier session."""
    images = _images(3)
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    if classifier == "pixel":
        start_batch = batch_pixel_classifier
        kwargs = {}
    else:
        start_batch = batch_object_classifier
        kwargs = {"segmentations": [ann.copy() for _ in images]}

    with tempfile.TemporaryDirectory() as tmpdir:
        output_folder = os.path.join(tmpdir, "results")
        training_path = os.path.join(output_folder, "training_data.joblib")
        kwargs["embedding_paths"] = [os.path.join(tmpdir, f"{i}.zarr") for i in range(len(images))]
        viewer = make_napari_viewer_proxy()
        viewer = start_batch(
            images, output_folder=output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True, **kwargs,
        )
        viewer.layers["annotations"].data = ann
        AnnotatorState().widgets["batch_next"]()
        wait_for_job()
        viewer.close()

        training_data = load(training_path)
        features, labels, settings = training_data["00000"]
        if old_cache is not None:
            if old_cache == "incomplete":
                old_settings = {key: settings[key] for key in ("model_type", "upsampling")}
            else:
                old_settings = {key: value for key, value in settings.items() if key != "model_weights"}
                old_settings["custom_weights"] = os.path.join(tmpdir, "another-checkpoint.pt")
            training_data["00000"] = (np.full_like(features, -1), labels, old_settings)
            dump(training_data, training_path)

        # The new session skips image 0. It trains on the saved data of image 0 and predicts on image 1.
        viewer = make_napari_viewer_proxy()
        viewer = start_batch(
            images, output_folder=output_folder, model_type=MODEL_TYPE, viewer=viewer, return_viewer=True,
            skip_done=True, **kwargs,
        )
        state = AnnotatorState()
        assert state.batch_item == "00001"
        np.testing.assert_array_equal(viewer.layers["image"].data, images[1])
        assert not viewer.layers["annotations"].data.any()
        resumed_features, resumed_labels, resumed_settings = load(training_path)["00000"]
        np.testing.assert_allclose(resumed_features, features)
        np.testing.assert_array_equal(resumed_labels, labels)
        assert resumed_settings == settings
        assert state.annotator._get_rf() is not None
        assert viewer.layers["prediction"].data.any()

        # Annotate image 1 and leave it. The saved training data now has both images.
        viewer.layers["annotations"].data = ann
        state.widgets["batch_next"]()
        wait_for_job()
        assert sorted(load(training_path)) == ["00000", "00001"]
        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_resume_warns_when_no_training_data_matches(make_napari_viewer_proxy, tmp_path, monkeypatch):
    images = _images(2)
    imageio.imwrite(tmp_path / "prediction_00000.tif", np.zeros(images[0].shape, dtype="uint32"))
    settings = {
        "model_type": "hvit_l", "model_weights": None, "upsampling": "interpolation",
        "classical_features": None, "n_channels": None,
    }
    data = {"00000": (np.ones((2, 256), dtype="float32"), np.array([1, 2]), settings)}
    dump(data, tmp_path / "training_data.joblib")

    warnings = []
    monkeypatch.setattr(_annotator, "show_warning", warnings.append)
    viewer = batch_pixel_classifier(
        images, tmp_path, model_type=MODEL_TYPE, viewer=make_napari_viewer_proxy(), return_viewer=True,
        embedding_paths=[None, str(tmp_path / "image-1.zarr")], skip_done=True,
    )
    state = AnnotatorState()
    assert state.batch_item == "00001"
    assert state.pixel_rf is None
    assert not viewer.layers["prediction"].data.any()
    assert len(warnings) == 1 and "00000" in warnings[0] and "model_type" in warnings[0]
    assert state.annotator.batch_training_set() == (None, None)
    assert len(warnings) == 1
    viewer.close()
