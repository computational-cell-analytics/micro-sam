import os
import platform
import importlib

import pytest
import numpy as np
import dask.array as da
import imageio.v3 as imageio
from skimage.data import binary_blobs

from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.batch_annotator import BatchAnnotator

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows."),
]


def _create_launcher(viewer, output_folder, names, task="Segmentation"):
    widget = BatchAnnotator(viewer)
    widget.input_dropdown.setCurrentText("Selected Layers")
    widget.task_dropdown.setCurrentText(task)
    widget.output_folder = str(output_folder)
    viewer.layers.selection.clear()
    for name in names:
        viewer.layers.selection.add(viewer.layers[name])
    return widget


def test_input_selector_toggles_options(make_napari_viewer_proxy, tmp_path):
    viewer = make_napari_viewer_proxy()
    for name in ("a", "b"):
        viewer.add_image(binary_blobs(64).astype("float32"), name=name)
    viewer.add_labels(np.ones((64, 64), dtype="uint32"), name="labels")
    widget = BatchAnnotator(viewer)
    assert widget._folder_container.isVisibleTo(widget)
    assert not widget._layers_label.isVisibleTo(widget)

    widget = _create_launcher(viewer, tmp_path, ["a", "b", "labels"])
    assert not widget._folder_container.isVisibleTo(widget)
    assert not widget._seg_folder_container.isVisibleTo(widget)
    assert widget._layers_label.isVisibleTo(widget)
    assert widget._layers_label.text() == "2 image layers selected."

    # A change of the task does not bring the segmentation folder back.
    widget.task_dropdown.setCurrentText("Object Classification")
    assert not widget._seg_folder_container.isVisibleTo(widget)

    widget.input_dropdown.setCurrentText("Folder")
    assert widget._folder_container.isVisibleTo(widget)
    assert widget._seg_folder_container.isVisibleTo(widget)


def test_segment_selected_layers(make_napari_viewer_proxy, fake_embeddings, wait_for_job, tmp_path):
    """Annotate the selected layers in the order of the layer list, and name the results after them."""
    images = {name: binary_blobs(256, rng=i).astype("float32") for i, name in enumerate(["a/1", "skipped", "b_0.5um"])}
    viewer = make_napari_viewer_proxy()
    for name, image in images.items():
        viewer.add_image(da.from_array(image) if name == "b_0.5um" else image.copy(), name=name)

    _create_launcher(viewer, tmp_path, ["b_0.5um", "a/1"])()
    state = AnnotatorState()
    batch_layer = viewer.layers[state.get_image_name(viewer)]
    np.testing.assert_array_equal(batch_layer.data, images["a/1"])
    assert not viewer.layers["a/1"].visible and viewer.layers["skipped"].visible

    # The name of a result does not change if the user renames the layer.
    viewer.layers["b_0.5um"].name = "renamed"
    for value in (1, 2):
        viewer.layers["committed_objects"].data = np.full((256, 256), value, dtype="uint32")
        if value == 1:
            state.widgets["batch_next"]()
            wait_for_job()
            np.testing.assert_array_equal(batch_layer.data, images["b_0.5um"])
        else:
            state.widgets["batch_previous"]()
            wait_for_job()

    assert sorted(os.listdir(tmp_path)) == ["a_1.tif", "b_0.5um.tif"]
    assert (imageio.imread(tmp_path / "a_1.tif") == 1).all()
    assert (imageio.imread(tmp_path / "b_0.5um.tif") == 2).all()
    np.testing.assert_array_equal(viewer.layers["a/1"].data, images["a/1"])
    viewer.close()


@pytest.mark.parametrize("task, module, function", [
    ("Segmentation", "batch_annotator", "batch_annotator"),
    ("Tracking", "annotator_tracking", "batch_tracking_annotator"),
    ("Pixel Classification", "pixel_classifier", "batch_pixel_classifier"),
    ("Object Classification", "object_classifier", "batch_object_classifier"),
])
def test_selected_layers_per_task(make_napari_viewer_proxy, monkeypatch, tmp_path, task, module, function):
    calls = []
    monkeypatch.setattr(
        importlib.import_module(f"micro_sam.sam_annotator.{module}"), function,
        lambda *args, **kwargs: calls.append(args) or kwargs["viewer"],
    )
    viewer = make_napari_viewer_proxy()
    shape = (3, 64, 64) if task == "Tracking" else (64, 64)
    for name in ("a", "b"):
        viewer.add_image(np.zeros(shape, dtype="float32"), name=name)
    _create_launcher(viewer, tmp_path, ["a", "b"], task=task)()
    assert len(calls) == 1
    assert [entry.name for entry in calls[0][0]] == ["a", "b"]


@pytest.mark.parametrize("shapes, task, message", [
    ({}, "Segmentation", "No image layer is selected"),
    ({"a": (64, 64), "b": (4, 64, 64)}, "Segmentation", "different dimensions"),
    ({"a/b": (64, 64), "A_b": (64, 64)}, "Segmentation", "same result file"),
    ({"a": (64, 64)}, "Tracking", "not supported"),
])
def test_invalid_layer_selection(make_napari_viewer_proxy, monkeypatch, tmp_path, shapes, task, message):
    module = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    messages = []
    monkeypatch.setattr(module.widgets, "_generate_message", lambda kind, text: messages.append((kind, text)) or True)
    viewer = make_napari_viewer_proxy()
    for name, shape in shapes.items():
        viewer.add_image(np.zeros(shape, dtype="float32"), name=name)
    _create_launcher(viewer, tmp_path, list(shapes), task=task)()
    assert len(messages) == 1
    assert messages[0][0] == "error" and message in messages[0][1]


def test_object_classification_without_segmentation(
    make_napari_viewer_proxy, fake_embeddings, wait_for_job, monkeypatch, tmp_path
):
    """An image without objects does not show an error when the batch opens it with an existing classifier."""
    module = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    messages = []
    monkeypatch.setattr(module.widgets, "_generate_message", lambda *args: messages.append(args))
    viewer = make_napari_viewer_proxy()
    for i, name in enumerate(["a", "b"]):
        viewer.add_image(binary_blobs(256, rng=i).astype("float32"), name=name)
    _create_launcher(viewer, tmp_path, ["a", "b"], task="Object Classification")()

    # Segment and annotate two objects in the first image.
    state = AnnotatorState()
    objects = np.zeros((256, 256), dtype="uint32")
    objects[20:80, 20:80], objects[120:200, 120:200] = 1, 2
    viewer.layers["segmentation"].data = objects.copy()
    viewer.layers["annotations"].data = objects.copy()
    state.annotator._run_train_and_predict(background=False)
    state.widgets["batch_next"]()
    wait_for_job()
    assert not viewer.layers["segmentation"].data.any()
    assert messages == []

    # The classifier of the first image also works for objects that the user segments now.
    viewer.layers["segmentation"].data = objects.copy()
    state.annotator._run_train_and_predict(background=False)
    assert viewer.layers["prediction"].data.any()
    assert messages == []
    viewer.close()


def test_object_classification_with_own_labels(make_napari_viewer_proxy, fake_embeddings, wait_for_job, tmp_path):
    """The labels layer that the user selects for an image is not used for the next image."""
    viewer = make_napari_viewer_proxy()
    for i, name in enumerate(["a", "b"]):
        viewer.add_image(binary_blobs(256, rng=i).astype("float32"), name=name)
    objects = np.zeros((256, 256), dtype="uint32")
    objects[20:80, 20:80], objects[120:200, 120:200] = 1, 2
    viewer.add_labels(objects.copy(), name="labels_a")
    _create_launcher(viewer, tmp_path, ["a", "b"], task="Object Classification")()

    state = AnnotatorState()
    state.segmentation_selection.value = viewer.layers["labels_a"]
    viewer.layers["annotations"].data = objects.copy()
    state.annotator._run_train_and_predict(background=False)
    state.widgets["batch_next"]()
    wait_for_job()
    assert state.segmentation_selection.value.name == "segmentation"
    assert not viewer.layers["segmentation"].data.any()
    assert not viewer.layers["prediction"].data.any()

    state.widgets["batch_previous"]()
    wait_for_job()
    np.testing.assert_array_equal(state.segmentation_selection.value.data, objects)
    viewer.close()


@pytest.mark.parametrize("task", ["Segmentation", "Tracking", "Pixel Classification", "Object Classification"])
def test_batch_keeps_the_scale_of_each_layer(make_napari_viewer_proxy, fake_embeddings, wait_for_job, tmp_path, task):
    is_tracking = task == "Tracking"
    scales = {"a": (0.5, 0.5), "b": (2.0, 3.0)}
    if is_tracking:
        scales = {name: (1.0,) + scale for name, scale in scales.items()}
    viewer = make_napari_viewer_proxy()
    for i, (name, scale) in enumerate(scales.items()):
        image = binary_blobs(256, rng=i).astype("float32")
        viewer.add_image(np.stack(3 * [image]) if is_tracking else image, name=name, scale=scale)
    _create_launcher(viewer, tmp_path, ["a", "b"], task=task)()

    state = AnnotatorState()
    layer_names = {"Pixel Classification": ["annotations", "prediction"]}
    layer_names["Object Classification"] = ["annotations", "prediction", "segmentation"]
    names = layer_names.get(task, ["current_object", "committed_objects", "point_prompts"])
    for i, scale in enumerate(scales.values()):
        for name in [state.get_image_name(viewer)] + names:
            np.testing.assert_allclose(viewer.layers[name].scale, scale, err_msg=name)
        if i == 0:
            if "committed_objects" in viewer.layers:
                committed = viewer.layers["committed_objects"]
                committed.data = np.ones_like(committed.data)
            state.widgets["batch_next"]()
            wait_for_job()
    viewer.close()
