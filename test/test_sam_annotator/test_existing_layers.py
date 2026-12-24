import platform

import pytest
import numpy as np
from skimage.data import binary_blobs

from micro_sam._test_util import DEFAULT_TEST_MODEL
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.annotator_tracking import batch_tracking_annotator
from micro_sam.sam_annotator import annotator, annotator_tracking, batch_annotator
from micro_sam.sam_annotator.pixel_classifier import batch_pixel_classifier, pixel_classifier
from micro_sam.sam_annotator.object_classifier import batch_object_classifier, object_classifier


def _start_batch(task, images, output_folder, viewer):
    kwargs = dict(model_type=DEFAULT_TEST_MODEL, viewer=viewer, return_viewer=True)
    if task == "segmentation":
        batch_annotator(images, output_folder, **kwargs)
    elif task == "tracking":
        batch_tracking_annotator(images, output_folder, **kwargs)
    elif task == "pixel_classification":
        batch_pixel_classifier(images, output_folder, **kwargs)
    else:
        segmentations = [image.astype("uint32") for image in images]
        batch_object_classifier(images, segmentations, output_folder, **kwargs)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("task", ["segmentation", "tracking", "pixel_classification", "object_classification"])
@pytest.mark.parametrize("name,shape", [("image", (256, 256)), ("volume", (4, 256, 256))])
def test_batch_uses_its_own_image_layer(make_napari_viewer_proxy, wait_for_job, tmp_path, task, name, shape):
    """The batch tools do not read, change or depend on an image layer that the viewer already contains."""
    images = [binary_blobs(256, rng=seed).astype("float32") for seed in range(2)]
    if task == "tracking":
        images = [np.stack(3 * [image]) for image in images]

    viewer = make_napari_viewer_proxy()
    user_data = np.random.default_rng(42).random(shape).astype("float32")
    user_layer = viewer.add_image(user_data.copy(), name=name)
    _start_batch(task, images, str(tmp_path), viewer)

    state = AnnotatorState()
    image_selection = state.widgets["embeddings"].image_selection

    def _check_layers(index):
        layer = viewer.layers[state.get_image_name(viewer)]
        # The test viewer wraps the layers in proxies, so compare the unique names.
        assert layer.name != name
        assert image_selection.get_value().name == layer.name
        np.testing.assert_array_equal(layer.data, images[index])
        np.testing.assert_array_equal(user_layer.data, user_data)

    _check_layers(0)
    if "committed_objects" in viewer.layers:
        viewer.layers["committed_objects"].data = np.ones(images[0].shape, dtype="uint32")
    state.widgets["batch_next"]()
    wait_for_job()
    _check_layers(1)

    # The session continues after the user removes the other layer.
    viewer.layers.remove(name)
    assert state.image_embeddings is not None
    _check_layers(1)

    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("tool", [annotator, annotator_tracking, pixel_classifier, object_classifier])
@pytest.mark.parametrize("name,shape", [("image", (256, 256)), ("volume", (4, 256, 256))])
def test_tool_selects_its_own_layers(make_napari_viewer_proxy, tool, name, shape):
    """The tools select the image and the segmentation they get, not the layers that the viewer already contains."""
    image = binary_blobs(256, rng=0).astype("float32")
    segmentation = image.astype("uint32")
    if tool is annotator_tracking:
        image = np.stack(3 * [image])
    inputs = (image, segmentation) if tool is object_classifier else (image,)

    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros(shape, dtype="float32"), name=name)
    viewer.add_labels(np.full(shape, 7, dtype="uint32"), name="segmentation")
    tool(*inputs, model_type=DEFAULT_TEST_MODEL, viewer=viewer, return_viewer=True)

    state = AnnotatorState()
    assert state.image_embeddings is not None
    np.testing.assert_array_equal(viewer.layers[state.get_image_name(viewer)].data, image)

    # The user can still select the other image layer.
    image_selection = state.widgets["embeddings"].image_selection
    np.testing.assert_array_equal(image_selection.get_value().data, image)
    assert name in [layer.name for layer in image_selection.choices]
    if tool is object_classifier:
        np.testing.assert_array_equal(state.segmentation_selection.get_value().data, segmentation)

    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_object_classification_batch_keeps_segmentation_layer(make_napari_viewer_proxy, wait_for_job, tmp_path):
    """The batch does not write its segmentations into a segmentation layer that the viewer already contains."""
    images = [binary_blobs(256, rng=seed).astype("float32") for seed in range(2)]
    segmentations = [image.astype("uint32") for image in images]
    viewer = make_napari_viewer_proxy()
    user_layer = viewer.add_labels(np.full((256, 256), 7, dtype="uint32"), name="segmentation")
    batch_object_classifier(
        images, segmentations, str(tmp_path), model_type=DEFAULT_TEST_MODEL, viewer=viewer, return_viewer=True,
    )

    state = AnnotatorState()
    np.testing.assert_array_equal(state.segmentation_selection.get_value().data, segmentations[0])
    state.widgets["batch_next"]()
    wait_for_job()
    np.testing.assert_array_equal(state.segmentation_selection.get_value().data, segmentations[1])
    assert (user_layer.data == 7).all()

    viewer.close()
