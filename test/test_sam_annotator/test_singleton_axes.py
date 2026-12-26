"""The annotators must accept images with singleton axes, which formats like CZI often have."""

import platform

import pytest
import numpy as np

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


@pytest.fixture(autouse=True)
def messages(monkeypatch, fake_embeddings):
    messages = []

    def generate_message(kind, message):
        messages.append(message)
        return kind == "error"

    monkeypatch.setattr(_widgets, "_generate_message", generate_message)
    return messages


def _image(shape):
    return np.random.default_rng(0).integers(0, 255, size=shape, dtype="uint8")


@pytest.mark.parametrize("tool, shape, expected_shape, expected_scale", [
    (PixelClassifier, (1, 1, 64, 48), (64, 48), (3, 4)),
    (ObjectClassifier, (1, 1, 1, 64, 48), (64, 48), (4, 5)),
    (PixelClassifier, (1, 5, 64, 48), (5, 64, 48), (2, 3, 4)),
    (AnnotatorTracking, (5, 1, 64, 48), (5, 64, 48), (1, 3, 4)),
    (AnnotatorTracking, (1, 5, 6, 64, 48), (5, 6, 64, 48), (2, 3, 4, 5)),
])
def test_compute_embeddings(
    make_napari_viewer_proxy, wait_for_job, messages, tool, shape, expected_shape, expected_scale
):
    viewer = make_napari_viewer_proxy()
    image = _image(shape)
    viewer.add_image(_image((32, 32)), name="other")
    layer = viewer.add_image(image, name="image", scale=range(1, len(shape) + 1))
    annotator = tool(viewer)
    embeddings = annotator._embedding_widget
    embeddings.image_selection.value = layer
    active = viewer.layers.selection.active.name
    embeddings()
    wait_for_job()

    assert messages == []
    assert AnnotatorState().image_shape == expected_shape
    prepared = viewer.layers["image"]
    np.testing.assert_array_equal(prepared.data, image.reshape(expected_shape))
    assert tuple(prepared.scale) == expected_scale
    assert embeddings.image_selection.value.name == "image"
    assert viewer.layers.selection.active.name == active
    # The image must not cover the annotations.
    assert [layer.name for layer in viewer.layers][:2] == ["other", "image"]
    annotations = "committed_objects" if tool is AnnotatorTracking else "annotations"
    assert viewer.layers[annotations].data.shape == expected_shape
    viewer.close()


def test_volume_with_channels(make_napari_viewer_proxy, wait_for_job, messages):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(_image((1, 5, 64, 48, 2)), name="image")
    annotator = PixelClassifier(viewer)
    annotator._embedding_widget()
    wait_for_job()

    assert messages == []
    assert AnnotatorState().image_shape == (5, 64, 48)
    assert viewer.layers["image"].rgb
    assert viewer.layers["image"].data.shape == (5, 64, 48, 3)
    viewer.close()


@pytest.mark.parametrize("tool, shape", [(PixelClassifier, (5, 6, 64, 48)), (AnnotatorTracking, (1, 1, 64, 48))])
def test_unsupported_image_is_not_changed(make_napari_viewer_proxy, messages, tool, shape):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(_image(shape), name="image")
    tool(viewer)._embedding_widget()

    assert len(messages) == 1
    assert viewer.layers["image"].data.shape == shape
    assert AnnotatorState().image_embeddings is None
    viewer.close()


@pytest.mark.parametrize("tool", [PixelClassifier, AnnotatorTracking])
def test_default_tiling_for_a_large_image(make_napari_viewer_proxy, tool):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((3, 1, 2500, 2500), dtype="uint8"), name="image")
    assert tool(viewer)._embedding_widget.tiling == "yes"
    viewer.close()


def test_segmentation_with_singleton_axes(make_napari_viewer_proxy, wait_for_job, messages):
    viewer = make_napari_viewer_proxy()
    segmentation = np.zeros((1, 1, 64, 64), dtype="uint32")
    segmentation[..., 4:28, 4:28], segmentation[..., 36:60, 36:60] = 1, 2
    viewer.add_image(_image(segmentation.shape), name="image")
    viewer.add_labels(segmentation, name="segmentation")
    annotator = ObjectClassifier(viewer)
    annotator._embedding_widget()
    wait_for_job()

    annotations = viewer.layers["annotations"]
    annotations.data[8:12, 8:12], annotations.data[40:44, 40:44] = 1, 2
    annotator._run_classification(train=True)
    wait_for_job()

    assert messages == []
    np.testing.assert_array_equal(viewer.layers["prediction"].data, segmentation[0, 0])

    viewer.layers["segmentation"].data = np.zeros((32, 32), dtype="uint32")
    annotator._run_classification(train=True)
    assert len(messages) == 1 and "do not match the image" in messages[0]
    viewer.close()


def test_segmentation_annotator_keeps_the_layer(make_napari_viewer_proxy):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(_image((32, 32)), name="other")
    layer = viewer.add_image(_image((1, 1, 64, 48)), name="image", scale=(1, 1, 2, 3))
    annotator = Annotator(viewer)
    selection = annotator._embedding_widget.image_selection
    selection.value = layer

    assert selection.value.name == "image"
    assert viewer.layers["image"].data.shape == (64, 48)
    assert tuple(viewer.layers["image"].scale) == (2, 3)
    assert [layer.name for layer in viewer.layers][:2] == ["other", "image"]
    viewer.close()
