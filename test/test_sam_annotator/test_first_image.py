import platform

import pytest
import numpy as np

from qtpy.QtWidgets import QApplication

from micro_sam.sam_annotator import Annotator
from micro_sam.sam_annotator.pixel_classifier import PixelClassifier
from micro_sam.sam_annotator.object_classifier import ObjectClassifier
from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking


def _process_events():
    # An event can start another event, so one call is not enough.
    for _ in range(10):
        QApplication.processEvents()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("annotator_class, shape", [
    (Annotator, (512, 640)), (Annotator, (8, 512, 640)), (Annotator, (512, 640, 3)), (Annotator, (1, 512, 640)),
    (AnnotatorTracking, (8, 512, 640)), (PixelClassifier, (512, 640)), (ObjectClassifier, (512, 640)),
])
def test_first_image_is_below_the_annotations(make_napari_viewer_proxy, annotator_class, shape):
    """An image that is loaded after the annotator was opened does not hide the annotations."""
    viewer = make_napari_viewer_proxy()
    annotator_class(viewer)
    viewer.add_image(np.zeros(shape, dtype="uint8"), name="image", rgb=shape[-1] == 3)
    _process_events()

    assert viewer.layers[0].name == "image"
    assert viewer.layers[0].data.shape == (shape[1:] if shape[0] == 1 else shape)
    np.testing.assert_allclose(viewer.camera.center[-2:], (255.5, 319.5), atol=1)

    # The annotator does not move the images that the user adds later.
    viewer.add_image(np.zeros((512, 640), dtype="uint8"), name="other")
    _process_events()
    assert viewer.layers[-1].name == "other"
    viewer.close()
