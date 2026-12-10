import os
import time
import platform
import tempfile

import pytest
import numpy as np
from skimage.data import binary_blobs

from qtpy.QtWidgets import QApplication

from micro_sam.v2.util import DEFAULT_MODEL
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.pixel_classifier import pixel_classifier


def _wait_for_text(button, text, timeout=5):
    # The button changes after a short timer, so process the Qt events until it shows the text.
    start = time.monotonic()
    while button.text != text:
        assert time.monotonic() - start < timeout, f"The button shows '{button.text}', not '{text}'."
        QApplication.processEvents()
        time.sleep(0.01)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_classifier_predicts_without_annotations(make_napari_viewer_proxy, wait_for_job):
    """Without annotations, the train button only predicts with a trained or loaded classifier."""
    image = binary_blobs(256).astype("float32")
    ann = np.zeros((256, 256), dtype="uint32")
    ann[10:60, 10:60] = 1
    ann[120:170, 120:170] = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        viewer = pixel_classifier(image, model_type=DEFAULT_MODEL, viewer=viewer, return_viewer=True)
        annotator = AnnotatorState().annotator
        button = annotator._train_button
        assert button.text == "Train and Predict [Shift + T]"

        viewer.layers["annotations"].data = ann
        annotator._run_train_and_predict()
        wait_for_job()
        annotator._save_rf(tmpdir)
        (rf_path,) = [os.path.join(tmpdir, name) for name in os.listdir(tmpdir) if name.endswith(".joblib")]

        # Start again without a classifier. The loaded classifier predicts on the image.
        annotator._clear_annotations()
        annotator._set_rf(None)
        assert button.text == "Train and Predict [Shift + T]"
        assert not viewer.layers["prediction"].data.any()
        annotator._load_rf(rf_path)
        wait_for_job()
        assert viewer.layers["prediction"].data.any()
        assert button.text == "Predict [Shift + T]"

        # The train button predicts again without annotations, and does not train a new classifier.
        rf = annotator._get_rf()
        viewer.layers["prediction"].data = np.zeros_like(viewer.layers["prediction"].data)
        annotator._run_train_and_predict()
        wait_for_job()
        assert viewer.layers["prediction"].data.any()
        assert annotator._get_rf() is rf

        # A brush stroke changes the button to train again. Undo removes the stroke and changes the button back.
        layer = viewer.layers["annotations"]
        layer.paint((30, 30), 1)
        _wait_for_text(button, "Train and Predict [Shift + T]")
        layer.undo()
        assert not layer.data.any()
        _wait_for_text(button, "Predict [Shift + T]")
        layer.redo()
        _wait_for_text(button, "Train and Predict [Shift + T]")

        # Annotations set from code also change the button.
        annotator._clear_annotations()
        _wait_for_text(button, "Predict [Shift + T]")
        layer.data = ann
        _wait_for_text(button, "Train and Predict [Shift + T]")
        viewer.close()
