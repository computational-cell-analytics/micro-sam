import os
import json
import platform
import warnings

try:
    # Avoid import warnigns from mobile_sam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mobile_sam.predictor import SamPredictor as MobileSamPredictor
except ImportError:
    from segment_anything.predictor import SamPredictor as MobileSamPredictor
from segment_anything.predictor import SamPredictor
import numpy as np
import pytest
import torch
import zarr

from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator._widgets import _WidgetBase, EmbeddingWidget, _mask_matched_objects
from micro_sam.util import _compute_data_signature


@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_string_and_path_param_empty_value_semantics(qtbot):
    widget = _WidgetBase()
    qtbot.addWidget(widget)

    widget.name = "sam_model"
    name_param, layout = widget._add_string_param("name", widget.name)
    widget.layout().addLayout(layout)
    name_param.setText("")
    assert widget.name == ""

    widget.checkpoint_path = "/path/to/checkpoint.pt"
    path_param, layout = widget._add_path_param("checkpoint_path", widget.checkpoint_path, "file")
    widget.layout().addLayout(layout)
    path_param.setText("")
    assert widget.checkpoint_path is None


# make_napari_viewer is a pytest fixture that returns a napari viewer object
# you don't need to import it, as long as napari is installed
# in your testing environment.
# tmp_path is a regular pytest fixture.
@pytest.mark.skipif(platform.system() in ("Windows", "Linux", "Darwin"), reason="Gui test is not working on windows.")
def test_embedding_widget(make_napari_viewer, tmp_path):
    """Test embedding widget for micro-sam napari plugin."""
    # Setup
    viewer = make_napari_viewer()
    layer = viewer.open_sample("napari", "camera")[0]
    my_widget = EmbeddingWidget()

    # Set the widget parameters
    my_widget.image = layer
    my_widget.model_type = "vit_t"
    my_widget.device = "cpu"
    my_widget.embeddings_save_path = tmp_path

    # Run image embedding widget.
    my_widget(skip_validate=True)

    # Previous version when we used a thread-worker
    # worker = my_widget(skip_validate=True)
    # worker.await_workers()  # blocks until thread worker is finished the embedding

    # Check in-memory state for predictor and embeddings.
    assert isinstance(AnnotatorState().predictor, (SamPredictor, MobileSamPredictor))
    assert AnnotatorState().image_embeddings is not None
    assert "features" in AnnotatorState().image_embeddings.keys()
    assert "input_size" in AnnotatorState().image_embeddings.keys()
    assert "original_size" in AnnotatorState().image_embeddings.keys()
    assert isinstance(AnnotatorState().image_embeddings["features"], (torch.Tensor, np.ndarray))
    assert AnnotatorState().image_embeddings["original_size"] == layer.data.shape

    # Check saved embedding results are what we expect to have.
    temp_path_files = os.listdir(tmp_path)
    temp_path_files.sort()
    assert temp_path_files == [".zattrs", ".zgroup", "features"]
    with open(os.path.join(tmp_path, ".zattrs")) as f:
        content = f.read()
    zarr_dict = json.loads(content)
    assert zarr_dict.get("original_size") == list(layer.data.shape)
    assert zarr_dict.get("data_signature") == _compute_data_signature(layer.data)
    assert zarr.open(os.path.join(tmp_path, "features")).shape == (1, 256, 64, 64)

    # Close the viewer at the end of the test.
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_show_activity_dock(make_napari_viewer_proxy):
    from micro_sam.sam_annotator._widgets import _show_activity_dock

    viewer = make_napari_viewer_proxy()
    dialog = viewer.__wrapped__.window._qt_window._activity_dialog
    assert dialog.isHidden()

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        restore = _show_activity_dock(viewer)
    assert not dialog.isHidden()
    restore()
    assert dialog.isHidden()

    # A dock that the user opened stays open after the run.
    dialog.show()
    _show_activity_dock(viewer)()
    assert not dialog.isHidden()

    # Without the private napari API, the function does nothing.
    _show_activity_dock(object())()


def test_mask_matched_objects():
    """A committed object is preserved if its intersection over union with a new object reaches the threshold."""
    committed = np.zeros((64, 64), dtype="uint32")
    committed[0:10, 0:10] = 1  # Matches the new object 1: the intersection over union is 0.9.
    committed[20:30, 0:10] = 2  # The new object 2 covers it, but is larger: the intersection over union is 0.69.
    committed[40, 0] = 3  # A small rest inside of the large new object 3.
    committed[50:60, 50:60] = 4  # Without a new object.
    seg = np.zeros((64, 64), dtype="uint32")
    seg[1:10, 0:10] = 1
    seg[20:32, 0:12] = 2
    seg[40:50, 0:10] = 3
    seg[0:10, 30:40] = 4  # Without a committed object.

    # The mask contains the matched committed objects and their new objects.
    np.testing.assert_array_equal(_mask_matched_objects(seg, committed, 0.75), committed == 1)
    np.testing.assert_array_equal(
        _mask_matched_objects(seg, committed, 0.5), (committed == 1) | (committed == 2) | (seg == 2)
    )
