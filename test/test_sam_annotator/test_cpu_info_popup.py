import platform

import pytest
import numpy as np

from qtpy import QtWidgets

from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.batch_annotator import BatchAnnotator
from micro_sam.sam_annotator._widgets import ClassificationEmbeddingWidget, EmbeddingWidget

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows."),
]


@pytest.fixture
def no_cpu_popup():
    """Keep the popup for the tests in this file."""


@pytest.fixture
def popups(monkeypatch):
    """Record the popups. An open popup blocks the test."""
    calls = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "information", lambda parent, title, text, *args: calls.append((title, text))
    )
    # The result must not depend on the GPU of the computer that runs the tests.
    monkeypatch.setattr("micro_sam.util.get_gpu_setup_warning", lambda: None)
    return calls


def make_widget(widget_class=EmbeddingWidget, device="cpu", model_type="hvit_s_cells", **kwargs):
    widget = widget_class(**kwargs)
    widget.device = device
    widget.model_type = model_type
    return widget


@pytest.mark.parametrize("model_type", ["hvit_t_cells", "hvit_s_cells", "hvit_l_cells"])
@pytest.mark.parametrize(
    "widget_class, kwargs",
    [(EmbeddingWidget, {}), (EmbeddingWidget, {"is_timeseries": True}), (ClassificationEmbeddingWidget, {})],
)
def test_cpu_popup_for_all_tools(make_napari_viewer_proxy, popups, widget_class, kwargs, model_type):
    make_napari_viewer_proxy()
    make_widget(widget_class, model_type=model_type, **kwargs)._maybe_warn_cpu()
    assert len(popups) == 1
    title, text = popups[0]
    assert title == "Running on CPU"
    # Only the text for the large model names a faster model.
    assert ("'hvit_s_cells'" in text) == (model_type == "hvit_l_cells")


def test_cpu_popup_for_custom_checkpoint(make_napari_viewer_proxy, popups):
    make_napari_viewer_proxy()
    widget = make_widget(model_type="hvit_l_cells")
    widget.custom_weights = "checkpoint.pt"
    widget._maybe_warn_cpu()
    assert len(popups) == 1
    assert "hvit" not in popups[0][1]


def test_cpu_popup_not_shown_on_gpu(make_napari_viewer_proxy, popups, monkeypatch):
    monkeypatch.setattr("micro_sam.util.get_device", lambda device: "cuda")
    make_napari_viewer_proxy()
    make_widget(device="cuda")._maybe_warn_cpu()
    assert not popups


def test_cpu_popup_shown_once_per_session(make_napari_viewer_proxy, popups):
    make_napari_viewer_proxy()
    widget = make_widget()
    widget._maybe_warn_cpu()
    widget._maybe_warn_cpu()
    make_widget(ClassificationEmbeddingWidget)._maybe_warn_cpu()
    assert len(popups) == 1
    assert AnnotatorState().cpu_info_shown


def test_cpu_popup_shows_gpu_setup_problem(make_napari_viewer_proxy, popups, monkeypatch):
    monkeypatch.setattr("micro_sam.util.get_gpu_setup_warning", lambda: "GPU not usable")
    make_napari_viewer_proxy()
    make_widget()._maybe_warn_cpu()
    assert popups == [("Running on CPU", "GPU not usable")]


def test_cpu_popup_when_embeddings_are_computed(make_napari_viewer_proxy, popups, monkeypatch, wait_for_job):
    viewer = make_napari_viewer_proxy()
    layer = viewer.add_image(np.zeros((64, 64), dtype="uint8"), name="image")
    widget = make_widget()
    widget.image_selection.reset_choices()
    widget.image_selection.value = layer

    monkeypatch.setattr(AnnotatorState, "initialize_predictor", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(EmbeddingWidget, "_update_model", lambda self, *args: None)
    monkeypatch.setattr("micro_sam.sam_annotator._widgets._download_model", lambda model_type: None)
    widget(skip_validate=True)
    wait_for_job()
    assert len(popups) == 1


def test_cpu_popup_when_batch_starts(make_napari_viewer_proxy, popups, monkeypatch):
    launcher = BatchAnnotator(make_napari_viewer_proxy())
    launcher._embedding_widget.device = "cpu"
    monkeypatch.setattr(BatchAnnotator, "_launch", lambda self: True)
    launcher(skip_validate=True)
    assert len(popups) == 1
