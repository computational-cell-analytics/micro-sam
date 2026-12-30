import sys
import platform

import pytest
import numpy as np
import imageio.v3 as imageio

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


# This volume has more tiles than the budget.
LARGE = ([(17, 64, 64)], (0, 0))


def make_widget(widget_class=EmbeddingWidget, device="cpu", **kwargs):
    widget = widget_class(**kwargs)
    widget.device = device
    return widget


def test_cpu_popup_for_all_tools(make_napari_viewer_proxy, popups):
    make_napari_viewer_proxy()
    for widget_class, kwargs in (
        (EmbeddingWidget, {}), (EmbeddingWidget, {"is_timeseries": True}), (ClassificationEmbeddingWidget, {}),
    ):
        popups.clear()
        AnnotatorState().cpu_info_shown = False
        make_widget(widget_class, **kwargs)._maybe_warn_cpu(*LARGE)
        assert [title for title, _ in popups] == ["Running on CPU"]


def test_cpu_popup_is_shown_once_and_only_if_needed(make_napari_viewer_proxy, popups, monkeypatch):
    small = ([(64, 64)], (0, 0))
    make_napari_viewer_proxy()
    widget = make_widget()
    widget._maybe_warn_cpu(*small)
    with monkeypatch.context() as context:
        context.setattr("micro_sam.util.get_device", lambda device: "cuda")
        make_widget(device="cuda")._maybe_warn_cpu(*LARGE)
    assert not popups
    assert not AnnotatorState().cpu_info_shown

    # A problem with the GPU setup is shown for each image size.
    monkeypatch.setattr("micro_sam.util.get_gpu_setup_warning", lambda: "GPU not usable")
    widget._maybe_warn_cpu(*small)
    widget._maybe_warn_cpu(*LARGE)
    make_widget(ClassificationEmbeddingWidget)._maybe_warn_cpu(*LARGE)
    assert popups == [("Running on CPU", "GPU not usable")]
    assert AnnotatorState().cpu_info_shown


def test_cpu_popup_when_embeddings_are_computed(make_napari_viewer_proxy, popups, monkeypatch, wait_for_job):
    viewer = make_napari_viewer_proxy()
    layer = viewer.add_image(np.zeros((17, 64, 64), dtype="uint8"), name="image")
    widget = make_widget()
    widget.image_selection.reset_choices()
    widget.image_selection.value = layer

    monkeypatch.setattr(AnnotatorState, "initialize_predictor", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(EmbeddingWidget, "_update_model", lambda self, *args: None)
    monkeypatch.setattr("micro_sam.sam_annotator._widgets._download_model", lambda model_type: None)
    widget(skip_validate=True)
    wait_for_job()
    assert len(popups) == 1


def test_cpu_popup_when_batch_starts(make_napari_viewer_proxy, popups, monkeypatch, tmp_path):
    viewer = make_napari_viewer_proxy()
    monkeypatch.setattr(sys.modules[BatchAnnotator.__module__], "image_folder_annotator", lambda **kwargs: viewer)
    for i in range(17):
        imageio.imwrite(tmp_path / f"{i}.tif", np.zeros((64, 64), dtype="uint8"))
        if i < 15:
            continue
        launcher = BatchAnnotator(viewer)
        launcher._embedding_widget.device = "cpu"
        launcher.folder = str(tmp_path)
        launcher(skip_validate=True)
        assert len(popups) == (i == 16)
