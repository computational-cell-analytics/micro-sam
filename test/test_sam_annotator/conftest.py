import time
from types import SimpleNamespace

import pytest
import numpy as np

from qtpy.QtWidgets import QApplication

from micro_sam.util import _compute_data_signature
from micro_sam.sam_annotator._state import AnnotatorState, Singleton


@pytest.fixture(autouse=True)
def reset_annotator_state():
    # 'AnnotatorState' is a process-wide singleton, so state set by one test leaks into the next and
    # makes the GUI tests order-dependent. Drop the cached instance around each test so every test
    # starts from a fresh state, with all dataclass fields back to their defaults.
    Singleton._instances.pop(AnnotatorState, None)
    yield
    Singleton._instances.pop(AnnotatorState, None)


@pytest.fixture(autouse=True)
def no_cpu_popup(monkeypatch):
    """Turn off the CPU popup, because it blocks a test until the user closes it."""
    from micro_sam.sam_annotator import _widgets
    monkeypatch.setattr(_widgets.EmbeddingWidget, "_maybe_warn_cpu", lambda self, *args: None)


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Replace the model and the embeddings, for tests that only need the layers, the widgets or a classifier."""
    def initialize_predictor(self, image_data, model_type, ndim, **kwargs):
        planes = image_data.shape[:ndim - 2]
        self.image_embeddings = {
            "features": np.random.default_rng(0).random((*planes, 1, 16, 64, 64), dtype="float32"),
            "input_size": 1024, "original_size": image_data.shape[ndim - 2:ndim],
        }
        self.predictor = SimpleNamespace(model_type=model_type)
        self.data_signature = _compute_data_signature(image_data)

    monkeypatch.setattr(AnnotatorState, "initialize_predictor", initialize_predictor)


@pytest.fixture
def run_jobs_inline(monkeypatch):
    """Run the background jobs of the widgets in the calling thread, for tests of their results."""
    from micro_sam.sam_annotator import _widgets

    def start_job(widget, work, on_done=None, viewer=None):
        result = work()
        if on_done is not None:
            on_done(result)

    monkeypatch.setattr(_widgets, "_start_job", start_job)


@pytest.fixture
def wait_for_job(qtbot):
    """Return a function that waits until the background job of the annotator finishes.

    The function processes the Qt events in a loop. It does not use a nested event loop, as
    'qtbot.waitUntil' does. On macOS, a nested event loop can miss its timer and never return.
    """
    def wait(timeout=60):
        start = time.monotonic()
        while AnnotatorState().job is not None:
            assert time.monotonic() - start < timeout, "The background job did not finish."
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
    return wait
