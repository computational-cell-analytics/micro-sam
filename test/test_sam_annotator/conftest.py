import time

import pytest

from qtpy.QtWidgets import QApplication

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
