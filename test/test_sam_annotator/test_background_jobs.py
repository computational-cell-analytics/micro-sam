"""The long computations of the annotators run as background jobs, one at a time."""

import platform
import importlib
import threading
from types import SimpleNamespace

import pytest
import numpy as np

from superqt import QCollapsible
from qtpy import QtCore, QtWidgets

from micro_sam import util
from micro_sam.sam_annotator import _widgets
from micro_sam.sam_annotator.annotator import Annotator
from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking
from micro_sam.sam_annotator._state import AnnotatorState

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows."),
]


def _dock(qtbot):
    """A dock widget with a panel that holds a button and a setting, like the annotator in the napari window."""
    dock = QtWidgets.QDockWidget()
    panel = QtWidgets.QWidget()
    panel.setLayout(QtWidgets.QVBoxLayout())
    button = QtWidgets.QPushButton("Run")
    panel.layout().addWidget(button)
    panel.layout().addWidget(QtWidgets.QSpinBox(objectName="setting"))
    disabled = QtWidgets.QPushButton("Disabled", objectName="disabled")
    disabled.setEnabled(False)
    panel.layout().addWidget(disabled)
    panel.layout().addWidget(QCollapsible("Settings"))
    dock.setWidget(panel)
    qtbot.addWidget(dock)
    return dock, panel, button


def test_job_runs_in_a_background_thread(qtbot, wait_for_job):
    dock, panel, button = _dock(qtbot)
    setting = panel.findChild(QtWidgets.QSpinBox, "setting")
    disabled = panel.findChild(QtWidgets.QPushButton, "disabled")
    header = panel.findChild(QCollapsible).toggleButton()
    main_thread = threading.get_ident()
    release = threading.Event()
    results = []

    def work():
        release.wait(10)
        return threading.get_ident()

    _widgets._start_job(button, work, lambda thread: results.append((thread, threading.get_ident())))
    # The job disables the buttons of the panel, but not the settings.
    assert AnnotatorState().job is not None
    assert not button.isEnabled()
    assert setting.isEnabled() and header.isEnabled()

    release.set()
    wait_for_job()
    # The job enables only the buttons that it disabled.
    assert button.isEnabled() and not disabled.isEnabled()
    [(job_thread, done_thread)] = results
    assert job_thread != main_thread
    assert done_thread == main_thread


def test_job_error_is_raised_and_releases_the_panel(qtbot, wait_for_job):
    dock, panel, button = _dock(qtbot)

    def work():
        raise RuntimeError("download failed")

    done = []
    with qtbot.capture_exceptions() as exceptions:
        _widgets._start_job(button, work, done.append)
        wait_for_job()
    assert [type(error) for _, error, _ in exceptions] == [RuntimeError]
    assert done == []
    assert button.isEnabled()
    assert AnnotatorState().job is None


def test_closing_the_annotator_stops_the_job(qtbot, wait_for_job):
    dock, panel, button = _dock(qtbot)
    signals = SimpleNamespace(pbar_update=SimpleNamespace(emit=lambda n: None))
    update = _widgets._progress_update(signals)
    started, steps, done = threading.Event(), [], []

    def work():
        for _ in range(1000):
            started.set()
            update(1)
            steps.append(1)
            threading.Event().wait(0.01)

    with qtbot.capture_exceptions() as exceptions:
        _widgets._start_job(button, work, done.append)
        started.wait(10)
        # The user closes the annotator: Qt deletes the panel.
        dock.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        wait_for_job()
    assert exceptions == []
    assert done == []
    assert len(steps) < 1000


def test_a_request_during_a_job_is_refused(monkeypatch):
    messages = []
    monkeypatch.setattr(_widgets, "show_info", messages.append)
    assert not _widgets._job_running()
    assert messages == []

    AnnotatorState().job = object()
    assert _widgets._job_running()
    assert messages == [_widgets.JOB_RUNNING_MESSAGE]


def _blocking_initialize_predictor(calls, release):
    def initialize_predictor(self, image_data, model_type, ndim, **kwargs):
        calls.append(model_type)
        release.wait(10)
        self.image_embeddings = {"features": None}
        self.predictor = SimpleNamespace(model_type=model_type)
        self.data_signature = util._compute_data_signature(image_data)
    return initialize_predictor


def test_a_second_compute_click_is_ignored(make_napari_viewer_proxy, monkeypatch, wait_for_job):
    calls, release = [], threading.Event()
    monkeypatch.setattr(AnnotatorState, "initialize_predictor", _blocking_initialize_predictor(calls, release))
    monkeypatch.setattr(_widgets, "_download_model", lambda model_type: None)
    messages = []
    monkeypatch.setattr(_widgets, "show_info", messages.append)

    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((64, 64), dtype="uint8"), name="image")
    annotator = Annotator(viewer)
    embeddings = annotator._embedding_widget

    assert embeddings() is not None
    # The job disables the button. The widgets also refuse a call from code or from a key.
    assert not embeddings.run_button.isEnabled()
    assert embeddings() is None
    assert annotator._widgets["interactive"].segment() is None
    assert messages.count(_widgets.JOB_RUNNING_MESSAGE) == 2

    release.set()
    wait_for_job()
    assert len(calls) == 1
    assert embeddings.run_button.isEnabled()
    assert AnnotatorState().image_embeddings is not None
    viewer.close()


def test_an_image_change_waits_for_the_job(make_napari_viewer_proxy, monkeypatch, wait_for_job):
    # The package exports a function with the name of the module.
    annotator_module = importlib.import_module("micro_sam.sam_annotator.annotator")
    messages = []
    monkeypatch.setattr(annotator_module, "show_info", messages.append)
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((64, 64), dtype="uint8"), name="image")
    annotator = Annotator(viewer)
    state = AnnotatorState()
    embeddings = {"features": None}
    state.image_embeddings = embeddings
    release = threading.Event()
    _widgets._start_job(annotator, lambda: release.wait(10))

    # The new image and the new dimensions wait for the job, because they reset the state.
    other = viewer.add_image(np.zeros((32, 32), dtype="uint8"), name="other")
    annotator._embedding_widget.image_selection.value = other
    annotator._embedding_widget.image_ndim_dropdown.setCurrentText("2d")
    assert state.image_embeddings is embeddings
    assert annotator._last_image_layer.name == "image"
    assert len(messages) == 1

    release.set()
    wait_for_job()
    assert state.image_embeddings is None
    assert annotator._last_image_layer.name == "other"
    assert len(messages) == 1
    viewer.close()


@pytest.mark.parametrize("annotator_cls", [Annotator, AnnotatorTracking])
def test_a_new_annotator_waits_for_the_job(make_napari_viewer_proxy, wait_for_job, tmp_path, annotator_cls):
    """Opening an annotator resets the state, which deletes the temporary embeddings that the job reads."""
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((3, 64, 64), dtype="uint8"), name="image")
    state = AnnotatorState()
    folder = tmp_path / "embeddings"
    folder.mkdir()
    embeddings = {"features": None}
    state.image_embeddings, state.embedding_tmpdir = embeddings, str(folder)
    release, found = threading.Event(), []

    def work():
        release.wait(10)
        return folder.exists()

    _widgets._start_job(QtWidgets.QWidget(), work, found.append)
    annotator = annotator_cls(viewer)
    assert state.annotator is annotator
    assert state.image_embeddings is embeddings

    release.set()
    wait_for_job()
    assert found == [True]
    assert state.image_embeddings is None
    assert not folder.exists()
    viewer.close()


@pytest.mark.parametrize("name", ["annotator", "annotator_tracking", "object_classifier", "pixel_classifier"])
def test_a_tool_does_not_start_during_a_job(wait_for_job, tmp_path, fake_embeddings, name):
    """Starting a tool resets the state, which deletes the temporary embeddings that the job reads."""
    module = importlib.import_module(f"micro_sam.sam_annotator.{name}")
    image = np.zeros((3, 64, 64) if name == "annotator_tracking" else (64, 64), dtype="uint8")
    args = (image, image.astype("uint32")) if name == "object_classifier" else (image,)
    state = AnnotatorState()
    folder = tmp_path / "embeddings"
    folder.mkdir()
    embeddings = {"features": None}
    state.image_embeddings, state.embedding_tmpdir = embeddings, str(folder)
    release, found = threading.Event(), []

    def work():
        release.wait(10)
        return folder.exists()

    _widgets._start_job(QtWidgets.QWidget(), work, found.append)
    try:
        with pytest.raises(RuntimeError, match="computation runs"):
            getattr(module, name)(*args, return_viewer=True)
        assert state.image_embeddings is embeddings
    finally:
        release.set()
        wait_for_job()
    assert found == [True]


def test_download_progress_counts_megabytes():
    events = []
    signal = lambda name: SimpleNamespace(emit=lambda *args: events.append((name, *args)))  # noqa
    signals = SimpleNamespace(
        pbar_reset=signal("reset"), pbar_total=signal("total"), pbar_update=signal("update"),
        pbar_description=signal("description"),
    )

    # The calls pooch makes for a download of 2.5 MB in chunks of 1 MB.
    bar = _widgets._DownloadProgress("hvit_t_cells", signals)
    bar.total = 2_500_000
    for _ in range(3):
        bar.update(1_000_000)
    bar.reset()
    bar.update(2_500_000)
    bar.close()

    assert events == [
        ("reset",), ("description", "Download 'hvit_t_cells'"), ("total", 3),
        ("update", 1), ("update", 1), ("update", 1), ("reset",), ("update", 2),
    ]


def test_cached_model_is_not_downloaded(monkeypatch, tmp_path):
    from micro_sam.v2.util import registry_files

    monkeypatch.setattr(util, "get_model_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(_widgets, "_create_pbar_for_threadworker", lambda *args: (None, None))
    assert _widgets._download_model("hvit_t_cells") is not None
    for name in registry_files("hvit_t_cells"):
        (tmp_path / name).touch()
    assert _widgets._download_model("hvit_t_cells") is None
    # Custom models and the models of the classification tools are not in the registry.
    assert _widgets._download_model("vit_b_lm") is None
