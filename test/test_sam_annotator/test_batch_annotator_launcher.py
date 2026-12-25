import os
import platform
import tempfile
import importlib

import pytest
import numpy as np
import imageio.v3 as imageio
from skimage.data import binary_blobs

from micro_sam.sam_annotator._widgets import JobCancelled
from micro_sam.sam_annotator.batch_annotator import BatchAnnotator, TASKS


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_expands_to_dock_height(make_napari_viewer_proxy):
    from qtpy import QtWidgets

    viewer = make_napari_viewer_proxy()
    widget = BatchAnnotator(viewer)
    viewer.window.add_dock_widget(widget, name="Batch Annotator")

    viewer.show()
    QtWidgets.QApplication.processEvents()

    size_policy = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
    assert widget.sizePolicy().verticalPolicy() == size_policy.Expanding


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_task_selector_toggles_segmentation_folder(make_napari_viewer_proxy):
    viewer = make_napari_viewer_proxy()
    widget = BatchAnnotator(viewer)

    # Continuing from existing outputs is enabled by default.
    assert widget.continue_annotation is True
    assert widget.continue_annotation_checkbox.isChecked()

    # The task dropdown offers all tasks. The default task is segmentation, which shows the segmentation folder.
    assert widget.task == "Segmentation"
    assert widget.continue_annotation_checkbox.isVisibleTo(widget)
    items = [widget.task_dropdown.itemText(i) for i in range(widget.task_dropdown.count())]
    assert items == TASKS
    assert widget._seg_folder_container.isVisibleTo(widget)

    # The launcher shows the segmentation folder only for segmentation and object classification.
    widget.task_dropdown.setCurrentText("Tracking")
    assert not widget._seg_folder_container.isVisibleTo(widget)

    widget.task_dropdown.setCurrentText("Object Classification")
    assert widget.task == "Object Classification"
    assert widget._seg_folder_container.isVisibleTo(widget)
    assert not widget.continue_annotation_checkbox.isVisibleTo(widget)

    widget.task_dropdown.setCurrentText("Pixel Classification")
    assert not widget._seg_folder_container.isVisibleTo(widget)

    widget.task_dropdown.setCurrentText("Segmentation")
    assert widget.continue_annotation_checkbox.isVisibleTo(widget)
    assert widget._seg_folder_container.isVisibleTo(widget)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_embedding_widget_swaps_per_task(make_napari_viewer_proxy):
    from micro_sam.sam_annotator._widgets import EmbeddingWidget, ClassificationEmbeddingWidget

    viewer = make_napari_viewer_proxy()
    widget = BatchAnnotator(viewer)

    # Segmentation: a plain embedding widget with the image-dimensions dropdown, no 'Advanced Models'.
    assert isinstance(widget._embedding_widget, EmbeddingWidget)
    assert not isinstance(widget._embedding_widget, ClassificationEmbeddingWidget)
    assert widget._embedding_widget.ndim_choice
    assert not hasattr(widget._embedding_widget, "advanced_checkbox")
    # The image selector and the Compute button are hidden (the launcher works on a folder).
    assert widget._embedding_widget.image_selection.native.isHidden()
    assert widget._embedding_widget.run_button.isHidden()

    # Classifier tasks: the classification embedding widget, which has the 'Advanced Models' selector.
    widget.task_dropdown.setCurrentText("Object Classification")
    assert isinstance(widget._embedding_widget, ClassificationEmbeddingWidget)
    assert hasattr(widget._embedding_widget, "advanced_checkbox")

    # Tracking: the timeseries widget (no image-dimensions dropdown, always 3d).
    widget.task_dropdown.setCurrentText("Tracking")
    assert isinstance(widget._embedding_widget, EmbeddingWidget)
    assert not isinstance(widget._embedding_widget, ClassificationEmbeddingWidget)
    assert widget._embedding_widget.is_timeseries
    assert not widget._embedding_widget.ndim_choice


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_model_dropdown_above_task(make_napari_viewer_proxy):
    # The model dropdown is relocated out of the embedding widget into the model row (above Task), and
    # re-relocated (pointing at the new widget's dropdown) whenever the task changes and the widget is
    # rebuilt.
    viewer = make_napari_viewer_proxy()
    widget = BatchAnnotator(viewer)

    def _row_widgets():
        row = widget._model_row
        return [row.itemAt(i).widget() for i in range(row.count()) if row.itemAt(i).widget() is not None]

    assert widget._relocated_model_dropdown is widget._embedding_widget.model_family_dropdown
    assert widget._relocated_model_dropdown in _row_widgets()

    # After switching tasks (which rebuilds the embedding widget), the row tracks the new dropdown.
    widget.task_dropdown.setCurrentText("Pixel Classification")
    assert widget._relocated_model_dropdown is widget._embedding_widget.model_family_dropdown
    assert widget._relocated_model_dropdown in _row_widgets()


# Each task must dispatch to its batch function. The launcher imports these lazily from their home
# modules, so patching the module attribute intercepts the call.
DISPATCH = [
    ("Segmentation", "micro_sam.sam_annotator.batch_annotator", "image_folder_annotator"),
    ("Tracking", "micro_sam.sam_annotator.annotator_tracking", "batch_tracking_annotator"),
    ("Pixel Classification", "micro_sam.sam_annotator.pixel_classifier", "batch_pixel_classifier"),
    ("Object Classification", "micro_sam.sam_annotator.object_classifier", "batch_object_classifier"),
]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("task, module_path, func_name", DISPATCH)
def test_launcher_dispatches_to_the_selected_task(
    make_napari_viewer_proxy, monkeypatch, task, module_path, func_name
):
    module = importlib.import_module(module_path)
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))
        return kwargs["viewer"]

    monkeypatch.setattr(module, func_name, launch)

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(2):
            imageio.imwrite(os.path.join(tmpdir, f"image-{i}.tif"), binary_blobs(64).astype(np.uint8) * 255)

        viewer = make_napari_viewer_proxy()
        widget = BatchAnnotator(viewer)
        widget.folder = tmpdir
        widget.output_folder = os.path.join(tmpdir, "out")
        widget.pattern = "*.tif"
        widget.task_dropdown.setCurrentText(task)

        widget(skip_validate=True)

        assert len(calls) == 1, f"expected exactly one dispatch for task '{task}'"
        # The output folder is forwarded to the selected batch function (positionally or by keyword).
        args, kwargs = calls[0]
        assert widget.output_folder in args or widget.output_folder in kwargs.values()
        if task == "Segmentation":
            assert kwargs["skip_segmented"] is True


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_can_restart_segmentation_from_first_image(make_napari_viewer_proxy, monkeypatch):
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))
        return kwargs["viewer"]

    monkeypatch.setattr(isa, "image_folder_annotator", launch)

    with tempfile.TemporaryDirectory() as tmpdir:
        imageio.imwrite(os.path.join(tmpdir, "image.tif"), binary_blobs(64).astype(np.uint8) * 255)

        viewer = make_napari_viewer_proxy()
        widget = BatchAnnotator(viewer)
        widget.folder = tmpdir
        widget.output_folder = os.path.join(tmpdir, "out")
        widget.pattern = "*.tif"
        widget.continue_annotation_checkbox.setChecked(False)

        widget(skip_validate=True)

        assert not widget.continue_annotation
        assert len(calls) == 1
        assert calls[0][1]["skip_segmented"] is False


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_forwards_segmentation_folder(make_napari_viewer_proxy, monkeypatch):
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    calls = []

    def launch(*args, **kwargs):
        calls.append(kwargs)
        return kwargs["viewer"]

    monkeypatch.setattr(isa, "image_folder_annotator", launch)

    with tempfile.TemporaryDirectory() as tmpdir:
        viewer = make_napari_viewer_proxy()
        widget = BatchAnnotator(viewer)
        widget.folder = tmpdir
        widget.output_folder = os.path.join(tmpdir, "out")

        # Without a segmentation folder, the launcher passes no initial segmentations.
        widget(skip_validate=True)
        assert calls[-1]["initial_segmentation_folder"] is None

        seg_folder = os.path.join(tmpdir, "seg")
        widget.segmentation_folder = seg_folder
        widget(skip_validate=True)
        assert calls[-1]["initial_segmentation_folder"] == seg_folder
        assert calls[-1]["initial_segmentation_pattern"] == "*"


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize("task", ["Segmentation", "Object Classification"])
def test_launcher_rejects_segmentation_count_mismatch(make_napari_viewer_proxy, monkeypatch, task):
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    messages = []
    monkeypatch.setattr(isa.widgets, "_generate_message", lambda *args: messages.append(args))

    with tempfile.TemporaryDirectory() as tmpdir:
        image_folder, seg_folder = os.path.join(tmpdir, "images"), os.path.join(tmpdir, "seg")
        os.makedirs(image_folder)
        os.makedirs(seg_folder)
        for i in range(2):
            imageio.imwrite(os.path.join(image_folder, f"image-{i}.tif"), np.zeros((32, 32), dtype="uint8"))
        imageio.imwrite(os.path.join(seg_folder, "image-0.tif"), np.zeros((32, 32), dtype="uint32"))

        viewer = make_napari_viewer_proxy()
        widget = BatchAnnotator(viewer)
        widget.task_dropdown.setCurrentText(task)
        widget.folder = image_folder
        widget.output_folder = os.path.join(tmpdir, "out")
        widget.segmentation_folder = seg_folder

        widget._validate_inputs()
        assert len(messages) == 1
        assert messages[0][0] == "error"
        assert "(2) and segmentations (1)" in messages[0][1]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_removes_itself_after_launch(make_napari_viewer_proxy, monkeypatch):
    # Once the task + settings are locked in and a launch happens, the console dock removes itself so
    # the annotator has the screen to itself.
    from qtpy.QtWidgets import QApplication
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")

    def launch(*args, **kwargs):
        return kwargs["viewer"]

    monkeypatch.setattr(isa, "image_folder_annotator", launch)

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(2):
            imageio.imwrite(os.path.join(tmpdir, f"image-{i}.tif"), binary_blobs(64).astype(np.uint8) * 255)

        viewer = make_napari_viewer_proxy()
        widget = BatchAnnotator(viewer)
        widget.folder = tmpdir
        widget.output_folder = os.path.join(tmpdir, "out")
        widget.pattern = "*.tif"
        viewer.window.add_dock_widget(widget, name="Batch Annotator")
        removed_widgets = []
        monkeypatch.setattr(viewer.window, "remove_dock_widget", removed_widgets.append)

        widget(skip_validate=True)
        # The removal is deferred to the event loop. Flush it.
        for _ in range(3):
            QApplication.processEvents()

        assert removed_widgets == [widget]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_stays_open_when_all_images_are_annotated(make_napari_viewer_proxy, monkeypatch):
    from qtpy.QtWidgets import QApplication
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    messages = []
    monkeypatch.setattr(isa, "image_folder_annotator", lambda *args, **kwargs: None)
    monkeypatch.setattr(isa.widgets, "_generate_message", lambda *args: messages.append(args))

    with tempfile.TemporaryDirectory() as tmpdir:
        imageio.imwrite(os.path.join(tmpdir, "image.tif"), binary_blobs(64).astype(np.uint8) * 255)

        viewer = make_napari_viewer_proxy()
        widget = BatchAnnotator(viewer)
        widget.folder = tmpdir
        widget.output_folder = os.path.join(tmpdir, "out")
        widget.pattern = "*.tif"
        viewer.window.add_dock_widget(widget, name="Batch Annotator")
        removed_widgets = []
        monkeypatch.setattr(viewer.window, "remove_dock_widget", removed_widgets.append)

        widget(skip_validate=True)
        for _ in range(3):
            QApplication.processEvents()

        assert removed_widgets == []
        assert len(messages) == 1
        assert messages[0][0] == "info"
        assert "All images have already been annotated" in messages[0][1]
        assert "Continue Annotation" in messages[0][1]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_ignores_a_second_click(make_napari_viewer_proxy, monkeypatch, tmp_path):
    # The progress bars process the Qt events, so a click can arrive while the batch computes the embeddings.
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    monkeypatch.setattr(isa.widgets, "_generate_message", lambda *args: None)
    widget = BatchAnnotator(make_napari_viewer_proxy())
    widget.folder = widget.output_folder = str(tmp_path)
    results = [None, JobCancelled(), ValueError("failed")]
    calls = []

    def launch(*args, **kwargs):
        calls.append(kwargs)
        assert len(calls) <= 3, "The launcher started a nested batch."
        widget.run_button.click()
        result = results[len(calls) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(isa, "image_folder_annotator", launch)

    # The button works again if the batch does not open.
    widget(skip_validate=True)
    assert len(calls) == 1 and widget.run_button.isEnabled()
    widget(skip_validate=True)
    assert len(calls) == 2 and widget.run_button.isEnabled()
    with pytest.raises(ValueError, match="failed"):
        widget(skip_validate=True)
    assert len(calls) == 3 and widget.run_button.isEnabled()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_forwards_the_state_caching(make_napari_viewer_proxy, monkeypatch, tmp_path):
    isa = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    calls = []

    def launch(*args, **kwargs):
        calls.append(kwargs)
        return kwargs["viewer"]

    monkeypatch.setattr(isa, "image_folder_annotator", launch)
    widget = BatchAnnotator(make_napari_viewer_proxy())
    widget.folder = widget.output_folder = str(tmp_path)

    # None selects the default of the batch annotator.
    widget(skip_validate=True)
    assert calls[-1]["precompute_autoseg_state"] is None

    widget._embedding_widget.cache_state_checkbox.setChecked(False)
    widget(skip_validate=True)
    assert calls[-1]["precompute_autoseg_state"] is False
