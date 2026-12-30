import platform
import importlib

import pytest
import numpy as np
import imageio.v3 as imageio

from qtpy import QtWidgets

from micro_sam.sam_annotator._widgets import JobCancelled
from micro_sam.sam_annotator.batch_annotator import BatchAnnotator, TASKS

# The package exports a function with the name of the module.
batch_module = importlib.import_module("micro_sam.sam_annotator.batch_annotator")


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_expands_to_dock_height(make_napari_viewer_proxy):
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

    def _check_model_dropdown():
        # The model dropdown of the current embedding widget is in the model row above the task.
        dropdown = widget._embedding_widget.model_family_dropdown
        assert widget._relocated_model_dropdown is dropdown
        assert widget._model_row.indexOf(dropdown) >= 0

    _check_model_dropdown()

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
    _check_model_dropdown()

    # Tracking: the timeseries widget (no image-dimensions dropdown, always 3d).
    widget.task_dropdown.setCurrentText("Tracking")
    assert isinstance(widget._embedding_widget, EmbeddingWidget)
    assert not isinstance(widget._embedding_widget, ClassificationEmbeddingWidget)
    assert widget._embedding_widget.is_timeseries
    assert not widget._embedding_widget.ndim_choice


# Each task must dispatch to its batch function. The launcher imports these lazily from their home
# modules, so patching the module attribute intercepts the call.
DISPATCH = [
    ("Segmentation", "micro_sam.sam_annotator.batch_annotator", "image_folder_annotator"),
    ("Tracking", "micro_sam.sam_annotator.annotator_tracking", "batch_tracking_annotator"),
    ("Pixel Classification", "micro_sam.sam_annotator.pixel_classifier", "batch_pixel_classifier"),
    ("Object Classification", "micro_sam.sam_annotator.object_classifier", "batch_object_classifier"),
]


def _create_launcher(viewer, tmp_path, n_images=1):
    folder = tmp_path / "images"
    folder.mkdir(exist_ok=True)
    for i in range(n_images):
        imageio.imwrite(folder / f"image-{i}.tif", np.zeros((32, 32), dtype="uint8"))
    widget = BatchAnnotator(viewer)
    widget.folder, widget.output_folder, widget.pattern = str(folder), str(tmp_path / "out"), "*.tif"
    return widget


def _record_launches(monkeypatch, module=batch_module, name="image_folder_annotator"):
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))
        return kwargs["viewer"]

    monkeypatch.setattr(module, name, launch)
    return calls


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_dispatches_to_the_selected_task(make_napari_viewer_proxy, monkeypatch, tmp_path):
    viewer = make_napari_viewer_proxy()
    for task, module_path, func_name in DISPATCH:
        calls = _record_launches(monkeypatch, importlib.import_module(module_path), func_name)
        widget = _create_launcher(viewer, tmp_path, n_images=2)
        widget.task_dropdown.setCurrentText(task)
        widget(skip_validate=True)

        assert len(calls) == 1, f"expected exactly one dispatch for task '{task}'"
        # The output folder is forwarded to the selected batch function (positionally or by keyword).
        args, kwargs = calls[0]
        assert widget.output_folder in args or widget.output_folder in kwargs.values()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_forwards_the_settings(make_napari_viewer_proxy, monkeypatch, tmp_path):
    calls = _record_launches(monkeypatch)
    widget = _create_launcher(make_napari_viewer_proxy(), tmp_path)

    # None for the state caching selects the default of the batch annotator.
    widget(skip_validate=True)
    expected = {"skip_segmented": True, "initial_segmentation_folder": None, "precompute_autoseg_state": None}
    assert {key: calls[-1][1][key] for key in expected} == expected

    widget.continue_annotation_checkbox.setChecked(False)
    widget.segmentation_folder = str(tmp_path / "seg")
    widget._embedding_widget.cache_state_checkbox.setChecked(False)
    widget(skip_validate=True)
    expected = {
        "skip_segmented": False, "initial_segmentation_folder": str(tmp_path / "seg"),
        "initial_segmentation_pattern": "*", "precompute_autoseg_state": False,
    }
    assert {key: calls[-1][1][key] for key in expected} == expected
    assert len(calls) == 2


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_rejects_segmentation_count_mismatch(make_napari_viewer_proxy, monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(batch_module.widgets, "_generate_message", lambda *args: messages.append(args))
    widget = _create_launcher(make_napari_viewer_proxy(), tmp_path, n_images=2)
    seg_folder = tmp_path / "seg"
    seg_folder.mkdir()
    imageio.imwrite(seg_folder / "image-0.tif", np.zeros((32, 32), dtype="uint32"))
    widget.segmentation_folder = str(seg_folder)

    for task in ("Segmentation", "Object Classification"):
        messages.clear()
        widget.task_dropdown.setCurrentText(task)
        widget._validate_inputs()
        assert len(messages) == 1
        assert messages[0][0] == "error"
        assert "(2) and segmentations (1)" in messages[0][1]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_removes_itself_only_after_a_launch(make_napari_viewer_proxy, monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(batch_module.widgets, "_generate_message", lambda *args: messages.append(args))
    viewer = make_napari_viewer_proxy()
    widget = _create_launcher(viewer, tmp_path)
    viewer.window.add_dock_widget(widget, name="Batch Annotator")
    removed_widgets = []
    monkeypatch.setattr(viewer.window, "remove_dock_widget", removed_widgets.append)

    def launch():
        widget(skip_validate=True)
        # The removal is deferred to the event loop. Flush it.
        for _ in range(3):
            QtWidgets.QApplication.processEvents()

    # The batch does not open if all images have a result already.
    monkeypatch.setattr(batch_module, "image_folder_annotator", lambda *args, **kwargs: None)
    launch()
    assert removed_widgets == []
    assert len(messages) == 1
    assert messages[0][0] == "info"
    assert "All images have already been annotated" in messages[0][1]
    assert "Continue Annotation" in messages[0][1]

    _record_launches(monkeypatch)
    launch()
    assert removed_widgets == [widget]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_launcher_ignores_a_second_click(make_napari_viewer_proxy, monkeypatch, tmp_path):
    # The progress bars process the Qt events, so a click can arrive while the batch computes the embeddings.
    monkeypatch.setattr(batch_module.widgets, "_generate_message", lambda *args: None)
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

    monkeypatch.setattr(batch_module, "image_folder_annotator", launch)

    # The button works again if the batch does not open.
    widget(skip_validate=True)
    assert len(calls) == 1 and widget.run_button.isEnabled()
    widget(skip_validate=True)
    assert len(calls) == 2 and widget.run_button.isEnabled()
    with pytest.raises(ValueError, match="failed"):
        widget(skip_validate=True)
    assert len(calls) == 3 and widget.run_button.isEnabled()
