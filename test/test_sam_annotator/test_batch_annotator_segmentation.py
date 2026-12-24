import os
import platform
import tempfile

import pytest
import numpy as np
import imageio.v3 as imageio
from skimage.data import binary_blobs

from qtpy import QtWidgets

from micro_sam.v2.util import DEFAULT_MODEL
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam._test_util import check_layer_initialization
from micro_sam.sam_annotator._batch import _maximize_dock_vertically
from micro_sam.sam_annotator import batch_annotator, image_folder_annotator


def _create_images(tmpdir, n_images):
    image_paths = []
    for i in range(n_images):
        im_path = os.path.join(tmpdir, f"image-{i}.png")
        image_data = binary_blobs(512)
        imageio.imwrite(im_path, image_data)
        image_paths.append(im_path)
    return image_paths


def test_maximize_dock_uses_public_qt_parent(qtbot):
    from qtpy.QtCore import Qt

    class MainWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.resize_calls = []

        def resizeDocks(self, docks, sizes, orientation):
            self.resize_calls.append((docks, sizes, orientation))

    main_window = MainWindow()
    qtbot.addWidget(main_window)
    dock = QtWidgets.QDockWidget()
    annotator = QtWidgets.QWidget()
    dock.setWidget(annotator)
    main_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    _maximize_dock_vertically(annotator)
    QtWidgets.QApplication.processEvents()

    size_policy = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
    assert annotator.sizePolicy().verticalPolicy() == size_policy.Expanding
    assert main_window.resize_calls == [([dock], [main_window.height()], Qt.Vertical)]


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_navigation(make_napari_viewer_proxy, wait_for_job):
    """Go forward and back in a segmentation batch.

    Each step saves the current image and loads the next or the previous image.
    """
    n_images = 3
    model_type = DEFAULT_MODEL

    with tempfile.TemporaryDirectory() as tmpdir:
        image_paths = _create_images(tmpdir, n_images)
        output_folder = os.path.join(tmpdir, "segmentation_results")

        viewer = make_napari_viewer_proxy()
        viewer = batch_annotator(image_paths, output_folder, model_type=model_type, viewer=viewer, return_viewer=True)

        check_layer_initialization(viewer, (512, 512))
        state = AnnotatorState()
        next_image = state.widgets["batch_next"]
        previous_image = state.widgets["batch_previous"]

        # In a batch session the launcher owns the embedding settings, so the docked annotator's
        # embedding section is hidden (its wrapping group box is explicitly hidden).
        embedding_widget = AnnotatorState().annotator._embedding_widget
        frame = embedding_widget
        while frame is not None and not isinstance(frame, QtWidgets.QGroupBox):
            frame = frame.parentWidget()
        assert frame is not None and frame.isHidden()

        def _result_path(index):
            return os.path.join(output_folder, os.path.splitext(os.path.basename(image_paths[index]))[0] + ".tif")

        # Item 0: paint a segmentation and advance. The tool saves it and loads the next image.
        seg0 = np.full((512, 512), 1, dtype="uint32")
        viewer.layers["committed_objects"].data = seg0
        next_image()
        wait_for_job()
        assert os.path.exists(_result_path(0))
        np.testing.assert_array_equal(imageio.imread(_result_path(0)), seg0)
        # The freshly loaded item starts from a cleared committed layer.
        assert viewer.layers["committed_objects"].data.sum() == 0

        # Item 1: paint a distinct segmentation and advance.
        seg1 = np.full((512, 512), 5, dtype="uint32")
        viewer.layers["committed_objects"].data = seg1
        next_image()
        wait_for_job()
        assert os.path.exists(_result_path(1))
        np.testing.assert_array_equal(imageio.imread(_result_path(1)), seg1)

        # Go back from the empty item 2. The tool does not save it. It restores the result of item 1.
        previous_image()
        wait_for_job()
        assert not os.path.exists(_result_path(2))
        np.testing.assert_array_equal(viewer.layers["committed_objects"].data, seg1)

        # Change item 1. Then go back to item 0. The tool saves the change. It restores the result of item 0.
        seg1_changed = np.full((512, 512), 7, dtype="uint32")
        viewer.layers["committed_objects"].data = seg1_changed
        previous_image()
        wait_for_job()
        np.testing.assert_array_equal(imageio.imread(_result_path(1)), seg1_changed)
        np.testing.assert_array_equal(viewer.layers["committed_objects"].data, seg0)

        # At the first item, 'batch_previous' does nothing.
        previous_image()
        wait_for_job()
        np.testing.assert_array_equal(viewer.layers["committed_objects"].data, seg0)

        viewer.close()  # must close the viewer at the end of tests


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_lazy_embeddings(make_napari_viewer_proxy, wait_for_job):
    """The segmentation batch computes embeddings lazily per item (saved to a per-item zarr) and
    reuses the loaded model across items, rather than precomputing everything up front.
    """
    model_type = "hvit_t"
    n_images = 3

    with tempfile.TemporaryDirectory() as tmpdir:
        image_paths = _create_images(tmpdir, n_images)
        output_folder = os.path.join(tmpdir, "seg")
        embedding_folder = os.path.join(tmpdir, "emb")

        viewer = make_napari_viewer_proxy()
        viewer = batch_annotator(
            image_paths, output_folder, model_type=model_type,
            embedding_path=embedding_folder, viewer=viewer, return_viewer=True,
        )

        def _zarr(index):
            stem = os.path.splitext(os.path.basename(image_paths[index]))[0]
            return os.path.join(embedding_folder, stem + ".zarr")

        state = AnnotatorState()
        # Only the first item's embeddings are computed at launch (lazy), not the whole batch.
        assert os.path.exists(_zarr(0))
        assert not os.path.exists(_zarr(1))

        predictor = state.predictor
        assert predictor is not None

        # Advancing computes the next item's embeddings now, reusing the already-loaded model.
        viewer.layers["committed_objects"].data = np.ones((512, 512), dtype="uint32")
        state.widgets["batch_next"]()
        wait_for_job()
        assert os.path.exists(_zarr(1))
        assert state.predictor is predictor

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_image_folder_annotator(make_napari_viewer_proxy):
    """Integration test for `image_folder_annotator`.
    """
    n_images = 3
    model_type = DEFAULT_MODEL

    with tempfile.TemporaryDirectory() as tmpdir:
        _create_images(tmpdir, n_images)
        output_folder = os.path.join(tmpdir, "segmentation_results")

        viewer = make_napari_viewer_proxy()
        # test generating image embedding, then adding micro-sam dock widgets to the GUI
        viewer = image_folder_annotator(
            tmpdir,
            output_folder,
            pattern="*.png",
            model_type=model_type,
            viewer=viewer,
            return_viewer=True,
        )

        check_layer_initialization(viewer, (512, 512))
        viewer.close()  # must close the viewer at the end of tests


def test_load_batch_image_from_containers(tmp_path):
    from micro_sam._test_util import write_container
    from micro_sam.sam_annotator._batch import load_batch_image

    raw = binary_blobs(64).astype("uint8")
    path = str(tmp_path / "data.zarr")
    write_container(path, raw, raw)
    with pytest.raises(ValueError, match="2 arrays"):
        load_batch_image(path)
    image, ndim = load_batch_image(path, key="raw")
    np.testing.assert_array_equal(image, raw)
    assert ndim == 2


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_image_folder_annotator_with_containers(make_napari_viewer_proxy, tmp_path):
    """The images and initial segmentations are loaded from the image and label image of ome-zarr files."""
    from micro_sam._test_util import write_ome_zarr

    labels = (binary_blobs(512, rng=0)).astype("uint32")
    for i in range(2):
        write_ome_zarr(str(tmp_path / f"image-{i}.ome.zarr"), binary_blobs(512, rng=i).astype("uint8"), labels)

    viewer = image_folder_annotator(
        str(tmp_path), str(tmp_path / "segmentation_results"), pattern="*.ome.zarr",
        initial_segmentation_folder=str(tmp_path), initial_segmentation_pattern="*.ome.zarr",
        model_type=DEFAULT_MODEL, viewer=make_napari_viewer_proxy(), return_viewer=True,
    )
    assert viewer.layers["image"].data.shape == (512, 512)
    np.testing.assert_array_equal(viewer.layers["committed_objects"].data != 0, labels != 0)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_annotator_continue_or_restart(make_napari_viewer_proxy):
    """Existing outputs are completion markers when continuing and editable inputs when restarting."""
    with tempfile.TemporaryDirectory() as tmpdir:
        image_paths = _create_images(tmpdir, 3)
        output_folder = os.path.join(tmpdir, "segmentation_results")
        os.makedirs(output_folder)

        completed = np.full((512, 512), 7, dtype="uint32")
        imageio.imwrite(os.path.join(output_folder, "image-0.tif"), completed)

        # Continue mode skips the completed first image and starts at the first missing output.
        viewer = make_napari_viewer_proxy()
        viewer = batch_annotator(
            image_paths, output_folder, model_type=DEFAULT_MODEL,
            viewer=viewer, return_viewer=True, skip_segmented=True,
        )
        np.testing.assert_array_equal(viewer.layers["image"].data, imageio.imread(image_paths[1]))
        assert viewer.layers["committed_objects"].data.sum() == 0
        viewer.close()

        # Restart mode begins at image 0 and loads its saved segmentation for review or editing.
        viewer = make_napari_viewer_proxy()
        viewer = batch_annotator(
            image_paths, output_folder, model_type=DEFAULT_MODEL,
            viewer=viewer, return_viewer=True, skip_segmented=False,
        )
        np.testing.assert_array_equal(viewer.layers["image"].data, imageio.imread(image_paths[0]))
        np.testing.assert_array_equal(viewer.layers["committed_objects"].data, completed)
        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_annotator_all_images_done(make_napari_viewer_proxy, capsys):
    """A napari launch reports an exhausted batch to its caller instead of writing to the terminal."""
    with tempfile.TemporaryDirectory() as tmpdir:
        image_paths = _create_images(tmpdir, 2)
        output_folder = os.path.join(tmpdir, "segmentation_results")
        os.makedirs(output_folder)
        for image_path in image_paths:
            result_path = os.path.join(output_folder, os.path.splitext(os.path.basename(image_path))[0] + ".tif")
            imageio.imwrite(result_path, np.zeros((512, 512), dtype="uint32"))

        viewer = make_napari_viewer_proxy()
        result = batch_annotator(
            image_paths, output_folder, model_type=DEFAULT_MODEL,
            viewer=viewer, return_viewer=True, skip_segmented=True,
        )

        assert result is None
        assert capsys.readouterr().out == ""
        viewer.close()
