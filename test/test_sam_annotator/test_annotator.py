import os
import platform

import pytest
import numpy as np
from skimage.data import binary_blobs


from micro_sam.sam_annotator._tooltips import get_tooltip
from micro_sam._test_util import DEFAULT_TEST_MODEL, check_layer_initialization
from micro_sam.sam_annotator.annotator import annotator, Annotator
from micro_sam.v2.util import DEFAULT_MODEL, DEFAULT_TILE_SHAPE, DEFAULT_HALO


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize(
    "shape, ndim, options, expected_tile, expected_halo",
    [
        ((2048, 2048, 3), 2, [], DEFAULT_TILE_SHAPE, DEFAULT_HALO),
        ((3, 2048, 1024), 2, [], DEFAULT_TILE_SHAPE, DEFAULT_HALO),
        ((768, 768), 2, [], None, None),
        ((4, 128, 2048), 3, [], DEFAULT_TILE_SHAPE, DEFAULT_HALO),
        ((2048, 2048), 2, ["--tile_shape", "416", "416", "--overlap", "64", "64"], (416, 416), (64, 64)),
    ],
)
def test_cli_annotator_default_tiling(
    make_napari_viewer_proxy, monkeypatch, shape, ndim, options, expected_tile, expected_halo,
):
    """CLI startup must resolve tiling before computing embeddings and show the same settings."""
    from click.testing import CliRunner
    from micro_sam._cli import cli
    from micro_sam import util
    from micro_sam.sam_annotator._state import AnnotatorState
    import napari

    image = np.zeros(shape, dtype="uint8")
    viewer = make_napari_viewer_proxy()
    captured = {}
    monkeypatch.setattr(util, "load_image_data", lambda *args, **kwargs: image)
    monkeypatch.setattr(napari, "Viewer", lambda: viewer)
    monkeypatch.setattr(napari, "run", lambda: None)
    monkeypatch.setattr(AnnotatorState, "initialize_predictor", lambda self, image, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Annotator, "_update_image", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli, ["annotator", "segmentation", "-i", "image.tif", "--ndim", str(ndim), *options])
    assert result.exit_code == 0, result.output or repr(result.exception)
    assert captured["tile_shape"] == expected_tile
    assert captured["halo"] == expected_halo
    widget = AnnotatorState().widgets["embeddings"]
    assert widget.tiling == ("no" if expected_tile is None else "yes")
    if expected_tile is not None:
        assert (widget.tile_x, widget.tile_y) == expected_tile
        assert (widget.halo_x, widget.halo_y) == expected_halo
    viewer.close()


def _run_annotator_cli(make_napari_viewer_proxy, monkeypatch, tool, image, options=()):
    """Invoke one of the 'micro_sam annotator' commands and capture how it computed the embeddings.

    Returns the kwargs passed to 'initialize_predictor' and the embedding widget the tool synced,
    so a test can check that the tool computed the embeddings with the settings it displays.
    """
    from click.testing import CliRunner
    from micro_sam._cli import cli
    from micro_sam import util
    from micro_sam.sam_annotator._state import AnnotatorState
    from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking
    from micro_sam.sam_annotator.object_classifier import ObjectClassifier
    from micro_sam.sam_annotator.pixel_classifier import PixelClassifier
    import napari

    viewer = make_napari_viewer_proxy()
    captured = {}
    monkeypatch.setattr(util, "load_image_data", lambda *args, **kwargs: image)
    monkeypatch.setattr(napari, "Viewer", lambda: viewer)
    monkeypatch.setattr(napari, "run", lambda: None)
    monkeypatch.setattr(AnnotatorState, "initialize_predictor", lambda self, image, **kwargs: captured.update(kwargs))
    for annotator_class in (Annotator, AnnotatorTracking, ObjectClassifier, PixelClassifier):
        monkeypatch.setattr(annotator_class, "_update_image", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli, ["annotator", tool, "-i", "image.tif", *options])
    assert result.exit_code == 0, result.output or repr(result.exception)
    return captured, AnnotatorState().widgets["embeddings"], viewer


# The tracking annotator is always 3d, the other tools take the dimensionality from the CLI.
@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize(
    "tool, options",
    [
        ("segmentation", ["--ndim", "2"]),
        ("pixel-classification", ["--ndim", "2"]),
        ("object-classification", ["--ndim", "2"]),
        ("tracking", []),
    ],
)
def test_cli_default_tiling_is_the_same_for_all_tools(make_napari_viewer_proxy, monkeypatch, tool, options):
    """Every annotator must compute the embeddings with the same default tiling for a large image."""
    image = np.zeros((2, 2048, 2048) if tool == "tracking" else (2048, 2048), dtype="uint8")
    captured, widget, viewer = _run_annotator_cli(make_napari_viewer_proxy, monkeypatch, tool, image, options)

    assert captured["tile_shape"] == DEFAULT_TILE_SHAPE
    assert captured["halo"] == DEFAULT_HALO
    # The tool must also show the settings it used, so the GUI does not claim a different tiling.
    assert widget.tiling == "yes"
    assert (widget.tile_x, widget.tile_y) == DEFAULT_TILE_SHAPE
    assert (widget.halo_x, widget.halo_y) == DEFAULT_HALO
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
@pytest.mark.parametrize(
    "tool, options",
    [
        ("segmentation", ["--ndim", "2"]),
        ("pixel-classification", ["--ndim", "2"]),
        ("object-classification", ["--ndim", "2"]),
    ],
)
def test_cli_reuses_cached_embeddings(make_napari_viewer_proxy, monkeypatch, tmp_path, tool, options):
    """Passing an embedding path must reuse the cache instead of recomputing it with another tiling."""
    from types import SimpleNamespace
    from micro_sam.util import _open_embeddings, _write_embedding_signature

    image = np.zeros((2048, 2048), dtype="uint8")
    predictor = SimpleNamespace(model_type="hvit_t_cells", model_name="hvit_t_cells", _hash=None, device="cpu")

    # Embeddings computed earlier (e.g. by another tool) with a tiling that is not the default.
    embedding_path = str(tmp_path / "embeddings.zarr")
    f = _open_embeddings(embedding_path, mode="a")
    _write_embedding_signature(f, image, predictor, (420, 420), (64, 64), input_size=None, original_size=None)
    getattr(f, "file", f).close()

    captured, widget, viewer = _run_annotator_cli(
        make_napari_viewer_proxy, monkeypatch, tool, image, [*options, "-e", embedding_path],
    )
    assert captured["save_path"] == embedding_path
    assert captured["tile_shape"] == (420, 420)
    assert captured["halo"] == (64, 64)
    assert (widget.tile_x, widget.tile_y) == (420, 420)
    assert (widget.halo_x, widget.halo_y) == (64, 64)
    viewer.close()


def test_progress_bar_initial_description(monkeypatch):
    """A progress description supplied at creation is visible before the backend reports a total."""
    from micro_sam.sam_annotator import _widgets

    captured = {}

    class FakeProgress:
        def update(self, value):
            pass

        def set_description(self, description):
            pass

        def close(self):
            pass

        def reset(self):
            pass

    def fake_progress(**kwargs):
        captured["kwargs"] = kwargs
        return FakeProgress()

    monkeypatch.setattr(_widgets, "progress", fake_progress)
    _widgets._create_pbar_for_threadworker("Preparing image embeddings")
    assert captured["kwargs"] == {"desc": "Preparing image embeddings", "total": 1}


class TestLoadBatchImage:
    """Every batch tool loads its images with 'load_batch_image', which prepares them like the annotator."""

    @pytest.mark.parametrize("shape, ndim, expected_shape, expected_ndim", [
        ((64, 64), None, (64, 64), 2),
        ((64, 64, 3), None, (64, 64, 3), 2),
        ((64, 64, 2), None, (64, 64, 3), 2),
        ((1, 64, 64), None, (64, 64), 2),
        ((5, 64, 64), None, (5, 64, 64), 3),
        ((5, 64, 64, 3), None, (5, 64, 64, 3), 3),
        ((3, 64, 64), 2, (64, 64, 3), 2),
        ((1, 64, 64), 3, (1, 64, 64), 3),
    ])
    def test_shapes(self, shape, ndim, expected_shape, expected_ndim):
        from micro_sam.sam_annotator._batch import load_batch_image
        image, detected_ndim = load_batch_image(np.zeros(shape, dtype="uint8"), ndim=ndim)
        assert image.shape == expected_shape
        assert detected_ndim == expected_ndim

    def test_file_matches_array(self, tmp_path):
        import imageio.v3 as imageio
        from micro_sam.sam_annotator._batch import load_batch_image
        data = np.random.randint(0, 255, size=(1, 32, 32), dtype="uint8")
        path = str(tmp_path / "image.tif")
        imageio.imwrite(path, data)
        from_file, ndim_file = load_batch_image(path)
        from_array, ndim_array = load_batch_image(data)
        assert ndim_file == ndim_array == 2
        np.testing.assert_array_equal(from_file, from_array)

    def test_unsupported_shape(self):
        from micro_sam.sam_annotator._batch import load_batch_image
        with pytest.raises(ValueError):
            load_batch_image(np.zeros((4, 5, 64, 64), dtype="uint8"))


class TestAnnotatorApiNdimOverride:
    """The annotator() API / CLI threads the ndim override into normalization (no GUI needed: these
    raise at the first line, before any model compute)."""

    def test_forcing_3d_on_2d_image_raises(self):
        with pytest.raises(ValueError, match="3D volume"):
            annotator(np.zeros((64, 64), dtype="uint8"), ndim=3)

    def test_invalid_ndim_raises(self):
        with pytest.raises(ValueError, match="Invalid ndim override"):
            annotator(np.zeros((64, 64), dtype="uint8"), ndim=5)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
class TestAnnotatorClass:
    """Test the unified Annotator class."""

    def test_annotator_2d(self, make_napari_viewer_proxy):
        image = binary_blobs(512)
        model_type = DEFAULT_TEST_MODEL

        viewer = make_napari_viewer_proxy()
        # test generating image embedding, then adding micro-sam dock widgets to the GUI
        viewer = annotator(image, model_type=model_type, viewer=viewer, return_viewer=True)

        check_layer_initialization(viewer, image.shape)
        viewer.close()  # must close the viewer at the end of tests

    def test_widget_no_image_defaults_to_2d(self, make_napari_viewer_proxy):
        # Reproduces opening the plugin from the napari Plugins menu with no image loaded.
        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer)
        assert widget._ndim == 2
        assert "scribble_prompts" not in viewer.layers
        assert viewer.layers["prompts"].ndim == 2
        assert viewer.layers["prompts"].current_properties["label"][0] == "positive"
        viewer.layers["prompts"].mode = "add_polyline"
        toggle_binding = next(callback for key, callback in viewer.layers["prompts"].keymap.items() if str(key) == "T")
        toggle_binding(viewer.layers["prompts"])
        assert widget._prompt_widget[0].value == "negative"
        assert viewer.layers["point_prompts"].current_properties["label"][0] == "negative"
        assert viewer.layers["prompts"].current_properties["label"][0] == "negative"
        assert viewer.layers["prompts"].current_edge_color == "red"
        toggle_binding(viewer.layers["prompts"])
        assert widget._prompt_widget[0].value == "positive"
        widget._prompt_widget[0].value = "negative"
        assert viewer.layers["point_prompts"].current_properties["label"][0] == "negative"
        assert viewer.layers["prompts"].current_properties["label"][0] == "negative"
        assert viewer.layers["prompts"].current_edge_color == "red"
        viewer.layers["prompts"].add_rectangles(np.array([[0, 0], [8, 8]]))
        viewer.layers["prompts"].add_paths(np.array([[1, 1], [7, 7]]))
        np.testing.assert_array_equal(viewer.layers["prompts"].properties["label"], ["positive", "negative"])
        # Selecting a scribble means working in the shape layer, so the menu relabels it.
        viewer.layers.selection.active = viewer.layers["prompts"]
        viewer.layers["prompts"].selected_data = {1}
        widget._prompt_widget[0].value = "positive"
        np.testing.assert_array_equal(viewer.layers["prompts"].properties["label"], ["positive", "positive"])

        # From the point layer the same menu change leaves the scribble alone.
        viewer.layers["prompts"].selected_data = {1}
        viewer.layers.selection.active = viewer.layers["point_prompts"]
        widget._prompt_widget[0].value = "negative"
        np.testing.assert_array_equal(viewer.layers["prompts"].properties["label"], ["positive", "positive"])
        assert viewer.layers["point_prompts"].current_properties["label"][0] == "negative"
        viewer.close()

    def test_tracking_point_layer_toggle_leaves_a_drawn_scribble_alone(self, make_napari_viewer_proxy):
        """The tracking annotator shares the rule: the toggle only relabels the layer in use."""
        from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking

        viewer = make_napari_viewer_proxy()
        viewer.add_image(np.stack(4 * [binary_blobs(64)]), name="timeseries")
        AnnotatorTracking(viewer)
        shapes, points = viewer.layers["prompts"], viewer.layers["point_prompts"]

        shapes.mode = "add_path"
        shapes.add_paths(np.array([[0.0, 1.0, 1.0], [0.0, 7.0, 7.0]]))
        assert shapes.properties["label"][0] == "positive"

        toggle = next(cb for key, cb in points.keymap.items() if str(key) == "T")
        toggle(points)

        assert points.current_properties["label"][0] == "negative"
        np.testing.assert_array_equal(shapes.properties["label"], ["positive"])
        viewer.close()

    def test_widget_detects_ndim_from_loaded_image(self, make_napari_viewer_proxy):
        # When an image is loaded before opening the widget, ndim is detected from it.
        viewer = make_napari_viewer_proxy()
        viewer.add_image(np.stack(4 * [binary_blobs(128)]), name="volume")
        widget = Annotator(viewer)
        assert widget._ndim == 3
        viewer.close()

    def test_widget_rebuilds_when_3d_image_loaded_after_open(self, make_napari_viewer_proxy):
        # Open the widget without an image (defaults to 2D), then load a 3D image.
        # Selecting it as input rebuilds the annotator for 3D.
        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer)
        assert widget._ndim == 2

        viewer.add_image(np.stack(4 * [binary_blobs(128)]), name="volume")
        widget._embedding_widget.image_selection.reset_choices()
        assert widget._ndim == 3
        # The prompt layers must be recreated with the new dimensionality.
        assert viewer.layers["point_prompts"].ndim == 3
        assert viewer.layers["prompts"].ndim == 3
        viewer.close()

    def test_annotator_3d(self, make_napari_viewer_proxy):
        image = np.stack(2 * [binary_blobs(512)])
        model_type = DEFAULT_TEST_MODEL

        viewer = make_napari_viewer_proxy()
        # test generating image embedding, then adding micro-sam dock widgets to the GUI
        viewer = annotator(image, model_type=model_type, viewer=viewer, return_viewer=True)

        check_layer_initialization(viewer, image.shape)
        viewer.close()  # must close the viewer at the end of tests

    def test_tiling_defaults_and_not_force_enabled(self, make_napari_viewer_proxy):
        # Regression for the tiling-criterion bugs: the embedding widget uses the centralized tiling
        # defaults, a small image (below the threshold) is not auto-tiled, and syncing the widget
        # after an embedding compute must not force the tiling dropdown to "yes".
        from micro_sam.sam_annotator._state import AnnotatorState
        from micro_sam.v2.util import DEFAULT_TILE_SHAPE, DEFAULT_HALO

        viewer = make_napari_viewer_proxy()
        viewer.add_image(binary_blobs(256), name="image")
        widget = Annotator(viewer)
        ew = widget._embedding_widget
        ew.image_selection.reset_choices()

        # Centralized defaults are used, and a 256x256 image is below the tiling threshold.
        assert (ew.tile_x, ew.tile_y) == DEFAULT_TILE_SHAPE
        assert (ew.halo_x, ew.halo_y) == DEFAULT_HALO
        assert ew.tiling == "no"

        # Syncing after a compute with tiling off must keep tiling off (used to be forced to "yes").
        # '_validate_model_type_and_custom_weights' sets 'model_type', as the first step of '__call__'.
        ew._validate_model_type_and_custom_weights()
        state = AnnotatorState()
        ew._update_model(state, ew.model_type, ew.custom_weights)
        assert ew.tiling == "no"
        assert ew.tiling_dropdown.currentText() == "no"

        # When the user enabled tiling, the choice and the values used must be retained across a sync.
        ew.tiling_dropdown.setCurrentText("yes")
        ew.tile_x_param.setValue(640)
        ew._update_model(state, ew.model_type, ew.custom_weights)
        assert ew.tiling_dropdown.currentText() == "yes"
        assert ew.tile_x == 640

        viewer.close()

    def test_sam2_model_sizes(self, qapp):
        from micro_sam.sam_annotator._widgets import ClassificationEmbeddingWidget, EmbeddingWidget

        # Only the classification tools offer the base size, which has no segmentation decoder.
        for widget, sizes in (
            (EmbeddingWidget(), ["tiny", "small", "large"]),
            (EmbeddingWidget(is_timeseries=True), ["tiny", "small", "large"]),
            (ClassificationEmbeddingWidget(), ["tiny", "small", "base", "large"]),
        ):
            for family, expected in (
                ("Natural Images", sizes), ("Microscopy", sizes),
                ("Mitochondria (EM)", ["small"]), ("Nuclei (EM)", ["small"]),
            ):
                widget.model_family_dropdown.setCurrentText(family)
                dropdown = widget.model_size_dropdown
                assert [dropdown.itemText(i) for i in range(dropdown.count())] == expected

        widget.set_model_family_size("Microscopy", "base")
        assert widget.model_type == "hvit_b_cells"

    def test_reset_inputs_keeps_optional_paths_unset(self, qapp):
        """Clearing inputs restores safe defaults without creating a blank custom checkpoint path."""
        from micro_sam.sam_annotator._widgets import EmbeddingWidget

        ew = EmbeddingWidget(ndim_choice=True)

        # Optional paths start unset, and whitespace entered in a path field is unset as well.
        assert ew.custom_weights is None
        assert ew.custom_weights_param.text() == ""
        ew.custom_weights_param.setText(" ")
        assert ew.custom_weights is None

        # Batching starts at the value the VRAM table recommends for the default model and device,
        # which is one without a GPU. Read from the table rather than from the widget's own helper,
        # which would agree with it trivially.
        from micro_sam.util import _get_default_device
        from micro_sam.v2.util import recommend_batch_size

        device = _get_default_device() if ew.device == "auto" else ew.device
        recommended = recommend_batch_size(ew.model_type, device)
        assert ew.batch_size == recommended
        assert ew.batch_size_param.value() == recommended

        # Reproduce the input reset used when a different image layer is selected.
        ew.custom_weights_param.setText("/tmp/custom-weights.pt")
        ew.batch_size_param.setValue(recommended + 1)
        assert ew.custom_weights == "/tmp/custom-weights.pt"
        assert ew.batch_size == recommended + 1
        ew._reset_inputs_to_defaults()
        assert ew.custom_weights is None
        assert ew.custom_weights_param.text() == ""
        assert ew.batch_size == recommended
        assert ew.batch_size_param.value() == recommended

    @pytest.mark.parametrize("ndim", [2, 3])
    def test_batched_checkbox_shown_when_tiled(self, make_napari_viewer_proxy, ndim):
        # Batched prompting works with tiling, so the 'Batched' checkbox stays shown and checked.
        from micro_sam.sam_annotator._state import AnnotatorState

        image = binary_blobs(256) if ndim == 2 else np.stack(4 * [binary_blobs(256)])
        shape = (256, 256) if ndim == 2 else (4, 256, 256)

        viewer = make_napari_viewer_proxy()
        viewer.add_image(image, name="image")
        widget = Annotator(viewer)
        assert widget._ndim == ndim
        interactive = widget._widgets["interactive"]

        interactive.batched_checkbox.setChecked(True)
        AnnotatorState().image_embeddings = {"input_size": None, "original_size": shape, "features": None}
        interactive._update_batched_visibility()
        assert not interactive.batched_checkbox.isHidden()
        assert interactive.batched

        viewer.close()

    @pytest.mark.parametrize("ndim", [2, 3])
    def test_batched_checkbox_disabled_with_scribbles(self, make_napari_viewer_proxy, ndim):
        """Batched mode is unavailable exactly while the prompt layer contains a scribble."""
        from micro_sam.sam_annotator._state import AnnotatorState

        image = binary_blobs(256) if ndim == 2 else np.stack(4 * [binary_blobs(256)])
        shape = (256, 256) if ndim == 2 else (4, 256, 256)
        scribble = (
            np.array([[1, 1], [7, 7]])
            if ndim == 2 else np.array([[1, 1, 1], [1, 7, 7]])
        )

        viewer = make_napari_viewer_proxy()
        viewer.add_image(image, name="image")
        widget = Annotator(viewer)
        interactive = widget._widgets["interactive"]
        prompt_layer = viewer.layers["prompts"]

        # Start in the normal, non-tiled state and enable batched mode.
        AnnotatorState().image_embeddings = {
            "input_size": (256, 256), "original_size": shape, "features": None,
        }
        interactive._update_batched_visibility()
        assert interactive.batched_checkbox.isEnabled()
        normal_tooltip = interactive.batched_checkbox.toolTip()
        interactive.batched_checkbox.setChecked(True)

        # Adding a scribble immediately resets and disables batched mode.
        prompt_layer.add_paths(scribble)
        assert not interactive.batched_checkbox.isChecked()
        assert not interactive.batched_checkbox.isEnabled()
        assert not interactive.batched
        assert interactive.batched_checkbox.toolTip() == get_tooltip("unified_segment", "batched_scribble_disabled")
        if ndim == 3:
            assert not interactive._segment_widget.batched

        # Removing the last scribble restores normal batched availability.
        prompt_layer.selected_data = {0}
        prompt_layer.remove_selected()
        assert interactive.batched_checkbox.isEnabled()
        assert interactive.batched_checkbox.toolTip() == normal_tooltip

        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
class TestNdimOverride:
    """Multi-channel handling via the 'image dimensions' (ndim) override dropdown."""

    def test_dropdown_only_in_segmentation_annotator(self, make_napari_viewer_proxy):
        from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking

        viewer = make_napari_viewer_proxy()
        seg = Annotator(viewer)
        assert seg._embedding_widget.ndim_choice is True
        assert hasattr(seg._embedding_widget, "image_ndim_dropdown")
        viewer.close()

        viewer = make_napari_viewer_proxy()
        track = AnnotatorTracking(viewer)
        assert track._embedding_widget.ndim_choice is False
        assert not hasattr(track._embedding_widget, "image_ndim_dropdown")
        viewer.close()

    def test_channels_first_forced_2d(self, make_napari_viewer_proxy):
        # A channels-first (C, H, W) array is auto-detected as a volume. Forcing '2d' reads it as a
        # 2d multi-channel image (mapped to RGB) and rebuilds the annotator for 2d.
        viewer = make_napari_viewer_proxy()
        viewer.add_image(np.zeros((4, 64, 64), dtype="uint8"), name="image")
        widget = Annotator(viewer)
        assert widget._ndim == 3  # auto: channels-first -> volume

        widget._embedding_widget.image_ndim_dropdown.setCurrentText("2d")
        assert widget._ndim == 2
        assert viewer.layers["image"].rgb is True
        assert tuple(viewer.layers["image"].data.shape) == (64, 64, 3)
        assert viewer.layers["point_prompts"].ndim == 2
        assert viewer.layers["prompts"].ndim == 2
        viewer.close()

    def test_channels_last_two_channel_auto(self, make_napari_viewer_proxy):
        # A channels-last 2-channel image is auto-detected as 2d and padded to RGB.
        viewer = make_napari_viewer_proxy()
        viewer.add_image(np.zeros((64, 64, 2), dtype="uint8"), name="image")
        widget = Annotator(viewer)
        assert widget._ndim == 2
        assert viewer.layers["image"].rgb is True
        assert tuple(viewer.layers["image"].data.shape) == (64, 64, 3)
        viewer.close()

    def test_ndim_override_round_trip_re_derives_from_original(self, make_napari_viewer_proxy):
        # (3, 64, 64): auto -> 3-slice volume; force '2d' -> RGB; force '3d' -> back to the original
        # 3-slice volume (re-derived from the stored original, not the reduced RGB layer).
        viewer = make_napari_viewer_proxy()
        viewer.add_image(np.zeros((3, 64, 64), dtype="uint8"), name="image")
        widget = Annotator(viewer)
        assert widget._ndim == 3

        widget._embedding_widget.image_ndim_dropdown.setCurrentText("2d")
        assert widget._ndim == 2
        assert tuple(viewer.layers["image"].data.shape) == (64, 64, 3)
        assert viewer.layers["image"].rgb is True

        widget._embedding_widget.image_ndim_dropdown.setCurrentText("3d")
        assert widget._ndim == 3
        assert tuple(viewer.layers["image"].data.shape) == (3, 64, 64)
        assert viewer.layers["image"].rgb is False
        viewer.close()

    def test_force_3d_on_2d_image_warns_and_reverts_to_auto(self, make_napari_viewer_proxy, monkeypatch):
        # Forcing '3d' on a genuinely 2D image is invalid: a modal warning is shown and the dropdown
        # reverts to 'auto' (the image stays 2D). The modal is patched so it does not block the test.
        from qtpy import QtWidgets

        calls = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: calls.append(a)))

        viewer = make_napari_viewer_proxy()
        viewer.add_image(np.zeros((64, 64), dtype="uint8"), name="image")
        widget = Annotator(viewer)
        assert widget._ndim == 2

        widget._embedding_widget.image_ndim_dropdown.setCurrentText("3d")
        assert len(calls) == 1  # a warning dialog was shown
        assert widget._embedding_widget.image_ndim_dropdown.currentText() == "auto"  # reverted
        assert widget._embedding_widget._ndim_override() is None
        assert widget._ndim == 2  # image is still 2D
        viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
class TestCommitLayerSelection:
    """The commit layer follows the last segmentation (interactive or automatic)."""

    def test_commit_layer_follows_last_segmentation(self, make_napari_viewer_proxy, monkeypatch):
        from micro_sam.sam_annotator import _widgets
        monkeypatch.setattr(_widgets, "_segment_object_2d", lambda viewer, batched=False: None)

        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=2)
        commit = widget._widgets["commit"]
        assert commit.layer.value == "current_object"

        widget._widgets["autosegment"].segmentation_finished.emit()
        assert commit.layer.value == "auto_segmentation"

        widget._widgets["interactive"].segment()
        assert commit.layer.value == "current_object"
        viewer.close()

    def test_commit_layer_selection_after_rebuild(self, make_napari_viewer_proxy):
        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=2)
        widget._rebuild_for_ndim(3)

        commit = widget._widgets["commit"]
        assert commit.layer.value == "current_object"
        widget._widgets["autosegment"].segmentation_finished.emit()
        assert commit.layer.value == "auto_segmentation"
        widget._widgets["interactive"].segment_requested.emit()
        assert commit.layer.value == "current_object"
        viewer.close()

    def test_image_change_resets_commit_layer(self, make_napari_viewer_proxy):
        from micro_sam.sam_annotator._state import AnnotatorState

        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=2)
        commit = widget._widgets["commit"]
        commit.layer.value = "auto_segmentation"

        state = AnnotatorState()
        state.image_shape = (64, 64)
        state.image_scale = (1.0, 1.0)
        widget._update_image()
        assert commit.layer.value == "current_object"
        viewer.close()

    def test_failed_autosegmentation_keeps_commit_layer(self, make_napari_viewer_proxy, monkeypatch):
        from micro_sam.sam_annotator import _widgets
        monkeypatch.setattr(_widgets, "_generate_message", lambda kind, msg: None)

        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=2)
        autoseg = widget._widgets["autosegment"]
        autoseg.with_decoder = False  # The run stops before segmentation.
        autoseg()
        assert widget._widgets["commit"].layer.value == "current_object"
        viewer.close()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_commit_keeps_edits_outside_the_segmented_slices(make_napari_viewer_proxy, wait_for_job):
    """Manual edits are committed in all slices, not only in the slices that were segmented (issue #995)."""
    from micro_sam.sam_annotator._state import AnnotatorState

    volume = np.zeros((8, 256, 256), dtype="float32")
    volume[:, 48:88, 48:88] = 1.0
    viewer = annotator(
        volume, model_type=DEFAULT_TEST_MODEL, viewer=make_napari_viewer_proxy(), device="cpu", ndim=3,
        return_viewer=True,
    )
    widgets = AnnotatorState().widgets
    interactive = widgets["interactive"]
    interactive.apply_to_volume_checkbox.setChecked(True)
    interactive.full_z_range_checkbox.setChecked(False)
    interactive.z_range_slider.setValue((2, 4))
    viewer.layers["point_prompts"].data = np.array([[3.0, 68.0, 68.0]])
    viewer.layers["point_prompts"].properties = {"label": np.array(["positive"], dtype=object)}
    interactive.segment()
    wait_for_job()

    layer = viewer.layers["current_object"]
    assert np.unique(np.nonzero(layer.data)[0]).tolist() == [2, 3, 4]

    # Extend the object inside and outside the segmented slices, and erase a part of it.
    object_id = int(layer.data.max())
    layer.paint((3, 150, 150), object_id)
    layer.paint((6, 150, 150), object_id)
    layer.paint((3, 68, 68), 0)
    edited = layer.data != 0
    assert edited[6].any() and not edited[3, 68, 68]

    widgets["commit"](viewer)
    np.testing.assert_array_equal(viewer.layers["committed_objects"].data != 0, edited)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
class TestZTilingControls:
    """The tools have no Z block controls. A stored decoder prediction belongs to one Z blocking of the decoder."""

    @pytest.mark.parametrize("ndim", [2, 3])
    def test_no_z_block_controls(self, make_napari_viewer_proxy, ndim):
        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=ndim)
        autoseg = widget._widgets["autosegment"]
        assert autoseg.volumetric is (ndim == 3)
        for tool in (widget._embedding_widget, autoseg):
            assert not hasattr(tool, "tile_z_param") and not hasattr(tool, "halo_z_param")
        viewer.close()


@pytest.mark.usefixtures("run_jobs_inline")
class TestAutoSegVolumeDispatch:
    """'Apply to volume' decides the run dimensionality of automatic segmentation on a 3d volume:
    off -> only the current slice (2d); on -> the whole volume (3d), segmented slice by slice.
    This is what makes the state caching happen per-slice, on demand."""

    def _dispatch(self, monkeypatch, *, apply_to_volume, current_slice=2):
        from types import SimpleNamespace
        from micro_sam.sam_annotator import _widgets
        from micro_sam.sam_annotator._widgets import AutoSegmentWidget

        volume = np.zeros((5, 16, 16), dtype="float32")
        auto_layer = SimpleNamespace(data=np.zeros((5, 16, 16), dtype="uint32"), refresh=lambda: None)
        viewer = SimpleNamespace(
            layers={
                "image": SimpleNamespace(data=volume, world_to_data=lambda point: point),
                "auto_segmentation": auto_layer,
            },
            dims=SimpleNamespace(point=(current_slice, 0, 0)),
        )

        calls = {}
        progress_events = []

        def fake_run(state, raw, ndim, z, settings, pbar_init=None, pbar_update=None):
            calls.update(raw_shape=tuple(raw.shape), ndim=ndim, z=z)
            for total, description in [(2, "Predict"), (1, "Segment")]:
                pbar_init(total, description)
                pbar_update(total)
            return np.zeros(raw.shape if ndim == 3 else raw.shape[-2:], dtype="uint32")

        # Duck-typed stand-in so we exercise the '__call__' dispatch without instantiating a QWidget.
        widget = SimpleNamespace(
            _viewer=viewer, mode="sparse", volumetric=True, apply_to_volume=apply_to_volume,
            with_decoder=True, _is_tracking=False, _run_ais=fake_run,
            _run_settings=lambda: {"mode": "sparse"},
            segmentation_finished=SimpleNamespace(emit=lambda: calls.update(finished=True)),
        )
        widget._show_segmentation = lambda seg, z: AutoSegmentWidget._show_segmentation(widget, seg, z)

        def fake_pbar(*args):
            signal = lambda name: SimpleNamespace(emit=lambda *args: progress_events.append((name, args)))  # noqa
            signals = SimpleNamespace(
                pbar_total=signal("total"), pbar_description=signal("description"),
                pbar_update=signal("update"), pbar_stop=signal("stop"), pbar_reset=signal("reset"),
            )
            return SimpleNamespace(), signals

        monkeypatch.setattr(
            _widgets, "AnnotatorState",
            lambda: SimpleNamespace(
                get_image_name=lambda v: "image", decoder=SimpleNamespace(), image_embeddings=None, job=None,
            ),
        )
        monkeypatch.setattr(_widgets, "_validate_layers", lambda *a, **k: False)
        monkeypatch.setattr(_widgets, "_validate_embeddings", lambda *a, **k: False)
        monkeypatch.setattr(_widgets, "_select_layer", lambda *a, **k: None)
        monkeypatch.setattr(_widgets, "_create_pbar_for_threadworker", fake_pbar)

        AutoSegmentWidget.__call__(widget)
        assert calls.pop("finished") is True
        assert [event for event in progress_events if event[0] != "description"] == [
            ("reset", ()), ("total", (2,)), ("update", (2,)),
            ("reset", ()), ("total", (1,)), ("update", (1,)), ("stop", ()),
        ]
        return calls

    def test_apply_to_volume_off_runs_current_slice_only(self, monkeypatch):
        calls = self._dispatch(monkeypatch, apply_to_volume=False, current_slice=2)
        assert calls["ndim"] == 2  # a single 2d slice, not the whole volume
        assert calls["z"] == 2  # the currently viewed slice
        # The run gets the volume, because the prediction of a slice uses the preprocessing of the volume.
        assert calls["raw_shape"] == (5, 16, 16)

    def test_apply_to_volume_on_runs_whole_volume(self, monkeypatch):
        calls = self._dispatch(monkeypatch, apply_to_volume=True)
        assert calls["ndim"] == 3  # the whole volume, segmented slice by slice
        assert calls["z"] is None
        assert calls["raw_shape"] == (5, 16, 16)


class _Decoder:
    model_type = "hvit_t"

    def parameters(self):
        from types import SimpleNamespace
        yield SimpleNamespace(device="cpu")


def _autoseg_widget_stand_in():
    """A stand-in for the automatic segmentation widget, with the prediction cache of the widget."""
    from types import MethodType, SimpleNamespace
    from micro_sam.sam_annotator._widgets import AutoSegmentWidget

    widget = SimpleNamespace(volumetric=False, _prediction=None, _prediction_key=None)
    widget._get_prediction = MethodType(AutoSegmentWidget._get_prediction, widget)
    widget._postprocess = MethodType(AutoSegmentWidget._postprocess, widget)
    return widget


class TestAutoSegStatePersistence:
    """A volume, a time series and a tiled image keep their decoder predictions in a Zarr.
    'AnnotatorState.decoder_prediction_path' selects it. The prediction of an image without tiling stays in memory,
    unless the user caches the state in the Zarr of the embeddings."""

    def test_prediction_store_selection_and_reset(self, tmp_path):
        from micro_sam.sam_annotator._state import AnnotatorState

        state = AnnotatorState()
        # Embeddings in a Zarr of the user: it holds the predictions only with the cache option.
        state.embedding_path = user_path = str(tmp_path / "embeddings.zarr")
        assert state.decoder_prediction_path(cache=True, on_disk=False) == user_path
        assert state.decoder_prediction_path(cache=False, on_disk=False) is None
        temporary_path = state.decoder_prediction_path(cache=False, on_disk=True)
        assert temporary_path not in (None, user_path)
        assert state.decoder_prediction_path(cache=False, on_disk=True) == temporary_path

        # Embeddings in the temporary Zarr of the tool: it also holds the predictions.
        state.embedding_path = state.embedding_tmpdir = str(tmp_path / "temporary_embeddings.zarr")
        assert state.decoder_prediction_path(cache=False, on_disk=True) == state.embedding_path

        os.makedirs(temporary_path)
        state.reset_state()
        assert not os.path.exists(temporary_path)
        assert state.prediction_tmpdir is None

    @pytest.mark.parametrize("on_disk", [False, True])
    def test_a_parameter_change_runs_no_model(self, monkeypatch, tmp_path, on_disk):
        from types import SimpleNamespace
        from micro_sam.sam_annotator._widgets import AutoSegmentWidget

        passes = []

        def encode_and_decode(predictor, decoder, input_, ndim, prediction=None, **kwargs):
            passes.append(ndim)
            if prediction is None:
                prediction = np.zeros((5, *input_.shape), dtype="float32")
            # The foreground of one square object. The distances are zero, so no flow particle moves.
            prediction[0, 4:12, 4:12] = 1.0
            return prediction

        monkeypatch.setattr("micro_sam.v2.batched_inference.encode_and_decode", encode_and_decode)

        state = SimpleNamespace(
            predictor=SimpleNamespace(model_name="hvit_t_cells"), decoder=_Decoder(), inference_devices=None,
            data_signature="image",
        )
        widget = _autoseg_widget_stand_in()
        # A tiled image keeps its prediction in a Zarr, an image without tiling in memory.
        settings = {
            "mode": "sparse", "norm_bounds": None, "save_path": str(tmp_path / "predictions.zarr") if on_disk else None,
            "tile_shape": (8, 8) if on_disk else None, "halo": (2, 2) if on_disk else None,
        }
        raw = np.zeros((16, 16), dtype="uint8")
        results = [
            AutoSegmentWidget._run_ais(
                widget, state, raw, ndim=2, z=None,
                settings={**settings, "postproc": {"min_size": min_size, "density_threshold": 0.5}},
            )
            for min_size in (0, 10, 1000)
        ]

        assert passes == [2]
        assert [int(result.max()) for result in results] == [1, 1, 0]  # The size filter removes the object.


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
class TestAutoSegDefaultMode:
    """The default automatic-segmentation mode reflects the default model's decoder availability."""

    def test_autoseg_default_for_decoder_model(self, make_napari_viewer_proxy):
        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=2)
        autoseg = widget._widgets["autosegment"]
        assert autoseg.with_decoder is True
        assert autoseg.mode == "sparse"
        assert autoseg.mode_dropdown.currentText() == "sparse"
        choices = [autoseg.mode_dropdown.itemText(i) for i in range(autoseg.mode_dropdown.count())]
        assert choices == ["sparse", "dense"]
        assert hasattr(autoseg, "density_threshold_param")
        viewer.close()

    def test_autoseg_is_disabled_without_a_decoder(self, make_napari_viewer_proxy):
        # Every mode runs off the decoder predictions - AMG and APG are not offered in the annotator - so
        # a model without a decoder disables the run button instead of falling back to another mode.
        from micro_sam.sam_annotator._widgets import AutoSegmentWidget

        viewer = make_napari_viewer_proxy()
        autoseg = AutoSegmentWidget(viewer, with_decoder=False, volumetric=False)
        choices = [autoseg.mode_dropdown.itemText(i) for i in range(autoseg.mode_dropdown.count())]
        assert choices == ["sparse", "dense"]  # never 'amg' or 'apg'
        assert autoseg.mode == "sparse"
        assert autoseg.run_button.isEnabled() is False

        autoseg._reset_segmentation_mode(True)
        assert autoseg.mode == "sparse"
        assert autoseg.run_button.isEnabled() is True

        autoseg._reset_segmentation_mode(False)
        assert autoseg.run_button.isEnabled() is False
        viewer.close()

    def test_loaded_model_selects_the_default_parameters(self, make_napari_viewer_proxy):
        # The defaults differ per backbone, so loading another model has to rebuild the settings with its values.
        from micro_sam.sam_annotator._widgets import AutoSegmentWidget
        from micro_sam.v2.postprocessing import default_postprocessing

        viewer = make_napari_viewer_proxy()
        autoseg = AutoSegmentWidget(viewer, with_decoder=True, volumetric=False)
        autoseg._reset_segmentation_mode(True, model_type=DEFAULT_TEST_MODEL)
        assert autoseg.mode == "sparse"
        defaults = default_postprocessing(DEFAULT_TEST_MODEL, "sparse")
        assert autoseg.min_object_size == defaults["min_size"]
        for name in ("foreground_threshold", "density_threshold", "sigma", "n_iter", "dt"):
            assert getattr(autoseg, name) == pytest.approx(defaults[name]), name

        autoseg.mode_dropdown.setCurrentText("dense")
        defaults = default_postprocessing(DEFAULT_TEST_MODEL, "dense")
        for name in ("beta", "density_threshold", "sigma", "n_iter", "dt"):
            assert getattr(autoseg, name) == pytest.approx(defaults[name]), name
        viewer.close()

    def test_running_without_a_decoder_reports_the_reason(self, make_napari_viewer_proxy, monkeypatch):
        # Clicking run anyway (the button can be enabled from a stale decoder state) explains why
        # nothing happens rather than falling back to another method.
        from micro_sam.sam_annotator import _widgets
        from micro_sam.sam_annotator._state import AnnotatorState

        messages = []
        monkeypatch.setattr(_widgets, "_generate_message", lambda kind, msg: messages.append((kind, msg)))

        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=2)
        autoseg = widget._widgets["autosegment"]
        assert AnnotatorState().decoder is None  # no embeddings computed yet
        autoseg()

        assert len(messages) == 1
        kind, msg = messages[0]
        assert kind == "error"
        assert "decoder" in msg
        viewer.close()

    def test_apply_to_volume_switches_between_slice_and_volume_parameters(self, make_napari_viewer_proxy):
        """A slice run and a volume run start from their own defaults and keep their own edits."""
        from micro_sam.v2.postprocessing import default_postprocessing

        viewer = make_napari_viewer_proxy()
        autoseg = Annotator(viewer, ndim=3)._widgets["autosegment"]
        assert autoseg.mode == "sparse"
        defaults_2d = default_postprocessing(DEFAULT_MODEL, "sparse", is_volume=False)
        defaults_3d = default_postprocessing(DEFAULT_MODEL, "sparse", is_volume=True)
        assert defaults_2d["min_size"] != defaults_3d["min_size"]

        def shown():
            return (
                autoseg.density_threshold_param.value(), autoseg.min_object_size_param.value(),
                autoseg.sigma_param.value(),
            )

        slice_defaults = (defaults_2d["density_threshold"], defaults_2d["min_size"], defaults_2d["sigma"])
        volume_defaults = (defaults_3d["density_threshold"], defaults_3d["min_size"], defaults_3d["sigma"])
        assert shown() == pytest.approx(slice_defaults)

        autoseg.apply_to_volume_checkbox.setChecked(True)
        assert shown() == pytest.approx(volume_defaults)
        autoseg.min_object_size_param.setValue(77)

        autoseg.apply_to_volume_checkbox.setChecked(False)
        assert shown() == pytest.approx(slice_defaults)
        assert autoseg._postproc_kwargs()["min_size"] == defaults_2d["min_size"]

        autoseg.apply_to_volume_checkbox.setChecked(True)  # the volume edit is still there
        assert shown() == pytest.approx((volume_defaults[0], 77, volume_defaults[2]))
        assert autoseg._postproc_kwargs()["min_size"] == 77
        viewer.close()

    def test_commit_settings_cover_every_mode(self, make_napari_viewer_proxy):
        """Committing an automatic segmentation to a commit path records the widget's settings, so
        every mode must report parameters it actually has, in a json-serializable form."""
        import json

        from micro_sam.sam_annotator._state import AnnotatorState
        from micro_sam.sam_annotator._widgets import _get_auto_segmentation_options

        viewer = make_napari_viewer_proxy()
        widget = Annotator(viewer, ndim=3)
        autoseg = widget._widgets["autosegment"]
        state = AnnotatorState()

        for mode in ("sparse", "dense"):
            autoseg.mode_dropdown.setCurrentText(mode)
            for apply_to_volume in (False, True):
                autoseg.apply_to_volume = apply_to_volume
                options = _get_auto_segmentation_options(state, np.array([1, 2]))
                assert options["object_ids"] == [1, 2]
                assert options["mode"] == mode
                assert options["apply_to_volume"] is apply_to_volume
                json.dumps(options)  # It is written to the zarr attributes of the commit path.

        assert _get_auto_segmentation_options(state, [])["mode"] == "dense"
        viewer.close()

    def test_embedding_recompute_clears_cached_prediction(self):
        from types import SimpleNamespace

        from types import MethodType

        from micro_sam.sam_annotator._widgets import AutoSegmentWidget, EmbeddingWidget

        autosegment = SimpleNamespace(_prediction=object(), _prediction_key=object())
        autosegment._drop_prediction = MethodType(AutoSegmentWidget._drop_prediction, autosegment)
        state = SimpleNamespace(widgets={"autosegment": autosegment})
        EmbeddingWidget._clear_autosegment_cache(state)
        # The prediction belongs to the embeddings that were just replaced.
        assert autosegment._prediction is None
        assert autosegment._prediction_key is None


def test_tracking_progress_counts_the_frames(monkeypatch, run_jobs_inline):
    from types import SimpleNamespace
    from micro_sam.sam_annotator import _widgets

    bar = SimpleNamespace(n=0, total=0, closed=False)
    descriptions = []

    def signal(callback):
        return SimpleNamespace(emit=callback)

    def update(n):
        bar.n += n
        assert bar.n <= bar.total

    signals = SimpleNamespace(
        pbar_reset=signal(lambda: setattr(bar, "n", 0)),
        pbar_total=signal(lambda n: setattr(bar, "total", n)),
        pbar_update=signal(update),
        pbar_description=signal(descriptions.append),
        pbar_stop=signal(lambda: setattr(bar, "closed", True)),
    )
    monkeypatch.setattr(_widgets, "_create_pbar_for_threadworker", lambda *args: (bar, signals))
    raw = np.zeros((2, 8, 8), dtype="uint8")
    layer = SimpleNamespace(data=np.zeros_like(raw, dtype="uint32"), refresh=lambda: None)

    predicted_frames = []

    def predict(state, raw, ndim, z, settings, pbar_init, pbar_update):
        # One pass predicts all frames, before the frames are segmented.
        predicted_frames.extend(z)
        pbar_init(len(z), "Predict volume")
        for _ in z:
            pbar_update(1)
        return {frame_id: f"prediction-{frame_id}" for frame_id in z}

    def segment(state, prediction, settings):
        # Each frame gets its prediction from the pass. The store is not read again.
        assert predicted_frames == [0, 1] and prediction in ("prediction-0", "prediction-1")
        return np.zeros(raw.shape[1:], dtype="uint32")

    widget = SimpleNamespace(
        mode="sparse", _viewer=SimpleNamespace(layers={"auto_segmentation": layer}),
        _get_prediction=predict, _postprocess=segment,
        _run_settings=lambda: {"mode": "sparse"},
        _empty_tracking_warning=lambda: None,
    )
    _widgets.AutoTrackWidget._segment_timeseries(widget, SimpleNamespace(), raw, track=True)
    assert bar.closed
    assert "Automatic segmentation (sparse): frame 2/2" in descriptions
    assert bar.n == bar.total == 2
