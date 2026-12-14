import platform

import pytest
import numpy as np

import micro_sam.util as util
import micro_sam.v2.util as v2_util
import micro_sam.sam_annotator._widgets as widgets
from micro_sam.v2.util import VRAM_BATCH_SIZES

LARGE_GPU = VRAM_BATCH_SIZES[80]["hvit_t"]


class _FakeSpinBox:
    """Stands in for the QSpinBox, so the widget logic is testable without a display."""

    def setValue(self, value):
        self._value = value

    def value(self):
        return self._value

    def blockSignals(self, block):
        pass


class _FakeContainer:
    def setVisible(self, visible):
        self.visible = visible


def _make_widget(model_type="hvit_t_cells", device="cuda", shape=(64, 512, 512), tiling="no", ndim=None):
    """An EmbeddingWidget with only the attributes the batch-size logic touches, and without '__init__'."""
    widget = widgets.EmbeddingWidget.__new__(widgets.EmbeddingWidget)
    widget.model_type = model_type
    widget.device = device
    widget.batch_size = 1
    widget._batch_size_is_auto = True
    widget.batch_size_param = _FakeSpinBox()
    widget._batch_size_widget = _FakeContainer()
    widget.tiling = tiling
    widget.tile_x, widget.tile_y = 512, 512
    widget.halo_x, widget.halo_y = 128, 128
    widget._ndim_override = lambda: ndim
    widget._selected_image_shape = lambda: shape
    return widget


@pytest.fixture(autouse=True)
def large_gpu(monkeypatch):
    """Let the default device be a GPU with 80 GB, so that the tests do not depend on the hardware."""
    monkeypatch.setattr(util, "_get_default_device", lambda: "cuda")
    monkeypatch.setattr(v2_util, "_free_vram_gib", lambda device: 92.6 if str(device).startswith("cuda") else None)


@pytest.mark.parametrize("model_type, device, expected", [
    ("hvit_t_cells", "cuda", LARGE_GPU),
    ("hvit_t_cells", "auto", LARGE_GPU),
    ("hvit_t_cells", "cpu", 1),
    ("vit_b_lm", "cuda", 1),  # the table is calibrated for the SAM2 encoders only
])
def test_recommended_batch_size(model_type, device, expected):
    assert _make_widget(model_type, device)._recommended_batch_size() == expected


@pytest.mark.parametrize("shape, tiling, ndim, expected", [
    ((4, 512, 512), "no", None, 4),
    ((4, 1024, 1024), "yes", None, 16),  # one encoder call per tile and slice
    ((512, 512), "yes", None, 1),
    ((4096, 4096), "no", None, 1),
    ((4, 1024, 1024), "yes", 2, 2),  # as a 2d image, the leading axis is tiled instead
    (None, "no", None, None),  # no image is selected
])
def test_recommendation_is_capped_by_the_encoder_jobs(shape, tiling, ndim, expected):
    widget = _make_widget(shape=shape, tiling=tiling, ndim=ndim)
    assert widget._encoder_job_count() == expected
    assert widget._recommended_batch_size() == min(expected or LARGE_GPU, LARGE_GPU)


@pytest.mark.parametrize("kwargs, visible", [
    ({}, True),
    ({"device": "cpu"}, False),
    ({"model_type": "vit_b_dinov2"}, False),  # the VFM encoders are not batched
    ({"shape": (4096, 4096)}, False),  # a single encoder call
    ({"shape": (4096, 4096), "tiling": "yes"}, True),
    ({"ndim": 2}, False),
    ({"shape": None}, True),  # the dimensionality is not known yet
])
def test_batch_size_is_shown_only_if_it_has_an_effect(kwargs, visible):
    widget = _make_widget(**kwargs)
    widget._refresh_batch_size()
    assert widget._batch_size_widget.visible is visible
    if not visible:
        assert widget._effective_batch_size() == 1


def test_effective_batch_size():
    """The backend chooses the batch size per device, unless the user typed a value."""
    widget = _make_widget()
    widget._refresh_batch_size()
    assert widget.batch_size == widget.batch_size_param.value() == LARGE_GPU
    assert widget._effective_batch_size() is None

    widget._on_batch_size_edited(7)
    widget.batch_size = 7
    assert widget._effective_batch_size() == 7

    # The SAM1 embedding function needs a number.
    widget = _make_widget(model_type="vit_b_lm")
    widget._refresh_batch_size()
    assert widget._effective_batch_size() == 1


@pytest.mark.gui
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_widget_follows_the_device_until_the_user_edits_the_batch_size(qtbot):
    widget = widgets.EmbeddingWidget()
    qtbot.addWidget(widget)
    assert widget.batch_size == widget.batch_size_param.value() == LARGE_GPU

    widget.device_dropdown.setCurrentText("cpu")
    assert widget.batch_size == 1
    assert widget._batch_size_widget.isHidden()
    widget.device_dropdown.setCurrentText("auto")
    assert widget.batch_size == LARGE_GPU

    widget.batch_size_param.setValue(7)
    widget.device_dropdown.setCurrentText("cpu")
    assert widget._effective_batch_size() == 1
    widget.device_dropdown.setCurrentText("auto")
    assert widget.batch_size == widget._effective_batch_size() == 7


@pytest.mark.gui
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_widget_follows_the_image_and_tiling(make_napari_viewer_proxy):
    viewer = make_napari_viewer_proxy()
    widget = widgets.EmbeddingWidget()

    # The large image is tiled automatically.
    for name, shape, tiling, batch_size in [
        ("flat", (64, 64), "no", 1), ("large", (2048, 2048), "yes", 16), ("volume", (8, 64, 64), "no", 8)
    ]:
        viewer.add_image(np.zeros(shape, dtype="uint8"), name=name)
        widget.image_selection.reset_choices()
        widget.image_selection.value = viewer.layers[name]
        widget.tiling_dropdown.setCurrentText("no")
        widget._set_default_tiling()
        assert widget.tiling == tiling
        assert widget.batch_size == batch_size
    viewer.close()
