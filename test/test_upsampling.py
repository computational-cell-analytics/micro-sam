import pytest
import numpy as np

import torch.nn.functional as F

from micro_sam.pixel_classification import _resize_to_grid
from micro_sam.upsampling import Upsampler, get_upsampler


class RecordingUpsampler(Upsampler):
    """Interpolates and records the guide shape, to test the shared pre- and postprocessing."""

    name = "test"

    def _normalize(self, guide):
        return guide

    def _upsample(self, features, guide, target_hw):
        self.guide_shape = tuple(guide.shape)
        return F.interpolate(features, size=target_hw, mode="bilinear")


def test_get_upsampler():
    assert get_upsampler("interpolation") is None
    with pytest.raises(ValueError):
        get_upsampler("bicubic")


def test_upsampler_pre_and_postprocessing():
    upsampler = RecordingUpsampler("cpu")
    embeddings = np.random.default_rng(0).normal(size=(4, 8, 8)).astype("float32")

    # The guide is padded to a square, and the result has the target shape with the channels last.
    result = upsampler(embeddings, np.zeros((20, 40), dtype="uint8"), (30, 30), pad_to_square=True)
    assert upsampler.guide_shape == (1, 3, 40, 40)
    assert result.shape == (30, 30, 4) and result.dtype == np.float32

    # Degenerate regions are interpolated.
    result = upsampler(embeddings[:, :1], np.zeros((1, 40), dtype="uint8"), (1, 30))
    np.testing.assert_allclose(result, _resize_to_grid(embeddings[:, :1], (1, 30)))
