from types import SimpleNamespace

import pytest
import numpy as np

import torch

from micro_sam.v1.inference import _process_masks_for_batch

pytestmark = pytest.mark.v1


def _run_tiled_inference(monkeypatch, expected, points, **kwargs):
    """Run tiled inference with a predictor that returns the foreground of `expected` in each (8, 8) tile."""
    from micro_sam.v1 import inference

    tiles = iter(np.split(expected, expected.shape[1] // 8, axis=1))

    def predict_torch(**kwargs):
        mask = torch.tensor(next(tiles) > 0)[None, None].float() * 10 - 5
        return mask, torch.ones((1, 1)), mask

    predictor = SimpleNamespace(
        predict_torch=predict_torch, get_image_embedding=lambda: None,
        device="cpu", original_size=(8, 8), model=SimpleNamespace(mask_threshold=0),
    )
    monkeypatch.setattr(inference, "set_precomputed", lambda *args, **kwargs: predictor)
    embeddings = {"features": SimpleNamespace(attrs={"shape": expected.shape, "tile_shape": (8, 8), "halo": (0, 0)})}
    return inference.batched_tiled_inference(
        predictor, None, 1, image_embeddings=embeddings,
        points=np.array(points)[:, None], point_labels=np.ones((len(points), 1)), **kwargs
    )


@pytest.mark.parametrize("optimize_memory", [False, True])
def test_tiled_masks_keep_border_pixels_and_distinct_ids(monkeypatch, optimize_memory):
    # One object at a tile border, an empty tile and a one-pixel object in the last tile.
    expected = np.zeros((8, 24), dtype="uint32")
    expected[5:, 5:8] = 1
    expected[0, 16] = 2
    result = _run_tiled_inference(
        monkeypatch, expected, points=[[6, 6], [10, 2], [16, 0]], optimize_memory=optimize_memory
    )
    # Connected components can number the objects in image order or in tile order.
    np.testing.assert_array_equal(result > 0, expected > 0)
    assert len(np.unique(result[expected == 1])) == 1
    assert result[5, 5] != result[0, 16]


@pytest.mark.parametrize("optimize_memory", [False, True])
def test_tiled_inference_separates_touching_objects(monkeypatch, optimize_memory):
    # Two objects in different tiles that touch at the tile border.
    expected = np.zeros((8, 16), dtype="uint32")
    expected[2:6, 4:8] = 1
    expected[2:6, 8:12] = 2
    points = [[6, 4], [10, 4]]
    result = _run_tiled_inference(monkeypatch, expected, points, optimize_memory=optimize_memory)
    np.testing.assert_array_equal(result, expected)


def test_tiled_masks_have_unique_ids(monkeypatch):
    expected = np.zeros((8, 16), dtype="uint32")
    expected[2:6, 4:8] = 1
    expected[2:6, 8:12] = 2
    masks = _run_tiled_inference(
        monkeypatch, expected, points=[[6, 4], [10, 4]], return_instance_segmentation=False
    )
    assert [mask["seg_id"] for mask in masks] == [1, 2]


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("highres", [False, True])
def test_auto_threshold_and_mask_feedback(channels, highres):
    logits = torch.arange(2 * channels * 16, dtype=torch.float32).reshape(2, channels, 4, 4)
    masks = torch.nn.functional.interpolate(logits, scale_factor=2)
    scores = torch.ones(2, channels)
    result = _process_masks_for_batch(masks, scores, logits, highres, "auto")
    expected = masks if highres else logits
    torch.testing.assert_close(result["logits"], expected.flatten(0, 1).unsqueeze(1))
    assert result["masks"].shape == (2 * channels, 8, 8)
    assert result["stability_scores"].shape == (2 * channels,)
    for index, mask in enumerate(result["masks"]):
        batch, channel = divmod(index, channels)
        single = (slice(batch, batch + 1), slice(channel, channel + 1))
        reference = _process_masks_for_batch(masks[single], scores[single], logits[single], highres, "auto")
        torch.testing.assert_close(mask, reference["masks"][0])
