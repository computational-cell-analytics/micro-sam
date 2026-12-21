import pytest

import torch

from micro_sam.v1.inference import _process_masks_for_batch

pytestmark = pytest.mark.v1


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
