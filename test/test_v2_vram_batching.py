import pytest

import micro_sam.v2.util as v2_util
from micro_sam.v2.util import FALLBACK_BACKBONE, VRAM_BATCH_SIZES, _backbone_of, _band_for, recommend_batch_size

# Peak reserved VRAM of one encoder call, as fixed + per_sample * batch (GiB) at 1024x1024.
ENCODER_COST = {
    "hvit_t": (0.82, 0.53),
    "hvit_s": (0.86, 0.53),
    "hvit_b": (1.08, 0.61),
    "hvit_l": (1.81, 0.78),
}


def test_every_batch_size_fits_its_band():
    for band, entry in VRAM_BATCH_SIZES.items():
        assert set(entry) == set(ENCODER_COST)
        # An unknown model uses the fallback, so it must not get a larger batch than another backbone.
        assert entry[FALLBACK_BACKBONE] == min(entry.values())
        for backbone, batch_size in entry.items():
            fixed, per_sample = ENCODER_COST[backbone]
            assert batch_size >= 1
            assert fixed + per_sample * batch_size <= band * 0.8, f"{backbone} at {band} GiB"


@pytest.mark.parametrize("free, band", [
    # A card does not report its full nominal size as free. These values are measured.
    (7.7, 8), (9.6, 10), (11.6, 12), (15.6, 16), (23.6, 24), (31.6, 32), (39.1, 40), (47.4, 48), (79.25, 80),
    # A card with memory in use must not reach its nominal band.
    (60.0, 48), (20.0, 16),
    (92.6, 80), (1.0, None),
])
def test_band_for_free_vram(free, band):
    assert _band_for(free) == band


def test_backbone_of_model():
    assert _backbone_of("hvit_t") == _backbone_of("hvit_t_cells") == "hvit_t"
    assert _backbone_of("vit_b_lm") == FALLBACK_BACKBONE


@pytest.mark.parametrize("free, model_type, n_jobs, expected", [
    (92.6, "hvit_t_cells", None, VRAM_BATCH_SIZES[80]["hvit_t"]),
    (4.0, "hvit_l", None, VRAM_BATCH_SIZES[4]["hvit_l"]),
    (2.0, "hvit_t", None, 1),  # below the smallest band
    (None, "hvit_t", None, 1),  # not a CUDA device
    (92.6, "hvit_t", 3, 3),
    (92.6, "hvit_t", 0, 1),
])
def test_recommend_batch_size(monkeypatch, free, model_type, n_jobs, expected):
    monkeypatch.setattr(v2_util, "_free_vram_gib", lambda device: free)
    assert recommend_batch_size(model_type, "cuda", n_jobs=n_jobs) == expected
