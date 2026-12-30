"""Tests for the SAM2 automatic-segmentation state caching ('autoseg_state').

These are model-free: the segmenters are constructed directly (bypassing the model download and
encoder pass) and populated with hand-built state, so the tests exercise `get_state`/`set_state`
and the storage of the decoder predictions without loading a SAM2 checkpoint.
"""

import pytest
import numpy as np

import torch

from sam2.utils.amg import mask_to_rle_pytorch

from bioimage_cpp.utils import Blocking

from micro_sam.util import _open_embeddings, _create_dataset_with_data
from micro_sam.v2.instance_segmentation import (
    InstanceSegmentationWithDecoder,
    AutomaticMaskGenerationSegmenter,
    TiledAutomaticMaskGenerationSegmenter,
    _LazyRLEMask,
)
from micro_sam.precompute_state import (
    AUTOSEG_STATE_ATTRIBUTE,
    AUTOSEG_STATE_GROUP,
    _has_autoseg_state,
    create_decoder_predictions,
    finish_decoder_predictions,
    open_decoder_predictions,
    temporary_intermediates,
)

DEFAULT_AMG_PARAMS = {
    "points_per_side": 32, "pred_iou_thresh": 0.8, "stability_score_thresh": 0.9, "model_type": "hvit_t",
}


def _rle_mask(binary):
    """A single AMG mask dict with an uncompressed RLE 'segmentation', as SAM2's AMG produces."""
    rle = mask_to_rle_pytorch(torch.from_numpy(binary[None]).to(torch.bool))[0]
    return {"segmentation": rle, "area": int(binary.sum())}


def _make_amg_segmenter(masks, original_size, params=None):
    segmenter = object.__new__(AutomaticMaskGenerationSegmenter)
    segmenter._masks = [_LazyRLEMask(mask) for mask in masks]
    segmenter._original_size = original_size
    segmenter._amg_params = dict(params or DEFAULT_AMG_PARAMS)
    segmenter._is_initialized = True
    return segmenter


def _make_tiled_amg_segmenter(masks_per_tile, original_size, tile_shape, halo, params=None):
    segmenter = object.__new__(TiledAutomaticMaskGenerationSegmenter)
    segmenter._masks = [[_LazyRLEMask(mask) for mask in tile] for tile in masks_per_tile]
    segmenter._original_size = original_size
    segmenter._tile_shape = tile_shape
    segmenter._halo = halo
    segmenter._amg_params = dict(params or DEFAULT_AMG_PARAMS)
    segmenter._tiling = Blocking([0, 0], list(original_size), list(tile_shape))
    segmenter._is_initialized = True
    return segmenter


def test_amg_get_set_state_roundtrip():
    m1 = np.zeros((16, 16), bool)
    m1[2:6, 2:6] = True
    m2 = np.zeros((16, 16), bool)
    m2[9:13, 9:13] = True
    segmenter = _make_amg_segmenter([_rle_mask(m1), _rle_mask(m2)], (16, 16))

    state = segmenter.get_state()
    # The masks are stored as compact RLE dicts (not decoded arrays) and the params are recorded.
    assert isinstance(state["masks"][0], dict) and isinstance(state["masks"][0]["segmentation"], dict)
    assert state["params"] == DEFAULT_AMG_PARAMS
    assert state["original_size"] == (16, 16)

    restored = object.__new__(AutomaticMaskGenerationSegmenter)
    restored.set_state(state)
    assert restored._is_initialized
    assert isinstance(restored._masks[0], _LazyRLEMask)

    out_original = segmenter.generate(min_object_size=0, with_background=False)
    out_restored = restored.generate(min_object_size=0, with_background=False)
    assert np.array_equal(out_original, out_restored)
    assert out_restored.max() == 2  # both objects survive the round-trip


def test_amg_empty_state_roundtrip():
    segmenter = _make_amg_segmenter([], (12, 12))
    restored = object.__new__(AutomaticMaskGenerationSegmenter)
    restored.set_state(segmenter.get_state())
    out = restored.generate()
    assert out.shape == (12, 12) and out.max() == 0


def test_tiled_amg_get_set_state_roundtrip():
    # Two tiles side by side: full (16, 32), tile (16, 16), no halo.
    tile1 = np.zeros((16, 16), bool)
    tile1[2:6, 2:6] = True
    tile2 = np.zeros((16, 16), bool)
    tile2[8:12, 8:12] = True
    segmenter = _make_tiled_amg_segmenter([[_rle_mask(tile1)], [_rle_mask(tile2)]], (16, 32), (16, 16), (0, 0))

    state = segmenter.get_state()
    assert state["tile_shape"] == (16, 16) and state["halo"] == (0, 0)

    restored = object.__new__(TiledAutomaticMaskGenerationSegmenter)
    restored.set_state(state)
    assert restored._tiling.number_of_blocks == segmenter._tiling.number_of_blocks
    assert restored._tile_shape == (16, 16) and restored._halo == (0, 0)

    out_original = segmenter.generate(min_object_size=0, with_background=False)
    out_restored = restored.generate(min_object_size=0, with_background=False)
    assert np.array_equal(out_original, out_restored)


def test_tiled_amg_measures_the_objects_inside_of_the_image():
    # The padding mirrors the image, so in the padded tile the object at the upper border has 28 pixels.
    image = np.zeros((2, 16, 16), dtype=bool)
    image[0, :4, 6:10] = True
    image[1, 6:10, 6:10] = True
    border, inner = (np.pad(mask, 4, mode="reflect") for mask in image)
    in_padding = np.zeros((24, 24), dtype=bool)
    in_padding[:3, :3] = True
    assert (border.sum(), inner.sum()) == (28, 16)

    def segment(masks, **kwargs):
        segmenter = _make_tiled_amg_segmenter([[_rle_mask(mask) for mask in masks]], (16, 16), (16, 16), (4, 4))
        return segmenter.generate(**{"with_background": False, **kwargs})

    # Both objects have 16 pixels in the image, so a size filter treats them in the same way.
    expected = image.any(axis=0)
    assert np.array_equal(segment([border, inner, in_padding], max_object_size=20) > 0, expected)
    assert np.array_equal(segment([border, inner, in_padding], min_object_size=16) > 0, expected)
    assert segment([border, inner, in_padding], min_object_size=20).max() == 0
    for with_background in (False, True):
        assert segment([in_padding], with_background=with_background).max() == 0


def test_ais_get_set_state_roundtrip():
    prediction = np.random.RandomState(0).rand(5, 16, 16).astype("float32")
    mask = np.zeros((16, 16), dtype=bool)
    mask[:8] = True
    segmenter = InstanceSegmentationWithDecoder(None)
    segmenter._prediction = prediction
    segmenter._mask = mask
    segmenter._is_initialized = True

    restored = InstanceSegmentationWithDecoder(None)
    restored.set_state(segmenter.get_state())
    assert restored._is_initialized
    assert np.array_equal(restored._prediction, prediction)
    assert restored._mask is mask


def test_decoder_predictions_are_stored_in_the_embedding_zarr(tmp_path):
    save_path = str(tmp_path / "embeddings.zarr")
    embeddings = _open_embeddings(save_path, mode="a")
    _create_dataset_with_data(embeddings, "features", data=np.zeros((1, 256, 8, 8), dtype="float32"))
    embeddings.attrs["original_size"] = [[64, 64]]

    signature = {"decoder": "a"}
    create_decoder_predictions(save_path, (5, 16, 16), signature)
    # The predictions are not valid before they are complete, and not for another signature.
    assert open_decoder_predictions(save_path, signature=signature) is None
    # The intermediate results of a post-processing run are not states.
    with temporary_intermediates(save_path) as group:
        group.create_group("intermediate")
        finish_decoder_predictions(save_path)
    assert open_decoder_predictions(save_path, signature=signature).shape == (5, 16, 16)
    assert open_decoder_predictions(save_path, signature={"decoder": "b"}) is None

    # One container holds the embeddings and the predictions.
    embeddings = _open_embeddings(save_path, mode="r")
    assert "features" in embeddings and "original_size" in embeddings.attrs
    assert embeddings.attrs[AUTOSEG_STATE_ATTRIBUTE] == ["ais"]
    group = embeddings[AUTOSEG_STATE_GROUP]["ais"]
    assert group.attrs["state_count"] == 1
    prediction = group["state"]["prediction"]
    assert prediction.dtype == np.float32
    assert prediction.chunks[0] == 1  # One chunk per channel, so that a read does not load all channels.

    # The completeness check reads only the metadata of the group.
    assert _has_autoseg_state(save_path, "ais")
    assert not _has_autoseg_state(save_path, "ais", state_count=2)


@pytest.mark.parametrize("model_type, shape, ndim, tile_shape, halo, expected", [
    # The annotation tools reuse the embeddings only if they have the same tiling.
    ("hvit_t", (16, 800), 2, None, None, ((512, 512), (128, 128))),
    ("hvit_t", (3, 16, 800), 3, None, None, ((3, 512, 512), (0, 128, 128))),  # SAM2 takes every axis
    ("vit_b", (3, 16, 800), 3, None, None, ((512, 512), (128, 128))),  # SAM1 only the in-plane ones
    ("hvit_t", (16, 16), 2, None, None, (None, None)),  # below the cutoff
    ("hvit_t", (16, 800), 2, (0, 0), (0, 0), (None, None)),  # tiling turned off
    ("hvit_t", (16, 800), 2, (256, 256), None, ((256, 256), (128, 128))),  # the default overlap
])
def test_precompute_state_tiles_like_the_annotation_tools(
    tmp_path, monkeypatch, model_type, shape, ndim, tile_shape, halo, expected,
):
    from micro_sam import util
    import micro_sam.precompute_state as ps

    calls = []

    def compute_embeddings(predictor, input_, save_path, ndim, verbose, tile_shape, halo):
        calls.append((tile_shape, halo))

    monkeypatch.setattr(util, "_get_sam_model", lambda **kwargs: (object(), None))
    monkeypatch.setattr(util, "get_embedding_function", lambda model_type: compute_embeddings)

    ps.precompute_state(
        np.zeros(shape, dtype="uint8"), str(tmp_path / "embeddings.zarr"), model_type=model_type, ndim=ndim,
        tile_shape=tile_shape, halo=halo,
    )
    assert calls == [expected]


@pytest.mark.parametrize("output, expected", [
    ("emb", "emb.zarr"), ("emb/", "emb.zarr"), ("emb.zarr", "emb.zarr"), ("emb.zarr/", "emb.zarr"),
    ("emb.v1", "emb.v1.zarr"),
])
def test_precompute_state_output_path(tmp_path, monkeypatch, output, expected):
    """A slash at the end of the output path must not give a hidden '.zarr' folder."""
    from micro_sam import util
    import micro_sam.precompute_state as ps

    paths = []

    def compute_embeddings(predictor, input_, save_path, ndim, verbose, tile_shape, halo):
        paths.append(save_path)

    monkeypatch.setattr(util, "_get_sam_model", lambda **kwargs: (object(), None))
    monkeypatch.setattr(util, "get_embedding_function", lambda model_type: compute_embeddings)
    ps.precompute_state(np.zeros((16, 16), dtype="uint8"), f"{tmp_path}/{output}", model_type="hvit_t", ndim=2)
    assert paths == [str(tmp_path / expected)]
