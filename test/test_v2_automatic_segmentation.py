import types
import inspect
import warnings
from pathlib import Path
from contextlib import nullcontext

import torch
import pytest
import numpy as np

from micro_sam._model_settings import DEFAULT_POSTPROCESSING
from micro_sam.v2.postprocessing import default_postprocessing, multicut_boundary_map, run_multicut
from micro_sam.v2.util import DEFAULT_MODEL, DEFAULT_TILE_Z, DEFAULT_HALO_Z, ImageEmbeddings
from micro_sam.v2.instance_segmentation import (
    _block_shape_and_halo, _set_image_predictor_from_backbone, _decode_3d_feature_batch,
    UniSAM2InstanceSegmentation, TiledUniSAM2InstanceSegmentation,
    TiledAutomaticMaskGenerationSegmenter, amg_3d_segmentation,
    get_instance_segmentation_generator, get_decoder, retile_instance_segmentation_generator,
    _segment_from_predictions,
)


def _run_decoder_3d(model, image_embeddings, device="cpu"):
    """Run the UniSAM2 decoder on 3d embeddings through the class (the only inference entry point)."""
    return UniSAM2InstanceSegmentation(model, device=device)._run_decoder_3d(image_embeddings)


def _run_decoder_2d(model, image_embeddings, device="cpu"):
    """Run the UniSAM2 decoder on 2d embeddings through the class (the only inference entry point)."""
    return UniSAM2InstanceSegmentation(model, device=device)._run_decoder_2d(image_embeddings)


def test_sparse_defaults_depend_on_dimensionality():
    for family, backbones in DEFAULT_POSTPROCESSING.items():
        for backbone, modes in backbones.items():
            model_type = f"{backbone}_{family}"
            assert default_postprocessing(model_type, "sparse") == modes["sparse"]["2d"]
            assert default_postprocessing(model_type, "sparse", is_volume=True) == modes["sparse"]["3d"]
            if "dense" in modes:
                assert default_postprocessing(model_type, "dense", is_volume=True) == modes["dense"]


def test_defaults_are_selected_by_model_family():
    # A backbone without a family uses the cells defaults; the EM organelle models have their own, and no dense ones.
    for backbone, modes in DEFAULT_POSTPROCESSING["cells"].items():
        assert default_postprocessing(backbone, "sparse") == modes["sparse"]["2d"]
    for family in ("em_mito", "em_nuclei"):
        model_type = f"hvit_s_{family}"
        assert default_postprocessing(model_type, "sparse") == DEFAULT_POSTPROCESSING[family]["hvit_s"]["sparse"]["2d"]
        assert default_postprocessing(model_type, "sparse") != DEFAULT_POSTPROCESSING["cells"]["hvit_s"]["sparse"]["2d"]
        with pytest.raises(ValueError):
            default_postprocessing(model_type, "dense")
    with pytest.raises(ValueError):
        default_postprocessing("hvit_t_em_mito", "sparse")


def test_run_multicut_uses_dense_defaults():
    signature = inspect.signature(run_multicut)
    assert signature.parameters["model_type"].default == DEFAULT_MODEL
    for backbone, modes in DEFAULT_POSTPROCESSING["cells"].items():
        assert default_postprocessing(backbone, "dense") == modes["dense"]


def test_run_multicut_reports_slice_progress_to_callbacks(capsys):
    rng = np.random.default_rng(0)
    boundary_map = rng.random((3, 16, 16)).astype("float32")
    distances = rng.standard_normal((2, 3, 16, 16)).astype("float32")
    calls = []

    run_multicut(
        boundary_map, distances, n_threads=2,
        pbar_init=lambda total, description: calls.append(("init", total)),
        pbar_update=lambda n: calls.append(("update", n)),
    )

    assert calls[0] == ("init", 3)
    assert sum(n for kind, n in calls if kind == "update") == 3
    assert "Slice-wise oversegmentation" not in capsys.readouterr().err


def test_multicut_boundary_map_inverts_and_scales_the_foreground():
    foreground = np.array([[0.2, 1.0], [0.6, 0.2]], dtype="float32")
    expected = np.array([[1.0, 0.0], [0.5, 1.0]], dtype="float32")
    for weight in (None, 0):
        np.testing.assert_allclose(multicut_boundary_map(foreground, None, weight), expected, atol=1e-6)


def test_multicut_boundary_map_mixes_in_the_clipped_boundary():
    foreground = np.array([[0.2, 1.0], [0.6, 0.2]], dtype="float32")
    boundary = np.array([[0.0, 1.5], [0.5, -0.5]], dtype="float32")
    boundary_map = multicut_boundary_map(foreground, boundary, 0.25)
    expected = 0.75 * np.array([[1.0, 0.0], [0.5, 1.0]]) + 0.25 * np.array([[0.0, 1.0], [0.5, 0.0]])
    np.testing.assert_allclose(boundary_map, expected, atol=1e-6)
    assert boundary_map.dtype == np.float32


def test_multicut_boundary_map_rejects_a_missing_or_mismatched_boundary():
    foreground = np.zeros((4, 4), dtype="float32")
    with pytest.raises(ValueError, match="needs the predicted boundary"):
        multicut_boundary_map(foreground, None, 0.5)
    with pytest.raises(ValueError, match="must have the shape"):
        multicut_boundary_map(foreground, np.zeros((4, 5), dtype="float32"), 0.5)


@pytest.mark.parametrize("shape", [(8, 8), (2, 8, 8)])
def test_dense_segmentation_passes_the_boundary_weight_to_the_boundary_map(monkeypatch, shape):
    import micro_sam.v2.instance_segmentation as instance_segmentation

    rng = np.random.default_rng(0)
    prediction = rng.random((5, *shape)).astype("float32")
    calls = []

    def fake_multicut(boundary_map, distances, **kwargs):
        calls.append((boundary_map, distances, kwargs))
        return np.ones(boundary_map.shape, dtype="uint64")

    monkeypatch.setattr(instance_segmentation, "run_multicut", fake_multicut)
    seg = _segment_from_predictions(prediction, mode="dense", boundary_weight=0.5, beta=0.6)

    boundary_map, distances, kwargs = calls[0]
    expected = multicut_boundary_map(prediction[0], prediction[4], 0.5)
    np.testing.assert_allclose(boundary_map.reshape(expected.shape), expected)
    assert distances.shape == (2, *boundary_map.shape)
    assert kwargs == {"beta": 0.6}
    assert seg.shape == shape and seg.dtype == np.uint32


class _FakeSAM2Model:
    """Mimics SAM2's `_prepare_backbone_features` (flatten + permute, no encoder), for model-free tests."""

    num_feature_levels = 3
    directly_add_no_mem_embed = False
    no_mem_embed = None

    def parameters(self):
        yield torch.zeros(1)  # so `next(model.parameters()).device` works

    def _prepare_backbone_features(self, backbone_out):
        feature_maps = backbone_out["backbone_fpn"][-self.num_feature_levels:]
        pos = backbone_out["vision_pos_enc"][-self.num_feature_levels:]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in pos]
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        vision_pos = [x.flatten(2).permute(2, 0, 1) for x in pos]
        return backbone_out, vision_feats, vision_pos, feat_sizes


class _FakePredictor:
    def __init__(self):
        self.model = _FakeSAM2Model()
        self._bb_feat_sizes = [(8, 8), (4, 4), (2, 2)]  # high -> low resolution
        self._features = None
        self._orig_hw = None
        self._is_image_set = False


class _FakeEmbeddingFile:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _make_tiled_amg_segmenter():
    segmenter = object.__new__(TiledAutomaticMaskGenerationSegmenter)
    segmenter._mask_generator = types.SimpleNamespace(predictor=object())

    def no_masks(shape):
        return []

    segmenter._generate_masks_for_shape = no_masks
    segmenter._is_initialized = False
    return segmenter


def _mock_tiled_amg_embeddings(monkeypatch, tmp_path, fail_precompute=False):
    temporary_paths = []
    embedding_files = []
    save_paths = []

    def make_temp_path():
        path = tmp_path / f"implicit-{len(temporary_paths)}.zarr"
        temporary_paths.append(path)
        return str(path)

    def fake_precompute(predictor, image, **kwargs):
        path = Path(kwargs["save_path"])
        path.mkdir(parents=True, exist_ok=True)
        save_paths.append(path)
        if fail_precompute:
            raise RuntimeError("encoder failed")
        embedding_file = _FakeEmbeddingFile()
        embedding_files.append(embedding_file)
        features = types.SimpleNamespace(
            attrs={"tile_shape": kwargs["tile_shape"], "halo": kwargs["halo"], "shape": image.shape[:2]},
            file=embedding_file,
        )
        return ImageEmbeddings({"features": features}, store=embedding_file)

    monkeypatch.setattr("micro_sam.v2.instance_segmentation.make_temp_embedding_path", make_temp_path)
    monkeypatch.setattr("micro_sam.v2.instance_segmentation.precompute_image_embeddings", fake_precompute)
    monkeypatch.setattr("micro_sam.v2.instance_segmentation.set_precomputed", lambda *args, **kwargs: None)
    return temporary_paths, embedding_files, save_paths


def test_tiled_amg_removes_implicit_embedding_store(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, save_paths = _mock_tiled_amg_embeddings(monkeypatch, tmp_path)

    segmenter.initialize(
        np.zeros((4, 4), dtype="uint8"),
        tile_shape=(4, 4), halo=(0, 0), verbose=False,
    )

    assert len(temporary_paths) == 1
    assert save_paths == temporary_paths
    assert not temporary_paths[0].exists()
    assert embedding_files[0].closed
    assert segmenter._is_initialized


def test_tiled_amg_removes_implicit_store_on_mask_error(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, _ = _mock_tiled_amg_embeddings(monkeypatch, tmp_path)

    def boom(shape):
        raise RuntimeError("mask generation failed")

    segmenter._generate_masks_for_shape = boom
    with pytest.raises(RuntimeError, match="mask generation failed"):
        segmenter.initialize(
            np.zeros((4, 4), dtype="uint8"),
            tile_shape=(4, 4), halo=(0, 0), verbose=False,
        )

    assert not temporary_paths[0].exists()
    assert embedding_files[0].closed
    assert not segmenter._is_initialized


def test_tiled_amg_removes_implicit_store_on_encoder_error(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, _ = _mock_tiled_amg_embeddings(
        monkeypatch, tmp_path, fail_precompute=True,
    )

    with pytest.raises(RuntimeError, match="encoder failed"):
        segmenter.initialize(
            np.zeros((4, 4), dtype="uint8"), tile_shape=(4, 4), halo=(0, 0), verbose=False,
        )

    assert not temporary_paths[0].exists()
    assert embedding_files == []
    assert not segmenter._is_initialized


def test_tiled_amg_keeps_user_embedding_store(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, save_paths = _mock_tiled_amg_embeddings(monkeypatch, tmp_path)
    user_path = tmp_path / "user-embeddings.zarr"

    segmenter.initialize(
        np.zeros((4, 4), dtype="uint8"),
        save_path=str(user_path), tile_shape=(4, 4), halo=(0, 0), verbose=False,
    )

    assert temporary_paths == []
    assert save_paths == [user_path]
    assert user_path.exists()
    assert embedding_files[0].closed


def test_tiled_3d_amg_does_not_accumulate_implicit_stores(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, _ = _mock_tiled_amg_embeddings(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "micro_sam.v2.instance_segmentation.merge_instance_segmentation_3d",
        lambda segmentation, **kwargs: segmentation,
    )

    result = amg_3d_segmentation(
        np.zeros((3, 4, 4), dtype="uint8"), segmenter,
        tile_shape=(4, 4), halo=(0, 0), verbose=False,
    )

    assert result.shape == (3, 4, 4)
    assert len(temporary_paths) == 3
    assert all(not path.exists() for path in temporary_paths)
    assert all(embedding_file.closed for embedding_file in embedding_files)


def test_set_image_predictor_from_backbone_reconstructs_features():
    # The reconstruction must pick slice i's per-level features, in the right order, reshaped back to
    # (1, C, H, W). The lowest-res level is stored as 'features', 'pos_enc' once for the volume.
    z, c = 4, 3
    sizes = [(8, 8), (4, 4), (2, 2)]
    fpn = [np.random.rand(z, 1, c, h, w).astype("float32") for (h, w) in sizes[:-1]]
    features = np.random.rand(z, 1, c, *sizes[-1]).astype("float32")
    pos_enc = [np.zeros((1, 1, c, h, w), dtype="float32") for (h, w) in sizes]

    predictor = _FakePredictor()
    _set_image_predictor_from_backbone(predictor, fpn, pos_enc, features, original_size=(64, 64), i=2)

    assert predictor._is_image_set is True
    assert predictor._orig_hw == [(64, 64)]
    image_embed = predictor._features["image_embed"]
    high_res = predictor._features["high_res_feats"]
    assert tuple(image_embed.shape) == (1, c, 2, 2)
    assert [tuple(f.shape) for f in high_res] == [(1, c, 8, 8), (1, c, 4, 4)]
    # The flatten/permute/reshape round-trips, so the features equal slice i of the input levels.
    assert np.allclose(image_embed.numpy(), features[2])
    assert np.allclose(high_res[0].numpy(), fpn[0][2])
    assert np.allclose(high_res[1].numpy(), fpn[1][2])


class _FakeUNETR:
    """A stand-in for UNETR3D that mimics its per-slice encoder loop, for model-free tests.

    `UniSAM2InstanceSegmentation._run_decoder_3d` swaps in a stub encoder and calls `model(dummy)`. This fake
    reproduces UNETR3D.forward's ``[self.encoder(x[:, :, i])[0] for i in range(Z)]`` loop, records the
    per-slice features the stub returned, and emits a (1, 4, Z, H, W) prediction of the dummy size.
    A plain (non-nn.Module) class so the encoder attribute can be freely swapped and restored.
    """

    def __init__(self, img_size=8, output_dtype=torch.float32):
        self.encoder = types.SimpleNamespace(img_size=img_size)
        self.seen = []  # features the stub returned on the most recent call
        self.output_dtype = output_dtype
        self.call_z = []  # z size of each decoder call (one per z block)
        self.call_hw = []

    def __call__(self, x):  # x: (1, 3, Z, H, W) dummy
        z = x.shape[2]
        self.seen = [self.encoder(x[:, :, i])[0] for i in range(z)]
        self.call_z.append(z)
        h, w = x.shape[-2:]
        self.call_hw.append((h, w))
        return torch.zeros((1, 5, z, h, w), dtype=self.output_dtype)


def test_decoder_3d_stub_returns_per_slice_features_in_order():
    # The stub must hand the decoder each slice's feature, in order, as a (1, C, h, w) tensor.
    # z <= DEFAULT_TILE_Z so it is a single decoder pass.
    z, c, h, w = DEFAULT_TILE_Z, 2, 4, 4
    feats = np.arange(z * c * h * w, dtype="float32").reshape(z, c, h, w)
    model = _FakeUNETR(img_size=8)
    out = _run_decoder_3d(model, {"features": feats, "original_size": (8, 8)})
    assert out.shape == (5, z, 8, 8)
    assert model.call_z == [z]  # single pass
    assert len(model.seen) == z
    for i, feat in enumerate(model.seen):
        assert tuple(feat.shape) == (1, c, h, w)
        assert np.allclose(feat[0].cpu().numpy(), feats[i])


def test_decoder_3d_squeezes_5d_features():
    # Regression: tiled / save-path features are (Z, 1, C, h, w); the singleton batch axis must be
    # squeezed so the decoder still gets (1, C, h, w) per slice (previously raised 'got 5').
    z, c, h, w = 3, 2, 4, 4
    feats5 = np.arange(z * 1 * c * h * w, dtype="float32").reshape(z, 1, c, h, w)
    model = _FakeUNETR(img_size=8)
    out = _run_decoder_3d(model, {"features": feats5, "original_size": (8, 8)})
    assert out.shape == (5, z, 8, 8)
    for i, feat in enumerate(model.seen):
        assert tuple(feat.shape) == (1, c, h, w)
        assert np.allclose(feat[0].cpu().numpy(), feats5[i, 0])


def test_decoder_2d_squeezes_5d_features():
    # Regression: a single slice from save-path 3d embeddings is (1, 1, C, h, w); the singleton batch
    # axis must be squeezed so the 2d decoder gets (1, C, h, w). This is the auto-tracking per-frame
    # and interactive single-slice path, which crashed ('got 5') when embeddings came from a cache.
    c, h, w = 2, 4, 4
    feats5 = np.arange(1 * 1 * c * h * w, dtype="float32").reshape(1, 1, c, h, w)
    model = _FakeUNETR(img_size=8)
    out = _run_decoder_2d(model, {"features": feats5, "original_size": (8, 8)})
    assert out.shape == (5, 8, 8)
    assert len(model.seen) == 1
    assert tuple(model.seen[0].shape) == (1, c, h, w)
    assert np.allclose(model.seen[0][0].cpu().numpy(), feats5[0, 0])


def test_decoder_2d_uses_original_non_square_shape():
    features = np.zeros((1, 2, 4, 4), dtype="float32")
    model = _FakeUNETR(img_size=8)
    out = _run_decoder_2d(model, {"features": features, "original_size": (4, 8)})

    assert out.shape == (5, 4, 8)
    assert model.call_hw == [(4, 8)]


def test_decoder_predictions_are_cached_as_float32():
    features = np.zeros((1, 2, 4, 4), dtype="float32")
    model = _FakeUNETR(img_size=8, output_dtype=torch.float16)
    out = _run_decoder_2d(model, {"features": features, "original_size": (8, 8)})

    assert out.dtype == np.float32


def test_decoder_autocast_follows_the_device_precision(monkeypatch):
    """The decoder uses the one policy, so on Ampere it is bfloat16 rather than a fixed fp16."""
    from micro_sam.v2.util import autocast

    calls = []

    def fake_autocast(device_type, dtype):
        calls.append((device_type, dtype))
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    monkeypatch.setattr(torch, "autocast", fake_autocast)
    with autocast(torch.device("cuda")):
        pass

    assert calls == [("cuda", torch.bfloat16)]


def test_decoder_autocast_is_disabled_on_cpu(monkeypatch):
    from micro_sam.v2.util import autocast

    def fail_autocast(*args, **kwargs):
        pytest.fail("Decoder inference on cpu must not enable autocast.")

    monkeypatch.setattr(torch, "autocast", fail_autocast)
    with autocast(torch.device("cpu")):
        pass


def test_inference_runs_in_fp16_on_mps(monkeypatch):
    from micro_sam.v2.util import autocast, precision_name

    calls = []

    def fake_autocast(device_type, dtype):
        calls.append((device_type, dtype))
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    with autocast(torch.device("mps")):
        pass

    assert calls == [("mps", torch.float16)]
    # The cache signature records the encoder precision.
    assert precision_name(torch.device("mps")) == "fp16"


def test_full_inference_uses_decoder_autocast(monkeypatch):
    autocast_devices = []

    def fake_autocast(device):
        autocast_devices.append(device)
        return nullcontext()

    def fake_predict_with_halo_pipelined(**kwargs):
        prediction_function = kwargs["prediction_function"]
        prediction_function(lambda inputs: inputs, torch.zeros(1))
        return kwargs["output"]

    monkeypatch.setattr(
        "micro_sam.v2.instance_segmentation.autocast",
        fake_autocast,
    )
    monkeypatch.setattr(
        "torch_em.util.prediction.predict_with_halo_pipelined",
        fake_predict_with_halo_pipelined,
    )

    model = _FakeUNETR(img_size=8)
    segmenter = UniSAM2InstanceSegmentation(model, device="cpu")
    output = segmenter._run_full_inference(
        np.zeros((8, 8), dtype="float32"),
        ndim=2,
        batch_size=1,
        devices="cpu",
    )

    assert output.shape == (5, 8, 8)
    assert autocast_devices == [torch.device("cpu")]


def test_full_inference_normalizes_each_volume_slice_independently(monkeypatch):
    from micro_sam.v2.normalization import normalize_raw

    crop = np.array(
        [[[[0.0, 1.0], [2.0, 3.0]], [[100.0, 110.0], [120.0, 130.0]]]],
        dtype="float32",
    )
    preprocessed = {}

    def fake_predict_with_halo_pipelined(**kwargs):
        preprocessed["crop"] = kwargs["preprocess"](crop)
        return kwargs["output"]

    monkeypatch.setattr(
        "torch_em.util.prediction.predict_with_halo_pipelined",
        fake_predict_with_halo_pipelined,
    )

    model = _FakeUNETR(img_size=8)
    segmenter = UniSAM2InstanceSegmentation(model, device="cpu")
    output = segmenter._run_full_inference(
        np.zeros((2, 2, 2), dtype="float32"),
        ndim=3,
        batch_size=1,
        devices="cpu",
    )

    expected = np.concatenate([normalize_raw(crop, axis=(-2, -1))] * 3, axis=0)
    assert output.shape == (5, 2, 2, 2)
    assert np.allclose(preprocessed["crop"], expected)
    assert np.allclose(preprocessed["crop"].min(axis=(-2, -1)), 0.0)
    assert np.allclose(preprocessed["crop"].max(axis=(-2, -1)), 1.0)


@pytest.mark.parametrize("segmenter_class", [UniSAM2InstanceSegmentation, TiledUniSAM2InstanceSegmentation])
@pytest.mark.parametrize("ndim", [2, 3])
def test_full_inference_keeps_three_input_channels(monkeypatch, segmenter_class, ndim):
    from micro_sam.v2.normalization import normalize_raw

    # Three distinct channels (e.g. membrane, nucleus, zeros), channels-last as the segmenter receives them.
    spatial_shape = (4, 6, 6) if ndim == 3 else (6, 6)
    rng = np.random.default_rng(0)
    raw = np.stack([
        rng.uniform(0, 10, spatial_shape), rng.uniform(100, 200, spatial_shape), np.zeros(spatial_shape),
    ], axis=-1).astype("float32")
    seen = {}

    def fake_predict_with_halo_pipelined(**kwargs):
        input_ = kwargs["input_"]
        seen["input"] = input_
        seen["crop"] = kwargs["preprocess"](np.asarray(input_))
        return kwargs["output"]

    monkeypatch.setattr("torch_em.util.prediction.predict_with_halo_pipelined", fake_predict_with_halo_pipelined)

    segmenter = segmenter_class(_FakeUNETR(img_size=8), device="cpu")
    output = segmenter._run_full_inference(raw, ndim=ndim, batch_size=1, devices="cpu")

    channels_first = np.moveaxis(raw, -1, 0)
    expected_input = channels_first if ndim == 3 else channels_first[:, np.newaxis]
    assert output.shape == (5,) + spatial_shape
    assert np.array_equal(seen["input"], expected_input)
    # Each channel is normalized on its own and none is replaced by a copy of another; the zero channel stays 0.
    assert np.allclose(seen["crop"], normalize_raw(expected_input, axis=(-2, -1)))
    assert np.allclose(seen["crop"][2], 0.0)
    assert not np.allclose(seen["crop"][0], seen["crop"][1])


def test_full_inference_repeats_grayscale_and_rejects_other_channel_counts(monkeypatch):
    seen = {}

    def fake_predict_with_halo_pipelined(**kwargs):
        seen["crop"] = kwargs["preprocess"](np.asarray(kwargs["input_"]))
        return kwargs["output"]

    monkeypatch.setattr("torch_em.util.prediction.predict_with_halo_pipelined", fake_predict_with_halo_pipelined)

    segmenter = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cpu")
    raw = np.random.default_rng(0).uniform(0, 10, (3, 6, 6)).astype("float32")
    segmenter._run_full_inference(raw, ndim=3, batch_size=1, devices="cpu")
    assert seen["crop"].shape == (3, 3, 6, 6)
    assert np.allclose(seen["crop"][0], seen["crop"][1]) and np.allclose(seen["crop"][0], seen["crop"][2])

    with pytest.raises(ValueError, match="3 channels"):
        segmenter._run_full_inference(np.zeros((3, 6, 6, 2), "float32"), ndim=3, batch_size=1, devices="cpu")


def _stage_3d_ais(
    monkeypatch, embedding_path, initialize=None, calls=None, segmenter=None, device=None, devices=None,
    tile_shape=None, halo=None, norm_bounds=None,
):
    """Drive `automatic_instance_segmentation` for 3d AIS with fakes, capturing the temp-store calls."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {"removed": []} if calls is None else calls
    embedding_model = object()
    embedding_file = _FakeEmbeddingFile()
    embeddings = ImageEmbeddings({
        "features": types.SimpleNamespace(file=embedding_file),
        "input_size": 8,
        "original_size": (8, 8),
    }, store=embedding_file)
    calls["embedding_file"] = embedding_file
    temp_path = "ephemeral-embeddings.zarr"

    def fake_precompute(predictor, raw, **kwargs):
        calls["precompute"] = (predictor, raw, kwargs)
        return embeddings

    monkeypatch.setattr("micro_sam.v2.util.precompute_image_embeddings", fake_precompute)
    monkeypatch.setattr("micro_sam.util.make_temp_embedding_path", lambda: temp_path)
    monkeypatch.setattr("shutil.rmtree", lambda path, **kwargs: calls["removed"].append(path))

    segmenter = segmenter or UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cpu")
    segmenter.initialize = initialize or (lambda raw, ndim, **kwargs: calls.__setitem__("initialize", (raw, kwargs)))
    segmenter.generate = lambda mode, **kwargs: np.ones((2, 8, 8), dtype="uint32")
    raw = np.zeros((2, 8, 8), dtype="uint8")
    result = automatic_instance_segmentation(
        predictor=types.SimpleNamespace(model=embedding_model),
        segmenter=segmenter, input_path=raw, ndim=3, embedding_path=embedding_path, verbose=False,
        device=device, devices=devices, tile_shape=tile_shape, halo=halo, norm_bounds=norm_bounds,
    )
    return calls, embeddings, embedding_model, raw, temp_path, result


def test_automatic_3d_ais_stages_embeddings_without_save_path(monkeypatch):
    calls, embeddings, embedding_model, raw, temp_path, result = _stage_3d_ais(monkeypatch, embedding_path=None)

    predictor, precompute_raw, precompute_kwargs = calls["precompute"]
    assert predictor is embedding_model
    assert precompute_raw is raw
    # The front end owns the ephemeral store: it passes the temp path and removes it after decoding.
    assert precompute_kwargs["save_path"] == temp_path
    assert precompute_kwargs["lazy_loading"] is True
    assert calls["initialize"][1]["image_embeddings"] is embeddings
    assert calls["removed"] == [temp_path]
    assert calls["embedding_file"].closed
    assert (result == 1).all()


def test_automatic_3d_ais_keeps_user_embedding_path(monkeypatch):
    calls, _, _, _, _, _ = _stage_3d_ais(monkeypatch, embedding_path="user.zarr")
    # A caller-provided path is used as-is and never removed.
    assert calls["precompute"][2]["save_path"] == "user.zarr"
    assert calls["removed"] == []
    assert calls["embedding_file"].closed


def test_automatic_3d_ais_keeps_full_3d_tile_shape(monkeypatch):
    tile_shape = (1, 4, 4)
    halo = (0, 1, 1)
    calls, _, _, _, _, _ = _stage_3d_ais(
        monkeypatch, embedding_path=None, tile_shape=tile_shape, halo=halo,
    )

    assert calls["precompute"][2]["tile_shape"] == tile_shape
    assert calls["precompute"][2]["halo"] == halo
    assert calls["initialize"][1]["tile_shape"] == tile_shape
    assert calls["initialize"][1]["halo"] == halo


def test_automatic_3d_ais_forwards_norm_bounds(monkeypatch):
    # The bounds of a larger volume reach the embeddings, so that a block is not normalized by its own bounds.
    norm_bounds = (np.array([100.0]), np.array([900.0]))
    calls, _, _, _, _, _ = _stage_3d_ais(monkeypatch, embedding_path=None, norm_bounds=norm_bounds)
    assert calls["precompute"][2]["norm_bounds"] is norm_bounds


def test_automatic_3d_ais_computes_its_own_norm_bounds_by_default(monkeypatch):
    calls, _, _, _, _, _ = _stage_3d_ais(monkeypatch, embedding_path=None)
    assert calls["precompute"][2]["norm_bounds"] is None


def test_precompute_3d_embeddings_uses_in_plane_tiles_internally(monkeypatch):
    from micro_sam.v2.util import precompute_image_embeddings

    calls = {}

    def fake_compute(input_, predictor, tile_shape, halo, *args, **kwargs):
        calls["tile_shape"] = tile_shape
        calls["halo"] = halo
        return {}

    monkeypatch.setattr("micro_sam.v2.batched_inference._compute_tiled_3d", fake_compute)
    embeddings = precompute_image_embeddings(
        object(), np.zeros((2, 8, 8), dtype="uint8"), ndim=3,
        tile_shape=(1, 4, 4), halo=(0, 1, 1), verbose=False,
    )
    embeddings.close()

    assert calls["tile_shape"] == (4, 4)
    assert calls["halo"] == (1, 1)


def test_precompute_3d_embeddings_requires_full_3d_tile_shape():
    from micro_sam.v2.util import precompute_image_embeddings

    with pytest.raises(ValueError, match="must have 3 entries for 3d data"):
        precompute_image_embeddings(
            object(), np.zeros((2, 8, 8), dtype="uint8"), ndim=3,
            tile_shape=(4, 4), halo=(1, 1), verbose=False,
        )


@pytest.mark.parametrize("embedding_path", [None, "embeddings.zarr"])
@pytest.mark.parametrize(
    "shape,ndim,tile_shape,halo",
    [((8, 8), 2, (4, 4), (1, 1)), ((2, 8, 8), 3, (1, 4, 4), (0, 1, 1))],
)
def test_tiled_apg_reads_its_blocks_from_cached_embeddings_only(
    monkeypatch, shape, ndim, tile_shape, halo, embedding_path,
):
    """Without an embedding path, the blocks encode themselves.

    With an embedding path, the front end caches the embeddings with the tiling of the blocks, and the
    blocks read them, as in the annotator.
    """
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    class TiledAPG:
        _is_decoder_based = True
        _precompute_embeddings_in_frontend = False
        _has_postprocessing_mode = False

        def _inference_devices(self, devices):
            return devices

        def initialize(self, image, ndim, tile_shape, halo, verbose, image_embeddings):
            self.image = image
            self.initialize_args = ndim, tile_shape, halo, verbose, image_embeddings

        def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            return np.ones(shape, dtype="uint32")

    class Embeddings(dict):
        closed = False

        def close(self):
            self.closed = True

    embeddings = Embeddings()
    precompute_calls = []

    def precompute(predictor, raw, **kwargs):
        precompute_calls.append(kwargs)
        return embeddings

    def fail(*args, **kwargs):
        pytest.fail("Tiled APG must not run slice-wise AMG.")

    monkeypatch.setattr("micro_sam.v2.util.precompute_image_embeddings", precompute)
    monkeypatch.setattr("micro_sam.v2.instance_segmentation.amg_3d_segmentation", fail)

    raw = np.zeros(shape, dtype="uint8")
    segmenter = TiledAPG()
    result = automatic_instance_segmentation(
        predictor=object(), segmenter=segmenter, input_path=raw, embedding_path=embedding_path,
        ndim=ndim, tile_shape=tile_shape, halo=halo, devices="cpu", verbose=False,
    )

    assert segmenter.image is raw
    assert segmenter.generate_kwargs == {}
    assert result.shape == shape
    if embedding_path is None:
        assert precompute_calls == []
        assert segmenter.initialize_args == (ndim, tile_shape, halo, False, None)
    else:
        assert len(precompute_calls) == 1
        call = precompute_calls[0]
        assert (call["save_path"], call["ndim"], call["tile_shape"], call["halo"]) == (
            embedding_path, ndim, tile_shape, halo,
        )
        assert segmenter.initialize_args == (ndim, tile_shape, halo, False, embeddings)
        assert embeddings.closed


def test_automatic_3d_ais_removes_temp_store_on_error(monkeypatch):
    calls = {"removed": []}

    def boom(raw, ndim, **kwargs):
        raise RuntimeError("decoder failed")

    with pytest.raises(RuntimeError, match="decoder failed"):
        _stage_3d_ais(monkeypatch, embedding_path=None, initialize=boom, calls=calls)
    # The temp store is removed even when decoding raises.
    assert calls["removed"] == ["ephemeral-embeddings.zarr"]
    assert calls["embedding_file"].closed


def test_inference_device_intent():
    # The 'devices=None' fallback: default pins to the model device. The front end's auto (None)
    # intent fans out (None); an explicit device/list is used as given.
    pin = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cuda:1")
    assert pin._inference_devices(None) == "cuda:1"
    fan_out = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cuda:1", inference_device=None)
    assert fan_out._inference_devices(None) is None
    explicit = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cuda:0", inference_device="cuda:1")
    assert explicit._inference_devices(None) == "cuda:1"
    assert fan_out._inference_devices(["cuda:0", "cuda:1"]) == ["cuda:0", "cuda:1"]


@pytest.mark.parametrize(
    "configured_device,device,devices,expected",
    [
        (None, None, None, None),
        ("cuda:1", None, None, "cuda:1"),
        (None, "cuda:1", None, "cuda:1"),
        ("cuda:0", "cuda:0", ["cuda:1"], ["cuda:1"]),
    ],
)
def test_automatic_ais_uses_same_effective_devices_for_encoder_and_decoder(
    monkeypatch, configured_device, device, devices, expected,
):
    segmenter = UniSAM2InstanceSegmentation(
        _FakeUNETR(img_size=8), device="cuda:0", inference_device=configured_device,
    )
    calls, _, _, _, _, _ = _stage_3d_ais(
        monkeypatch,
        embedding_path=None,
        segmenter=segmenter,
        device=device,
        devices=devices,
    )

    assert calls["precompute"][2]["devices"] == expected
    assert calls["initialize"][1]["devices"] == expected


def test_decoder_3d_zchunks_deep_volume():
    # Regression for the z-tiling fix: a deep volume (small in-plane, not tiled in-plane) must be
    # decoded in bounded z blocks, not all at once, so peak memory stays bounded.
    z, c, h, w = 10, 2, 4, 4

    feats = np.zeros((z, c, h, w), dtype="float32")
    model = _FakeUNETR(img_size=8)
    out = _run_decoder_3d(model, {"features": feats, "original_size": (8, 8)})
    assert out.shape == (5, z, 8, 8)
    assert len(model.call_z) > 1  # chunked along z, not a single whole-stack pass
    # Every decoder call stays within one z block plus the halo on each side.
    assert max(model.call_z) <= DEFAULT_TILE_Z + 2 * DEFAULT_HALO_Z
    # The inner z blocks fully tile the stack (ceil(10 / 4) = 3 blocks).
    assert len(model.call_z) == int(np.ceil(z / DEFAULT_TILE_Z))


def test_block_shape_3d_no_tiling_chunks_z():
    # Deep volume, no in-plane tiling -> chunk along z with the default z block + halo, full in-plane.
    # Regression: this used to be the whole volume as one block, which blew up memory.
    block, halo = _block_shape_and_halo((100, 512, 512), ndim=3, tile_shape=None, halo=None)
    assert block == (DEFAULT_TILE_Z, 512, 512)
    assert halo == (DEFAULT_HALO_Z, 0, 0)


def test_block_shape_3d_no_tiling_shallow_volume():
    # Fewer slices than the default z block -> single z block, no z halo.
    block, halo = _block_shape_and_halo((3, 256, 256), ndim=3, tile_shape=None, halo=None)
    assert block == (3, 256, 256)
    assert halo == (0, 0, 0)


def test_block_shape_2d_no_tiling_single_block():
    block, halo = _block_shape_and_halo((256, 256), ndim=2, tile_shape=None, halo=None)
    assert block == (1, 256, 256)
    assert halo == (0, 0, 0)


def test_block_shape_3d_tiling_uses_tile():
    block, halo = _block_shape_and_halo((50, 1024, 1024), ndim=3, tile_shape=(4, 512, 512), halo=(2, 64, 64))
    assert block == (4, 512, 512)
    assert halo == (2, 64, 64)


def test_block_shape_3d_tiling_rejects_in_plane_only():
    # A 3d tile_shape is always the full (z, y, x); an in-plane (y, x) one is no longer accepted.
    with pytest.raises(ValueError, match="3 entries"):
        _block_shape_and_halo((50, 1024, 1024), ndim=3, tile_shape=(512, 512), halo=(64, 64))


def test_block_shape_3d_matches_predict_with_halo_arity():
    # predict_with_halo asserts len(block_shape) == len(halo) == ndim.
    block, block_halo = _block_shape_and_halo(
        (50, 1024, 1024), ndim=3, tile_shape=(4, 512, 512), halo=(2, 64, 64),
    )
    assert len(block) == len(block_halo) == 3


def test_block_shape_2d_tiling_uses_tile():
    block, halo = _block_shape_and_halo((1024, 1024), ndim=2, tile_shape=(512, 512), halo=(64, 64))
    assert block == (1, 512, 512)
    assert halo == (0, 64, 64)


def test_factory_dispatch_ais():
    # A decoder + 'ais' resolves to the (tiled) decoder-based segmenter. Construction is model-free.
    decoder = object()
    seg = get_instance_segmentation_generator(decoder=decoder, segmentation_mode="ais")
    assert isinstance(seg, UniSAM2InstanceSegmentation)
    assert not isinstance(seg, TiledUniSAM2InstanceSegmentation)
    seg_tiled = get_instance_segmentation_generator(decoder=decoder, is_tiled=True, segmentation_mode="ais")
    assert isinstance(seg_tiled, TiledUniSAM2InstanceSegmentation)


def test_factory_defaults_to_ais_with_decoder():
    # With a decoder and no explicit mode, the factory defaults to AIS.
    assert isinstance(get_instance_segmentation_generator(decoder=object()), UniSAM2InstanceSegmentation)


def test_factory_amg_dispatch(monkeypatch):
    # 'amg' (and the no-decoder default) route to get_amg_segmenter with the SAM2 model. Stub it so
    # the dispatch is tested without building a real SAM2 mask generator.
    sentinel = object()
    calls = {}

    def fake_get_amg(model, is_tiled=False, **kwargs):
        calls["model"], calls["is_tiled"] = model, is_tiled
        return sentinel

    monkeypatch.setattr("micro_sam.v2.instance_segmentation.get_amg_segmenter", fake_get_amg)
    model = object()
    assert get_instance_segmentation_generator(model=model, is_tiled=True, segmentation_mode="amg") is sentinel
    assert calls == {"model": model, "is_tiled": True}
    # No decoder and no mode also defaults to AMG.
    assert get_instance_segmentation_generator(model=model) is sentinel


def test_retile_generator_swaps_the_tiling_variant():
    from micro_sam.v2.instance_segmentation import retile_instance_segmentation_generator

    decoder = object()
    untiled = get_instance_segmentation_generator(decoder=decoder, segmentation_mode="ais")
    assert isinstance(untiled, UniSAM2InstanceSegmentation)
    assert not isinstance(untiled, TiledUniSAM2InstanceSegmentation)

    # The same tiling is a no-op, the other one swaps in the matching class built from the same decoder.
    assert retile_instance_segmentation_generator(untiled, is_tiled=False) is untiled
    tiled = retile_instance_segmentation_generator(untiled, is_tiled=True)
    assert isinstance(tiled, TiledUniSAM2InstanceSegmentation)

    # The counterpart is cached, so swapping back and forth reuses the same two objects.
    assert retile_instance_segmentation_generator(untiled, is_tiled=True) is tiled
    assert retile_instance_segmentation_generator(tiled, is_tiled=False) is untiled

    # A generator built by hand carries no config, so it is left alone rather than silently replaced.
    handmade = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cpu")
    assert retile_instance_segmentation_generator(handmade, is_tiled=True) is handmade


@pytest.fixture
def precompute_calls(monkeypatch):
    """Stands in for the encoder, which the decoder-based front-end always runs first."""
    calls = []

    class Embeddings(dict):
        def close(self):
            pass

    def precompute(predictor, raw, **kwargs):
        calls.append(kwargs)
        return Embeddings(features=raw)

    monkeypatch.setattr("micro_sam.v2.util.precompute_image_embeddings", precompute)
    return calls


@pytest.mark.parametrize(
    "shape, expect_tiled",
    [((2048, 2048), True), ((769, 100), True), ((768, 768), False), ((256, 256), False)],
)
def test_inference_tiles_large_images_by_default(precompute_calls, shape, expect_tiled):
    """The headless front-end applies the same size cutoff as the GUI, and swaps the segmenter.

    It decodes from precomputed embeddings like the GUI, also without an embedding path. It keeps
    them in memory for an untiled image, and in an ephemeral store for a tiled image.
    """
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
    from micro_sam.v2.util import DEFAULT_TILE_SHAPE, DEFAULT_HALO

    calls = {}
    untiled = get_instance_segmentation_generator(decoder=_FakeUNETR(img_size=8), segmentation_mode="ais")

    def track(segmenter):
        segmenter.initialize = lambda raw, ndim, **kwargs: calls.update(
            tile_shape=kwargs.get("tile_shape"), halo=kwargs.get("halo"), used=segmenter,
            image_embeddings=kwargs.get("image_embeddings"),
        )
        segmenter.generate = lambda mode, **kwargs: np.ones(shape, dtype="uint32")
        return segmenter

    track(untiled)
    track(retile_instance_segmentation_generator(untiled, is_tiled=True))

    automatic_instance_segmentation(
        predictor=types.SimpleNamespace(model=object()), segmenter=untiled,
        input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
    )

    assert isinstance(calls["used"], TiledUniSAM2InstanceSegmentation) is expect_tiled
    assert calls["tile_shape"] == (DEFAULT_TILE_SHAPE if expect_tiled else None)
    assert calls["halo"] == (DEFAULT_HALO if expect_tiled else None)

    assert len(precompute_calls) == 1
    precompute = precompute_calls[0]
    assert precompute["tile_shape"] == calls["tile_shape"] and precompute["halo"] == calls["halo"]
    assert (precompute["save_path"] is not None) is expect_tiled  # an untiled image stays in memory
    assert precompute["lazy_loading"] is expect_tiled
    assert calls["image_embeddings"]["features"].shape == shape


@pytest.mark.parametrize(
    "shape, ndim, expect_array, expect_spatial, expect_tiled",
    [
        # A channels-first image must be read as an image, not as a 3-slice volume: before it was
        # normalized the spatial shape came out as (3, 700) and the 2048-wide X axis was never seen.
        ((3, 700, 2048), 2, (700, 2048, 3), (700, 2048), True),
        ((3, 700, 700), 2, (700, 700, 3), (700, 700), False),
        # RGB without an explicit ndim is an image, not a 2048-slice volume.
        ((2048, 2048, 3), None, (2048, 2048, 3), (2048, 2048), True),
        ((700, 700, 3), None, (700, 700, 3), (700, 700), False),
        # 2- and 4-channel inputs are mapped to RGB, and singleton axes are squeezed out.
        ((700, 2048, 2), None, (700, 2048, 3), (700, 2048), True),
        ((1, 700, 2048), None, (700, 2048), (700, 2048), True),
        # Plain images are untouched. (Volumes go through the 3d staging path, covered separately.)
        ((2048, 2048), 2, (2048, 2048), (2048, 2048), True),
        ((768, 768), 2, (768, 768), (768, 768), False),
    ],
)
def test_inference_normalizes_the_channel_axis(
    precompute_calls, shape, ndim, expect_array, expect_spatial, expect_tiled,
):
    """The headless path reads the same array the GUI does, so tiling sees the real spatial axes."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
    from micro_sam.v2.util import DEFAULT_TILE_SHAPE

    calls = {}
    untiled = get_instance_segmentation_generator(decoder=_FakeUNETR(img_size=8), segmentation_mode="ais")
    for segmenter in (untiled, retile_instance_segmentation_generator(untiled, is_tiled=True)):
        segmenter.initialize = lambda raw, _s=segmenter, **kwargs: calls.update(
            array=raw.shape, ndim=kwargs.get("ndim"), tile_shape=kwargs.get("tile_shape"),
        )
        segmenter.generate = lambda mode, **kwargs: np.ones((4, 4), dtype="uint32")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the 4-channel mapping warns, which is not what is tested here
        automatic_instance_segmentation(
            predictor=types.SimpleNamespace(model=object()), segmenter=untiled,
            input_path=np.zeros(shape, dtype="uint8"), ndim=ndim, verbose=False,
        )

    assert calls["array"] == expect_array
    assert calls["ndim"] == len(expect_spatial)
    assert calls["tile_shape"] == (DEFAULT_TILE_SHAPE if expect_tiled else None)


def test_headless_and_gui_read_the_same_array():
    """Both front-ends share one normalizer, so they cannot disagree on the spatial axes."""
    from micro_sam.util import prepare_annotation_image
    from micro_sam.sam_annotator.util import prepare_annotation_image as gui_prepare

    assert gui_prepare is prepare_annotation_image


def test_inference_does_not_claim_tiling_a_handmade_segmenter_cannot_do(precompute_calls):
    """A segmenter built by hand cannot be swapped, so auto-tiling backs off instead of being dropped."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}
    shape = (2048, 2048)
    segmenter = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cpu")
    segmenter.initialize = lambda raw, ndim, **kwargs: calls.update(tile_shape=kwargs.get("tile_shape"))
    segmenter.generate = lambda mode, **kwargs: np.ones(shape, dtype="uint32")

    with pytest.warns(UserWarning, match="cannot be swapped"):
        automatic_instance_segmentation(
            predictor=types.SimpleNamespace(model=object()), segmenter=segmenter,
            input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
        )
    # It must not be handed a tile shape whose in-plane entries it would ignore.
    assert calls["tile_shape"] is None


def test_inference_tiling_can_be_turned_off(precompute_calls):
    """An all-zero tile shape runs a large image in one piece, overriding the size cutoff."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}
    shape = (2048, 2048)
    untiled = get_instance_segmentation_generator(decoder=_FakeUNETR(img_size=8), segmentation_mode="ais")
    for segmenter in (untiled, retile_instance_segmentation_generator(untiled, is_tiled=True)):
        segmenter.initialize = lambda raw, ndim, _s=segmenter, **kwargs: calls.update(
            tile_shape=kwargs.get("tile_shape"), used=_s,
        )
        segmenter.generate = lambda mode, **kwargs: np.ones(shape, dtype="uint32")

    automatic_instance_segmentation(
        predictor=types.SimpleNamespace(model=object()), segmenter=untiled,
        input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
        tile_shape=(0, 0), halo=(0, 0),
    )
    assert calls["used"] is untiled
    assert calls["tile_shape"] is None


def test_factory_invalid_and_missing_args():
    with pytest.raises(ValueError):
        get_instance_segmentation_generator(decoder=object(), segmentation_mode="bogus")
    with pytest.raises(ValueError):  # 'ais' requires a decoder
        get_instance_segmentation_generator(segmentation_mode="ais")
    with pytest.raises(ValueError):  # 'amg' requires a model
        get_instance_segmentation_generator(segmentation_mode="amg")


def test_get_decoder_requires_a_source():
    # A base backbone with neither a checkpoint nor a registered decoder cannot resolve a decoder.
    with pytest.raises(ValueError):
        get_decoder("hvit_t")


def test_unisam2_string_encoder_defaults_to_cpu(monkeypatch):
    from micro_sam.v2.models import util as models_util

    requested_devices = []

    def get_sam2_model(**kwargs):
        requested_devices.append(kwargs["device"])
        return types.SimpleNamespace(image_encoder=torch.nn.Linear(1, 1))

    monkeypatch.setattr(models_util, "get_sam2_model", get_sam2_model)

    model = models_util.UniSAM2(encoder="hvit_t", initial_features=4)

    assert requested_devices == [torch.device("cpu")]
    assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}


def test_unisam2_uses_one_device(monkeypatch):
    from micro_sam.v2.models import util as models_util

    def get_sam2_model(**kwargs):
        return types.SimpleNamespace(image_encoder=torch.nn.Linear(1, 1, device=kwargs["device"]))

    monkeypatch.setattr(models_util, "get_device", lambda device: device)
    monkeypatch.setattr(models_util, "get_sam2_model", get_sam2_model)

    model = models_util.UniSAM2(encoder="hvit_t", initial_features=4, device="meta")

    assert {parameter.device.type for parameter in model.parameters()} == {"meta"}


def test_get_decoder_preserves_the_peft_encoder_architecture(tmp_path, monkeypatch):
    from micro_sam.v2 import util as v2_util
    from micro_sam.v2.models import peft_sam2
    from micro_sam.v2.models import util as models_util

    class FakeUniSAM2:
        def __init__(self, encoder, output_channels, initial_features=64, device=None):
            self.encoder = encoder

        def load_state_dict(self, state):
            self.state = state

        def eval(self):
            return self

    built_encoder = object()
    requested_model_types = []

    def get_sam2_model(model_type, **kwargs):
        requested_model_types.append(model_type)
        return types.SimpleNamespace(image_encoder=built_encoder)

    monkeypatch.setattr(v2_util, "get_sam2_model", get_sam2_model)
    monkeypatch.setattr(models_util, "UniSAM2", FakeUniSAM2)
    monkeypatch.setattr(peft_sam2, "PEFT_Sam2", lambda model, **kwargs: types.SimpleNamespace(sam=model))

    checkpoint = tmp_path / "decoder.pt"
    model_state = {"out_conv.weight": torch.zeros(5, 64, 1, 1, 1)}
    torch.save(
        {"model_state": model_state, "peft_kwargs": {"rank": 2, "peft_module": "LoRASurgery"}}, checkpoint
    )

    decoder = get_decoder("hvit_l", checkpoint=checkpoint, encoder=object())

    assert requested_model_types == ["hvit_l"]
    assert decoder.encoder is built_encoder


def test_get_unisam2_model_converts_automatic_qlora_state(tmp_path, monkeypatch):
    from micro_sam.v2 import util as v2_util
    from micro_sam.v2.models import peft_sam2
    from micro_sam.v2.models import util as models_util
    from micro_sam.v2.instance_segmentation import get_unisam2_model

    class FakeUniSAM2(torch.nn.Module):
        def __init__(self, encoder, output_channels, initial_features=64, device=None):
            super().__init__()
            self.encoder = torch.nn.Module()
            self.encoder.inner = torch.nn.Module()
            self.encoder.inner.frozen_weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]), requires_grad=False)
            self.encoder.inner.adapter_weight = torch.nn.Parameter(torch.tensor([0.0]))
            self.decoder_weight = torch.nn.Parameter(torch.tensor([0.0]))
            self.out_conv = torch.nn.Conv3d(initial_features, output_channels, 1)

    monkeypatch.setattr(v2_util, "get_sam2_model", lambda **kwargs: types.SimpleNamespace(image_encoder=object()))
    monkeypatch.setattr(models_util, "UniSAM2", FakeUniSAM2)
    monkeypatch.setattr(peft_sam2, "PEFT_Sam2", lambda model, **kwargs: types.SimpleNamespace(sam=model))

    checkpoint = tmp_path / "automatic-qlora.pt"
    torch.save(
        {
            "model_state": {
                "encoder.inner.frozen_weight": torch.tensor([9], dtype=torch.uint8),
                "encoder.inner.frozen_weight.quant_state.bitsandbytes__nf4": torch.tensor([8]),
                "encoder.inner.adapter_weight": torch.tensor([3.0]),
                "decoder_weight": torch.tensor([4.0]),
                "out_conv.weight": torch.zeros(5, 64, 1, 1, 1),
                "out_conv.bias": torch.zeros(5),
            },
            "peft_kwargs": {"rank": 2, "peft_module": "LoRASurgery", "quantize": True},
        },
        checkpoint,
    )

    model = get_unisam2_model(checkpoint, encoder="hvit_t")

    assert torch.equal(model.encoder.inner.frozen_weight, torch.tensor([1.0, 2.0]))
    assert torch.equal(model.encoder.inner.adapter_weight, torch.tensor([3.0]))
    assert torch.equal(model.decoder_weight, torch.tensor([4.0]))


def test_train_automatic_multi_gpu_preserves_peft_positional_slot():
    from micro_sam.v2.training.training import train_automatic_multi_gpu

    parameters = list(inspect.signature(train_automatic_multi_gpu).parameters)

    assert parameters[17:19] == ["peft_kwargs", "initial_features"]


class _AttrArray(np.ndarray):
    """A numpy array carrying a zarr-like `.attrs` dict, to mimic a per-tile embedding dataset."""

    def __new__(cls, data, attrs):
        obj = np.asarray(data).view(cls)
        obj.attrs = attrs
        return obj


class _FakeFeatsGroup:
    """Mimic a zarr features group: per-tile datasets keyed by str(tile_id), plus tiling attrs."""

    def __init__(self, tiles, attrs):
        self._tiles = tiles
        self.attrs = attrs

    def __getitem__(self, key):
        return self._tiles[key]


def test_tiled_decoder_2d_stitches_all_tiles():
    # A (8, 8) image tiled into four (4, 4) tiles (no halo): the tiled AIS decoder must decode each
    # tile through the class (_run_decoder_2d) and stitch them into a (5, 8, 8) prediction.
    c, h, w = 2, 2, 2
    tile_shape, shape = (4, 4), (8, 8)
    tiles = {
        str(tid): _AttrArray(np.zeros((1, c, h, w), dtype="float32"), {"original_size": tile_shape})
        for tid in range(4)
    }
    feats_group = _FakeFeatsGroup(tiles, {"shape": shape, "tile_shape": tile_shape, "halo": (0, 0)})

    model = _FakeUNETR(img_size=8)
    segmenter = TiledUniSAM2InstanceSegmentation(model, device="cpu")
    out = segmenter._run_decoder_tiled_2d({"features": feats_group})
    assert out.shape == (5, *shape)
    assert len(model.call_z) == 4  # one decoder pass per tile


@pytest.mark.parametrize("devices,expected", [(None, "cuda:1"), ("cpu", "cpu")])
def test_configured_device_is_used_when_no_devices_are_given(devices, expected, monkeypatch):
    # Regression: the batched decoder paths only forwarded 'devices', so the device the segmenter was
    # constructed with was silently replaced by the model's device (or by all visible GPUs).
    import micro_sam.v2.batched_inference as batched_inference

    forwarded = {}

    def fake_decode(model, image_embeddings, **kwargs):
        forwarded["devices"] = kwargs["devices"]
        return np.zeros((5, 1, 8, 8), dtype="float32")

    monkeypatch.setattr(batched_inference, "_decode_volume_embeddings", fake_decode)
    segmenter = UniSAM2InstanceSegmentation(_FakeUNETR(img_size=8), device="cuda:1")
    segmenter._run_decoder_3d({"features": np.zeros((1, 2, 4, 4), dtype="float32")}, devices=devices)
    assert forwarded["devices"] == expected


class _RecordingOutput:
    """Stands in for the decoder output tensor and records the conversions applied to it."""

    def __init__(self, array, calls):
        self._array = array
        self._calls = calls

    def detach(self):
        self._calls.append("detach")
        return self

    def cpu(self):
        self._calls.append("cpu")
        return self

    def float(self):
        self._calls.append("float")
        return self

    def numpy(self):
        return self._array


class _RecordingModel:
    def __init__(self, output):
        self.encoder = types.SimpleNamespace(img_size=8)
        self._output = output

    def __call__(self, x):
        return self._output


def test_decoder_output_is_moved_to_cpu_before_the_float_cast():
    # Casting on the device would hold an fp32 copy of the whole output next to the fp16 one,
    # cancelling out the memory that fp16 inference saves.
    calls = []
    array = np.zeros((1, 5, 1, 8, 8), dtype="float32")
    model = _RecordingModel(_RecordingOutput(array, calls))

    out = _decode_3d_feature_batch(model, torch.zeros((1, 1, 2, 4, 4)), (8, 8), "cpu")

    assert out is array
    assert calls == ["detach", "cpu", "float"]


def test_decoder_width_mismatch_names_torch_em():
    """An outdated torch-em builds a fixed-width decoder; say so instead of dumping size mismatches."""
    from micro_sam.v2.instance_segmentation import CONFIGURABLE_DECODER_WIDTH_VERSION, _check_decoder_width

    # Only 'out_conv.weight.shape[1]' is read, so a bare namespace stands in for the built model.
    model = types.SimpleNamespace(out_conv=types.SimpleNamespace(weight=torch.zeros(5, 64, 1, 1, 1)))

    _check_decoder_width(model, 64)  # Matching width: no error.

    with pytest.raises(RuntimeError) as excinfo:
        _check_decoder_width(model, 32)
    message = str(excinfo.value)
    assert "torch-em" in message
    assert CONFIGURABLE_DECODER_WIDTH_VERSION in message
    assert "64" in message and "32" in message


def test_decoder_width_check_skips_models_without_out_conv():
    """The check is a diagnostic, so a module that has no 'out_conv' passes through it untouched."""
    from micro_sam.v2.instance_segmentation import _check_decoder_width

    _check_decoder_width(types.SimpleNamespace(), 32)


def test_automatic_tracking_checks_trackastra_before_segmenting(monkeypatch):
    from micro_sam.v2 import automatic_segmentation

    def missing_trackastra():
        raise RuntimeError("Automatic tracking requires trackastra.")

    monkeypatch.setattr("micro_sam.v1.multi_dimensional_segmentation._require_trackastra", missing_trackastra)
    monkeypatch.setattr(
        automatic_segmentation, "automatic_instance_segmentation",
        lambda **kwargs: pytest.fail("The frames were segmented."),
    )

    with pytest.raises(RuntimeError, match="requires trackastra"):
        automatic_segmentation.automatic_tracking(
            predictor=None, segmenter=None, input_path=np.zeros((2, 8, 8), dtype="float32"), verbose=False,
        )


@pytest.fixture
def failed_trackastra_import(monkeypatch):
    """The state of the module after its import of trackastra failed. The fixture restores the state after the test."""
    import micro_sam.v1.multi_dimensional_segmentation as mds

    for name in ("Trackastra", "graph_to_ctc", "graph_to_napari_tracks"):
        monkeypatch.setattr(mds, name, None)
    monkeypatch.setattr(mds, "TRACKASTRA_IMPORT_ERROR", ModuleNotFoundError("No module named 'trackastra'"))
    return mds


def test_require_trackastra_retries_a_failed_import(failed_trackastra_import, monkeypatch):
    # For example, the user installed trackastra while napari was open.
    import sys
    import types

    mds = failed_trackastra_import
    model, tracking = types.ModuleType("trackastra.model"), types.ModuleType("trackastra.tracking")
    model.Trackastra = object()
    tracking.graph_to_ctc = tracking.graph_to_napari_tracks = lambda *args: None
    monkeypatch.setitem(sys.modules, "trackastra", types.ModuleType("trackastra"))
    monkeypatch.setitem(sys.modules, "trackastra.model", model)
    monkeypatch.setitem(sys.modules, "trackastra.tracking", tracking)

    mds._require_trackastra()
    assert mds.Trackastra is model.Trackastra
    assert mds.TRACKASTRA_IMPORT_ERROR is None


def test_require_trackastra_reports_a_missing_package(failed_trackastra_import, monkeypatch):
    import sys

    for name in ("trackastra", "trackastra.model", "trackastra.tracking"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(RuntimeError, match="pip install trackastra"):
        failed_trackastra_import._require_trackastra()


def test_require_trackastra_reports_a_broken_dependency(failed_trackastra_import, monkeypatch):
    import sys
    import types

    def raise_numpy_error(name):
        raise RuntimeError("Numpy is not available")

    broken = types.ModuleType("trackastra.model")
    broken.__getattr__ = raise_numpy_error
    monkeypatch.setitem(sys.modules, "trackastra", types.ModuleType("trackastra"))
    monkeypatch.setitem(sys.modules, "trackastra.model", broken)
    monkeypatch.setattr("micro_sam.v1.multi_dimensional_segmentation.find_spec", lambda name: object())
    with pytest.raises(RuntimeError, match="fails to import: Numpy is not available"):
        failed_trackastra_import._require_trackastra()
