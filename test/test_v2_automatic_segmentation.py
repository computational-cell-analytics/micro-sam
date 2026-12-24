import os
import types
import warnings
from pathlib import Path
from contextlib import nullcontext

import pytest
import zarr
import numpy as np

import torch

from micro_sam._model_settings import DEFAULT_POSTPROCESSING
from micro_sam.v2.postprocessing import (
    default_postprocessing, flow_instance_segmentation, multicut_boundary_map, multicut_segmentation,
)
from micro_sam.v2.util import ImageEmbeddings
from micro_sam.v2.instance_segmentation import (
    _set_image_predictor_from_backbone, AutomaticMaskGenerationSegmenter, InstanceSegmentationWithDecoder,
    TiledAutomaticMaskGenerationSegmenter, amg_3d_segmentation,
    get_instance_segmentation_generator, get_decoder, retile_instance_segmentation_generator,
)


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


def test_dense_tem_preset_replaces_the_dense_defaults(monkeypatch):
    """The 'tem' preset selects its own multicut parameters, and a given parameter still replaces its value."""
    from micro_sam.v2 import postprocessing

    for backbone, modes in DEFAULT_POSTPROCESSING["cells"].items():
        assert default_postprocessing(f"{backbone}_cells", "dense", preset="tem") == modes["dense_tem"]
        assert modes["dense_tem"] != modes["dense"]
    for model_type, mode, preset in (("hvit_s_em_mito", "dense", "tem"), ("hvit_s_cells", "dense", "sem")):
        with pytest.raises(ValueError):
            default_postprocessing(model_type, mode, preset=preset)

    seen = []

    def record(parameters, defaults, optional=()):
        seen.append(dict(defaults, **parameters))
        raise RuntimeError("resolved")

    monkeypatch.setattr(postprocessing, "_resolve_parameters", record)
    prediction = np.zeros((5, 2, 16, 16), dtype="float32")
    for kwargs in ({}, {"preset": "tem"}, {"preset": "tem", "beta": 0.3}):
        with pytest.raises(RuntimeError, match="resolved"):
            multicut_segmentation(prediction, model_type="hvit_s_cells", verbose=False, **kwargs)
    tables = DEFAULT_POSTPROCESSING["cells"]["hvit_s"]
    assert seen == [tables["dense"], tables["dense_tem"], dict(tables["dense_tem"], beta=0.3)]
    assert "preset" in postprocessing.postprocessing_parameter_names("hvit_s_cells", "dense")


def test_multicut_segmentation_reports_slice_progress_to_callbacks(capsys):
    rng = np.random.default_rng(0)
    prediction = rng.random((5, 3, 16, 16)).astype("float32")
    prediction[1:4] = rng.standard_normal((3, 3, 16, 16))
    stages = []

    def pbar_init(total, description):
        stages.append([description, total, 0])

    def pbar_update(n):
        stages[-1][2] += n

    multicut_segmentation(prediction, num_workers=2, pbar_init=pbar_init, pbar_update=pbar_update)

    # The over-segmentation reports one step per slice to the callbacks and not to the terminal.
    assert ["Slice-wise oversegmentation", 3, 3] in stages
    assert "Slice-wise oversegmentation" not in capsys.readouterr().err


def _cut_object(shape=(8, 24, 24)):
    """An object that fills the volume, with its flow pointing out of the volume (its centre lies outside)."""
    foreground = np.ones(shape, dtype="float32")
    distances = np.zeros((3, *shape), dtype="float32")
    distances[2] = 1.0  # The flow is the negated distance: every voxel moves towards x = 0 and leaves the volume.
    return foreground, distances


def _flow_segmentation(foreground, distances, **parameters):
    prediction = np.concatenate([foreground[None], distances, np.zeros_like(foreground)[None]])
    return flow_instance_segmentation(
        prediction, foreground_threshold=0.5, dt=1.0, sigma=1.0, min_size=10, foreground_weight=1.0,
        spacing=None, boundary_weight=None, boundary_mask_threshold=None, verbose=False, **parameters,
    )


def test_flow_segmentation_keeps_an_object_without_a_seed():
    foreground, distances = _cut_object()
    seg = _flow_segmentation(foreground, distances, n_iter=20, density_threshold=1e6)
    assert np.unique(seg[seg > 0]).tolist() == [1]
    assert (seg > 0).all()


def test_flow_segmentation_drops_an_object_without_a_seed_when_disabled():
    foreground, distances = _cut_object()
    seg = _flow_segmentation(foreground, distances, n_iter=20, density_threshold=1e6, fill_unseeded=False)
    assert seg.max() == 0


def test_flow_segmentation_seeds_only_the_regions_without_a_seed():
    # Two separate objects: the left one has a seed at its centre; the right one touches the border at x = 47 and
    # its flow leaves the volume there, so it has none.
    shape = (8, 24, 48)
    foreground = np.zeros(shape, dtype="float32")
    foreground[:, 4:20, 2:20] = 1.0
    foreground[:, 4:20, 28:48] = 1.0
    distances = np.zeros((3, *shape), dtype="float32")
    zz, yy, xx = np.meshgrid(*(np.arange(n, dtype="float32") for n in shape), indexing="ij")
    left = foreground.astype(bool) & (xx < 24)
    for axis, (grid, centre) in enumerate(zip((zz, yy, xx), (3.5, 11.5, 10.5))):
        distances[axis][left] = (grid - centre)[left] / 10.0
    distances[2][foreground.astype(bool) & (xx >= 24)] = -1.0
    seg = _flow_segmentation(foreground, distances, n_iter=50, density_threshold=50.0)
    assert len(np.unique(seg[:, 4:20, 2:20])) == 1 and seg[4, 12, 10] > 0
    assert len(np.unique(seg[:, 4:20, 28:48])) == 1 and seg[4, 12, 37] > 0
    assert seg[4, 12, 10] != seg[4, 12, 37]


def test_flow_segmentation_does_not_fill_an_unseeded_region_inside():
    # A blob inside the volume whose flow converges nowhere gets no seed and stays background.
    shape = (8, 24, 24)
    foreground = np.zeros(shape, dtype="float32")
    foreground[2:6, 8:16, 8:16] = 1.0
    distances = np.zeros((3, *shape), dtype="float32")
    seg = _flow_segmentation(foreground, distances, n_iter=20, density_threshold=1e6)
    assert seg.max() == 0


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
    segmenter._mask_generator = types.SimpleNamespace(predictor=types.SimpleNamespace())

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

    def fake_set_precomputed(predictor, image_embeddings, tile_id=None):
        # The size of a tile holds its padding, see `micro_sam.v2.util.tile_size`.
        from micro_sam.v2.transforms.resize import TileSize
        predictor._orig_hw = [TileSize((4, 4), ((0, 0), (0, 0)))]

    monkeypatch.setattr("micro_sam.v2.instance_segmentation.set_precomputed", fake_set_precomputed)
    return temporary_paths, embedding_files, save_paths


def test_tiled_amg_removes_implicit_embedding_store(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, save_paths = _mock_tiled_amg_embeddings(monkeypatch, tmp_path)

    segmenter.initialize(np.zeros((4, 4), dtype="uint8"), tile_shape=(4, 4), halo=(0, 0), verbose=False)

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
        segmenter.initialize(np.zeros((4, 4), dtype="uint8"), tile_shape=(4, 4), halo=(0, 0), verbose=False)

    assert not temporary_paths[0].exists()
    assert embedding_files[0].closed
    assert not segmenter._is_initialized


def test_tiled_amg_removes_implicit_store_on_encoder_error(monkeypatch, tmp_path):
    segmenter = _make_tiled_amg_segmenter()
    temporary_paths, embedding_files, _ = _mock_tiled_amg_embeddings(monkeypatch, tmp_path, fail_precompute=True)

    with pytest.raises(RuntimeError, match="encoder failed"):
        segmenter.initialize(np.zeros((4, 4), dtype="uint8"), tile_shape=(4, 4), halo=(0, 0), verbose=False)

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


def _stage_3d_ais(segmenter=None, **kwargs):
    """Run `automatic_instance_segmentation` for 3d AIS and return the arguments of `initialize`."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}
    segmenter = segmenter or InstanceSegmentationWithDecoder(object(), device="cpu")
    segmenter.initialize = lambda raw, ndim, **init_kwargs: calls.update(init_kwargs)
    segmenter.generate = lambda mode, **generate_kwargs: np.ones((2, 8, 8), dtype="uint32")
    automatic_instance_segmentation(
        predictor=None, segmenter=segmenter, input_path=np.zeros((2, 8, 8), dtype="uint8"), ndim=3, verbose=False,
        **kwargs,
    )
    return calls


def test_generate_rejects_an_unknown_mode_for_a_stored_prediction():
    segmenter = InstanceSegmentationWithDecoder(object(), device="cpu")
    segmenter.set_state({"prediction": np.zeros((5, 8, 8), dtype="float32")})
    with pytest.raises(ValueError, match="Invalid postprocessing mode 'desne'"):
        segmenter.generate(mode="desne")


def test_automatic_ais_rejects_an_unknown_mode_before_the_inference():
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    segmenter = InstanceSegmentationWithDecoder(object(), device="cpu")
    segmenter.initialize = lambda *args, **kwargs: pytest.fail("The inference ran.")
    with pytest.raises(ValueError, match="Invalid postprocessing mode 'desne'"):
        automatic_instance_segmentation(
            predictor=None, segmenter=segmenter, input_path=np.zeros((8, 8), dtype="uint8"), ndim=2,
            mode="desne", verbose=False,
        )


def test_automatic_tracking_rejects_an_unknown_mode_before_the_inference(monkeypatch):
    from micro_sam.v2 import automatic_segmentation

    monkeypatch.setattr("micro_sam.v1.multi_dimensional_segmentation._require_trackastra", lambda: None)
    monkeypatch.setattr(
        "micro_sam.precompute_state.get_decoder_predictions", lambda *args, **kwargs: pytest.fail("The inference ran."),
    )
    segmenter = InstanceSegmentationWithDecoder(object(), device="cpu")
    # The mode is checked before the parameter names: an unknown name otherwise gives a TypeError.
    with pytest.raises(ValueError, match="Invalid postprocessing mode 'desne'"):
        automatic_segmentation.automatic_tracking(
            predictor=None, segmenter=segmenter, input_path=np.zeros((2, 8, 8), dtype="uint8"),
            mode="desne", verbose=False, not_a_parameter=1,
        )


def test_automatic_3d_ais_splits_the_tile_shape_into_z_block_and_tiles():
    calls = _stage_3d_ais(tile_shape=(1, 8, 8), halo=(0, 1, 1))
    assert (calls["z_block"], calls["z_halo"]) == (1, 0)
    assert calls["tile_shape"] == (8, 8) and calls["halo"] == (1, 1)

    # Without a tile shape the decoder selects the Z block.
    calls = _stage_3d_ais()
    assert calls["tile_shape"] is None and calls["z_block"] is None


def test_automatic_3d_ais_forwards_norm_bounds():
    # The bounds of a larger volume reach the encoder, so that a block is not normalized by its own bounds.
    norm_bounds = (np.array([100.0]), np.array([900.0]))
    assert _stage_3d_ais(norm_bounds=norm_bounds)["norm_bounds"] is norm_bounds


@pytest.mark.parametrize("engine, ndim, mode, valid", [
    ("ais", 2, "sparse", {"foreground_threshold": 0.5, "num_workers": 2}),
    ("ais", 3, "sparse", {"spacing": (4, 1, 1)}),
    ("ais", 3, "dense", {"beta": 0.6, "boundary_weight": None}),
    ("amg", 2, "sparse", {"min_object_size": 10}),
    ("amg", 3, "sparse", {"min_object_size": 10, "gap_closing": 2}),
    ("apg", 2, "sparse", {"candidate_threshold": 0.5}),
])
@pytest.mark.parametrize("is_tiled", [False, True])
def test_unknown_parameters_fail_before_the_inference(engine, ndim, mode, valid, is_tiled):
    from micro_sam.v2.automatic_prompt_generation import AutomaticPromptGenerator, TiledAutomaticPromptGenerator
    from micro_sam.v2.automatic_segmentation import _check_generate_kwargs, automatic_instance_segmentation

    classes = {
        "ais": (InstanceSegmentationWithDecoder, InstanceSegmentationWithDecoder),
        "amg": (AutomaticMaskGenerationSegmenter, TiledAutomaticMaskGenerationSegmenter),
        "apg": (AutomaticPromptGenerator, TiledAutomaticPromptGenerator),
    }
    segmenter = object.__new__(classes[engine][is_tiled])
    segmenter._model_type = "hvit_t_cells"
    segmenter.initialize = lambda *args, **kwargs: pytest.fail("The inference ran.")

    _check_generate_kwargs(segmenter, mode, ndim, valid)
    tiling = {"tile_shape": (8, 8), "halo": (0, 0)} if is_tiled else {}
    with pytest.raises(TypeError, match="Unknown post-processing parameters: embedding_path"):
        automatic_instance_segmentation(
            predictor=None, segmenter=segmenter, input_path=np.zeros((2, 16, 16)[-ndim:], dtype="uint8"), ndim=ndim,
            mode=mode, verbose=False, embedding_path="embeddings.zarr", **valid, **tiling,
        )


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


@pytest.mark.parametrize("with_prediction_path", [False, True])
@pytest.mark.parametrize(
    "shape,ndim,tile_shape,halo",
    [((16, 16), 2, (8, 8), (1, 1)), ((2, 16, 16), 3, (1, 8, 8), (0, 1, 1))],
)
def test_decoder_based_segmenter_gets_a_prediction_store(tmp_path, shape, ndim, tile_shape, halo, with_prediction_path):
    """A volume or a tiled image keeps the prediction in a Zarr: the one of the caller, or a temporary one."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    class TiledAPG:
        _is_decoder_based = True
        _has_postprocessing_mode = False
        cleared = False

        def _inference_devices(self, devices):
            return devices

        def initialize(self, image, ndim, save_path, **kwargs):
            self.image, self.save_path, self.kwargs = image, save_path, kwargs
            os.makedirs(save_path)

        def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            return np.ones(shape, dtype="uint32")

        def clear_state(self):
            self.cleared = True

    raw = np.zeros(shape, dtype="uint8")
    segmenter = TiledAPG()
    prediction_path = str(tmp_path / "predictions.zarr") if with_prediction_path else None
    result = automatic_instance_segmentation(
        predictor=object(), segmenter=segmenter, input_path=raw, decoder_prediction_path=prediction_path,
        ndim=ndim, tile_shape=tile_shape, halo=halo, devices="cpu", verbose=False,
    )

    assert segmenter.image is raw
    assert segmenter.generate_kwargs == {}
    assert result.shape == shape
    assert segmenter.cleared
    # The segmenter gets the in-plane tiling. The Z entry of a 3D tile shape is the Z block.
    assert (segmenter.kwargs["tile_shape"], segmenter.kwargs["halo"]) == (tile_shape[-2:], halo[-2:])
    assert (segmenter.kwargs["z_block"], segmenter.kwargs["z_halo"]) == ((1, 0) if ndim == 3 else (None, None))
    if with_prediction_path:
        assert segmenter.save_path == prediction_path and os.path.exists(prediction_path)
    else:
        assert not os.path.exists(segmenter.save_path)


@pytest.mark.parametrize("is_large", [False, True])
def test_ais_keeps_the_prediction_of_a_small_volume_in_memory(monkeypatch, is_large):
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    save_paths = []

    def initialize(image, ndim, save_path, **kwargs):
        save_paths.append(save_path)

    if is_large:
        monkeypatch.setattr("micro_sam.v2.postprocessing.MAX_IN_MEMORY_VOXELS", 1)
    segmenter = InstanceSegmentationWithDecoder(object(), model=object(), device="cpu")
    segmenter.initialize = initialize
    monkeypatch.setattr(
        "micro_sam.v2.automatic_segmentation.postprocess_prediction",
        lambda segmenter, mode, spatial_shape, **kwargs: np.ones(spatial_shape, dtype="uint32"),
    )
    automatic_instance_segmentation(
        predictor=object(), segmenter=segmenter, input_path=np.zeros((2, 8, 8), dtype="uint8"), ndim=3,
        device="cpu", verbose=False,
    )
    assert len(save_paths) == 1
    assert (save_paths[0] is not None) == is_large


def test_inference_device_intent():
    # The 'devices=None' fallback: default pins to the model device. The front end's auto (None)
    # intent fans out (None); an explicit device/list is used as given.
    pin = InstanceSegmentationWithDecoder(object(), device="cuda:1")
    assert pin._inference_devices(None) == "cuda:1"
    fan_out = InstanceSegmentationWithDecoder(object(), device="cuda:1", inference_device=None)
    assert fan_out._inference_devices(None) is None
    explicit = InstanceSegmentationWithDecoder(object(), device="cuda:0", inference_device="cuda:1")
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
def test_automatic_ais_resolves_the_inference_devices(monkeypatch, configured_device, device, devices, expected):
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}

    def fake_predictions(predictor, decoder, input_, ndim, **kwargs):
        calls.update(kwargs)
        return np.zeros((5, *input_.shape), dtype="float32")

    # The front end passes the device selection on. `initialize` resolves it with the device intent.
    monkeypatch.setattr("micro_sam.v2.batched_inference.encode_and_decode", fake_predictions)
    segmenter = InstanceSegmentationWithDecoder(
        object(), model=object(), device="cuda:0", inference_device=configured_device,
    )
    segmenter.generate = lambda mode, **generate_kwargs: np.ones((2, 8, 8), dtype="uint32")
    automatic_instance_segmentation(
        predictor=None, segmenter=segmenter, input_path=np.zeros((2, 8, 8), dtype="uint8"), ndim=3, verbose=False,
        device=device, devices=devices,
    )
    assert calls["devices"] == expected


def test_a_model_normalizes_with_the_percentiles_of_its_family(tmp_path):
    """The embeddings and the decoder prediction of a model use the percentiles of its family."""
    from micro_sam._model_settings import DEFAULT_NORM_PERCENTILES
    from micro_sam.precompute_state import decoder_prediction_signature
    from micro_sam.util import _open_embeddings
    from micro_sam.v2.batched_inference import _volume_normalization_bounds
    from micro_sam.v2.normalization import IMAGE_PREPROCESSING, VIDEO_PREPROCESSING, preprocessing_tag, to_image
    from micro_sam.v2.util import (
        _write_normalization_bounds, default_norm_percentiles, load_normalization_bounds, model_norm_percentiles,
    )

    assert default_norm_percentiles("hvit_t_cells") == (1.0, 99.5)
    assert default_norm_percentiles("hvit_s_em_nuclei") == (0.0, 98.0)
    assert default_norm_percentiles("hvit_s_em_mito") == (2.0, 98.0)
    # A SAM2 backbone without a family keeps the percentiles of the training.
    assert default_norm_percentiles("hvit_t") is None
    assert set(DEFAULT_NORM_PERCENTILES) == set(DEFAULT_POSTPROCESSING)

    def model(name):
        return types.SimpleNamespace(model_name=name, _hash="h")

    # The model, the image predictor around it and the video predictor give the same percentiles.
    assert model_norm_percentiles(model("hvit_l_cells")) == (1.0, 99.5)
    assert model_norm_percentiles(types.SimpleNamespace(model=model("hvit_l_cells"))) == (1.0, 99.5)
    assert model_norm_percentiles(types.SimpleNamespace(model_type="hvit_s_em_nuclei")) == (0.0, 98.0)
    assert model_norm_percentiles(model("hvit_t")) is None and model_norm_percentiles(object()) is None

    rng = np.random.default_rng(0)
    image = rng.integers(0, 4000, size=(64, 64)).astype("uint16")
    assert np.array_equal(to_image(image), to_image(image, (2, 98)))
    assert not np.array_equal(to_image(image), to_image(image, (1, 99.5)))
    assert (to_image(image, (0, 98)) == 0).sum() < (to_image(image) == 0).sum()
    with pytest.raises(ValueError):
        to_image(image, (98, 2))
    volume = rng.integers(0, 4000, size=(4, 64, 64)).astype("uint16")
    default_bounds = _volume_normalization_bounds(volume)
    bounds = _volume_normalization_bounds(volume, percentiles=(1, 99.5))
    assert bounds[0] < default_bounds[0] and bounds[1] > default_bounds[1]

    # Stored results are valid only for their percentiles. The training percentiles keep the old policy.
    assert preprocessing_tag(IMAGE_PREPROCESSING, (2, 98)) == IMAGE_PREPROCESSING
    assert preprocessing_tag(IMAGE_PREPROCESSING, (1, 99.5)) == IMAGE_PREPROCESSING + "_p1_99.5"
    signatures = {
        name: decoder_prediction_signature(image, model(name), object(), 2)["normalization"]
        for name in ("hvit_t", "hvit_s_em_mito", "hvit_s_cells", "hvit_s_em_nuclei")
    }
    assert signatures["hvit_t"] == signatures["hvit_s_em_mito"] == IMAGE_PREPROCESSING
    assert len(set(signatures.values())) == 3

    # The bounds of embeddings with the percentiles of the training are not used for a cells model.
    path = str(tmp_path / "embeddings.zarr")
    f = _open_embeddings(path, mode="a")
    f.attrs["normalization"] = VIDEO_PREPROCESSING
    _write_normalization_bounds(f, default_bounds)
    assert load_normalization_bounds(path) is not None
    assert load_normalization_bounds(path, predictor=model("hvit_s_em_mito")) is not None
    assert load_normalization_bounds(path, predictor=model("hvit_s_cells")) is None


def test_automatic_ais_reuses_the_tiling_of_stored_predictions(tmp_path, monkeypatch):
    """Without tiling arguments, a later call uses the tiling of the stored predictions and runs no model."""
    from micro_sam.precompute_state import read_decoder_prediction_tiling
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    runs = []

    def fake_encode_and_decode(predictor, decoder, input_, ndim, tile_shape=None, halo=None, prediction=None, **kwargs):
        runs.append((tile_shape, halo))
        prediction[:] = np.zeros(prediction.shape, dtype="float32")
        return prediction

    monkeypatch.setattr("micro_sam.v2.batched_inference.encode_and_decode", fake_encode_and_decode)
    image = np.random.default_rng(0).integers(0, 255, size=(32, 40)).astype("uint8")
    segmenter = InstanceSegmentationWithDecoder(object(), model=object(), device="cpu")
    segmenter._image_predictor = types.SimpleNamespace(model=types.SimpleNamespace(model_name="m", _hash="h"))
    segmenter.generate = lambda mode, **generate_kwargs: np.zeros(image.shape, dtype="uint32")
    path = str(tmp_path / "predictions.zarr")
    assert read_decoder_prediction_tiling(path) is None

    def segment(**tiling):
        automatic_instance_segmentation(
            predictor=None, segmenter=segmenter, input_path=image, ndim=2, verbose=False,
            decoder_prediction_path=path, **tiling,
        )

    segment(tile_shape=(16, 16), halo=(4, 4))
    assert runs == [((16, 16), (4, 4))]
    assert read_decoder_prediction_tiling(path) == ((16, 16), (4, 4))

    # The image is below the size for the default tiling, so only the stored tiling matches the predictions.
    segment()
    assert len(runs) == 1

    # A tiling from the caller is used as it is.
    segment(tile_shape=(8, 8), halo=(2, 2))
    assert runs[-1] == ((8, 8), (2, 2)) and len(runs) == 2


def test_factory_dispatch_ais():
    # A decoder + 'ais' resolves to the decoder-based segmenter. Construction is model-free.
    decoder, model = object(), object()
    segmenter = get_instance_segmentation_generator(model=model, decoder=decoder, segmentation_mode="ais")
    assert isinstance(segmenter, InstanceSegmentationWithDecoder)
    assert segmenter._decoder is decoder and segmenter._sam_model is model
    # With a decoder and no explicit mode, the factory defaults to AIS.
    assert isinstance(get_instance_segmentation_generator(decoder=decoder), InstanceSegmentationWithDecoder)
    # Tiling is an argument of 'initialize', so there is no other class to swap in.
    assert retile_instance_segmentation_generator(segmenter, is_tiled=True) is segmenter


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


@pytest.mark.parametrize(
    "shape, expect_tiled",
    [((2048, 2048), True), ((769, 100), True), ((768, 768), False), ((256, 256), False)],
)
def test_inference_tiles_large_images_by_default(shape, expect_tiled):
    """The headless front-end applies the same size cutoff as the GUI."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
    from micro_sam.v2.util import DEFAULT_TILE_SHAPE, DEFAULT_HALO

    calls = {}
    segmenter = get_instance_segmentation_generator(decoder=object(), segmentation_mode="ais")
    segmenter.initialize = lambda raw, ndim, **kwargs: calls.update(kwargs)
    segmenter.generate = lambda mode, **kwargs: np.ones(shape, dtype="uint32")

    automatic_instance_segmentation(
        predictor=None, segmenter=segmenter, input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
    )

    assert calls["tile_shape"] == (DEFAULT_TILE_SHAPE if expect_tiled else None)
    assert calls["halo"] == (DEFAULT_HALO if expect_tiled else None)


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
        # Plain images are untouched. (Volumes go through the 3d path, covered separately.)
        ((2048, 2048), 2, (2048, 2048), (2048, 2048), True),
        ((768, 768), 2, (768, 768), (768, 768), False),
    ],
)
def test_inference_normalizes_the_channel_axis(shape, ndim, expect_array, expect_spatial, expect_tiled):
    """The headless path reads the same array the GUI does, so tiling sees the real spatial axes."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
    from micro_sam.v2.util import DEFAULT_TILE_SHAPE

    calls = {}
    segmenter = get_instance_segmentation_generator(decoder=object(), segmentation_mode="ais")
    segmenter.initialize = lambda raw, **kwargs: calls.update(
        array=raw.shape, ndim=kwargs.get("ndim"), tile_shape=kwargs.get("tile_shape"),
    )
    segmenter.generate = lambda mode, **kwargs: np.ones((4, 4), dtype="uint32")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the 4-channel mapping warns, which is not what is tested here
        automatic_instance_segmentation(
            predictor=None, segmenter=segmenter, input_path=np.zeros(shape, dtype="uint8"), ndim=ndim, verbose=False,
        )

    assert calls["array"] == expect_array
    assert calls["ndim"] == len(expect_spatial)
    assert calls["tile_shape"] == (DEFAULT_TILE_SHAPE if expect_tiled else None)


def test_inference_does_not_claim_tiling_a_handmade_segmenter_cannot_do():
    """A segmenter without a tiled variant cannot be swapped, so auto-tiling backs off instead of being dropped."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}
    shape = (2048, 2048)
    segmenter = types.SimpleNamespace(
        _is_decoder_based=True, _has_postprocessing_mode=False,
        _inference_devices=lambda devices: devices,
        initialize=lambda raw, ndim, **kwargs: calls.update(tile_shape=kwargs.get("tile_shape")),
        generate=lambda **kwargs: np.ones(shape, dtype="uint32"),
    )

    with pytest.warns(UserWarning, match="cannot be swapped"):
        automatic_instance_segmentation(
            predictor=None, segmenter=segmenter, input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
        )
    # It must not be handed a tile shape whose in-plane entries it would ignore.
    assert calls["tile_shape"] is None


def test_inference_tiling_can_be_turned_off():
    """An all-zero tile shape runs a large image in one piece, overriding the size cutoff."""
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}
    shape = (2048, 2048)
    segmenter = get_instance_segmentation_generator(decoder=object(), segmentation_mode="ais")
    segmenter.initialize = lambda raw, ndim, **kwargs: calls.update(kwargs)
    segmenter.generate = lambda mode, **kwargs: np.ones(shape, dtype="uint32")

    automatic_instance_segmentation(
        predictor=None, segmenter=segmenter, input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
        tile_shape=(0, 0), halo=(0, 0),
    )
    assert calls["tile_shape"] is None


def test_inference_forwards_the_mask(tmp_path):
    import imageio.v3 as imageio
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    calls = {}
    shape = (64, 64)
    segmenter = get_instance_segmentation_generator(decoder=object(), segmentation_mode="ais")
    segmenter.initialize = lambda raw, ndim, **kwargs: calls.update(kwargs)
    segmenter.generate = lambda mode, **kwargs: np.ones(shape, dtype="uint32")
    mask = np.zeros((1, *shape), dtype="uint8")
    mask[0, :10] = 255
    mask_path = tmp_path / "mask.tif"
    imageio.imwrite(mask_path, mask)

    automatic_instance_segmentation(
        predictor=None, segmenter=segmenter, input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
        mask_path=mask_path,
    )
    assert calls["mask"].dtype == bool
    np.testing.assert_array_equal(calls["mask"], mask[0] > 0)

    with pytest.raises(ValueError, match="does not match"):
        automatic_instance_segmentation(
            predictor=None, segmenter=segmenter, input_path=np.zeros(shape, dtype="uint8"), ndim=2, verbose=False,
            mask_path=np.ones((32, 32), dtype=bool),
        )


def test_amg_does_not_run_for_an_empty_mask():
    segmenter = AutomaticMaskGenerationSegmenter.__new__(AutomaticMaskGenerationSegmenter)
    segmenter._mask_generator = types.SimpleNamespace(predictor=None)
    segmenter.initialize(np.zeros((16, 16), dtype="uint8"), mask=np.zeros((16, 16), dtype=bool))
    np.testing.assert_array_equal(segmenter.generate(), 0)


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


@pytest.mark.parametrize("extension", [".tif", ".ome.zarr"])
def test_automatic_instance_segmentation_skips_existing_output(tmp_path, extension):
    from micro_sam._io import write_segmentation
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    image = np.zeros((16, 16), dtype="uint8")
    stored = np.arange(256, dtype="uint32").reshape(16, 16)
    output_path = str(tmp_path / f"out{extension}")
    write_segmentation(output_path, stored, label_name="cells")

    # Without the model, the function can only return the stored result.
    result = automatic_instance_segmentation(
        predictor=None, segmenter=None, input_path=image, output_path=output_path, label_name="cells",
    )
    np.testing.assert_array_equal(result, stored)


def test_automatic_instance_segmentation_with_selections(tmp_path):
    from micro_sam._test_util import write_ome_zarr
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    path, mask_path = str(tmp_path / "image.ome.zarr"), str(tmp_path / "mask.ome.zarr")
    raw = np.random.default_rng(0).integers(0, 255, size=(3, 2, 32, 32)).astype("uint8")
    write_ome_zarr(path, raw, n_scales=2, axes="tcyx")
    mask = np.zeros((3, 32, 32), dtype="uint8")
    mask[:, 8:] = 1
    write_ome_zarr(mask_path, mask, axes="tyx")

    # A segmenter without a model: it gives two objects for the image that it gets.
    seen = {}

    def initialize(image, verbose=False, mask=None):
        seen.update(image=image, mask=mask)

    def generate():
        segmentation = np.zeros(seen["image"].shape, dtype="uint32")
        segmentation[:4], segmentation[4:8] = 1, 2
        return segmentation

    segmenter = types.SimpleNamespace(initialize=initialize, generate=generate)
    kwargs = dict(
        predictor=None, segmenter=segmenter, input_path=path, output_path=path, label_name="cells",
        mask_path=mask_path, verbose=False,
    )

    # The image and the mask are loaded with the selection. The mask has no channel axis.
    first = automatic_instance_segmentation(selection={"t": 0, "c": 1, "y": slice(8, 24)}, **kwargs)
    np.testing.assert_array_equal(seen["image"], raw[0, 1, 8:24])
    assert seen["mask"].shape == (16, 32) and seen["mask"].all()
    assert set(np.unique(first)) == {0, 1, 2}

    # The result of the next time point is added to the label image, with unique ids.
    second = automatic_instance_segmentation(selection={"t": 1, "c": 1, "y": slice(8, 24)}, **kwargs)
    assert set(np.unique(second)) == {0, 3, 4}
    labels = zarr.open_group(path, mode="r")["labels/cells"]
    assert labels["s0"].shape == (3, 32, 32) and labels["s1"].shape == (3, 16, 16)
    np.testing.assert_array_equal(labels["s0"][0, 8:24], first)
    np.testing.assert_array_equal(labels["s0"][1, 8:24], second)
    assert not labels["s0"][2].any() and not labels["s0"][:, :8].any()
    steps = labels.attrs["provenance:steps"]
    assert [step["inputs"][0]["micro_sam:selection"]["t"] for step in steps] == [0, 1]

    # A stored part is loaded and not computed again.
    seen.clear()
    stored = automatic_instance_segmentation(selection={"t": 1, "c": 1, "y": slice(8, 24)}, **kwargs)
    assert not seen
    np.testing.assert_array_equal(stored, second)

    with pytest.raises(ValueError, match="3 time points"):
        automatic_instance_segmentation(**{**kwargs, "output_path": None})


def _provenance_segmenter(engine, **config):
    model = types.SimpleNamespace(
        model_type="hvit_t_cells", _weights_reference={"uri": "https://a.org/model", "name": "model"}
    )
    decoder = None if engine == "amg" else types.SimpleNamespace(
        _weights_reference={"uri": "https://a.org/decoder", "name": "decoder"}
    )

    def generate(mode="sparse", min_object_size=0, pbar_init=None, **kwargs):
        pass

    segmenter = types.SimpleNamespace(
        generate=generate,
        _generator_config=dict(model=model, decoder=decoder, segmentation_mode=engine, is_tiled=False, **config),
    )
    return model, segmenter


def test_provenance_step(tmp_path):
    from micro_sam._test_util import write_ome_zarr
    from micro_sam.v2.automatic_segmentation import _provenance_step

    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, np.zeros((4, 4), dtype="uint8"))
    model, segmenter = _provenance_segmenter("ais")
    step = _provenance_step(
        model, segmenter, path, None, path, ndim=2, tile_shape=(64, 64), halo=(8, 8), mode="sparse",
        norm_bounds=None, generate_kwargs={"min_object_size": 5}, started=None,
    )
    assert step["software"]["entry_point"].startswith("micro_sam.v2.automatic_segmentation")
    assert [reference["name"] for reference in step["inputs"]] == ["image", "model", "decoder"]
    assert step["inputs"][0]["path"] == "."
    parameters = step["parameters"]
    assert parameters["model_type"] == "hvit_t_cells" and parameters["segmentation_mode"] == "ais"
    assert parameters["mode"] == "sparse" and parameters["tile_shape"] == [64, 64]
    # The defaults of the model, updated with the parameters of the call.
    defaults = default_postprocessing("hvit_t_cells", "sparse")
    assert set(defaults) <= set(parameters["generate"])
    assert parameters["generate"]["min_object_size"] == 5
    assert "pbar_init" not in parameters["generate"] and "mode" not in parameters["generate"]

    # A joint checkpoint is recorded once, and an array input is not recorded.
    segmenter._generator_config["decoder"]._weights_reference = {**model._weights_reference, "name": "decoder"}
    step = _provenance_step(
        model, segmenter, np.zeros((4, 4)), None, path, ndim=2, tile_shape=None, halo=None, mode="dense",
        norm_bounds=None, generate_kwargs={}, started=None,
    )
    assert [reference["name"] for reference in step["inputs"]] == ["model"]

    model, segmenter = _provenance_segmenter("amg", points_per_side=8)
    step = _provenance_step(
        model, segmenter, path, None, path, ndim=3, tile_shape=None, halo=None, mode="sparse",
        norm_bounds=None, generate_kwargs={}, started=None,
    )
    parameters = step["parameters"]
    assert "mode" not in parameters and parameters["segmenter"] == {"points_per_side": 8}
    assert parameters["generate"] == {"min_object_size": 0} and parameters["norm_bounds"] == "default"

    # A model without a model type has no default parameters.
    model, segmenter = _provenance_segmenter("ais")
    model.model_type = None
    step = _provenance_step(
        model, segmenter, path, None, path, ndim=2, tile_shape=None, halo=None, mode="sparse",
        norm_bounds=None, generate_kwargs={}, started=None,
    )
    assert step["parameters"]["model_type"] is None and step["parameters"]["generate"] == {"min_object_size": 0}
