import os
import shutil
from types import SimpleNamespace

import pytest
import numpy as np
import imageio.v3 as imageio
import z5py

import torch

from micro_sam._test_util import DEFAULT_TEST_MODEL

MODEL_TYPE = DEFAULT_TEST_MODEL


def test_sam2_registry():
    from micro_sam.v2 import util

    backbones = {"hvit_t", "hvit_s", "hvit_b", "hvit_l"}
    assert set(util.SUPPORTED_MODELS) == set(util.CFG_PATHS) == set(util.URLS) == set(util.HASHES) == backbones
    finetuned = {f"{name}_cells" for name in backbones} | {"hvit_s_em_mito", "hvit_s_em_nuclei"}
    assert set(util.get_model_names()) == finetuned
    with_decoder = finetuned - {"hvit_b_cells"}
    files = finetuned | {f"{name}_decoder" for name in with_decoder}
    assert set(util.FINETUNED_URLS) == set(util.FINETUNED_HASHES) == files
    assert util.registry_files("hvit_b_cells") == ["hvit_b_cells"]
    for name in with_decoder:
        assert util.registry_files(name) == [name, f"{name}_decoder"]


@pytest.mark.parametrize("width,depth,expected", [
    (96, 12, "hvit_t"), (96, 16, "hvit_s"), (112, 24, "hvit_b"), (144, 48, "hvit_l"), (112, 12, None),
])
def test_sam2_backbone_detection(width, depth, expected):
    from micro_sam.v2.util import detect_sam2_backbone

    state = {
        "image_encoder.trunk.patch_embed.proj.weight": torch.empty(width, 3, 7, 7),
        f"image_encoder.trunk.blocks.{depth - 1}.norm1.weight": torch.empty(width),
    }
    if expected is None:
        with pytest.raises(ValueError, match="No SAM2 backbone"):
            detect_sam2_backbone(state)
    else:
        assert detect_sam2_backbone(state) == expected


def test_find_decoder_checkpoint(tmp_path):
    from micro_sam.v2.instance_segmentation import find_decoder_checkpoint

    model_path = os.path.join(tmp_path, f"{MODEL_TYPE}.pt")
    open(model_path, "w").close()
    assert find_decoder_checkpoint(model_path) is None

    for decoder_name in (f"{MODEL_TYPE}_decoder", f"{MODEL_TYPE}_decoder.pt"):
        decoder_path = os.path.join(tmp_path, decoder_name)
        open(decoder_path, "w").close()
        assert find_decoder_checkpoint(model_path) == decoder_path
        os.remove(decoder_path)

    # A model file without an extension, as in the model cache.
    model_path = os.path.join(tmp_path, MODEL_TYPE)
    open(model_path, "w").close()
    open(model_path + "_decoder", "w").close()
    assert find_decoder_checkpoint(model_path) == model_path + "_decoder"


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """The registry files as a model file and a decoder file, a joint checkpoint, and a model file alone."""
    from micro_sam.util import load_checkpoint
    from micro_sam.v2.util import _download_finetuned_sam2_model

    model_path, _, decoder_path = _download_finetuned_sam2_model(MODEL_TYPE)
    folder = tmp_path_factory.mktemp("checkpoints")

    pair = os.path.join(folder, "pair")
    os.makedirs(pair)
    shutil.copyfile(model_path, os.path.join(pair, f"{MODEL_TYPE}.pt"))
    shutil.copyfile(decoder_path, os.path.join(pair, f"{MODEL_TYPE}_decoder.pt"))

    joint = os.path.join(folder, "best.pt")
    torch.save({"model_state": load_checkpoint(model_path)["model"], **load_checkpoint(decoder_path)}, joint)

    alone = os.path.join(folder, "alone")
    os.makedirs(alone)
    shutil.copyfile(model_path, os.path.join(alone, f"{MODEL_TYPE}.pt"))
    return {
        "pair": os.path.join(pair, f"{MODEL_TYPE}.pt"), "joint": joint,
        "alone": os.path.join(alone, f"{MODEL_TYPE}.pt"),
    }


@pytest.fixture(scope="module")
def image():
    from micro_sam.sample_data import fetch_livecell_example_data
    from micro_sam.util import get_cache_directory
    return imageio.imread(fetch_livecell_example_data(get_cache_directory() / "sample_data"))[:256, :256]


@pytest.mark.slow
def test_automatic_segmentation_with_decoder_files(checkpoints, image):
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

    predictor, segmenter = get_predictor_and_segmenter(MODEL_TYPE, device="cpu")
    expected = automatic_instance_segmentation(predictor, segmenter, image, ndim=2, verbose=False)
    assert len(np.unique(expected)) > 2

    for source in ("pair", "joint"):
        predictor, segmenter = get_predictor_and_segmenter(MODEL_TYPE, checkpoint=checkpoints[source], device="cpu")
        segmentation = automatic_instance_segmentation(predictor, segmenter, image, ndim=2, verbose=False)
        assert np.array_equal(segmentation, expected), source

    # The same files as a model without a family: the input is normalized with the percentiles of the training,
    # not with the ones of the cells models, see `micro_sam.v2.util.default_norm_percentiles`.
    predictor, segmenter = get_predictor_and_segmenter("hvit_t", checkpoint=checkpoints["pair"], device="cpu")
    segmentation = automatic_instance_segmentation(predictor, segmenter, image, ndim=2, verbose=False)
    assert len(np.unique(segmentation)) > 2 and not np.array_equal(segmentation, expected)


@pytest.mark.slow
def test_tiled_volume_segmentation(image, tmp_path, monkeypatch):
    from micro_sam.precompute_state import open_decoder_predictions
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

    # Two tiles and two Z blocks, so that the decoder reads the context slices of the other block.
    raw = np.stack([image[:128]] * 2)
    kwargs = {"ndim": 3, "tile_shape": (1, 128, 128), "halo": (1, 16, 16), "verbose": False}
    kwargs["decoder_prediction_path"] = str(tmp_path / "predictions.zarr")

    predictor, segmenter = get_predictor_and_segmenter(MODEL_TYPE, device="cpu")
    segmentation = automatic_instance_segmentation(predictor, segmenter, raw, **kwargs)
    assert segmentation.shape == raw.shape
    assert len(np.unique(segmentation)) > 2
    assert open_decoder_predictions(kwargs["decoder_prediction_path"]).shape == (5, *raw.shape)

    # The next calls read the stored predictions and run no model.
    monkeypatch.setattr(
        "micro_sam.v2.batched_inference.encode_and_decode",
        lambda *args, **kwargs: pytest.fail("The inference ran again."),
    )
    assert np.array_equal(automatic_instance_segmentation(predictor, segmenter, raw, **kwargs), segmentation)

    # The block-wise post-processing gives the same result for a numpy output and for an output on disk.
    kwargs["postprocessing_block_shape"] = (1, 64, 64)
    output = z5py.ZarrFile(str(tmp_path / "segmentation.zarr"), mode="a", zarr_format=3).create_dataset(
        "segmentation", shape=raw.shape, dtype="uint32", chunks=(1, 64, 64),
    )
    assert automatic_instance_segmentation(predictor, segmenter, raw, output=output, **kwargs) is output
    assert len(np.unique(output[:])) > 2
    assert np.array_equal(output[:], automatic_instance_segmentation(predictor, segmenter, raw, **kwargs))


@pytest.mark.slow
def test_tiles_are_padded_to_the_full_size(image):
    # The image encoder gets each tile with its halo in the full size, so that each tile has the same magnification.
    # A tile at the image border gives the same result as the padded tile on its own with the bounds of the image.
    from bioimage_cpp.utils import Blocking

    from micro_sam.util import _get_sam_model
    from micro_sam.v2.instance_segmentation import get_decoder
    from micro_sam.v2.normalization import normalize_raw, to_image
    from micro_sam.v2.util import encode_image, model_norm_percentiles, precompute_image_embeddings, tile_size
    from micro_sam.v2.batched_inference import _image_normalization_bounds, encode_and_decode, pad_tile, padded_tile

    raw, tile_shape, halo = image[:160, :200], (128, 128), (16, 16)
    predictor, _ = _get_sam_model(MODEL_TYPE, 2, "cpu", None, None, True)
    decoder = get_decoder(MODEL_TYPE, device="cpu")
    prediction = np.zeros((5, *raw.shape), dtype="float32")
    embeddings = precompute_image_embeddings(
        predictor, raw, ndim=2, tile_shape=tile_shape, halo=halo, verbose=False, decoder=decoder, prediction=prediction,
    )

    tiling = Blocking([0, 0], list(raw.shape), list(tile_shape))
    tile_id = tiling.number_of_blocks - 1
    outer, padding, inner, local = padded_tile(tiling, tile_shape, halo, tile_id)
    size = tile_size(embeddings["features"][str(tile_id)])
    assert tuple(size) == (48, 88) and size.padding == ((0, 112), (0, 72)) and size.padded == (160, 160)

    padded = pad_tile(raw[outer], padding)
    assert padded.shape == (160, 160)
    bounds = _image_normalization_bounds(raw, percentiles=model_norm_percentiles(predictor))
    expected = encode_and_decode(
        predictor, decoder, padded, 2, normalization=lambda tile: normalize_raw(tile, bounds=bounds),
    )
    np.testing.assert_allclose(prediction[(slice(None),) + inner], expected[(slice(None),) + local], atol=1e-4)
    encode_image(predictor, to_image(padded, bounds=bounds))
    expected_features = predictor.get_image_embedding().cpu().numpy()
    np.testing.assert_allclose(embeddings["features"][str(tile_id)][:], expected_features, atol=1e-4)


@pytest.mark.slow
def test_precompute_state_stores_the_decoder_predictions(image, tmp_path, monkeypatch):
    from micro_sam.precompute_state import get_decoder_predictions, open_decoder_predictions, precompute_state
    from micro_sam.util import _get_sam_model, _open_embeddings
    from micro_sam.v2.batched_inference import _volume_normalization_bounds
    from micro_sam.v2.instance_segmentation import get_decoder
    from micro_sam.v2.util import default_norm_percentiles, load_normalization_bounds

    volume = np.stack([image[:128, :128]] * 3)
    save_path = str(tmp_path / "embeddings.zarr")

    # One encoder pass writes the embeddings and the decoder predictions to the same Zarr.
    precompute_state(volume, save_path, model_type=MODEL_TYPE, ndim=3, precompute_autoseg_state=True)
    assert "features" in _open_embeddings(save_path, mode="r")
    assert open_decoder_predictions(save_path).shape == (5, *volume.shape)
    # A later encoder pass can read the normalization bounds of the embeddings.
    # They are the bounds for the percentiles of the model.
    percentiles = default_norm_percentiles(MODEL_TYPE)
    bounds = load_normalization_bounds(save_path)
    expected_bounds = _volume_normalization_bounds(volume, percentiles=percentiles)
    assert all(np.array_equal(bound, expected) for bound, expected in zip(bounds, expected_bounds))

    # The annotation tools read the predictions with this function. It runs no model for stored predictions.
    predictor, _ = _get_sam_model(MODEL_TYPE, 3, "cpu", None, None, True)
    decoder = get_decoder(MODEL_TYPE, device="cpu")
    with monkeypatch.context() as context:
        context.setattr(
            "micro_sam.v2.batched_inference.encode_and_decode",
            lambda *args, **kwargs: pytest.fail("The inference ran again."),
        )
        prediction, _ = get_decoder_predictions(predictor, decoder, volume, 3, save_path)
    assert prediction.shape == (5, *volume.shape)

    # The prediction for a single slice is a separate state. The prediction of the volume stays.
    predictions, _ = get_decoder_predictions(predictor, decoder, volume, 3, save_path, state_index=1)
    assert predictions[1].shape == (5, *volume.shape[1:])
    assert open_decoder_predictions(save_path, state_index=1).shape == (5, *volume.shape[1:])
    assert open_decoder_predictions(save_path).shape == (5, *volume.shape)


@pytest.mark.slow
@pytest.mark.parametrize("tile_shape,halo", [(None, None), ((128, 128), (32, 32))])
def test_stored_embeddings_are_loaded_without_decoder_predictions(image, tmp_path, tile_shape, halo):
    from micro_sam.precompute_state import get_decoder_predictions, open_decoder_predictions
    from micro_sam.util import _get_sam_model
    from micro_sam.v2.instance_segmentation import get_decoder
    from micro_sam.v2.util import precompute_image_embeddings

    predictor, _ = _get_sam_model(MODEL_TYPE, 2, "cpu", None, None, True)
    decoder = get_decoder(MODEL_TYPE, device="cpu")
    image = image[:128]  # Two tiles.
    encoder_calls = []
    predictor.model.image_encoder.register_forward_hook(lambda *args: encoder_calls.append(1))
    tiling = dict(tile_shape=tile_shape, halo=halo)

    def embeddings_without_rerun(save_path):
        return get_decoder_predictions(
            predictor, decoder, image, 2, save_path, with_embeddings=True, decode_cached=False, **tiling,
        )

    # Without stored embeddings, one encoder pass writes the embeddings and the prediction.
    reference_path = str(tmp_path / "reference.zarr")
    reference, embeddings = embeddings_without_rerun(reference_path)
    assert reference.shape == (5, *image.shape)
    n_calls = len(encoder_calls)
    assert n_calls > 0

    # Stored embeddings without a prediction are only loaded.
    save_path = str(tmp_path / "embeddings.zarr")
    precompute_image_embeddings(predictor, image, save_path, verbose=False, **tiling)
    default_path = str(tmp_path / "default.zarr")
    shutil.copytree(save_path, default_path)
    n_calls = len(encoder_calls)
    prediction, loaded = embeddings_without_rerun(save_path)
    assert prediction is None
    assert open_decoder_predictions(save_path) is None
    assert len(encoder_calls) == n_calls
    assert np.allclose(np.asarray(loaded["features"]["0"] if tile_shape else loaded["features"]),
                       np.asarray(embeddings["features"]["0"] if tile_shape else embeddings["features"]))

    # The automatic segmentation then computes the prediction, and stores it with the embeddings.
    prediction, _ = get_decoder_predictions(predictor, decoder, image, 2, save_path, **tiling)
    assert len(encoder_calls) > n_calls
    assert np.allclose(prediction[:], reference[:], atol=1e-4)
    assert open_decoder_predictions(save_path).shape == (5, *image.shape)

    # By default the function computes the prediction for stored embeddings.
    prediction, _ = get_decoder_predictions(predictor, decoder, image, 2, default_path, with_embeddings=True, **tiling)
    assert np.allclose(prediction[:], reference[:], atol=1e-4)


@pytest.mark.slow
def test_apg_segmentation(image):
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

    predictor, segmenter = get_predictor_and_segmenter(MODEL_TYPE, device="cpu", segmentation_mode="apg")
    encoder_calls = []
    predictor.model.image_encoder.register_forward_hook(lambda *args: encoder_calls.append(1))

    segmentation = automatic_instance_segmentation(predictor, segmenter, image, ndim=2, verbose=False)
    assert len(np.unique(segmentation)) > 2
    assert len(encoder_calls) == 1


@pytest.mark.slow
def test_registry_model_has_the_registered_hash(checkpoints):
    from micro_sam.v2.util import FINETUNED_HASHES, get_sam2_model, get_sam2_image_predictor

    model = get_sam2_model(MODEL_TYPE, device="cpu")
    assert model._hash == FINETUNED_HASHES[MODEL_TYPE]
    # The embedding signature reads the hash from the predictor.
    assert get_sam2_image_predictor(model)._hash == FINETUNED_HASHES[MODEL_TYPE]
    # The same weights from a file have the same hash, so they share the cached embeddings.
    assert get_sam2_model(MODEL_TYPE, device="cpu", checkpoint_path=checkpoints["alone"])._hash == model._hash


@pytest.mark.slow
def test_model_file_without_decoder(checkpoints):
    from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter
    from micro_sam.v2.instance_segmentation import NoDecoderError

    with pytest.raises(NoDecoderError):
        get_predictor_and_segmenter("hvit_t", checkpoint=checkpoints["alone"], device="cpu")


@pytest.mark.slow
@pytest.mark.parametrize("source,has_decoder", [("pair", True), ("joint", True), ("alone", False)])
def test_annotator_state_loads_decoder_files(checkpoints, image, source, has_decoder):
    from micro_sam.sam_annotator._state import AnnotatorState

    state = AnnotatorState()
    state.reset_state()
    try:
        state.initialize_predictor(
            image, model_type="hvit_t", ndim=2, device="cpu", checkpoint_path=checkpoints[source],
        )
        assert (state.decoder is not None) == has_decoder
    finally:
        state.reset_state()


@pytest.mark.slow
def test_annotator_state_takes_a_decoder_path(checkpoints, image):
    from micro_sam.sam_annotator._state import AnnotatorState

    pair_folder = os.path.dirname(checkpoints["pair"])
    state = AnnotatorState()
    state.reset_state()
    try:
        state.initialize_predictor(
            image, model_type="hvit_t", ndim=2, device="cpu", checkpoint_path=checkpoints["alone"],
            decoder_path=os.path.join(pair_folder, f"{MODEL_TYPE}_decoder.pt"),
        )
        assert state.decoder is not None
    finally:
        state.reset_state()


def test_load_hiera_u_decoder(tmp_path, monkeypatch):
    from micro_sam.v2 import util
    from micro_sam.v2.instance_segmentation import get_decoder, NoDecoderError, SegmentationDecoder

    config = {"decoder": "hiera_u", "decoder_kwargs": {}, "out_channels": 5}
    weights = SegmentationDecoder(MODEL_TYPE, MODEL_TYPE, config).state_dict()
    model_path = tmp_path / f"{MODEL_TYPE}.pt"
    decoder_path = tmp_path / f"{MODEL_TYPE}_decoder.pt"
    torch.save({"model": {}}, model_path)
    with pytest.raises(NoDecoderError):
        get_decoder(MODEL_TYPE, model_path)

    torch.save({"decoder_state": weights, "decoder_config": config, "encoder_model_type": MODEL_TYPE}, decoder_path)
    registry = {f"{MODEL_TYPE}_decoder": decoder_path}
    monkeypatch.setattr(util, "models", lambda: SimpleNamespace(fetch=registry.__getitem__))
    for source in (model_path, decoder_path, None):
        decoder = get_decoder(MODEL_TYPE, source, device="cpu")
        assert not decoder.training
        assert not hasattr(decoder, "encoder")
        assert decoder.encoder_model_type == MODEL_TYPE
        torch.testing.assert_close(decoder.state_dict(), weights)

    with pytest.raises(ValueError, match="backbone mismatch"):
        get_decoder("hvit_s_cells", decoder_path)
    with pytest.warns(UserWarning, match=MODEL_TYPE):
        get_decoder("hvit_t", decoder_path)


@pytest.mark.parametrize("layout", ["weights", "decoder_state", "unetr_state", "model_state"])
def test_reject_unetr_decoder(tmp_path, layout):
    from micro_sam.v2.instance_segmentation import get_decoder, NoDecoderError

    weights = {"module.out_conv.weight": torch.empty(5, 64, 1, 1, 1)}
    path = tmp_path / "old_decoder.pt"
    torch.save(weights if layout == "weights" else {layout: weights}, path)
    with pytest.raises(ValueError, match="UNETR") as error:
        get_decoder(MODEL_TYPE, path)
    assert not isinstance(error.value, NoDecoderError)


def test_reject_semantic_decoder(tmp_path):
    from micro_sam.v2.models.hiera_u import HieraUSAM2
    from micro_sam.v2.instance_segmentation import get_decoder

    # Five classes give the shapes of the decoder for instance segmentation, so only the task tells them apart.
    model = HieraUSAM2(torch.nn.Linear(2, 2), out_channels=5, semantic=True, model_type=MODEL_TYPE)
    path = tmp_path / "semantic.pt"
    torch.save(model.decoder_checkpoint(), path)
    with pytest.raises(ValueError, match="semantic segmentation"):
        get_decoder(MODEL_TYPE, path)
