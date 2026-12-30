import types
import unittest

import pytest
import numpy as np
from skimage.data import binary_blobs

from magicgui.widgets import Container

from micro_sam._test_util import DEFAULT_TEST_MODEL


class TestState(unittest.TestCase):
    model_type = DEFAULT_TEST_MODEL

    def test_state_for_interactive_segmentation(self):
        from micro_sam.sam_annotator._state import AnnotatorState
        image = binary_blobs(512)

        state = AnnotatorState()
        state.initialize_predictor(image, self.model_type, ndim=2)
        state.image_shape = image.shape
        self.assertTrue(state.initialized_for_interactive_segmentation())

    def test_state_for_tracking(self):
        from micro_sam.sam_annotator._state import AnnotatorState

        state = AnnotatorState()
        state.current_track_id = 1
        state.lineage = {1: {}}
        state.committed_lineages = []
        state.widgets = {"tracking": Container()}
        self.assertTrue(state.initialized_for_tracking())


def test_staged_image_predictor_is_isolated_until_applied(monkeypatch):
    from micro_sam.sam_annotator._state import AnnotatorState
    from micro_sam.v2.util import get_sam2_image_predictor, set_precomputed

    model = types.SimpleNamespace(image_size=8, image_encoder=None, device="cpu")
    state = AnnotatorState()
    state.predictor = get_sam2_image_predictor(model)
    first = {"features": np.ones((1, 1, 2, 2)), "high_res_feats": [], "input_size": 8, "original_size": [(8, 8)]}
    second = {**first, "features": np.zeros_like(first["features"])}
    set_precomputed(state.predictor, first)
    image = np.zeros((8, 8), dtype="uint8")
    kwargs = dict(image_data=image, ndim=2, predictor=state.predictor, model_type="hvit_t")

    def fail_after_encoding(self, *args, **kwargs):
        set_precomputed(self.predictor, second)
        raise RuntimeError("Could not save embeddings")

    monkeypatch.setattr(AnnotatorState, "compute_image_embeddings", fail_after_encoding)
    with pytest.raises(RuntimeError, match="Could not save"):
        AnnotatorState.prepare_state(**kwargs)
    np.testing.assert_array_equal(state.predictor.get_image_embedding().numpy(), first["features"])

    staged = AnnotatorState.prepare_state(save_path=second, **kwargs)
    np.testing.assert_array_equal(state.predictor.get_image_embedding().numpy(), first["features"])
    state.apply_prepared_state(staged)
    assert state.predictor.model is model
    np.testing.assert_array_equal(state.predictor.get_image_embedding().numpy(), second["features"])


def test_blank_model_paths_are_normalized(monkeypatch):
    """Blank API paths must fall back to the registered model instead of being loaded as files."""
    import micro_sam.sam_annotator._state as state_module
    import micro_sam.v2.util as v2_util

    captured = {}

    def fake_get_sam_model(model_type, ndim, device, checkpoint_path, decoder_path, use_cli):
        captured["checkpoint_path"] = checkpoint_path
        captured["decoder_path"] = decoder_path
        return object(), {}

    def fake_precompute_image_embeddings(**kwargs):
        captured["batch_size"] = kwargs["batch_size"]
        return {
            "features": np.zeros((1, 1, 1, 1), dtype="float32"),
            "input_size": (8, 8),
            "original_size": (8, 8),
        }

    monkeypatch.setattr(state_module, "_get_sam_model", fake_get_sam_model)
    monkeypatch.setattr(v2_util, "precompute_image_embeddings", fake_precompute_image_embeddings)

    state = state_module.AnnotatorState()
    state.initialize_predictor(
        np.zeros((8, 8), dtype="uint8"),
        model_type="hvit_t",
        ndim=2,
        checkpoint_path=" ",
        decoder_path="\t",
        prefer_decoder=False,
        batch_size=4,
    )

    assert captured == {"checkpoint_path": None, "decoder_path": None, "batch_size": 4}


def test_stored_embeddings_are_loaded_without_decoder_predictions(monkeypatch):
    """The state must not run the encoder again for the decoder predictions of stored embeddings."""
    import micro_sam.util as util
    import micro_sam.precompute_state as precompute_state
    import micro_sam.sam_annotator._state as state_module

    captured = {}

    def fake_predictions(*args, **kwargs):
        captured.update(kwargs)
        embeddings = {
            "features": np.zeros((1, 1, 1, 1), dtype="float32"), "input_size": (8, 8), "original_size": (8, 8),
        }
        return None, embeddings

    monkeypatch.setattr(precompute_state, "get_decoder_predictions", fake_predictions)
    monkeypatch.setattr(util, "_open_embeddings", lambda *args, **kwargs: types.SimpleNamespace(
        attrs={"data_signature": "signature"},
    ))

    state = state_module.AnnotatorState()
    try:
        state.initialize_predictor(
            np.zeros((8, 8), dtype="uint8"), model_type="hvit_t", ndim=2, save_path="embeddings.zarr",
            predictor=object(), decoder=object(), precompute_autoseg_state=True,
        )
    finally:
        state.reset_state()

    assert captured["with_embeddings"]
    assert not captured["decode_cached"]


def test_embeddings_are_saved_to_a_path_object(monkeypatch, tmp_path):
    """A save path from pathlib must not be replaced by a temporary Zarr."""
    import micro_sam.util as util
    import micro_sam.precompute_state as precompute_state
    import micro_sam.sam_annotator._state as state_module

    captured = {}

    def fake_predictions(predictor, decoder, image, ndim, save_path, **kwargs):
        captured["save_path"] = save_path
        embeddings = {
            "features": np.zeros((1, 1, 1, 1), dtype="float32"), "input_size": (8, 8), "original_size": (8, 8),
        }
        return None, embeddings

    monkeypatch.setattr(precompute_state, "get_decoder_predictions", fake_predictions)
    monkeypatch.setattr(util, "_open_embeddings", lambda *args, **kwargs: types.SimpleNamespace(
        attrs={"data_signature": "signature"},
    ))

    save_path = tmp_path / "embeddings.zarr"
    state = state_module.AnnotatorState()
    try:
        state.initialize_predictor(
            np.zeros((8, 8), dtype="uint8"), model_type="hvit_t", ndim=2, save_path=save_path,
            predictor=object(), decoder=object(), precompute_autoseg_state=True,
        )
        assert captured["save_path"] == state.embedding_path == str(save_path)
        assert state.embedding_tmpdir is None
    finally:
        state.reset_state()


def test_decoder_predictions_without_save_path_use_temporary_embeddings(monkeypatch):
    """An image without tiling and without a save path needs a Zarr for its decoder predictions."""
    import micro_sam.util as util
    import micro_sam.precompute_state as precompute_state
    import micro_sam.sam_annotator._state as state_module

    captured = {}

    def fake_predictions(predictor, decoder, image, ndim, save_path, **kwargs):
        captured["save_path"] = save_path
        embeddings = {
            "features": np.zeros((1, 1, 1, 1), dtype="float32"), "input_size": (8, 8), "original_size": (8, 8),
        }
        return None, embeddings

    monkeypatch.setattr(precompute_state, "get_decoder_predictions", fake_predictions)
    monkeypatch.setattr(util, "_open_embeddings", lambda *args, **kwargs: types.SimpleNamespace(
        attrs={"data_signature": "signature"},
    ))

    state = state_module.AnnotatorState()
    try:
        state.initialize_predictor(
            np.zeros((8, 8), dtype="uint8"), model_type="hvit_t", ndim=2,
            predictor=object(), decoder=object(), precompute_autoseg_state=True,
        )
        assert captured["save_path"] is not None
        assert captured["save_path"] == state.embedding_tmpdir == state.embedding_path
    finally:
        state.reset_state()


def run_initialize_predictor_with_embedding_fn(monkeypatch, embedding_fn, device):
    """Drive 'initialize_predictor' far enough to record how the embedding function was called."""
    import micro_sam.util as util
    import micro_sam.sam_annotator._state as state_module

    monkeypatch.setattr(util, "get_embedding_function", lambda model_type: embedding_fn)
    state = state_module.AnnotatorState()
    state.initialize_predictor(
        np.zeros((8, 8), dtype="uint8"), model_type="hvit_t", ndim=2,
        device=device, predictor=object(), prefer_decoder=False,
    )


@pytest.mark.parametrize(
    "device,expected",
    [(None, None), ("auto", None), ("cuda", "cuda"), ("cuda:1", "cuda:1"), ("cpu", "cpu")],
)
def test_annotator_pins_inference_to_the_selected_device(monkeypatch, device, expected):
    """An explicit device must constrain inference; only None / 'auto' may fan out over all GPUs."""
    captured = {}

    def fake_embedding_fn(devices=None, **kwargs):
        captured["devices"] = devices
        return {
            "features": np.zeros((1, 1, 1, 1), dtype="float32"),
            "input_size": (8, 8),
            "original_size": (8, 8),
        }

    run_initialize_predictor_with_embedding_fn(monkeypatch, fake_embedding_fn, device)
    assert captured["devices"] == expected


def test_annotator_expands_sam2_volume_tiles_for_embedding_api(monkeypatch):
    import micro_sam.util as util
    import micro_sam.sam_annotator._state as state_module
    import micro_sam.v2.prompt_based_segmentation as prompt_based_segmentation

    captured = {}

    def fake_embedding_fn(**kwargs):
        captured.update(kwargs)
        return {"features": object(), "input_size": None}

    monkeypatch.setattr(util, "get_embedding_function", lambda model_type: fake_embedding_fn)
    monkeypatch.setattr(util, "make_temp_embedding_path", lambda: "temporary.zarr")
    monkeypatch.setattr(util, "_open_embeddings", lambda *args, **kwargs: types.SimpleNamespace(
        attrs={"data_signature": "signature"},
    ))
    monkeypatch.setattr(prompt_based_segmentation, "TiledPromptableSegmentation3D", lambda **kwargs: object())

    state = state_module.AnnotatorState()
    state.initialize_predictor(
        np.zeros((2, 8, 8), dtype="uint8"), model_type="hvit_t", ndim=3,
        predictor=object(), prefer_decoder=False, tile_shape=(4, 4), halo=(1, 1),
    )

    assert captured["tile_shape"] == (2, 4, 4)
    assert captured["halo"] == (0, 1, 1)


def test_embedding_function_without_devices_is_called_unchanged(monkeypatch):
    """The SAM1 embedding function has no 'devices' parameter, so it must not receive one."""
    captured = {}

    def fake_embedding_fn(**kwargs):
        captured.update(kwargs)
        return {
            "features": np.zeros((1, 1, 1, 1), dtype="float32"),
            "input_size": (8, 8),
            "original_size": (8, 8),
        }

    run_initialize_predictor_with_embedding_fn(monkeypatch, fake_embedding_fn, "cuda:1")
    assert "devices" not in captured


def test_reset_keeps_the_classifiers_and_the_segmentation_selection():
    """'Compute Embeddings' resets the state. The classifier tools still need their widget and a loaded classifier."""
    from micro_sam.sam_annotator._state import AnnotatorState

    state = AnnotatorState()
    kept = {name: object() for name in ("segmentation_selection", "object_rf", "pixel_rf")}
    cached = ("object_features", "seg_ids", "pixel_features", "pixel_grid_shape")
    try:
        for name, value in kept.items():
            setattr(state, name, value)
        for name in cached:
            setattr(state, name, object())
        state.reset_state(keep_annotations=True)
        assert all(getattr(state, name) is value for name, value in kept.items())
        assert all(getattr(state, name) is None for name in cached)
    finally:
        for name in kept:
            setattr(state, name, None)


if __name__ == "__main__":
    unittest.main()
