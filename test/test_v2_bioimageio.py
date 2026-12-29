import os
import platform

import pytest
import numpy as np
import imageio.v3 as imageio

import torch

from micro_sam._test_util import DEFAULT_TEST_MODEL

pytestmark = pytest.mark.skipif(platform.system() == "Windows", reason="The model export does not work on Windows.")

MODEL_TYPE = DEFAULT_TEST_MODEL


def test_device_change_invalidates_cached_predictions(monkeypatch):
    from micro_sam.v2 import util
    from micro_sam.v2.bioimageio.predictor_adaptor import SAM2PredictorAdaptor

    class Backbone(torch.nn.Linear):
        image_size = 8
        image_encoder = None

        @property
        def device(self):
            return self.weight.device

    monkeypatch.setattr(util, "_build_sam2_backbone", lambda *args: Backbone(1, 1))
    encoded = []
    monkeypatch.setattr(util, "encode_image", lambda predictor, image: encoded.append(predictor.device.type))
    adaptor = SAM2PredictorAdaptor("hvit_t")
    image = np.arange(64, dtype="uint8").reshape(8, 8)
    adaptor._set_image(image)
    adaptor._set_image(image)
    assert encoded == ["cpu"]

    # The predictor reports the device of the shared model even after a move.
    adaptor._segmenter = object()
    adaptor.to("meta")
    adaptor._set_image(image)
    assert encoded == ["cpu", "meta"]
    assert adaptor._segmenter is None


@pytest.fixture(scope="module")
def registry_files():
    from micro_sam.v2.util import _download_finetuned_sam2_model
    checkpoint_path, _, decoder_path = _download_finetuned_sam2_model(MODEL_TYPE)
    return checkpoint_path, decoder_path


@pytest.fixture(scope="module")
def image():
    from micro_sam.sample_data import fetch_livecell_example_data
    from micro_sam.util import get_cache_directory
    return imageio.imread(fetch_livecell_example_data(get_cache_directory() / "sample_data"))


def _predict(package, inputs):
    import bioimageio.core
    from bioimageio.core.digest_spec import create_sample_for_model

    model = bioimageio.core.load_description(package)
    sample = create_sample_for_model(model=model, inputs=inputs)
    with bioimageio.core.create_prediction_pipeline(model, devices=["cpu"]) as pp:
        prediction = pp.predict_sample_without_blocking(sample)
    return np.asarray(prediction.members["masks"].data)


@pytest.mark.slow
def test_weights_hold_the_model_and_the_decoder(registry_files, tmp_path):
    from micro_sam.util import load_checkpoint
    from micro_sam.v2.bioimageio.model_export import _get_weights

    weight_path, backbone, with_decoder = _get_weights(MODEL_TYPE, None, None, tmp_path)
    assert backbone == "hvit_t" and with_decoder

    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    model_state = load_checkpoint(registry_files[0])["model"]
    assert weights["model_state"].keys() == model_state.keys()
    assert all(torch.equal(weights["model_state"][k], v) for k, v in model_state.items())
    decoder = load_checkpoint(registry_files[1])
    assert weights["decoder_state"].keys() == decoder["decoder_state"].keys()
    assert weights["decoder_config"] == decoder["decoder_config"]
    assert weights["encoder_model_type"] == MODEL_TYPE


@pytest.mark.slow
def test_weights_reject_a_decoder_with_another_encoder(registry_files, tmp_path):
    from micro_sam.util import load_checkpoint
    from micro_sam.v2.bioimageio.model_export import _get_weights

    decoder = load_checkpoint(registry_files[1])
    decoder["encoder_model_type"] = "hvit_s_cells"
    decoder_path = os.path.join(tmp_path, "decoder.pt")
    torch.save(decoder, decoder_path)
    with pytest.raises(ValueError, match="image encoder"):
        _get_weights(MODEL_TYPE, registry_files[0], decoder_path, tmp_path)


@pytest.mark.slow
def test_export_does_interactive_and_automatic_segmentation(image, tmp_path):
    from micro_sam.v2.bioimageio import export_sam2_model

    package = os.path.join(tmp_path, "model.zip")
    export_sam2_model(image, None, MODEL_TYPE, "micro-sam2 test", package)
    assert os.path.exists(package)

    image_tensor = image.astype("float32")[None, None]
    masks = _predict(package, {"image": image_tensor})
    assert masks.ndim == 5 and masks.shape[1] > 10 and masks.shape[-2:] == image.shape

    boxes = np.array([[[100, 100, 160, 150], [300, 200, 360, 260]]], dtype="int64")
    masks = _predict(package, {"image": image_tensor, "box_prompts": boxes})
    assert masks.shape == (1, 2, 1) + image.shape
    assert all(mask.sum() > 0 for mask in masks[0, :, 0])


@pytest.mark.slow
def test_export_without_decoder_needs_prompts(registry_files, image, tmp_path):
    from micro_sam.v2.bioimageio import export_sam2_model

    labels = np.zeros(image.shape, dtype="uint32")
    labels[100:150, 100:160], labels[200:260, 300:360] = 1, 2
    package = os.path.join(tmp_path, "model.zip")
    with pytest.raises(ValueError, match="label_image"):
        export_sam2_model(image, None, "my_model", "micro-sam2 test", package, checkpoint_path=registry_files[0])
    export_sam2_model(image, labels, "my_model", "micro-sam2 test", package, checkpoint_path=registry_files[0])

    with pytest.raises(Exception, match="no decoder"):
        _predict(package, {"image": image.astype("float32")[None, None]})
