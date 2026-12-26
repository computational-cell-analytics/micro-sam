import os

import pytest
import numpy as np

import torch
import torch.nn.functional as F

from micro_sam._test_util import DEFAULT_TEST_MODEL


# The last shape is larger than the encoder input.
SHAPES = [(300, 420), (420, 230), (1300, 1100)]
VOLUME_SHAPE = (3, 120, 420)


@pytest.fixture(scope="module")
def models():
    from micro_sam.v2.util import get_sam2_model
    from micro_sam.v2.instance_segmentation import get_decoder

    return get_sam2_model(DEFAULT_TEST_MODEL, device="cpu"), get_decoder(DEFAULT_TEST_MODEL, device="cpu")


def _image(shape):
    return np.random.default_rng(0).integers(0, 255, size=shape, dtype="uint8")


def _onnx_inputs(image):
    from micro_sam.v2.util import default_norm_percentiles
    from micro_sam.v2.normalization import normalize_raw, to_image
    from micro_sam.v2.transforms.resize import get_preprocess_shape

    lower, upper = default_norm_percentiles(DEFAULT_TEST_MODEL)
    if image.ndim == 2:
        tensor = torch.from_numpy(to_image(image, (lower, upper))).permute(2, 0, 1)[None].float() / 255
    else:
        normalized = normalize_raw(image, lower_percentile=lower, upper_percentile=upper)
        tensor = torch.from_numpy(normalized)[:, None].repeat(1, 3, 1, 1)
    shape = get_preprocess_shape(*image.shape[-2:], 1024)
    tensor = F.interpolate(tensor, shape, mode="bilinear", align_corners=False, antialias=True)
    return tensor, torch.tensor(image.shape[-2:], dtype=torch.int64)


def _expected_prediction(models, image):
    from micro_sam.v2.instance_segmentation import InstanceSegmentationWithDecoder

    model, decoder = models
    segmenter = InstanceSegmentationWithDecoder(decoder, model=model, device="cpu")
    segmenter.initialize(image, ndim=image.ndim)
    return segmenter.get_state()["prediction"]


@pytest.mark.slow
@pytest.mark.parametrize("shape", SHAPES + [VOLUME_SHAPE])
def test_onnx_module_matches_ais(models, shape):
    from micro_sam.v2.bioimageio.onnx_export import AISOnnxModel

    image = _image(shape)
    with torch.no_grad():
        prediction = AISOnnxModel(*models, ndim=image.ndim).eval()(*_onnx_inputs(image))[0].numpy()
    np.testing.assert_allclose(prediction, _expected_prediction(models, image), atol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("shapes", [SHAPES, [VOLUME_SHAPE]], ids=["2d", "3d"])
def test_exported_model_matches_ais(models, shapes, tmp_path):
    pytest.importorskip("onnx")
    onnxruntime = pytest.importorskip("onnxruntime")
    from micro_sam.v2.bioimageio.onnx_export import export_ais_to_onnx

    onnx_path = os.path.join(tmp_path, "ais.onnx")
    export_ais_to_onnx(DEFAULT_TEST_MODEL, onnx_path, ndim=len(shapes[0]))
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for shape in shapes:
        image = _image(shape)
        tensor, original_size = _onnx_inputs(image)
        inputs = {"image": tensor.numpy(), "original_size": original_size.numpy()}
        prediction = session.run(["prediction"], inputs)[0][0]
        np.testing.assert_allclose(prediction, _expected_prediction(models, image), atol=1e-3)
