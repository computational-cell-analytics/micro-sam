import numpy as np
import pytest
import imageio.v3 as imageio
from click.testing import CliRunner

import torch

import micro_sam.util as util
from micro_sam._cli import cli
from micro_sam._test_util import write_ome_zarr
from micro_sam.v2 import semantic_segmentation as semantic


class _ThresholdModel(torch.nn.Module):
    """Predict class one for bright pixels, and class two if the channels differ."""
    model_type = "hvit_t"
    out_channels = 3

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.shapes = []

    def forward(self, x):
        assert x.ndim == 5 and x.shape[1] == 3
        self.shapes.append(tuple(x.shape[2:]))
        bright = (x[:, 0] > 0.5).float()
        colored = 2 * ((x[:, 0] - x[:, 1]).abs() > 0.5).float()
        return torch.stack([torch.full_like(bright, 0.5), bright, colored], dim=1)


@pytest.fixture
def image():
    image = np.zeros((96, 128), dtype="uint8")
    image[20:60, 30:90] = 200
    return image


@pytest.fixture
def model(monkeypatch):
    model = _ThresholdModel()
    monkeypatch.setattr(semantic, "get_semantic_model", lambda **kwargs: model)
    return model


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "best.pt"
    path.write_bytes(b"model")
    return str(path)


def _run(*args):
    return CliRunner().invoke(cli, ["inference", "semantic-segmentation", "-d", "cpu", *map(str, args)])


@pytest.mark.parametrize("tile_shape, halo, expected", [
    (None, None, (1, 768, 768)), ((32, 32), (8, 8), (1, 48, 48)), ((0, 0), None, (1, 96, 128)),
])
def test_semantic_segmentation_2d(image, tile_shape, halo, expected):
    model = _ThresholdModel()
    prediction = semantic.semantic_segmentation(model, image, tile_shape, halo, verbose=False)
    np.testing.assert_array_equal(prediction, image > 0)
    assert set(model.shapes) == {expected}


@pytest.mark.parametrize("tile_shape, halo, expected", [
    ((32, 32), (8, 8), (8, 48, 48)), ((2, 32, 32), (1, 8, 8), (4, 48, 48)), ((0, 0), None, (8, 96, 128)),
])
def test_semantic_segmentation_3d(image, tile_shape, halo, expected):
    model = _ThresholdModel()
    volume = np.stack([image] * 6)
    prediction = semantic.semantic_segmentation(model, volume, tile_shape, halo, verbose=False)
    np.testing.assert_array_equal(prediction, volume > 0)
    assert set(model.shapes) == {expected}


def test_semantic_segmentation_with_channels(image):
    rgb = np.stack([image, image.T.reshape(image.shape), image], axis=-1)
    prediction = semantic.semantic_segmentation(_ThresholdModel(), rgb, (32, 32), (8, 8), False, with_channels=True)
    expected = np.where(rgb[..., 0] != rgb[..., 1], 2, rgb[..., 0] > 0)
    np.testing.assert_array_equal(prediction, expected)


@pytest.mark.parametrize("num_classes, dtype", [(1, "uint8"), (2, "uint8"), (256, "uint8"), (300, "uint16")])
def test_semantic_segmentation_supports_any_number_of_classes(image, num_classes, dtype):
    class LastClassModel(_ThresholdModel):
        """Predict the last class for bright pixels."""
        out_channels = num_classes

        def forward(self, x):
            logits = torch.zeros((1, num_classes) + tuple(x.shape[2:]))
            logits[:, -1] = x[:, 0] - 0.5
            return logits

    prediction = semantic.semantic_segmentation(LastClassModel(), image, (0, 0), verbose=False)
    assert prediction.dtype == dtype
    np.testing.assert_array_equal(prediction, (image > 0) * max(num_classes - 1, 1))


@pytest.mark.parametrize("tile_shape, halo", [((0, 0), (8, 8)), ((4, 32, 32), (8, 8)), ((32, 0), (8, 8))])
def test_semantic_segmentation_rejects_invalid_tiling(image, tile_shape, halo):
    with pytest.raises(ValueError):
        semantic.semantic_segmentation(_ThresholdModel(), image, tile_shape, halo)


def test_cli_folder(image, model, checkpoint, tmp_path):
    (tmp_path / "images").mkdir()
    for name in ("a", "b"):
        imageio.imwrite(tmp_path / "images" / f"{name}.tif", image)
    args = ["-i", tmp_path / "images", "-o", tmp_path / "out", "-c", checkpoint, "--tile_shape", "none"]
    result = _run(*args)
    assert result.exit_code == 0, result.output
    for name in ("a", "b"):
        np.testing.assert_array_equal(imageio.imread(tmp_path / "out" / f"{name}.tif"), image > 0)

    # The results exist now, so nothing is computed.
    n_calls = len(model.shapes)
    result = _run(*args)
    assert result.exit_code == 0 and "already stored" in result.output
    assert len(model.shapes) == n_calls


def test_cli_ome_zarr(image, model, checkpoint, tmp_path):
    import z5py

    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, np.stack([image] * 3), axes="tyx")
    result = _run("-i", path, "-o", path, "-c", checkpoint, "--select", "t=1")
    assert result.exit_code == 0, result.output

    label_key = "labels/image_semantic_segmentation"
    stored = util.load_image_data(path, key=label_key)
    np.testing.assert_array_equal(stored[1], image > 0)
    assert not stored[0].any() and not stored[2].any()
    step, = z5py.File(path, mode="r")[label_key].attrs["provenance:steps"]
    assert step["name"] == "Semantic segmentation" and step["parameters"]["num_classes"] == 3
    assert step["inputs"][1]["id"] == "best.pt"


def test_cli_needs_a_checkpoint(image, tmp_path):
    imageio.imwrite(tmp_path / "image.tif", image)
    args = ["-i", tmp_path / "image.tif", "-o", tmp_path / "out.tif"]
    result = _run(*args)
    assert result.exit_code == 2 and "--checkpoint" in result.output
    result = _run(*args, "-c", tmp_path / "missing.pt")
    assert result.exit_code == 2 and "does not exist" in result.output


HEAD = {"decoder.out_conv.weight": torch.zeros(5, 2)}


@pytest.mark.parametrize("content, message", [
    ({"model": {}}, "holds no model for semantic segmentation"),  # A pretrained SAM2 model.
    ({"model_state": {"image_encoder": torch.zeros(1)}}, "holds no model for semantic segmentation"),
    ({"model_state": HEAD, "decoder_task": "instance"}, "holds a model for automatic instance segmentation"),
    ({"model_state": HEAD}, "holds a model for automatic instance segmentation"),
])
def test_cli_rejects_other_checkpoints(image, tmp_path, content, message):
    """Only a model that was finetuned for semantic segmentation is valid."""
    imageio.imwrite(tmp_path / "image.tif", image)
    torch.save(content, tmp_path / "model.pt")
    result = _run("-i", tmp_path / "image.tif", "-o", tmp_path / "out.tif", "-c", tmp_path / "model.pt")
    assert result.exit_code == 1 and message in result.output
    assert not (tmp_path / "out.tif").exists()


def test_get_semantic_model_checks_the_arguments(tmp_path):
    with pytest.raises(ValueError, match="without a checkpoint"):
        semantic.get_semantic_model("hvit_t")
    torch.save({"model_state": HEAD, "decoder_task": "semantic"}, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="for 5 classes, not 3"):
        semantic.get_semantic_model(num_classes=3, checkpoint_path=tmp_path / "model.pt")
