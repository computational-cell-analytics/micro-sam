import pytest

import torch

from torch_em.util import get_constructor_arguments

from micro_sam.v2.models.hiera_u import HieraUSAM2
from micro_sam.v2.models.segmentation_decoder import CustomActivation


class DummyEncoder(torch.nn.Module):
    """An image encoder with the output format of SAM2: 256 channels at stride 4, 8 and 16."""
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        features = self.scale * x.mean(dim=1, keepdim=True).expand(-1, 256, -1, -1)
        return {"backbone_fpn": [torch.nn.functional.avg_pool2d(features, stride) for stride in (4, 8, 16)]}


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("n_z", [1, 3])
def test_forward_and_backward(semantic, n_z):
    out_channels = 3 if semantic else 5
    model = HieraUSAM2(DummyEncoder(), out_channels=out_channels, semantic=semantic, img_size=64)
    assert isinstance(model.final_activation, type(None) if semantic else CustomActivation)
    output = model(torch.rand(2, 3, n_z, 64, 64))
    assert output.shape == (2, out_channels, n_z, 64, 64)
    output.square().mean().backward()
    # The encoder is trained too. The z layers get gradients for volumes only.
    assert model.encoder.inner.scale.grad.abs() > 0
    unused = [name for name, parameter in model.decoder.named_parameters() if parameter.grad is None]
    assert (len(unused) > 0) == (n_z == 1)


def test_constructor_arguments_hold_no_modules():
    # The trainer stores the arguments in each checkpoint, which already holds the weights of the encoder.
    encoder = DummyEncoder()
    model = HieraUSAM2(encoder, out_channels=3, semantic=True, img_size=64, model_type="hvit_s")
    arguments = get_constructor_arguments(model)
    assert arguments == {
        "out_channels": 3, "semantic": True, "model_type": "hvit_s", "img_size": 64, "max_batch_size": None,
        "perform_range_checks": True,
    }
    rebuilt = HieraUSAM2(encoder, **arguments)
    rebuilt.load_state_dict(model.state_dict())
    assert rebuilt.decoder_config == model.decoder_config == {
        "decoder": "hiera_u", "decoder_kwargs": {}, "out_channels": 3,
    }


@pytest.mark.parametrize("semantic", [False, True])
def test_decoder_checkpoint_names_the_task(semantic):
    checkpoint = HieraUSAM2(DummyEncoder(), semantic=semantic, model_type="hvit_t_cells").decoder_checkpoint()
    assert checkpoint["decoder_task"] == ("semantic" if semantic else "instance")
    assert checkpoint["encoder_model_type"] == "hvit_t_cells"


def test_decoder_checkpoint_loads_for_inference(tmp_path):
    from micro_sam.v2.instance_segmentation import get_decoder

    model = HieraUSAM2(DummyEncoder(), model_type="hvit_t_cells")
    path = tmp_path / "best.pt"
    torch.save(model.decoder_checkpoint(), path)
    decoder = get_decoder("hvit_t_cells", path, device="cpu")
    torch.testing.assert_close(decoder.state_dict(), model.decoder_state())


def test_load_decoder_state_rejects_other_entries():
    model = HieraUSAM2(DummyEncoder())
    with pytest.raises(RuntimeError, match="do not belong"):
        model.load_decoder_state(model.state_dict())


class RecordingEncoder(DummyEncoder):
    """Keeps the images that it gets."""
    def forward(self, x):
        self.image = x.detach().clone()
        return super().forward(x)


def test_padding_comes_before_the_normalization():
    from micro_sam.v2.models.hiera_u import PIXEL_MEAN, PIXEL_STD

    encoder = RecordingEncoder()
    model = HieraUSAM2(encoder, img_size=64)
    mean, std = torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1), torch.tensor(PIXEL_STD).view(1, 3, 1, 1)

    # The longest side has the size of the encoder, so the image is not resized and gets 24 rows of padding.
    x = torch.rand(2, 3, 40, 64)
    expected = (torch.nn.functional.pad(x, (0, 0, 0, 24)) - mean) / std
    features, input_shape = model.encode(x)
    assert tuple(input_shape) == (1, 40, 64)
    # The encoder gets the padding in image space, as in the inference: it is not zero after the normalization.
    torch.testing.assert_close(encoder.image, expected)
    torch.testing.assert_close(encoder.image[:, :, 40:], (-mean / std).expand(2, 3, 24, 64))
    # The decoder gets the same image with zero padding.
    torch.testing.assert_close(features["image"][:, :, :40], expected[:, :, :40])
    assert not features["image"][:, :, 40:].any()

    # The training of the encoder works with the padded image.
    output = model(x)
    assert output.shape == (2, 5, 40, 64)
    output.square().mean().backward()
    assert model.encoder.inner.scale.grad.abs() > 0
