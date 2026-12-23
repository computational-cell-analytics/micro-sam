import pytest

import torch

from torch_em.util import get_constructor_arguments

from micro_sam.v2.models.util import CustomActivation
from micro_sam.v2.models.hiera_u import HieraUSAM2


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
    model = HieraUSAM2(
        DummyEncoder(), out_channels=out_channels, img_size=64,
        final_activation=None if semantic else CustomActivation(),
    )
    output = model(torch.rand(2, 3, n_z, 64, 64))
    assert output.shape == (2, out_channels, n_z, 64, 64)
    output.square().mean().backward()
    # The encoder is trained too. The z layers get gradients for volumes only.
    assert model.encoder.inner.scale.grad.abs() > 0
    unused = [name for name, parameter in model.decoder.named_parameters() if parameter.grad is None]
    assert (len(unused) > 0) == (n_z == 1)


def test_constructor_arguments_rebuild_the_model():
    encoder = DummyEncoder()
    model = HieraUSAM2(encoder, out_channels=3, img_size=64, model_type="hvit_s", perform_range_checks=False)
    arguments = get_constructor_arguments(model)
    rebuilt = HieraUSAM2(**arguments)
    assert rebuilt.encoder.inner is encoder
    assert rebuilt.model_type == "hvit_s" and rebuilt.perform_range_checks is False
    rebuilt.load_state_dict(model.state_dict())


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
