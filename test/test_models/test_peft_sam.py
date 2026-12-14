import pytest

import torch

from micro_sam.v1.util import get_sam_model

pytestmark = pytest.mark.v1  # SAM1 test module, runs in the 'v1' CI suite.


@pytest.mark.parametrize("surgery, kwargs", [
    ("LoRASurgery", {}),
    ("FacTSurgery", {}),
    ("AttentionSurgery", {}),
    ("LayerNormSurgery", {}),
    ("BiasSurgery", {}),
    ("SSFSurgery", {}),
    ("AdaptFormer", {"projection_size": 64, "alpha": 2.0, "dropout": 0.5}),
])
def test_peft_sam(surgery, kwargs):
    from micro_sam.v1.models import peft_sam

    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    model = peft_sam.PEFT_Sam(sam, rank=2, peft_module=getattr(peft_sam, surgery), **kwargs)

    shape = (3, 1024, 1024)
    with torch.no_grad():
        output = model([{"image": torch.rand(*shape), "original_size": shape[1:]}], multimask_output=True)
    assert output[0]["masks"].shape == (1, 3, 1024, 1024)
