import os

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


@pytest.mark.parametrize("components", [["mask_decoder"], ["image_encoder", "mask_decoder"]])
def test_mask_decoder_lora(components, tmp_path):
    from micro_sam.v1.training.util import get_trainable_sam_model

    peft_kwargs = {"rank": 2, "components": components, "update_matrices": ["q", "k", "v", "mlp"]}
    freeze = None if "image_encoder" in components else ["image_encoder"]
    _, reference = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    sam = get_trainable_sam_model("vit_b", device="cpu", freeze=freeze, peft_kwargs=peft_kwargs).sam

    # Without 'freeze' the parts without PEFT stay trainable.
    if components == ["mask_decoder"]:
        unfrozen = get_trainable_sam_model("vit_b", device="cpu", peft_kwargs=peft_kwargs).sam
        assert all(p.requires_grad for p in unfrozen.image_encoder.parameters())

    trainable = [n for n, p in sam.named_parameters() if p.requires_grad and not n.startswith("prompt_encoder.")]
    assert all("w_a_linear" in n or "w_b_linear" in n for n in trainable)
    assert {n.split(".")[0] for n in trainable} == set(components)
    # Three attention layers with three matrices and a MLP with two layers per block, and the final attention layer.
    n_decoder = sum(n.startswith("mask_decoder.") for n in trainable)
    assert n_decoder == 2 * (2 * (3 * 3 + 2) + 3)

    # LoRA must not change the predictions before training.
    inputs = [{"image": torch.rand(3, 1024, 1024), "original_size": (1024, 1024)}]
    with torch.no_grad():
        expected = reference(inputs, multimask_output=True)[0]["low_res_logits"]
        assert torch.allclose(sam(inputs, multimask_output=True)[0]["low_res_logits"], expected, atol=1e-3)
        for name, param in sam.named_parameters():
            if "w_b_linear" in name:
                param.normal_(0.0, 0.02)
        expected = sam(inputs, multimask_output=True)[0]["low_res_logits"]

    checkpoint_path = os.path.join(tmp_path, "lora.pt")
    torch.save(sam.state_dict(), checkpoint_path)
    _, loaded = get_sam_model(
        model_type="vit_b", return_sam=True, device="cpu", checkpoint_path=checkpoint_path, peft_kwargs=peft_kwargs,
    )
    with torch.no_grad():
        assert torch.allclose(loaded(inputs, multimask_output=True)[0]["low_res_logits"], expected, atol=1e-5)


# The methods, whether they keep the predictions before training, and the number of their trainable decoder tensors.
DECODER_METHODS = [
    ("FacTSurgery", True, 28),
    ("AdaptFormer", True, 10),
    ("SSFSurgery", False, 80),
    ("AttentionSurgery", True, 56),
    ("LayerNormSurgery", True, 16),
    ("BiasSurgery", True, 40),
    ("ClassicalSurgery", True, 80),
]


@pytest.mark.parametrize("surgery, keeps_predictions, n_trainable", DECODER_METHODS)
def test_mask_decoder_peft_methods(surgery, keeps_predictions, n_trainable, tmp_path):
    from micro_sam.v1.models import peft_sam

    embeddings, prompts = torch.randn(1, 256, 64, 64), torch.randn(1, 2, 256)

    def run(sam):
        masks, scores = sam.mask_decoder(
            image_embeddings=embeddings, image_pe=sam.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=prompts,
            dense_prompt_embeddings=torch.zeros_like(embeddings), multimask_output=True,
        )
        return torch.cat([masks.flatten(), scores.flatten()])

    peft_kwargs = {"rank": 2, "peft_module": getattr(peft_sam, surgery), "components": ["mask_decoder"]}
    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    encoder_shapes = {k: v.shape for k, v in sam.image_encoder.state_dict().items()}
    expected = run(sam)
    sam = peft_sam.PEFT_Sam(sam, **peft_kwargs).sam.eval()
    if keeps_predictions:
        torch.testing.assert_close(run(sam), expected)

    # The PEFT method must change only the mask decoder, and all of its parameters must be trained.
    assert {k: v.shape for k, v in sam.image_encoder.state_dict().items()} == encoder_shapes
    assert all(p.requires_grad for p in sam.image_encoder.parameters())
    trainable = [p for p in sam.mask_decoder.parameters() if p.requires_grad]
    assert len(trainable) == n_trainable
    run(sam).pow(2).sum().backward()
    assert all(p.grad is not None for p in trainable)
    assert all(p.grad is None for p in sam.mask_decoder.parameters() if not p.requires_grad)

    with torch.no_grad():
        for param in trainable:
            param.add_(0.01)
    checkpoint_path = os.path.join(tmp_path, "peft.pt")
    torch.save(sam.state_dict(), checkpoint_path)
    _, loaded = get_sam_model(
        model_type="vit_b", return_sam=True, device="cpu", checkpoint_path=checkpoint_path, peft_kwargs=peft_kwargs,
    )
    torch.testing.assert_close(run(loaded.eval()), run(sam))


def test_default_peft_changes_only_the_image_encoder():
    from micro_sam.v1.models.peft_sam import PEFT_Sam

    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    names = list(sam.mask_decoder.state_dict())
    sam = PEFT_Sam(sam, rank=2).sam
    assert list(sam.mask_decoder.state_dict()) == names
    assert all(p.requires_grad for p in sam.mask_decoder.parameters())
    trainable = [n for n, p in sam.image_encoder.named_parameters() if p.requires_grad]
    assert trainable and all("w_a_linear" in n or "w_b_linear" in n for n in trainable)


def test_invalid_peft_components():
    from micro_sam.v1.models.peft_sam import PEFT_Sam, SSFSurgery
    from micro_sam.v1.training.util import get_trainable_sam_model

    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    for components in ([], ["prompt_encoder"], "mask_decoder"):
        with pytest.raises(ValueError, match="components"):
            PEFT_Sam(sam, rank=2, components=components)
    with pytest.raises(ValueError, match="attention_layers_to_update"):
        PEFT_Sam(sam, rank=2, components=["mask_decoder"], attention_layers_to_update=[11])

    for frozen, peft_kwargs in (
        ("image_encoder", {"rank": 2}),
        ("image_encoder", {"peft_module": SSFSurgery}),
        ("mask_decoder", {"rank": 2, "components": ["mask_decoder"]}),
    ):
        with pytest.raises(ValueError, match="cannot use PEFT and freeze"):
            get_trainable_sam_model("vit_b", device="cpu", freeze=[frozen], peft_kwargs=peft_kwargs)


def test_qlora_export_preserves_finetuned_non_encoder_weights(tmp_path):
    from micro_sam.v1.models.peft_sam import PEFT_Sam
    from micro_sam.v1.util import export_custom_qlora_model

    peft_kwargs = {"rank": 2, "components": ["image_encoder", "mask_decoder"]}
    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    sam = PEFT_Sam(sam, **peft_kwargs).sam
    with torch.no_grad():
        for name, param in sam.named_parameters():
            if param.requires_grad:
                param.add_(1.0)
    finetuned_path, exported_path = os.path.join(tmp_path, "qlora.pt"), os.path.join(tmp_path, "lora.pt")
    torch.save({"model_state": {f"sam.{k}": v for k, v in sam.state_dict().items()}}, finetuned_path)

    export_custom_qlora_model(None, finetuned_path, "vit_b", exported_path)

    _, exported = get_sam_model(
        model_type="vit_b", return_sam=True, device="cpu", checkpoint_path=exported_path, peft_kwargs=peft_kwargs,
    )
    state = exported.state_dict()
    assert all(torch.equal(state[k], v) for k, v in sam.state_dict().items())


def _simulate_qlora_training(model, encoder_prefix):
    """Change the trainable parameters, and get the state with 'quantized' (invalid) linear layers in the encoder."""
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(1.0)
    state = dict(model.state_dict())
    for name, module in model.named_modules():
        is_linear = isinstance(module, torch.nn.Linear) and name.startswith(encoder_prefix)
        if is_linear and not module.weight.requires_grad:
            state[f"{name}.weight"] = torch.zeros(1, dtype=torch.uint8)
            state[f"{name}.weight.quant_state.bitsandbytes__nf4"] = torch.zeros(1)
    return state


@pytest.mark.parametrize("surgery", ["FacTSurgery", "SSFSurgery", "AdaptFormer", "LayerNormSurgery", "BiasSurgery"])
def test_qlora_export_rejects_other_peft_methods(surgery):
    from micro_sam.v1.models import peft_sam
    from micro_sam.models.peft import restore_qlora_encoder

    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    base_state = {k: v.clone() for k, v in sam.state_dict().items()}
    sam = peft_sam.PEFT_Sam(sam, rank=2, peft_module=getattr(peft_sam, surgery)).sam
    state = _simulate_qlora_training(sam, "image_encoder.")
    with pytest.raises(ValueError, match="only LoRA|other than LoRA"):
        restore_qlora_encoder(state, base_state, ("image_encoder.",))


@pytest.mark.parametrize("quantized", [False, True])
def test_export_instance_segmentation_model_with_lora(quantized, tmp_path):
    from micro_sam.v1.util import export_custom_qlora_model
    from micro_sam.v1.training.util import get_trainable_sam_model
    from micro_sam.v1.training.training import export_instance_segmentation_model
    from micro_sam.v1.instance_segmentation import get_predictor_and_decoder, get_unetr

    peft_kwargs = {"rank": 2, "update_matrices": ["q", "v", "mlp"]}
    sam = get_trainable_sam_model("vit_b", device="cpu", peft_kwargs=peft_kwargs).sam
    unetr = get_unetr(sam.image_encoder, device="cpu")
    trained_state = _simulate_qlora_training(unetr, "encoder.")
    expected = unetr.state_dict()

    trained_path, export_path = os.path.join(tmp_path, "best.pt"), os.path.join(tmp_path, "exported.pt")
    torch.save({"model_state": trained_state if quantized else expected}, trained_path)
    if quantized:
        with pytest.raises(ValueError, match="quantized"):
            export_instance_segmentation_model(trained_path, export_path, "vit_b")
        lora_path = os.path.join(tmp_path, "lora.pt")
        export_custom_qlora_model(None, trained_path, "vit_b", lora_path)
        trained_path = lora_path

    export_instance_segmentation_model(trained_path, export_path, "vit_b")
    predictor, decoder = get_predictor_and_decoder("vit_b", export_path, device="cpu", peft_kwargs=peft_kwargs)
    state = predictor.model.image_encoder.state_dict()
    encoder_state = {k[len("encoder."):]: v for k, v in expected.items() if k.startswith("encoder.")}
    assert set(state) == set(encoder_state)
    assert all(torch.equal(state[k], v) for k, v in encoder_state.items())
    assert torch.equal(decoder.out_conv.weight, expected["out_conv.weight"])


def test_export_instance_segmentation_model_checks_model_type(tmp_path):
    from micro_sam.v1.training.training import export_instance_segmentation_model

    trained_path = os.path.join(tmp_path, "best.pt")
    torch.save({"model_state": {"encoder.patch_embed.proj.weight": torch.zeros(1024, 3, 16, 16)}}, trained_path)
    with pytest.raises(ValueError, match="'vit_l' model, not 'vit_b'"):
        export_instance_segmentation_model(trained_path, os.path.join(tmp_path, "exported.pt"), "vit_b")


def test_ssf_checkpoint_round_trip(tmp_path):
    from micro_sam.v1.models.peft_sam import PEFT_Sam, SSFSurgery
    from micro_sam.v1.instance_segmentation import get_predictor_and_decoder, get_unetr

    peft_kwargs = {"peft_module": SSFSurgery}
    _, sam = get_sam_model(model_type="vit_b", return_sam=True, device="cpu")
    sam = PEFT_Sam(sam, **peft_kwargs).sam
    checkpoint_path = os.path.join(tmp_path, "ssf.pt")
    unetr = get_unetr(sam.image_encoder, device="cpu")
    decoder_state = {k: v for k, v in unetr.state_dict().items() if not k.startswith("encoder.")}
    torch.save({"model_state": sam.state_dict(), "decoder_state": decoder_state}, checkpoint_path)

    predictor, _ = get_predictor_and_decoder("vit_b", checkpoint_path, device="cpu", peft_kwargs=peft_kwargs)
    assert predictor.model_type == "vit_b"
    state = predictor.model.state_dict()
    assert all(torch.equal(state[k], v) for k, v in sam.state_dict().items())


def test_peft_initialization():
    from micro_sam.models.peft import FacTSurgery, ScaleShiftLayer

    # FacT must not change the output before training.
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.qkv = torch.nn.Linear(8, 24)
    x = torch.randn(2, 4, 8)
    expected = block.attn.qkv(x)
    FacTSurgery(rank=2, block=block)
    assert hasattr(block.attn.qkv, "FacTv")
    assert torch.equal(block.attn.qkv(x), expected)

    layer = ScaleShiftLayer(torch.nn.Identity(), 10000)
    assert layer.scale.std().item() == pytest.approx(0.02, rel=0.1)
    assert layer.shift.std().item() == pytest.approx(0.02, rel=0.1)
