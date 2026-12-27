"""Tests for the start weights of a micro-sam2 training: all checkpoint formats, on one GPU and with DDP."""
import os
import shutil

import pytest

import torch

from micro_sam._test_util import DEFAULT_TEST_MODEL

MODEL_TYPE = DEFAULT_TEST_MODEL


@pytest.fixture(scope="module")
def registry_states():
    from micro_sam.util import load_checkpoint
    from micro_sam.v2.util import _download_finetuned_sam2_model

    model_path, _, decoder_path = _download_finetuned_sam2_model(MODEL_TYPE)
    model_state = load_checkpoint(model_path)["model"]
    return model_path, decoder_path, model_state, load_checkpoint(decoder_path)


@pytest.fixture(scope="module")
def checkpoints(registry_states, tmp_path_factory):
    """Write the registry weights in each checkpoint format that a training can start from."""
    model_path, decoder_path, model_state, decoder = registry_states
    folder = tmp_path_factory.mktemp("checkpoints")
    encoder_state = {
        "encoder.inner." + k[len("image_encoder."):]: v
        for k, v in model_state.items() if k.startswith("image_encoder.")
    }

    paths = {"model_file": model_path}
    contents = {
        # The 'best.pt' of interactive training. DDP and torch.compile add a prefix to the keys.
        "interactive": {"model_state": model_state},
        "ddp": {"model_state": {"module." + k: v for k, v in model_state.items()}},
        "compiled": {"model_state": {"_orig_mod." + k: v for k, v in model_state.items()}},
        # The 'best.pt' of joint training and of automatic training.
        "joint": {"model_state": model_state, **decoder},
        "automatic": {"model_state": {**encoder_state, **decoder["decoder_state"]}, **decoder},
    }
    for name, content in contents.items():
        paths[name] = os.path.join(folder, f"{name}.pt")
        torch.save(content, paths[name])

    # A model file with its decoder file next to it, as the registry and the export provide them.
    paths["pair"] = os.path.join(folder, "my_model.pt")
    shutil.copy(model_path, paths["pair"])
    shutil.copy(decoder_path, os.path.join(folder, "my_model_decoder.pt"))
    return paths


def _assert_same(state, expected, prefix_map=("", "")):
    old, new = prefix_map
    for key, value in expected.items():
        if key.startswith(old):
            assert torch.equal(state[new + key[len(old):]].cpu(), value.cpu()), key


@pytest.mark.slow
@pytest.mark.parametrize("name", ["model_file", "interactive", "ddp", "compiled", "joint", "pair"])
def test_interactive_training_starts_from_checkpoint(checkpoints, registry_states, name):
    pytest.importorskip("training.model.sam2")
    from micro_sam.v2.training.util import get_sam2_train_model

    # The backbone comes from the checkpoint, not from the model type.
    model = get_sam2_train_model(model_type="hvit_s", device="cpu", checkpoint_path=checkpoints[name])
    _assert_same(model.state_dict(), registry_states[2])


@pytest.mark.slow
def test_interactive_training_starts_from_peft_checkpoint(tmp_path):
    pytest.importorskip("training.model.sam2")
    from micro_sam.v2.models.peft_sam2 import LoRASurgery
    from micro_sam.v2.training.util import get_sam2_train_model

    peft_kwargs = {"rank": 2, "peft_module": LoRASurgery}
    model = get_sam2_train_model(model_type="hvit_t", device="cpu", peft_kwargs=peft_kwargs)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "w_b_linear" in name:
                parameter.fill_(0.5)
    checkpoint_path = os.path.join(tmp_path, "best.pt")
    torch.save({"model_state": model.state_dict(), "peft_kwargs": model.peft_config}, checkpoint_path)

    # Without 'peft_kwargs' the training continues with the PEFT layers of the checkpoint.
    restarted = get_sam2_train_model(model_type="hvit_t", device="cpu", checkpoint_path=checkpoint_path)
    assert restarted.peft_config == model.peft_config
    _assert_same(restarted.state_dict(), model.state_dict())

    with pytest.raises(ValueError, match="PEFT layers"):
        get_sam2_train_model(
            model_type="hvit_t", device="cpu", checkpoint_path=checkpoint_path,
            peft_kwargs={"rank": 4, "peft_module": LoRASurgery},
        )


@pytest.mark.slow
def test_freeze():
    pytest.importorskip("training.model.sam2")
    from micro_sam.v2.training.training import _build_hiera_u_model, _get_start_sam2_model
    from micro_sam.v2.training.util import get_sam2_train_model

    model = get_sam2_train_model(model_type="hvit_t", device="cpu")
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    # SAM2 itself keeps some parameters fixed, so compare with the model that nothing was frozen for.
    prefixes = ("image_encoder.", "sam_prompt_encoder.")
    assert any(name.startswith(prefixes) for name in trainable)
    model = get_sam2_train_model(model_type="hvit_t", device="cpu", freeze=["image_encoder", "sam_prompt_encoder"])
    expected = {name for name in trainable if not name.startswith(prefixes)}
    assert {name for name, param in model.named_parameters() if param.requires_grad} == expected
    with pytest.raises(ValueError, match="no parameter matches"):
        get_sam2_train_model(model_type="hvit_t", device="cpu", freeze=["encoder"])

    # The automatic and the semantic training.
    for freeze in (None, ["image_encoder"]):
        model = _build_hiera_u_model(_get_start_sam2_model("hvit_t", "cpu", freeze=freeze))
        assert all(param.requires_grad == (freeze is None) for param in model.encoder.parameters())
        assert all(param.requires_grad for param in model.decoder.parameters())


@pytest.mark.slow
@pytest.mark.parametrize("components", [["mask_decoder"], ["image_encoder", "mask_decoder"]])
def test_trainings_with_mask_decoder_peft(tmp_path, components):
    pytest.importorskip("training.model.sam2")
    from micro_sam.v2.util import get_sam2_model
    from micro_sam.v2.training.training import _build_hiera_u_model, _get_start_sam2_model
    from micro_sam.v2.training.util import get_sam2_train_model

    peft_kwargs = {"rank": 2, "components": components}
    freeze = None if "image_encoder" in components else ["image_encoder"]
    model = get_sam2_train_model(model_type="hvit_t", device="cpu", freeze=freeze, peft_kwargs=peft_kwargs)
    assert model.peft_config["components"] == components
    with pytest.raises(ValueError, match="freeze the mask decoder"):
        get_sam2_train_model(model_type="hvit_t", device="cpu", freeze=["sam_mask_decoder"], peft_kwargs=peft_kwargs)
    with pytest.raises(ValueError, match="does not use the mask decoder"):
        _get_start_sam2_model("hvit_t", "cpu", peft_kwargs=peft_kwargs)

    interactive_path = os.path.join(tmp_path, "interactive.pt")
    torch.save({"model_state": model.state_dict(), "peft_kwargs": model.peft_config}, interactive_path)

    # The automatic training holds only the image encoder, so its checkpoint must load without PEFT in the mask decoder.
    automatic = _build_hiera_u_model(_get_start_sam2_model("hvit_t", "cpu", interactive_path))
    peft_config = getattr(automatic, "peft_config", None)
    assert peft_config == ({**model.peft_config, "components": ["image_encoder"]} if freeze is None else None)
    automatic_path = os.path.join(tmp_path, "automatic.pt")
    torch.save({"model_state": automatic.state_dict(), "peft_kwargs": peft_config}, automatic_path)
    loaded = get_sam2_model("hvit_t", device="cpu", checkpoint_path=automatic_path)
    assert not any("w_a_linear" in name for name in loaded.sam_mask_decoder.state_dict())


@pytest.mark.slow
@pytest.mark.parametrize("num_classes", [None, 3])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("surgery", ["LoRASurgery", "SSFSurgery"])
def test_automatic_and_semantic_peft_checkpoints(tmp_path, surgery, quantized, num_classes):
    from micro_sam.v2.models import peft_sam2
    from micro_sam.v2.semantic_segmentation import get_semantic_model
    from micro_sam.v2.training.training import _build_hiera_u_model, _get_start_sam2_model
    from micro_sam.v2.util import export_custom_qlora_sam2_model, get_sam2_model

    if quantized and surgery != "LoRASurgery":
        pytest.skip("The QLoRA export supports only LoRA.")

    peft_kwargs = {"rank": 2, "peft_module": getattr(peft_sam2, surgery)}
    if surgery == "LoRASurgery":
        peft_kwargs["update_matrices"] = ["q", "v", "mlp"]
    model = _build_hiera_u_model(
        _get_start_sam2_model("hvit_t", "cpu", peft_kwargs=peft_kwargs), num_classes=num_classes
    )
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(1.0)
    expected = model.state_dict()

    # A quantized model cannot be trained without CUDA, so the weights of the linear layers are made invalid instead.
    trained_state = dict(expected)
    if quantized:
        for name, module in model.encoder.named_modules():
            if isinstance(module, torch.nn.Linear) and not module.weight.requires_grad:
                trained_state[f"encoder.{name}.weight"] = torch.zeros(1, dtype=torch.uint8)
                trained_state[f"encoder.{name}.weight.quant_state.bitsandbytes__nf4"] = torch.zeros(1)
    checkpoint_path = os.path.join(tmp_path, "best.pt")
    torch.save({
        "model_state": trained_state,
        "peft_kwargs": {**model.peft_config, "quantize": quantized},
        "decoder_task": "instance" if num_classes is None else "semantic",
        "encoder_model_type": "hvit_t",
    }, checkpoint_path)
    if quantized:
        exported_path = os.path.join(tmp_path, "exported.pt")
        export_custom_qlora_sam2_model(None, checkpoint_path, "hvit_t", exported_path)
        checkpoint_path = exported_path

    if num_classes is None:
        loaded = get_sam2_model("hvit_t", device="cpu", checkpoint_path=checkpoint_path)
        encoder_state = {k: v for k, v in expected.items() if k.startswith("encoder.inner.")}
        assert len(loaded.image_encoder.state_dict()) == len(encoder_state)
        _assert_same(loaded.state_dict(), encoder_state, prefix_map=("encoder.inner.", "image_encoder."))
    else:
        loaded = get_semantic_model(checkpoint_path=checkpoint_path, device="cpu")
        _assert_same(loaded.state_dict(), expected)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name, has_decoder",
    [("joint", True), ("automatic", True), ("pair", True), ("ddp", False), ("interactive", False)],
)
def test_automatic_training_starts_from_checkpoint(checkpoints, registry_states, name, has_decoder):
    from micro_sam.v2.training.training import _build_hiera_u_model, _get_start_sam2_model

    _, _, model_state, decoder = registry_states
    sam2_model = _get_start_sam2_model("hvit_t", "cpu", checkpoints[name])
    model = _build_hiera_u_model(sam2_model, checkpoints[name])
    _assert_same(model.state_dict(), model_state, prefix_map=("image_encoder.", "encoder.inner."))

    if has_decoder:
        _assert_same(model.state_dict(), decoder["decoder_state"])
    else:  # Without a decoder in the checkpoint, the decoder starts from random weights.
        key = "decoder.out_conv.weight"
        assert not torch.equal(model.state_dict()[key], decoder["decoder_state"][key])


@pytest.mark.slow
def test_semantic_training_starts_from_checkpoint(checkpoints, registry_states):
    from micro_sam.v2.training.training import _build_hiera_u_model, _get_start_sam2_model

    _, _, model_state, decoder = registry_states
    sam2_model = _get_start_sam2_model("hvit_t", "cpu", checkpoints["joint"])
    state = _build_hiera_u_model(sam2_model, checkpoints["joint"], num_classes=3).state_dict()
    _assert_same(state, model_state, prefix_map=("image_encoder.", "encoder.inner."))
    # The decoder comes from the checkpoint. The output head for the classes is new.
    _assert_same(state, {k: v for k, v in decoder["decoder_state"].items() if not k.startswith("decoder.out_conv.")})
    assert state["decoder.out_conv.weight"].shape[0] == 3


def test_strip_wrapper_prefixes():
    from micro_sam.v2.util import strip_wrapper_prefixes

    state = {"module._orig_mod.a": 1, "_orig_mod.b": 2, "c": 3}
    assert strip_wrapper_prefixes(state) == {"a": 1, "b": 2, "c": 3}
