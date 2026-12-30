import os
import tempfile
import unittest

import pytest
import numpy as np

import torch

from micro_sam.v2.util import get_sam2_model


class TestPEFTSam2(unittest.TestCase):
    model_type = "hvit_t"

    def _get_model(self):
        return get_sam2_model(model_type=self.model_type, device="cpu")

    def _run_encoder(self, sam, x=None):
        """Run the (PEFT-wrapped) image encoder and return the primary feature tensor."""
        if x is None:
            x = torch.rand(1, 3, 1024, 1024)
        return sam.image_encoder(x)["vision_features"]

    def _trainable_encoder_params(self, sam):
        return [name for name, p in sam.image_encoder.named_parameters() if p.requires_grad]

    def _check_output(self, sam):
        with torch.no_grad():
            features = self._run_encoder(sam)
        self.assertEqual(tuple(features.shape), (1, 256, 64, 64))

    def _check_no_frozen_gradients(self, sam):
        features = self._run_encoder(sam)
        features.float().pow(2).mean().backward()
        trainable_with_grad = 0
        for _, param in sam.image_encoder.named_parameters():
            if param.requires_grad:
                if param.grad is not None:
                    trainable_with_grad += 1
            else:
                self.assertIsNone(param.grad)
        self.assertGreater(trainable_with_grad, 0)

    def test_lora_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, LoRASurgery

        model = self._get_model()
        # LoRA must not change the encoder output before training.
        x = torch.rand(1, 3, 1024, 1024)
        with torch.no_grad():
            reference = self._run_encoder(model, x).clone()

        sam = PEFT_Sam2(model, rank=2, peft_module=LoRASurgery).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(len(names) > 0)
        self.assertTrue(all("w_a_linear" in n or "w_b_linear" in n for n in names))
        # By default the mask decoder has no PEFT layers and stays trainable.
        decoder = dict(sam.sam_mask_decoder.named_parameters())
        self.assertFalse(any("w_a_linear" in n for n in decoder))
        self.assertTrue(all(p.requires_grad for p in decoder.values()))
        with torch.no_grad():
            self.assertTrue(torch.allclose(self._run_encoder(sam, x), reference, atol=1e-5))
        self._check_no_frozen_gradients(sam)

    def test_lora_with_mlp_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, LoRASurgery

        model = self._get_model()
        sam = PEFT_Sam2(model, rank=2, peft_module=LoRASurgery, update_matrices=["q", "k", "v", "mlp"]).sam
        self._check_output(sam)
        self._check_no_frozen_gradients(sam)

    def test_classical_surgery_late_finetuning_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, ClassicalSurgery

        model = self._get_model()
        last = len(model.image_encoder.trunk.blocks) - 1
        sam = PEFT_Sam2(model, peft_module=ClassicalSurgery, attention_layers_to_update=[last]).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(len(names) > 0)
        self.assertTrue(all(n.startswith(f"trunk.blocks.{last}.") for n in names))
        self._check_no_frozen_gradients(sam)

    def test_attention_layer_peft_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, AttentionSurgery

        model = self._get_model()
        sam = PEFT_Sam2(model, peft_module=AttentionSurgery).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(all(".attn." in n for n in names))
        self._check_no_frozen_gradients(sam)

    def test_norm_layer_peft_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, LayerNormSurgery

        model = self._get_model()
        sam = PEFT_Sam2(model, peft_module=LayerNormSurgery).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(all("norm1" in n or "norm2" in n for n in names))
        self._check_no_frozen_gradients(sam)

    def test_bias_layer_peft_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, BiasSurgery

        model = self._get_model()
        sam = PEFT_Sam2(model, peft_module=BiasSurgery).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(all(n.endswith("bias") for n in names))
        self._check_no_frozen_gradients(sam)

    def test_fact_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, FacTSurgery

        model = self._get_model()
        sam = PEFT_Sam2(model, rank=2, peft_module=FacTSurgery).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(len(names) > 0)
        self.assertTrue(all("FacT" in n for n in names))
        self._check_no_frozen_gradients(sam)

    def test_ssf_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, SSFSurgery

        model = self._get_model()
        sam = PEFT_Sam2(model, peft_module=SSFSurgery).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(len(names) > 0)
        self.assertTrue(all("scale" in n or "shift" in n for n in names))
        self._check_no_frozen_gradients(sam)

    def test_adaptformer_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, AdaptFormer

        model = self._get_model()
        sam = PEFT_Sam2(model, rank=2, peft_module=AdaptFormer, projection_size=64, alpha=2.0, dropout=0.5).sam
        self._check_output(sam)

        names = self._trainable_encoder_params(sam)
        self.assertTrue(len(names) > 0)
        self.assertTrue(all("down_proj" in n or "up_proj" in n or "alpha" in n for n in names))
        self._check_no_frozen_gradients(sam)

    def _predict(self, sam, image):
        """Run the full image model for one point prompt."""
        from micro_sam.v2.util import get_sam2_image_predictor

        predictor = get_sam2_image_predictor(sam)
        predictor.set_image(image)
        return predictor.predict(point_coords=np.array([[128, 128]]), point_labels=np.array([1]), return_logits=True)[0]

    def test_mask_decoder_lora_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2
        from micro_sam.models.peft import serialize_peft_kwargs

        image = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype="uint8")
        reference = self._predict(self._get_model(), image)

        for components in (["mask_decoder"], ["image_encoder", "mask_decoder"]):
            peft_kwargs = {"rank": 2, "components": components, "update_matrices": ["q", "k", "v", "mlp"]}
            sam = PEFT_Sam2(self._get_model(), **peft_kwargs).sam

            names = [
                f"{component}.{n}" for component in components
                for n, p in getattr(sam, "sam_" * (component == "mask_decoder") + component).named_parameters()
                if p.requires_grad
            ]
            self.assertTrue(all("w_a_linear" in n or "w_b_linear" in n for n in names))
            # PEFT in the mask decoder alone does not change the image encoder.
            if "image_encoder" not in components:
                encoder = dict(sam.image_encoder.named_parameters())
                self.assertTrue(all(p.requires_grad and "w_a_linear" not in n for n, p in encoder.items()))
            # Three attention layers with three matrices and a MLP with two layers per block, and the final attention.
            n_decoder = sum(n.startswith("mask_decoder.") for n in names)
            self.assertEqual(n_decoder, 2 * (2 * (3 * 3 + 2) + 3))

            # LoRA must not change the predictions before training.
            np.testing.assert_allclose(self._predict(sam, image), reference, atol=1e-2)
            with torch.no_grad():
                for name, param in sam.named_parameters():
                    if "w_b_linear" in name:
                        param.normal_(0.0, 0.02)
            expected = self._predict(sam, image)
            self.assertFalse(np.allclose(expected, reference, atol=1e-2))

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = os.path.join(tmpdir, "peft.pt")
                torch.save({"model": sam.state_dict(), "peft_kwargs": serialize_peft_kwargs(peft_kwargs)}, ckpt)
                for input_type in ("images", "videos"):
                    loaded = get_sam2_model(
                        model_type=self.model_type, device="cpu", checkpoint_path=ckpt, input_type=input_type,
                    )
                    self.assertEqual(loaded.peft_config["components"], components)
                    if input_type == "images":
                        np.testing.assert_allclose(self._predict(loaded, image), expected, atol=1e-4)

    def test_invalid_components_sam2(self):
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2

        model = self._get_model()
        with self.assertRaisesRegex(ValueError, "components"):
            PEFT_Sam2(model, rank=2, components=["sam_mask_decoder"])

    def _make_lora_checkpoint(self, tmpdir, include_config):
        """Build a LoRA model with random weights and save its checkpoint."""
        from micro_sam.models.peft import serialize_peft_kwargs
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, LoRASurgery

        peft_kwargs = {"rank": 2, "peft_module": LoRASurgery}
        source = PEFT_Sam2(self._get_model(), **peft_kwargs).sam
        with torch.no_grad():
            for name, p in source.image_encoder.named_parameters():
                if "w_b_linear" in name:
                    p.normal_(0.0, 0.02)

        ckpt = os.path.join(tmpdir, "peft.pt")
        save_dict = {"model": source.state_dict()}
        if include_config:
            save_dict["peft_kwargs"] = serialize_peft_kwargs(peft_kwargs)
        torch.save(save_dict, ckpt)
        return source, ckpt, peft_kwargs

    def test_lora_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source, ckpt, peft_kwargs = self._make_lora_checkpoint(tmpdir, include_config=False)
            loaded = get_sam2_model(
                model_type=self.model_type, device="cpu", checkpoint_path=ckpt, peft_kwargs=peft_kwargs,
            )
            src_sd, load_sd = source.state_dict(), loaded.state_dict()
            lora_keys = [k for k in src_sd if "w_a_linear" in k or "w_b_linear" in k]
            self.assertTrue(len(lora_keys) > 0)
            self.assertTrue(all(torch.equal(src_sd[k], load_sd[k]) for k in lora_keys))
            x = torch.rand(1, 3, 1024, 1024)
            with torch.no_grad():
                out_src = source.image_encoder(x)["vision_features"]
                out_load = loaded.image_encoder(x)["vision_features"]
            self.assertTrue(torch.allclose(out_src, out_load, atol=1e-6))

    def test_lora_load_auto_detect(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source, ckpt, _ = self._make_lora_checkpoint(tmpdir, include_config=True)
            loaded = get_sam2_model(model_type=self.model_type, device="cpu", checkpoint_path=ckpt)
            names = self._trainable_encoder_params(loaded)
            self.assertTrue(any("w_a_linear" in n or "w_b_linear" in n for n in names))
            src_sd, load_sd = source.state_dict(), loaded.state_dict()
            lora_keys = [k for k in src_sd if "w_a_linear" in k or "w_b_linear" in k]
            self.assertTrue(all(torch.equal(src_sd[k], load_sd[k]) for k in lora_keys))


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
def test_mask_decoder_peft_methods_sam2(surgery, keeps_predictions, n_trainable, tmp_path):
    from micro_sam.v2.models import peft_sam2
    from micro_sam.models.peft import serialize_peft_kwargs

    embeddings, prompts = torch.randn(1, 256, 16, 16), torch.randn(1, 2, 256)
    position, features = torch.randn(1, 256, 16, 16), [torch.randn(1, 32, 64, 64), torch.randn(1, 64, 32, 32)]

    def run(sam):
        outputs = sam.sam_mask_decoder(
            image_embeddings=embeddings, image_pe=position, sparse_prompt_embeddings=prompts,
            dense_prompt_embeddings=torch.zeros_like(embeddings), multimask_output=True, repeat_image=False,
            high_res_features=features,
        )
        return torch.cat([output.flatten() for output in outputs])

    peft_kwargs = {"rank": 2, "peft_module": getattr(peft_sam2, surgery), "components": ["mask_decoder"]}
    sam = get_sam2_model("hvit_t", device="cpu")
    encoder_shapes = {k: v.shape for k, v in sam.image_encoder.state_dict().items()}
    expected = run(sam)
    sam = peft_sam2.PEFT_Sam2(sam, **peft_kwargs).sam.eval()
    if keeps_predictions:
        torch.testing.assert_close(run(sam), expected)

    # The PEFT method must change only the mask decoder, and all of its parameters must be trained.
    assert {k: v.shape for k, v in sam.image_encoder.state_dict().items()} == encoder_shapes
    assert all(p.requires_grad for p in sam.image_encoder.parameters())
    trainable = [p for p in sam.sam_mask_decoder.parameters() if p.requires_grad]
    assert len(trainable) == n_trainable
    run(sam).pow(2).sum().backward()
    assert all(p.grad is not None for p in trainable)
    assert all(p.grad is None for p in sam.sam_mask_decoder.parameters() if not p.requires_grad)

    with torch.no_grad():
        for param in trainable:
            param.add_(0.01)
    checkpoint_path = tmp_path / "peft.pt"
    torch.save({"model_state": sam.state_dict(), "peft_kwargs": serialize_peft_kwargs(peft_kwargs)}, checkpoint_path)
    loaded = get_sam2_model("hvit_t", device="cpu", checkpoint_path=checkpoint_path)
    torch.testing.assert_close(run(loaded), run(sam))


def test_ssf_load_auto_detect(tmp_path):
    from micro_sam.models.peft import serialize_peft_kwargs
    from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, SSFSurgery

    peft_kwargs = {"peft_module": SSFSurgery}
    sam = PEFT_Sam2(get_sam2_model("hvit_t", device="cpu"), **peft_kwargs).sam
    checkpoint_path = tmp_path / "ssf.pt"
    torch.save({"model_state": sam.state_dict(), "peft_kwargs": serialize_peft_kwargs(peft_kwargs)}, checkpoint_path)

    # The backbone comes from the checkpoint, not from the model type.
    loaded = get_sam2_model("hvit_s", device="cpu", checkpoint_path=checkpoint_path)
    assert loaded.model_type == "hvit_t"
    state = loaded.state_dict()
    assert all(torch.equal(state[k], v) for k, v in sam.state_dict().items())


def test_adaptformer_starts_from_the_original_mlp_output():
    from micro_sam.models.peft import AdaptFormer

    class HieraMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 8), torch.nn.Linear(8, 4)])

        def forward(self, x):
            return self.layers[1](torch.relu(self.layers[0](x)))

    block = torch.nn.Module()
    block.mlp = HieraMLP()
    x = torch.randn(2, 4)
    expected = block.mlp(x)

    AdaptFormer(rank=2, block=block, projection_size=2, alpha=1.0)

    assert torch.allclose(block.mlp(x), expected)


def test_peft_load_restores_eval_mode(monkeypatch):
    from micro_sam.v2 import util as v2_util
    from micro_sam.v2.models.peft_sam2 import PEFT_Sam2, FacTSurgery

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(4, 12)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attention()

    class Trunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block()])

    class ImageEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = Trunk()

    class Sam(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder = ImageEncoder()

        def forward(self, x):
            return self.image_encoder.trunk.blocks[0].attn.qkv(x)

    peft_kwargs = {"rank": 2, "peft_module": FacTSurgery}
    source = PEFT_Sam2(Sam().eval(), **peft_kwargs).sam
    monkeypatch.setattr(v2_util, "_build_sam2_backbone", lambda *args, **kwargs: Sam().eval())

    loaded = v2_util._load_sam2_from_state("config", "images", source.state_dict(), "cpu", peft_kwargs)
    fact = loaded.image_encoder.trunk.blocks[0].attn.qkv
    assert not loaded.training
    assert not fact.dp_q.training
    assert not fact.dp_v.training

    x = torch.randn(256, 4)
    with torch.no_grad():
        assert torch.equal(loaded(x), loaded(x))


def test_qlora_export_preserves_finetuned_non_encoder_weights(tmp_path, monkeypatch):
    from micro_sam.v2 import util as v2_util

    base_state = {
        "image_encoder.trunk.blocks.0.attn.qkv.weight": torch.tensor([1.0]),
        "sam_prompt_encoder.weight": torch.tensor([2.0]),
        "sam_mask_decoder.weight": torch.tensor([3.0]),
        "memory_attention.weight": torch.tensor([4.0]),
    }
    finetuned_state = {
        "image_encoder.trunk.blocks.0.attn.qkv.qkv_proj.weight": torch.tensor([10.0]),
        "image_encoder.trunk.blocks.0.attn.qkv.qkv_proj.weight.quant_state.bitsandbytes__nf4": torch.tensor([11.0]),
        "image_encoder.trunk.blocks.0.attn.qkv.w_a_linear.weight": torch.tensor([12.0]),
        "image_encoder.trunk.blocks.0.attn.qkv.w_b_linear.weight": torch.tensor([13.0]),
        "sam_prompt_encoder.weight": torch.tensor([20.0]),
        "sam_mask_decoder.weight": torch.tensor([30.0]),
        "memory_attention.weight": torch.tensor([40.0]),
    }

    class BaseModel:
        def state_dict(self):
            return base_state

    monkeypatch.setattr(v2_util, "get_sam2_model", lambda **kwargs: BaseModel())
    finetuned_path = tmp_path / "qlora.pt"
    exported_path = tmp_path / "lora.pt"
    torch.save({"model_state": finetuned_state, "peft_kwargs": {"quantize": True}}, finetuned_path)

    v2_util.export_custom_qlora_sam2_model(None, finetuned_path, "hvit_t", exported_path)

    exported = torch.load(exported_path, weights_only=False)
    exported_state = exported["model_state"]
    assert torch.equal(
        exported_state["image_encoder.trunk.blocks.0.attn.qkv.qkv_proj.weight"], torch.tensor([1.0])
    )
    assert torch.equal(
        exported_state["image_encoder.trunk.blocks.0.attn.qkv.w_a_linear.weight"], torch.tensor([12.0])
    )
    assert torch.equal(exported_state["sam_prompt_encoder.weight"], torch.tensor([20.0]))
    assert torch.equal(exported_state["sam_mask_decoder.weight"], torch.tensor([30.0]))
    assert torch.equal(exported_state["memory_attention.weight"], torch.tensor([40.0]))
    assert all("quant_state" not in key for key in exported_state)
    assert exported["peft_kwargs"] == {"quantize": True}


if __name__ == "__main__":
    unittest.main()
