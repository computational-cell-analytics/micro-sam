import pytest

import torch

from micro_sam.v2.models.hiera_u import HieraUSAM2
from micro_sam.v2 import util as registry_util
from micro_sam.v2.training import util as training_util, training

MODEL_TYPE = "hvit_t_cells"


def _model(out_channels=5, semantic=False):
    return HieraUSAM2(torch.nn.Linear(2, 2), out_channels=out_channels, semantic=semantic, model_type=MODEL_TYPE)


def _sam2_model():
    model = torch.nn.Module()
    model.image_encoder = torch.nn.Linear(2, 2)
    model.sam_mask_decoder = torch.nn.Module()
    model.sam_mask_decoder.conv_s0 = torch.nn.Conv2d(256, 32, 1)
    model.sam_mask_decoder.conv_s1 = torch.nn.Conv2d(256, 64, 1)
    model.model_type, model.image_size = MODEL_TYPE, 1024
    return model


@pytest.fixture
def registered_decoder(tmp_path, monkeypatch):
    model = _model()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.25)
    checkpoint = tmp_path / "decoder.pt"
    torch.save(model.decoder_checkpoint(), checkpoint)
    monkeypatch.setattr(
        registry_util, "_download_finetuned_sam2_model", lambda model_type: ("encoder.pt", "hash", checkpoint)
    )
    return model


def test_automatic_model_starts_from_registered_decoder(registered_decoder):
    sam2_model = _sam2_model()
    encoder_state = {key: value.clone() for key, value in sam2_model.image_encoder.state_dict().items()}
    model = training._build_hiera_u_model(sam2_model)

    assert model.out_channels == 5 and not model.semantic
    assert model.encoder.inner is sam2_model.image_encoder
    torch.testing.assert_close(dict(sam2_model.image_encoder.state_dict()), encoder_state)
    torch.testing.assert_close(model.decoder_state(), registered_decoder.decoder_state())


@pytest.mark.parametrize("num_classes", [3, 5])
def test_semantic_model_has_a_new_output_head(registered_decoder, num_classes):
    model = training._build_hiera_u_model(_sam2_model(), num_classes=num_classes)
    assert model.semantic and model.final_activation is None
    expected = registered_decoder.decoder_state()
    for key, value in model.decoder_state().items():
        if key == "decoder.out_conv.weight":
            assert value.shape[0] == num_classes and not (value == 0.25).any()
        elif not key.startswith("decoder.out_conv."):
            torch.testing.assert_close(value, expected[key])


def test_new_decoder_starts_from_the_sam2_projections():
    sam2_model = _sam2_model()
    sam2_model.model_type = "hvit_t"
    model = training._build_hiera_u_model(sam2_model)
    assert torch.equal(model.decoder.proj_s4.weight, sam2_model.sam_mask_decoder.conv_s0.weight)
    assert torch.equal(model.decoder.proj_s8.weight, sam2_model.sam_mask_decoder.conv_s1.weight)


def test_decoder_with_other_channels_is_rejected(registered_decoder):
    with pytest.raises(ValueError, match="does not match the model"):
        training._init_decoder(_model(out_channels=4), MODEL_TYPE)


def test_semantic_decoder_does_not_start_an_instance_decoder(tmp_path):
    # Five classes give the shapes of the decoder for instance segmentation, so only the task tells them apart.
    checkpoint = tmp_path / "semantic.pt"
    torch.save(_model(semantic=True).decoder_checkpoint(), checkpoint)
    with pytest.raises(ValueError, match="semantic segmentation"):
        training._init_decoder(_model(), MODEL_TYPE, checkpoint_path=checkpoint)
    training._init_decoder(_model(semantic=True), MODEL_TYPE, checkpoint_path=checkpoint)


@pytest.mark.parametrize("key", ["decoder_state", "unetr_state", "model_state"])
def test_unetr_decoder_does_not_start_a_training(tmp_path, key):
    checkpoint = tmp_path / "unetr.pt"
    torch.save({key: {"out_conv.weight": torch.empty(5, 32, 1, 1, 1)}}, checkpoint)
    with pytest.raises(ValueError, match="UNETR"):
        training._init_decoder(_model(), MODEL_TYPE, checkpoint_path=checkpoint)


def test_all_ranks_get_the_same_data_group():
    # The manual gradient reduction of the joint training relies on this: the z layers have no gradients in 2D.
    from micro_sam.v2.datasets.sampler import DistributedUniBatchSampler

    groups = [2] * 37 + [(3, 8)] * 23
    sequences = []
    for rank in range(3):
        sampler = DistributedUniBatchSampler(groups, 1, {2: 4}, drop_last=True, rank=rank, world_size=3)
        sampler.set_epoch(1)
        sequences.append([groups[batch[0]] for batch in sampler])
    assert len(set(sequences[0])) == 2
    assert sequences[0] == sequences[1] == sequences[2]


def test_interactive_training_resolves_registry_checkpoint(monkeypatch):
    from sam2 import build_sam

    captured = {}
    fetched = []

    def fetch(model_type):
        fetched.append(model_type)
        return "registered.pt", "hash", "decoder.pt"

    def build(**kwargs):
        captured.update(kwargs)
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(registry_util, "_download_finetuned_sam2_model", fetch)
    monkeypatch.setattr(training_util, "_download_finetuned_sam2_model", fetch)
    monkeypatch.setattr(training_util, "sam2_train_class", lambda: torch.nn.Linear)
    monkeypatch.setattr(build_sam, "build_sam2", build)
    training_util.get_sam2_train_model(model_type="hvit_t_cells", device="cpu")

    # A custom checkpoint is read by 'read_start_weights' instead, see test_v2_training_start_weights.py.
    assert captured["ckpt_path"] == "registered.pt"
    assert captured["config_file"] == registry_util.CFG_PATHS["hvit_t"]
    assert fetched == ["hvit_t_cells"]
