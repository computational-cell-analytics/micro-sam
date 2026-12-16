"""Tests for the embeddings of `micro_sam.v2.prompt_based_tracking`, with a small encoder in place of SAM2."""

import pytest
import numpy as np

import torch

from micro_sam.v2.prompt_based_tracking import (
    FlatPlanes, OnDemandEmbeddings, PromptableTracking3D, _subset_embeddings,
)

IMAGE_SIZE = 32


class Encoder(torch.nn.Module):
    """An encoder whose features hold the mean of each frame, so a test can identify the plane."""

    model_type = "test_encoder"
    image_size = IMAGE_SIZE

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.batch_sizes = []

    def forward_image(self, batch):
        self.batch_sizes.append(len(batch))
        mean = batch.mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1)
        levels = [mean.expand(-1, 2, 8, 8), mean.expand(-1, 2, 4, 4), mean.expand(-1, 2, 2, 2)]
        return {
            "vision_features": levels[-1], "backbone_fpn": levels,
            "vision_pos_enc": [torch.zeros_like(level) for level in levels],
        }


def make_volume(n_planes=12):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(n_planes, 16, 16)).astype("uint8")


def test_planes_are_computed_when_they_are_read(tmp_path):
    encoder, volume = Encoder(), make_volume()
    embeddings = OnDemandEmbeddings(encoder, volume, tmp_path / "embeddings.zarr", group_size=4, batch_size=4)

    # The first plane gives the shapes of the datasets, so its group is in the store.
    assert embeddings.n_computed == 4
    assert embeddings["input_size"] == IMAGE_SIZE
    assert embeddings["original_size"] == (16, 16)
    assert len(embeddings["fpn"]) == 2

    features = embeddings["features"][9]
    assert features.shape == (1, 2, 2, 2)
    # The planes 8 to 11 are one group, and no plane of another group is computed.
    assert embeddings._computed.tolist() == [True] * 4 + [False] * 4 + [True] * 4
    assert encoder.batch_sizes == [4, 4]

    # A plane in the store is not computed again.
    embeddings["fpn"][0][10]
    assert encoder.batch_sizes == [4, 4]


def test_planes_differ_and_agree_with_a_single_computation(tmp_path):
    volume = make_volume()
    batched = OnDemandEmbeddings(Encoder(), volume, tmp_path / "batched.zarr", batch_size=8)
    single = OnDemandEmbeddings(Encoder(), volume, tmp_path / "single.zarr", batch_size=1)

    values = [float(batched["features"][plane].mean()) for plane in range(len(volume))]
    assert len(set(np.round(values, 5))) == len(volume)
    for plane in range(len(volume)):
        np.testing.assert_allclose(batched["features"][plane], single["features"][plane], atol=1e-6)


def test_store_of_an_earlier_run_keeps_its_planes(tmp_path):
    volume, path = make_volume(), tmp_path / "embeddings.zarr"
    first = OnDemandEmbeddings(Encoder(), volume, path, group_size=4, batch_size=4)
    expected = np.asarray(first["features"][5])

    encoder = Encoder()
    second = OnDemandEmbeddings(encoder, volume, path, group_size=4, batch_size=4)
    assert second.n_computed == 8
    np.testing.assert_array_equal(second["features"][5], expected)
    assert encoder.batch_sizes == []


def test_store_of_another_volume_is_rejected(tmp_path):
    path = tmp_path / "embeddings.zarr"
    OnDemandEmbeddings(Encoder(), make_volume(), path)
    with pytest.raises(RuntimeError, match="data_signature"):
        OnDemandEmbeddings(Encoder(), make_volume() + 1, path)


def test_store_of_another_checkpoint_is_rejected(tmp_path):
    volume, path = make_volume(), tmp_path / "embeddings.zarr"
    encoder = Encoder()
    encoder._hash = "first-checkpoint"
    OnDemandEmbeddings(encoder, volume, path)

    encoder._hash = "second-checkpoint"
    with pytest.raises(RuntimeError, match="model_hash"):
        OnDemandEmbeddings(encoder, volume, path)


def test_store_of_another_precision_is_reused(tmp_path):
    from micro_sam.util import _open_embeddings

    volume, path = make_volume(), tmp_path / "embeddings.zarr"
    OnDemandEmbeddings(Encoder(), volume, path, batch_size=4)
    _open_embeddings(str(path), mode="a").attrs["precision"] = "bf16"

    encoder = Encoder()
    with pytest.warns(UserWarning, match="computed in bf16"):
        embeddings = OnDemandEmbeddings(encoder, volume, path, batch_size=4)
    assert embeddings.n_computed == 4
    assert encoder.batch_sizes == []


def test_subset_reads_the_planes_of_its_index_list(tmp_path):
    volume = make_volume()
    embeddings = OnDemandEmbeddings(Encoder(), volume, tmp_path / "embeddings.zarr", batch_size=2)
    indices = [3, 7]
    subset = _subset_embeddings(embeddings, indices)

    np.testing.assert_array_equal(subset["features"][1], embeddings["features"][7])
    # The index list can change after the subset exists.
    indices[1] = 10
    np.testing.assert_array_equal(subset["features"][1], embeddings["features"][10])
    np.testing.assert_array_equal(subset["fpn"][0][0], embeddings["fpn"][0][3])


def test_store_has_the_attributes_that_the_annotator_validates(tmp_path):
    from micro_sam.util import _compute_data_signature, _open_embeddings

    volume, path = make_volume(), tmp_path / "embeddings.zarr"
    OnDemandEmbeddings(Encoder(), volume, path, group_size=4)

    attrs = _open_embeddings(str(path), mode="r").attrs
    assert attrs["input_size"] == IMAGE_SIZE
    assert list(attrs["original_size"]) == [16, 16]
    assert attrs["model_name"] == Encoder.model_type
    assert attrs["precision"] == "fp32"
    # The annotator compares the signature with the one of the (T, Z, Y, X) image.
    assert attrs["data_signature"] == _compute_data_signature(volume.reshape(3, 4, 16, 16))


def test_flat_planes_read_the_timeseries_lazily():
    from micro_sam.util import _compute_data_signature

    timeseries = make_volume().reshape(3, 4, 16, 16)
    planes = FlatPlanes(timeseries)
    assert planes.shape == (12, 16, 16) and planes.ndim == 3 and len(planes) == 12
    np.testing.assert_array_equal(planes[6], timeseries[1, 2])
    np.testing.assert_array_equal(planes[3:9], timeseries.reshape(12, 16, 16)[3:9])
    assert _compute_data_signature(planes) == _compute_data_signature(timeseries)


def test_on_compute_gets_the_planes_before_the_encoder(tmp_path):
    encoder = Encoder()
    embeddings = OnDemandEmbeddings(encoder, make_volume(), tmp_path / "embeddings.zarr", group_size=4, batch_size=2)
    calls = []
    embeddings.on_compute = lambda planes: calls.append((list(planes), len(encoder.batch_sizes)))
    embeddings["features"][9]
    assert calls == [([8, 9], 1)]


def test_default_batch_size_is_the_recommended_one(tmp_path):
    embeddings = OnDemandEmbeddings(Encoder(), make_volume(), tmp_path / "embeddings.zarr", group_size=4)
    # A device without CUDA computes one plane at a time.
    assert embeddings.batch_size == 1
    assert embeddings.n_computed == 1


def make_tracker(calls):
    """Build a tracker whose volume segmentation only records its calls."""
    tracker = PromptableTracking3D.__new__(PromptableTracking3D)
    tracker.shape = (3, 4, 16, 16)
    tracker._points, tracker._boxes = {}, {}
    tracker._volumes = {}

    def segment(t):
        calls.append(t)
        mask = np.zeros(tracker.shape[1:], dtype=bool)
        mask[t, :t + 1] = True
        return mask

    tracker._segment_timepoint = segment
    tracker._segment_from_mask = lambda t, z, mask: segment(t)
    return tracker


def test_tracker_segments_a_volume_again_only_if_its_prompts_change():
    calls = []
    tracker = make_tracker(calls)
    tracker.add_point_prompts(1, 2, np.array([[3.0, 4.0]]), np.array([1]))
    first = tracker.segment_timepoint(1)
    second = tracker.segment_timepoint(1)
    assert calls == [1]
    np.testing.assert_array_equal(first, second)

    tracker.add_point_prompts(1, 3, np.array([[5.0, 6.0]]), np.array([0]))
    tracker.segment_timepoint(1)
    assert calls == [1, 1]

    mask = np.zeros((16, 16), dtype=bool)
    mask[2, 2] = True
    tracker._volume_from_mask(2, 1, mask)
    tracker._volume_from_mask(2, 1, mask)
    assert calls == [1, 1, 2]
    mask[3, 3] = True
    tracker._volume_from_mask(2, 1, mask)
    assert calls == [1, 1, 2, 2]
    # A new volume replaces the volume of its timepoint, so the corrections do not increase the cache.
    assert sorted(tracker._volumes) == [1, 2]


def test_tracker_keeps_the_features_of_an_unchanged_timepoint():
    class Segmenter:
        calls = []

        def release(self):
            self.calls.append("release")

        def reset_tracking(self):
            self.calls.append("reset_tracking")

    tracker = PromptableTracking3D.__new__(PromptableTracking3D)
    tracker.shape = (3, 4, 16, 16)
    tracker._volume_segmenter, tracker._volume_planes, tracker._volume_timepoint = Segmenter(), [0, 1, 2, 3], 0

    for t in (0, 2, 2, 1):
        tracker._enter_timepoint(t)
    assert Segmenter.calls == ["reset_tracking", "release", "reset_tracking", "release"]
    assert tracker._volume_planes == [4, 5, 6, 7]
