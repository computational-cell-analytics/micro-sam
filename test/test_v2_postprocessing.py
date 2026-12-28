from types import SimpleNamespace

import numpy as np
import pytest
import z5py
from bioimage_py.evaluation import matching
from scipy.ndimage import distance_transform_edt, gaussian_filter

from micro_sam.v2.postprocessing import create_intermediates, flow_instance_segmentation, multicut_segmentation
from micro_sam.v2.transforms.labels import DirectedPerObjectBoundaryDistanceTransform


def _prediction(shape, n_objects, radius):
    """Compute the decoder targets for touching balls, with noise so that no threshold sits on a step edge."""
    rng = np.random.default_rng(0)
    seeds = np.zeros(shape, dtype="uint32")
    seeds[tuple(rng.integers(0, size, size=n_objects) for size in shape)] = np.arange(1, n_objects + 1)
    distances, nearest = distance_transform_edt(seeds == 0, return_indices=True)
    labels = np.where(distances < radius, seeds[tuple(nearest)], 0).astype("uint32")

    transform = DirectedPerObjectBoundaryDistanceTransform(
        foreground=True, apply_label=True, with_boundaries=True, n_threads=2,
    )
    prediction = transform(labels).astype("float32")
    prediction[0] = np.clip(gaussian_filter(prediction[0], 1.0) + rng.normal(0, 0.03, shape), 0, 1)
    prediction[1:4] = np.clip(prediction[1:4] * (prediction[0] > 0.2) + rng.normal(0, 0.03, (3, *shape)), -1, 1)
    return prediction


def _store(tmp_path, prediction, mode, block_shape):
    spatial_shape = prediction.shape[1:]
    f = z5py.ZarrFile(str(tmp_path / "data.zarr"), mode="a", zarr_format=3)
    chunks = (1,) * (prediction.ndim - 2) + (64, 64)
    stored = f.create_dataset("prediction", shape=prediction.shape, dtype="float32", chunks=chunks)
    stored[:] = prediction
    output = f.create_dataset("segmentation", shape=spatial_shape, dtype="uint32", chunks=block_shape)
    return stored, output, create_intermediates(f.create_group("intermediates"), mode, spatial_shape, block_shape)


@pytest.mark.parametrize("shape, block_shape, n_objects, radius", [
    ((512, 512), (256, 256), 250, 14), ((24, 160, 160), (8, 80, 80), 150, 10),
])
def test_blockwise_sparse_segmentation(tmp_path, shape, block_shape, n_objects, radius):
    prediction = _prediction(shape, n_objects, radius)
    # The step size is set here. With a step size of 1.5 or more, the flow density of a pixel depends on the
    # origin of the array, so a block does not give the seeds of the full image (the default of 'hvit_t' is 2.0).
    parameters = {"model_type": "hvit_t", "n_iter": 20, "min_size": 30, "dt": 1.0}
    expected = flow_instance_segmentation(prediction, **parameters)
    assert expected.max() > n_objects // 2

    stored, output, intermediates = _store(tmp_path, prediction, "sparse", block_shape)
    result = flow_instance_segmentation(
        stored, output, block_shape=block_shape, num_workers=2, verbose=False, **intermediates, **parameters,
    )
    assert result is output
    assert matching(output[:], expected, threshold=0.75)["f1"] >= 0.99


@pytest.mark.parametrize("shape, block_shape", [((256, 256), (128, 128)), ((6, 128, 128), (2, 64, 64))])
def test_blockwise_dense_segmentation(tmp_path, shape, block_shape):
    prediction = _prediction(shape, n_objects=60, radius=14)
    parameters = {"model_type": "hvit_t", "min_size": 20, "verbose": False}
    expected = multicut_segmentation(prediction, **parameters)
    assert expected.min() == 1 and expected.max() > 10

    stored, output, intermediates = _store(tmp_path, prediction, "dense", block_shape)
    multicut_segmentation(stored, output, block_shape=block_shape, num_workers=2, **intermediates, **parameters)
    assert np.array_equal(output[:], expected)


def test_dense_segmentation_is_zero_outside_of_the_mask(tmp_path):
    shape, block_shape = (128, 128), (64, 64)
    prediction = _prediction(shape, n_objects=20, radius=14)
    mask = np.zeros(shape, dtype=bool)
    mask[:, :70] = True

    expected = multicut_segmentation(prediction, model_type="hvit_t", mask=mask, verbose=False)
    assert expected[~mask].max() == 0 and expected[mask].max() > 0

    stored, output, intermediates = _store(tmp_path, prediction, "dense", block_shape)
    multicut_segmentation(
        stored, output, model_type="hvit_t", block_shape=block_shape, mask=mask, num_workers=2, verbose=False,
        **intermediates,
    )
    assert np.array_equal(output[:], expected)


@pytest.mark.parametrize("shape, block_shape", [((256, 256), (128, 128)), ((6, 128, 128), (2, 64, 64))])
@pytest.mark.parametrize("use_mask", [False, True])
def test_dense_segmentation_removes_small_objects(shape, block_shape, use_mask):
    prediction = _prediction(shape, n_objects=60, radius=14)
    mask = None
    if use_mask:
        mask = np.zeros(shape, dtype=bool)
        mask[..., 10:90] = True
    domain = np.ones(shape, dtype=bool) if mask is None else mask
    parameters = {"model_type": "hvit_t", "mask": mask, "verbose": False}
    unfiltered = multicut_segmentation(prediction, min_size=0, **parameters)
    ids, sizes = np.unique(unfiltered[domain], return_counts=True)
    min_size = int(np.median(sizes)) + 1

    filtered = multicut_segmentation(prediction, min_size=min_size, **parameters)
    filtered_ids, filtered_sizes = np.unique(filtered[domain], return_counts=True)
    assert filtered_sizes.min() >= min_size
    # There are no holes, and the large objects stay separate.
    assert np.array_equal(filtered_ids, np.arange(1, (sizes >= min_size).sum() + 1))
    for object_id in ids[sizes >= min_size]:
        assert len(np.unique(filtered[(unfiltered == object_id) & domain])) == 1

    blockwise = multicut_segmentation(
        prediction, min_size=min_size, block_shape=block_shape, num_workers=2, **parameters,
    )
    assert np.array_equal(blockwise, filtered)


@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_blockwise_segmentation_with_a_block_larger_than_the_volume(tmp_path, mode):
    # The default block shape has 64 slices. A volume with fewer slices must not get chunks that the container clips.
    shape, block_shape = (12, 160, 160), (64, 80, 80)
    prediction = _prediction(shape, n_objects=100, radius=10)
    segment = flow_instance_segmentation if mode == "sparse" else multicut_segmentation
    parameters = {"model_type": "hvit_t", "verbose": False}
    if mode == "sparse":
        # All parameters are given, so that the agreement of the two paths does not depend on the model defaults.
        parameters.update(
            foreground_threshold=0.5, density_threshold=80.0, min_size=30, sigma=0.5, n_iter=20, dt=1.0,
            foreground_weight=0.9, boundary_weight=1.0,
        )
    expected = segment(prediction, **parameters)

    f = z5py.ZarrFile(str(tmp_path / "data.zarr"), mode="a", zarr_format=3)
    intermediates = create_intermediates(f.create_group("intermediates"), mode, shape, block_shape)
    for container in intermediates.values():
        assert all(block % chunk == 0 for block, chunk in zip(block_shape, container.chunks))
    result = segment(prediction, block_shape=block_shape, num_workers=2, **intermediates, **parameters)
    if mode == "sparse":
        assert matching(result, expected, threshold=0.75)["f1"] >= 0.99
    else:
        assert np.array_equal(result, expected)


def test_none_switches_an_optional_parameter_off(monkeypatch):
    """An explicit None for a boundary parameter is not replaced by the default of the model."""
    from micro_sam.v2 import postprocessing

    defaults = postprocessing.default_postprocessing("hvit_s_cells", "sparse")
    assert defaults["boundary_mask_threshold"] == 0.5

    seen = []

    def record(hmap, seeds, fg_mask, boundary, boundary_mask_threshold):
        seen.append((boundary is not None, boundary_mask_threshold))
        return np.zeros(hmap.shape, dtype="uint32")

    monkeypatch.setattr(postprocessing, "_seeded_watershed", record)
    prediction = np.random.default_rng(0).random((5, 16, 16)).astype("float32")

    flow_instance_segmentation(prediction, model_type="hvit_s_cells", min_size=0)
    flow_instance_segmentation(prediction, model_type="hvit_s_cells", min_size=0, boundary_mask_threshold=None)
    # The boundary is read only if a boundary parameter uses it. The default weight of the model is zero.
    assert seen == [(True, 0.5), (False, None)]

    # For the other parameters, None selects the default.
    resolved = postprocessing._resolve_parameters(
        {"n_iter": None, "boundary_weight": None}, defaults, optional=("spacing", "boundary_weight"),
    )
    assert resolved["n_iter"] == defaults["n_iter"] and resolved["boundary_weight"] is None
    assert postprocessing._resolve_parameters({}, defaults, optional=("spacing",))["boundary_weight"] == 0.0


def test_intermediates_require_a_block_shape_in_multiples_of_8(tmp_path):
    f = z5py.ZarrFile(str(tmp_path / "data.zarr"), mode="a", zarr_format=3)
    for block_shape in ((1021, 1024), (64, 256, 1042)):
        with pytest.raises(ValueError, match="multiples of 8"):
            create_intermediates(f, "sparse", (3000,) * len(block_shape), block_shape)
    # The block along Z is not restricted.
    containers = create_intermediates(f, "sparse", (30, 3000, 3000), (7, 1000, 1016))
    assert containers["seeds"].chunks == (7, 500, 508)


def test_default_block_shape_for_an_output_with_odd_chunks(tmp_path):
    from micro_sam.v2.postprocessing import default_block_shape

    f = z5py.ZarrFile(str(tmp_path / "data.zarr"), mode="a", zarr_format=3)
    output = f.create_dataset("segmentation", shape=(100, 3000, 3000), dtype="uint32", chunks=(5, 300, 127))
    # The block shape is a multiple of the chunks of the output, and in-plane also of 8.
    assert default_block_shape(output.shape, containers=[output]) == (65, 600, 1016)


@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_generate_with_a_block_that_is_larger_than_the_image(tmp_path, mode):
    from micro_sam.v2.instance_segmentation import InstanceSegmentationWithDecoder

    prediction = _prediction((160, 160), n_objects=40, radius=10)
    parameters = {"verbose": False}
    if mode == "sparse":
        parameters.update(n_iter=20, min_size=30, dt=1.0)
    segmenter = InstanceSegmentationWithDecoder(SimpleNamespace(model_type="hvit_t"))
    segmenter.set_state({"prediction": prediction})
    expected = segmenter.generate(mode=mode, **parameters)
    assert expected.max() > 10

    f = z5py.ZarrFile(str(tmp_path / "data.zarr"), mode="a", zarr_format=3)
    output = f.create_dataset("segmentation", shape=(160, 160), dtype="uint32", chunks=(64, 64))
    group = f.create_group("intermediates")
    segmenter.generate(mode=mode, output=output, block_shape=(1024, 1024), intermediates=group, **parameters)
    assert len(list(group.keys())) > 0 and all(group[name].chunks == (128, 128) for name in group.keys())
    assert np.array_equal(output[:], expected)
