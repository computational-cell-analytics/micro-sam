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
    expected = multicut_segmentation(prediction, model_type="hvit_t", verbose=False)
    assert expected.min() == 1 and expected.max() > 10

    stored, output, intermediates = _store(tmp_path, prediction, "dense", block_shape)
    multicut_segmentation(
        stored, output, model_type="hvit_t", block_shape=block_shape, num_workers=2, verbose=False, **intermediates,
    )
    assert np.array_equal(output[:], expected)


@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_blockwise_segmentation_with_a_block_larger_than_the_volume(tmp_path, mode):
    # The default block shape has 64 slices. A volume with fewer slices must not get chunks that the container clips.
    shape, block_shape = (12, 160, 160), (64, 80, 80)
    prediction = _prediction(shape, n_objects=100, radius=10)
    segment = flow_instance_segmentation if mode == "sparse" else multicut_segmentation
    parameters = {"model_type": "hvit_t", "verbose": False}
    if mode == "sparse":
        parameters.update(n_iter=20, min_size=30, dt=1.0)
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
