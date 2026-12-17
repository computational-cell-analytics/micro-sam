import types

import zarr
import pytest
import numpy as np
from skimage.measure import label
from skimage.segmentation import relabel_sequential

import micro_sam.v2.automatic_segmentation as automatic_segmentation
from micro_sam.v2.batched_inference import _volume_normalization_bounds
from micro_sam.v2.automatic_segmentation import _match_overlap, blockwise_instance_segmentation


DECODER_SEGMENTER = types.SimpleNamespace(_is_decoder_based=True)


@pytest.fixture
def calls(monkeypatch):
    """Replace the model with connected components, and record the arguments for each block."""
    calls = []

    def segment(predictor, segmenter, image, ndim, **kwargs):
        assert isinstance(image, np.ndarray)
        calls.append({"shape": image.shape, "ndim": ndim, **kwargs})
        return label(image if image.ndim == ndim else image[..., 0]).astype("uint32")

    monkeypatch.setattr(automatic_segmentation, "automatic_instance_segmentation", segment)
    return calls


def _make_image(shape, spacing=23, radius=8):
    center = spacing // 2
    distances = sum((pos % spacing - center) ** 2 for pos in np.ogrid[tuple(slice(size) for size in shape)])
    return (distances < radius ** 2).astype("uint8")


def _assert_same_objects(segmentation, expected):
    pairs = np.unique(np.stack([segmentation.ravel(), expected.ravel()]), axis=1)
    assert pairs.shape[1] == len(np.unique(segmentation)) == len(np.unique(expected))
    np.testing.assert_array_equal(segmentation == 0, expected == 0)


@pytest.mark.parametrize("shape, block_shape, block_halo, tile_shape, halo", [
    ((300, 420), (100, 128), (20, 20), (4, 4), (1, 1)),
    ((300, 420), (64, 64), (20, 20), (4, 4), (1, 1)),
    ((300, 420), (16, 16), (20, 20), (4, 4), (1, 1)),  # The halo is larger than the block.
    ((300, 420), (512, 512), (20, 20), (4, 4), (1, 1)),
    ((60, 90, 100), (16, 32, 48), (12, 16, 16), (4, 8, 8), (1, 1, 1)),
    ((60, 90, 100), (128, 32, 48), (12, 16, 16), (4, 8, 8), (1, 1, 1)),
    ((60, 90, 100), (16, 32, 32), (12, 16, 16), None, None),
])
@pytest.mark.parametrize("with_channels", [False, True])
def test_blockwise_matches_global_segmentation(
    tmp_path, calls, shape, block_shape, block_halo, tile_shape, halo, with_channels,
):
    ndim = len(shape)
    image = _make_image(shape)
    data = np.stack([image] * 3, axis=-1) if with_channels else image
    raw = zarr.open_group(str(tmp_path / "raw.zarr"), mode="w")
    raw.create_array("raw", data=data, chunks=(32,) * ndim + (3,) * with_channels)

    output_path = str(tmp_path / "seg.zarr")
    result = blockwise_instance_segmentation(
        None, DECODER_SEGMENTER, str(tmp_path / "raw.zarr"), output_path, key="raw", block_shape=block_shape,
        block_halo=block_halo, tile_shape=tile_shape, halo=halo, verbose=False,
    )
    assert isinstance(result, zarr.Array) and result.dtype == "uint32" and result.shape == shape
    assert all(call["ndim"] == ndim for call in calls)
    if tile_shape is None:  # Not tiled in-plane, so only cut along z.
        assert len(calls) == 4 and all(call["shape"][1:3] == shape[1:] for call in calls)

    segmentation = zarr.open_group(output_path, mode="r")["segmentation"][:]
    _assert_same_objects(segmentation, label(image))
    np.testing.assert_array_equal(segmentation, relabel_sequential(segmentation)[0])


@pytest.mark.parametrize("segmenter, shape, tile_shape, halo, steps", [
    (None, (200, 230), (32, 32), (8, 8), (32, 32)),
    (DECODER_SEGMENTER, (30, 80, 90), (4, 32, 32), (2, 8, 8), (4, 32, 32)),
    (None, (30, 80, 90), (32, 32), (8, 8), (1, 32, 32)),  # AMG segments a volume slice by slice.
])
def test_blocks_use_the_tile_grid_of_the_input(tmp_path, monkeypatch, segmenter, shape, tile_shape, halo, steps):
    begins = []

    def segment(predictor, segmenter, image, ndim, **kwargs):
        assert (kwargs["tile_shape"], kwargs["halo"]) == (tile_shape, halo)
        begins.append(np.unravel_index(int(image.flat[0]), shape))
        return np.zeros(image.shape, dtype="uint32")

    monkeypatch.setattr(automatic_segmentation, "automatic_instance_segmentation", segment)
    ndim = len(shape)
    blockwise_instance_segmentation(
        None, segmenter, np.arange(np.prod(shape), dtype="uint32").reshape(shape), str(tmp_path / "seg.zarr"),
        block_shape=(11, 33, 50)[-ndim:], block_halo=(3, 20, 20)[-ndim:],
        tile_shape=tile_shape, halo=halo, verbose=False,
    )
    assert len(begins) > 1
    assert (np.array(begins) % np.array(steps) == 0).all()


@pytest.mark.parametrize("n_channels", [None, 2, 3, 4])
def test_volume_blocks_share_the_normalization(tmp_path, calls, n_channels):
    shape = (32, 16, 16) if n_channels is None else (32, 16, 16, n_channels)
    raw = np.random.default_rng(0).integers(0, 255, shape).astype("uint8")
    blockwise_instance_segmentation(
        None, DECODER_SEGMENTER, raw, str(tmp_path / "seg.zarr"), block_shape=(8, 16, 16), block_halo=(4, 16, 16),
        verbose=False,
    )
    # The bounds are for the image that the model gets, which has three channels.
    prepared = raw
    if n_channels is not None:
        prepared = np.pad(raw, ((0, 0),) * 3 + ((0, 1),))[..., :3]
    expected = _volume_normalization_bounds(prepared)
    assert len(calls) == 4
    for call in calls:
        np.testing.assert_array_equal(call["norm_bounds"], expected)


@pytest.mark.parametrize("ndim", [2, 3])
def test_blockwise_object_over_many_blocks(tmp_path, calls, ndim):
    image = np.zeros((64,) * ndim, dtype="uint8")
    image[28:36] = 1
    image[:, 28:36] = 1
    result = blockwise_instance_segmentation(
        None, DECODER_SEGMENTER, image, str(tmp_path / "seg.zarr"), block_shape=(16,) * ndim, block_halo=(4,) * ndim,
        tile_shape=(4,) * ndim, halo=(1,) * ndim, verbose=False,
    )
    assert len(calls) == 4 ** ndim
    np.testing.assert_array_equal(result[:], image)


def test_blockwise_empty_image(tmp_path, calls):
    image = np.zeros((100, 100), dtype="uint8")
    result = blockwise_instance_segmentation(
        None, None, image, str(tmp_path / "seg.zarr"), block_shape=(48, 48), block_halo=(8, 8),
        tile_shape=(8, 8), halo=(2, 2), verbose=False,
    )
    assert not result[:].any()


def test_blockwise_invalid_inputs(tmp_path, calls):
    image, output_path = np.zeros((100, 100), dtype="uint8"), str(tmp_path / "seg.zarr")
    with pytest.raises(ValueError, match="block halo"):
        blockwise_instance_segmentation(
            None, None, image, output_path, block_shape=(48, 48), block_halo=(0, 0), tile_shape=(8, 8),
        )
    with pytest.raises(ValueError, match="must have 2 entries"):
        blockwise_instance_segmentation(None, None, image, output_path, block_shape=(8, 48, 48))
    with pytest.raises(ValueError, match="overlap_threshold"):
        blockwise_instance_segmentation(None, None, image, output_path, overlap_threshold=0.2)
    with pytest.raises(ValueError, match="embedding_path"):
        blockwise_instance_segmentation(None, None, image, output_path, embedding_path="embeds.zarr")
    for shape, ndim in [((4, 5, 10, 10), None), ((100,), None), ((10, 100, 100), 2), ((100, 100), 3)]:
        with pytest.raises(ValueError, match="Expected an image"):
            blockwise_instance_segmentation(None, None, np.zeros(shape), output_path, ndim=ndim)

    # An existing segmentation is not overwritten.
    blockwise_instance_segmentation(None, None, image, output_path, verbose=False)
    with pytest.raises(zarr.errors.ContainsArrayError):
        blockwise_instance_segmentation(None, None, image, output_path, verbose=False)


def test_match_overlap():
    labels = np.array([[1, 1, 1, 0, 2, 2, 2, 2]])
    other_labels = np.array([[7, 7, 7, 7, 8, 8, 9, 9]])
    np.testing.assert_array_equal(_match_overlap(labels, other_labels, 0.5), [[1, 7]])
