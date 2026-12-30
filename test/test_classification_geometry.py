"""Geometry tests for the classification feature extraction.

The image encoders (SAM1, SAM2 and the VFM encoders) all resize the longest side and zero-pad the
bottom/right, so a non-square image has its content in the top-left sub-rectangle of the square
embedding. These tests pin that the padded region is discarded instead of being treated as image
content, which silently misplaces every feature for non-square inputs. The area test pins that the
area feature is the pixel count of the object. This is true with and without tiling.
"""

import pytest
import numpy as np

from bioimage_cpp.utils import Blocking

from micro_sam.object_classification import compute_object_features
from micro_sam.pixel_classification import _resize_to_grid, compute_pixel_features, project_prediction_to_image

IMAGE_SHAPE = (48, 64)  # Non-square, so a quarter of the square embedding is padding.
EMBEDDING_SIZE = 16
N_CHANNELS = 8


def _padded_embeddings():
    """A (1, C, 16, 16) embedding that is 1.0 in the content region and 0.0 in the padded region."""
    content_rows = int(round(EMBEDDING_SIZE * IMAGE_SHAPE[0] / max(IMAGE_SHAPE)))
    features = np.zeros((1, N_CHANNELS, EMBEDDING_SIZE, EMBEDDING_SIZE), dtype="float32")
    features[:, :, :content_rows] = 1.0
    return {
        "features": features,
        "high_res_feats": [],  # Marks the embeddings as SAM2, which pads exactly like SAM1.
        "input_size": 1024,
        "original_size": IMAGE_SHAPE,
    }


def test_pixel_features_exclude_padding():
    features, grid_shape = compute_pixel_features(_padded_embeddings(), IMAGE_SHAPE, verbose=False)

    # The grid keeps the image aspect ratio and every feature comes from the content region.
    assert np.isclose(grid_shape[0] / grid_shape[1], IMAGE_SHAPE[0] / IMAGE_SHAPE[1], atol=0.01)
    assert features.shape == (grid_shape[0] * grid_shape[1], N_CHANNELS)
    assert np.allclose(features, 1.0), f"padded region leaked into the features: min {features.min()}"


def test_object_features_exclude_padding():
    # An object low in the image, which lands in the padded region if the geometry is wrong.
    # It is inset from the last rows so that interpolation at the content/padding border does not
    # bleed into it, which would blur the distinction this test draws.
    segmentation = np.zeros(IMAGE_SHAPE, dtype="uint32")
    segmentation[-16:-6, -12:] = 1

    seg_ids, features = compute_object_features(_padded_embeddings(), segmentation, verbose=False)

    assert seg_ids.tolist() == [1]
    # Feature layout is [area, per-channel mean], so the embedding means follow the area column.
    assert np.allclose(features[0, 1:], 1.0), f"padded region leaked into the object features: {features[0, 1:]}"


@pytest.mark.parametrize("target_hw", [(64, 64), (40, 57), (16, 16), (9, 9), (9, 40)])
def test_resize_to_grid_matches_skimage(target_hw):
    # Upsampling, no resizing, downsampling, and downsampling of a single axis.
    from skimage.transform import resize

    embeddings = np.random.default_rng(0).normal(size=(N_CHANNELS, EMBEDDING_SIZE, EMBEDDING_SIZE)).astype("float32")
    result = _resize_to_grid(embeddings, target_hw)
    expected = resize(embeddings.transpose(1, 2, 0), target_hw + (N_CHANNELS,), preserve_range=True)
    assert result.shape == expected.shape and result.dtype == np.float32

    # The cells within half an embedding pixel of the edge differ: torch repeats the edge pixel, skimage mirrors it.
    inner = tuple(slice(margin, -margin) for margin in (int(np.ceil(t / EMBEDDING_SIZE)) for t in target_hw))
    assert np.allclose(result[inner], expected[inner], atol=1e-5)


@pytest.mark.parametrize("shape, objects", [
    ((64, 64), [np.s_[8:20, 8:20], np.s_[30:40, 40:56]]),  # upsampling of the embedding, with torch
    ((8, 8), [np.s_[2:4, 2:4], np.s_[4:6, 3:6]]),  # downsampling of the embedding, with bioimage-cpp
])
def test_object_features_match_skimage_interpolation(shape, objects):
    # The objects stay off the 2 px edge, where torch repeats the edge pixel and skimage mirrors it.
    from skimage.transform import resize

    features = np.random.default_rng(0).normal(size=(1, N_CHANNELS, EMBEDDING_SIZE, EMBEDDING_SIZE))
    embeddings = {**_padded_embeddings(), "features": features.astype("float32"), "original_size": shape}
    segmentation = np.zeros(shape, dtype="uint32")
    for seg_id, bb in enumerate(objects, start=1):
        segmentation[bb] = seg_id

    _, object_features = compute_object_features(embeddings, segmentation, verbose=False)

    resized = resize(features[0].transpose(1, 2, 0), shape + (N_CHANNELS,), preserve_range=True)
    expected = [resized[segmentation == seg_id].mean(axis=0) for seg_id in range(1, len(objects) + 1)]
    assert np.allclose(object_features[:, 1:], expected, atol=1e-5)


class _TileGroup(dict):
    """A dict that replaces the zarr group of the tiled embeddings. It keeps the tiling in 'attrs'."""


class _Tile(np.ndarray):
    """An array that replaces the dataset of a tile. It keeps the size and the padding of the tile in 'attrs'."""

    def __array_finalize__(self, obj):
        self.attrs = getattr(obj, "attrs", None)


def _tiled_embeddings(shape, tile_shape, halo, n_slices=None):
    from micro_sam.v2.batched_inference import padded_tile

    tiling = Blocking([0, 0], list(shape), list(tile_shape))
    if n_slices is None:
        embedding = np.ones((1, N_CHANNELS, EMBEDDING_SIZE, EMBEDDING_SIZE), dtype="float32")
    else:  # The embeddings of a volume have a slice axis and SAM2 stores the shape of the volume with its z axis.
        embedding = np.ones((n_slices, 1, N_CHANNELS, EMBEDDING_SIZE, EMBEDDING_SIZE), dtype="float32")

    features = _TileGroup()
    for tile_id in range(tiling.number_of_blocks):
        # The embeddings of a tile come from the tile padded to its full size, as SAM2 computes them.
        outer, padding, _, _ = padded_tile(tiling, tile_shape, halo, tile_id)
        tile = embedding.copy().view(_Tile)
        size = [bb.stop - bb.start for bb in outer]
        tile.attrs = {"original_size": size, "padding": [list(axis) for axis in padding]}
        features[str(tile_id)] = tile
    shape = shape if n_slices is None else (n_slices, *shape)
    features.attrs = {"shape": shape, "tile_shape": tile_shape, "halo": halo}
    return {"features": features, "input_size": None, "original_size": None}


@pytest.mark.parametrize("mode", ["2d", "2d_tiled", "3d", "3d_tiled"])
def test_object_area_is_pixel_count(mode):
    # The objects are identical. The tiles overlap and are larger than the feature grid.
    shape = (600, 600)
    segmentation = np.zeros(shape, dtype="uint32")
    corners = range(6, shape[0] - 12, 24)
    for seg_id, (y, x) in enumerate(((y, x) for y in corners for x in corners), start=1):
        segmentation[y:y + 12, x:x + 12] = seg_id
    expected_size = 12 * 12

    if mode == "2d":
        embeddings = {**_padded_embeddings(), "original_size": shape}
    elif mode == "2d_tiled":
        embeddings = _tiled_embeddings(shape, tile_shape=(256, 256), halo=(32, 32))
    else:  # Each object spans both slices.
        segmentation = np.stack([segmentation, segmentation])
        if mode == "3d_tiled":
            embeddings = _tiled_embeddings(shape, tile_shape=(256, 256), halo=(32, 32), n_slices=2)
        else:
            features = np.ones((2, 1, N_CHANNELS, EMBEDDING_SIZE, EMBEDDING_SIZE), dtype="float32")
            embeddings = {"features": features, "input_size": 1024, "original_size": shape}
        expected_size *= 2
    seg_ids, features = compute_object_features(embeddings, segmentation, verbose=False)

    assert seg_ids.tolist() == list(range(1, segmentation.max() + 1))
    assert np.array_equal(features[:, 0], np.full(len(seg_ids), expected_size))


@pytest.mark.parametrize("shape,halo", [((1000, 1300), (32, 32)), ((1000, 1300), (0, 0)), ((520, 770), (64, 64))])
def test_tiled_pixel_features_cover_the_image(shape, halo):
    # Includes thin edge tiles (520 = 2 * 256 + 8) and tiling without overlap.
    embeddings = _tiled_embeddings(shape, tile_shape=(256, 256), halo=halo)
    features, grid_shape = compute_pixel_features(embeddings, shape, max_grid_size=128, verbose=False)
    assert features.shape == (grid_shape[0] * grid_shape[1], N_CHANNELS)
    assert np.allclose(features, 1.0), f"tiled features have gaps or wrong weights: {features.min()}, {features.max()}"


def test_tiled_pixel_features_blend_over_the_overlap():
    # Each tile has a different constant embedding: the features must change gradually across the
    # overlap of two tiles, without a jump at the tile border (issue #219).
    shape, tile_shape, halo = (256, 512), (256, 256), (64, 64)
    embeddings = _tiled_embeddings(shape, tile_shape=tile_shape, halo=halo)
    embeddings["features"]["1"] = embeddings["features"]["1"] * 2.0
    features, grid_shape = compute_pixel_features(embeddings, shape, max_grid_size=512, verbose=False)
    row = features.reshape(grid_shape + (N_CHANNELS,))[grid_shape[0] // 2, :, 0]

    assert np.isclose(row[0], 1.0) and np.isclose(row[-1], 2.0)
    assert np.all(np.diff(row) >= -1e-6), "the blended features must increase monotonically"
    # The transition spans the full overlap (2 * halo cells), so no step between neighbour cells is large.
    assert np.abs(np.diff(row)).max() < 2.0 / (2 * halo[1])


def test_project_prediction_to_image_is_smooth():
    # Class 5 on the left half of the grid and class 9 on the right half.
    grid_shape, image_shape = (4, 8), (40, 80)
    probabilities = np.zeros(grid_shape + (2,), dtype="float32")
    probabilities[:, :4, 0], probabilities[:, 4:, 1] = 1.0, 1.0
    classes = np.array([5, 9], dtype="uint8")

    prediction = project_prediction_to_image(probabilities.reshape(-1, 2), classes, grid_shape, image_shape)
    assert prediction.shape == image_shape and prediction.dtype == classes.dtype
    assert (prediction[:, :40] == 5).all() and (prediction[:, 40:] == 9).all()


def _interpolate_all_pixels(probabilities, classes, grid_shape, image_shape):
    probabilities = probabilities.reshape(grid_shape + (-1,))

    def interpolate(values, n_out, axis):
        n_in = values.shape[axis]
        coords = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        low = np.floor(coords).astype("int64")
        high = np.minimum(low + 1, n_in - 1)
        frac = np.expand_dims((coords - low).astype("float32"), tuple(range(axis + 1, 0)))
        return np.take(values, low, axis=axis) * (1 - frac) + np.take(values, high, axis=axis) * frac

    full = interpolate(interpolate(probabilities, image_shape[-2], axis=-3), image_shape[-1], axis=-2)
    return classes[full.argmax(axis=-1)]


@pytest.mark.parametrize("grid_shape,image_shape", [
    ((16, 24), (200, 301)), ((32, 32), (20, 27)), ((3, 16, 16), (3, 70, 64)), ((1, 5), (9, 40)),
])
@pytest.mark.parametrize("smooth", [True, False])
def test_project_prediction_to_image_matches_interpolation_of_all_pixels(grid_shape, image_shape, smooth):
    # The projection interpolates only at the class borders. The result must be the same as for the
    # interpolation of all pixels, for large class regions (smooth) and for noise.
    rng = np.random.default_rng(0)
    n_classes = 4
    probabilities = rng.random(grid_shape + (n_classes,)).astype("float32")
    if smooth:
        for axis in (-3, -2):
            probabilities = sum(np.roll(probabilities, shift, axis=axis) for shift in range(-3, 4))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    classes = np.array([3, 1, 7, 2], dtype="uint8")

    prediction = project_prediction_to_image(probabilities.reshape(-1, n_classes), classes, grid_shape, image_shape)
    expected = _interpolate_all_pixels(probabilities, classes, grid_shape, image_shape)
    assert np.array_equal(prediction, expected)


def test_project_prediction_to_image_3d():
    grid_shape, image_shape = (2, 4, 4), (2, 16, 16)
    probabilities = np.zeros(grid_shape + (2,), dtype="float32")
    probabilities[0, ..., 0], probabilities[1, ..., 1] = 1.0, 1.0
    prediction = project_prediction_to_image(probabilities.reshape(-1, 2), np.array([1, 2]), grid_shape, image_shape)
    assert prediction.shape == image_shape
    assert (prediction[0] == 1).all() and (prediction[1] == 2).all()


def test_tile_size_without_padding():
    """Tiles of SAM1 and of the other feature models have no 'padding' attribute, so they have no padding."""
    from types import SimpleNamespace
    from micro_sam.v2.util import tile_size

    size = tile_size(SimpleNamespace(attrs={"original_size": [48, 64]}))
    assert tuple(size) == (48, 64)
    assert size.padding == ((0, 0), (0, 0)) and size.padded == (48, 64)

    size = tile_size(SimpleNamespace(attrs={"original_size": [[48, 64]], "padding": [[0, 16], [8, 0]]}))
    assert tuple(size) == (48, 64) and size.padded == (64, 72)
