import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import h5py
import numpy as np
import pytest
import z5py
import zarr
import tifffile
import imageio.v3 as imageio

from micro_sam._io import (
    _storage_options, check_output, check_unique_input_names, get_image_shape, get_input_name, get_input_paths,
    get_label_name, get_output_path, is_container, is_remote, is_same_path, is_wsi, load_output, output_exists,
    resolve_container_key, resolve_selection, skip_existing_output, write_label_image, write_segmentation,
)
from micro_sam._test_util import write_ome_zarr
from micro_sam.util import load_aligned_data, load_image_data, load_input, load_timeseries

SHAPE = (32, 32)


def _data(seed, shape=SHAPE):
    return np.random.default_rng(seed).integers(0, 255, size=shape).astype("uint8")


@pytest.fixture
def raw():
    return _data(0)


@pytest.fixture
def labels():
    return _data(1)


# Image files and folders keep the behavior they had before containers were supported.


def test_image_files_and_folders(tmp_path, raw):
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(3):
        imageio.imwrite(folder / f"im{i}.tif", _data(i))
        imageio.imwrite(folder / f"im{i}.png", _data(i))

    path = str(folder / "im0.tif")
    np.testing.assert_array_equal(load_image_data(path), _data(0))
    assert get_image_shape(path) == SHAPE

    volume_path = str(tmp_path / "volume.tif")
    imageio.imwrite(volume_path, _data(0, (5,) + SHAPE))
    assert get_image_shape(volume_path) == load_image_data(volume_path).shape == (5,) + SHAPE

    stack = load_image_data(str(folder), key="*.tif")
    assert stack.shape == (3,) + SHAPE
    assert get_image_shape(str(folder), key="*.tif") == (3,) + SHAPE
    assert not is_container(str(folder))

    assert get_input_paths(path) == [path]
    assert get_input_paths(str(folder), "*.png") == [str(folder / f"im{i}.png") for i in range(3)]
    assert len(get_input_paths(str(folder))) == 6

    h5_path = str(tmp_path / "data.h5")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("raw", data=raw)
    np.testing.assert_array_equal(load_image_data(h5_path, key="raw"), raw)


# zarr and n5 files.


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_zarr(tmp_path, raw, labels, zarr_format):
    path = str(tmp_path / "single.zarr")
    zarr.open_group(path, mode="w", zarr_format=zarr_format).create_group("a").create_array("b", data=raw)
    assert is_container(path)
    assert resolve_container_key(path) == "a/b"
    np.testing.assert_array_equal(load_image_data(path), raw)
    np.testing.assert_array_equal(load_image_data(path, key="a"), raw)
    assert isinstance(load_image_data(path, lazy_loading=True), zarr.Array)

    # A path to the array itself, and a zarr folder without a container extension.
    np.testing.assert_array_equal(load_image_data(os.path.join(path, "a", "b")), raw)
    path = str(tmp_path / "no_extension")
    zarr.open_group(path, mode="w", zarr_format=zarr_format).create_array("raw", data=raw)
    assert is_container(path)
    np.testing.assert_array_equal(load_image_data(path), raw)

    path = str(tmp_path / "multiple.zarr")
    group = zarr.open_group(path, mode="w", zarr_format=zarr_format)
    group.create_array("raw", data=raw)
    group.create_array("labels", data=labels)
    with pytest.raises(ValueError, match="2 arrays"):
        load_image_data(path)
    with pytest.raises(ValueError, match="2 arrays"):
        load_image_data(path, is_segmentation=True)
    np.testing.assert_array_equal(load_image_data(path, key="labels"), labels)
    with pytest.raises(KeyError):
        load_image_data(path, key="missing")


def test_n5(tmp_path, raw, labels):
    path = str(tmp_path / "single.n5")
    with z5py.File(path, "w") as f:
        f.create_group("a").create_dataset("raw", data=raw, chunks=SHAPE)
    assert is_container(path)
    np.testing.assert_array_equal(load_image_data(path), raw)
    assert get_image_shape(path) == SHAPE

    path = str(tmp_path / "multiple.n5")
    with z5py.File(path, "w") as f:
        f.create_dataset("raw", data=raw, chunks=SHAPE)
        f.create_dataset("labels", data=labels, chunks=SHAPE)
    with pytest.raises(ValueError, match="2 arrays"):
        load_image_data(path)
    np.testing.assert_array_equal(load_image_data(path, key="labels"), labels)


# ome-zarr files.


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ome_zarr(tmp_path, raw, labels, version):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, raw, labels, version=version, n_scales=2)
    low_res = "s1" if version == "0.5" else "1"

    np.testing.assert_array_equal(load_image_data(path), raw)
    np.testing.assert_array_equal(load_image_data(path, is_segmentation=True), labels)
    np.testing.assert_array_equal(load_image_data(path, key="labels/cells"), labels)
    np.testing.assert_array_equal(load_image_data(path, key="labels"), labels)
    np.testing.assert_array_equal(load_image_data(path, key=low_res), raw[::2, ::2])
    assert get_image_shape(path) == SHAPE

    path = str(tmp_path / "two_labels.ome.zarr")
    write_ome_zarr(path, raw, labels, version=version, label_names=("cells", "nuclei"))
    with pytest.raises(ValueError, match="2 label images"):
        load_image_data(path, is_segmentation=True)
    np.testing.assert_array_equal(load_image_data(path, key="labels/nuclei"), labels)
    np.testing.assert_array_equal(load_image_data(path), raw)

    # Without a 'labels' group, the image is the segmentation.
    path = str(tmp_path / "no_labels.ome.zarr")
    write_ome_zarr(path, labels, version=version, n_scales=2)
    np.testing.assert_array_equal(load_image_data(path, is_segmentation=True), labels)


def test_ome_zarr_collection(tmp_path, raw):
    # A bioformats2raw layout has no image at the root, only one image per series.
    path = str(tmp_path / "collection.ome.zarr")
    root = zarr.open_group(path, mode="w")
    root.attrs["ome"] = {"version": "0.5", "bioformats2raw.layout": 3}
    for series in ("0", "1"):
        write_ome_zarr(os.path.join(path, series), raw)

    with pytest.raises(ValueError, match="without an image.*2 image"):
        load_image_data(path)
    np.testing.assert_array_equal(load_image_data(path, key="1"), raw)


def test_ome_zarr_key_rules(tmp_path, raw):
    path = str(tmp_path / "collection.ome.zarr")
    root = zarr.open_group(path, mode="w")
    root.attrs["ome"] = {"version": "0.5", "bioformats2raw.layout": 3}
    for series, name in (("0", "overview"), ("1", "embryo"), ("2", "embryo")):
        write_ome_zarr(os.path.join(path, series), raw + int(series), n_scales=2, name=name)

    # A key is the path or the unique name of an image, or the full path of an array.
    assert resolve_container_key(path, "1") == "1/s0"
    assert resolve_container_key(path, "overview") == "0/s0"
    assert resolve_container_key(path, "1/s1") == "1/s1"
    with pytest.raises(KeyError, match="name of 2 images"):
        resolve_container_key(path, "embryo")
    with pytest.raises(KeyError, match="not a path and not the name"):
        resolve_container_key(path, "larva")

    # The scale level is an index. It is not valid together with the full path of an array.
    assert resolve_container_key(path, "overview", scale=1) == "0/s1"
    np.testing.assert_array_equal(load_image_data(path, key="1", selection={"s": 1}), (raw + 1)[::2, ::2])
    with pytest.raises(ValueError, match="must be in the range 0 to 1"):
        load_image_data(path, key="1", selection={"s": 2})
    with pytest.raises(ValueError, match="full path of an array"):
        load_image_data(path, key="1/s1", selection={"s": 1})


def test_selection(tmp_path):
    path = str(tmp_path / "image.ome.zarr")
    raw = _data(0, shape=(3, 2, 6, 32, 32))
    write_ome_zarr(path, raw, n_scales=2, axes="tczyx")

    selection = {"t": 1, "c": 0, "z": slice(1, 5), "y": slice(8, None), "x": slice(-16, -4)}
    np.testing.assert_array_equal(load_image_data(path, selection=selection), raw[1, 0, 1:5, 8:, -16:-4])
    # The channel axis is moved to the last position.
    channels = load_image_data(path, selection={"t": 0, "c": [1, 0], "z": 2})
    np.testing.assert_array_equal(channels, np.moveaxis(raw[0, [1, 0], 2], 0, -1))
    low_res = load_image_data(path, selection={"s": 1, "t": -1, "c": 1, "y": slice(0, 8)})
    np.testing.assert_array_equal(low_res, raw[2, 1, ::2, ::2, ::2][:, :8])

    # The axes of the image give the dimensionality.
    image, ndim, is_rgb, resolved = load_input(path, selection={"t": 0, "c": [0, 1], "z": 3})
    assert (image.shape, ndim, is_rgb) == ((32, 32, 3), 2, True)
    assert resolved.to_json() == {"s": 0, "t": 0, "c": [0, 1], "z": 3, "y": "0:32", "x": "0:32"}
    assert load_input(path, selection={"t": 0, "c": 0})[:3] == (pytest.approx(raw[0, 0]), 3, False)
    with pytest.raises(ValueError, match="3 time points"):
        load_input(path, selection={"c": 0})

    timeseries = load_timeseries(path, selection={"t": slice(1, 3), "c": 1, "z": 4})
    np.testing.assert_array_equal(timeseries, raw[1:3, 1, 4])
    with pytest.raises(ValueError, match="one time point"):
        load_timeseries(path, selection={"t": 0, "c": 1, "z": 4})
    with pytest.raises(ValueError, match="Expected a .T, Y, X. timeseries"):
        load_timeseries(path, selection={"c": 1})

    for invalid, message in [
        ({"q": 0}, "has the axes"), ({"t": 3}, "out of bounds"), ({"z": slice(4, 9)}, "out of bounds"),
        ({"z": slice(0, 6, 2)}, "step"), ({"z": [0, 1]}, "only valid for the channel axis"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_image_data(path, selection=invalid)
    # A selection needs the axis names of an ome-zarr image.
    imageio.imwrite(tmp_path / "image.tif", raw[0, 0, 0])
    for input_ in (str(tmp_path / "image.tif"), raw):
        with pytest.raises(ValueError, match="needs the axis names"):
            load_input(input_, selection={"y": slice(0, 8)})


@pytest.mark.parametrize("axes", ["cyx", "zyx"])
def test_tracking_needs_a_time_axis_in_ome_zarr(tmp_path, axes):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, (3, *SHAPE)), axes=axes)
    with pytest.raises(ValueError, match="time axis"):
        load_timeseries(path)


def test_stored_single_slice_volume(tmp_path, labels):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, (1, *SHAPE)), axes="zyx")
    write_segmentation(path, labels[None], "cells", selection=resolve_selection(path))
    np.testing.assert_array_equal(load_output(path, "cells", resolve_selection(path)), labels[None])
    plane = resolve_selection(path, selection={"z": slice(0, 1)})
    np.testing.assert_array_equal(load_output(path, "cells", plane), labels)
    np.testing.assert_array_equal(load_output(path, "cells", plane, ndim=3), labels[None])


def test_aligned_labels_can_omit_singleton_axes(tmp_path, labels):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, (2, 2, 1, *SHAPE)), axes="tczyx")
    selection = resolve_selection(path, selection={"t": 1, "c": 0})
    write_segmentation(path, labels, "cells", selection=selection)
    np.testing.assert_array_equal(load_aligned_data(path, "labels/cells", selection), labels)

    other = str(tmp_path / "other.ome.zarr")
    write_ome_zarr(other, labels)
    with pytest.raises(ValueError, match="has the axes"):
        load_aligned_data(other, None, selection)


def test_aligned_data_has_the_scale_level_of_the_image(tmp_path, raw, labels):
    path, low_res_path = str(tmp_path / "image.ome.zarr"), str(tmp_path / "low_res.ome.zarr")
    write_ome_zarr(path, raw, labels, n_scales=2)
    write_ome_zarr(low_res_path, labels[::2, ::2])
    crop = {"y": slice(0, 8), "x": slice(4, 12)}
    expected = labels[::2, ::2][:8, 4:12]

    # The scale level is given by the selection or by the key of the image.
    for key, selection in ((None, {"s": 1, **crop}), ("s1", crop)):
        resolved = load_input(path, key, selection)[-1]
        np.testing.assert_array_equal(load_aligned_data(path, "labels/cells", resolved), expected)
        np.testing.assert_array_equal(load_aligned_data(path, None, resolved, is_segmentation=True), expected)
    # The data can have its own key for the scale level, or only the resolution of the image.
    np.testing.assert_array_equal(load_aligned_data(path, "labels/cells/s1", resolved), expected)
    np.testing.assert_array_equal(load_aligned_data(low_res_path, None, resolved), expected)


def test_ome_zarr_invalid_metadata(tmp_path, raw):
    path = str(tmp_path / "invalid.ome.zarr")
    root = zarr.open_group(path, mode="w")
    root.create_array("0", data=raw)
    root.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": [{"name": "y", "type": "space"}], "datasets": []}]}
    with pytest.raises(ValueError, match="invalid ome-zarr metadata"):
        load_image_data(path)


# Whole slide images.


def _write_pyramid(path, image, n_levels, overview=None):
    with tifffile.TiffWriter(path) as f:
        if overview is not None:
            f.write(overview, photometric="rgb")
        f.write(image, subifds=n_levels - 1, tile=(16, 16), photometric="rgb")
        for level in range(1, n_levels):
            f.write(image[::2 ** level, ::2 ** level], subfiletype=1, tile=(16, 16), photometric="rgb")


def test_whole_slide_image(tmp_path):
    image = _data(0, shape=(64, 96, 3))
    path = str(tmp_path / "slide.svs")
    _write_pyramid(path, image, n_levels=3)
    assert is_wsi(path) and is_wsi(str(tmp_path / "SLIDE.NDPI"))
    assert not is_container(path) and not is_wsi("https://data.org/slide.svs")

    np.testing.assert_array_equal(load_image_data(path), image)
    np.testing.assert_array_equal(load_image_data(path, key="2"), image[::4, ::4])
    assert get_image_shape(path) == image.shape
    assert get_image_shape(path, key="1") == (32, 48, 3)
    lazy = load_image_data(path, key="1", lazy_loading=True)
    assert isinstance(lazy, zarr.Array)
    np.testing.assert_array_equal(lazy[:8, :8], image[::2, ::2][:8, :8])
    with pytest.raises(KeyError, match="'0', '1', '2'"):
        load_image_data(path, key="3")

    assert get_input_paths(str(tmp_path), "*.svs") == [path]
    assert get_input_name(path) == "slide"

    # The main image is the largest image in the file, also after a smaller overview image.
    path = str(tmp_path / "overview.scn")
    _write_pyramid(path, image, n_levels=2, overview=image[::4, ::4])
    np.testing.assert_array_equal(load_image_data(path), image)
    np.testing.assert_array_equal(load_image_data(path, key="1"), image[::2, ::2])

    # A slide without a pyramid has only the level '0'.
    path = str(tmp_path / "flat.svs")
    _write_pyramid(path, image, n_levels=1)
    np.testing.assert_array_equal(load_image_data(path), image)
    with pytest.raises(KeyError, match="'0'"):
        load_image_data(path, key="1")

    # Only RGB slides are supported.
    path = str(tmp_path / "rgba.svs")
    tifffile.imwrite(path, _data(0, shape=(64, 96, 4)), photometric="rgb", extrasamples=["unassalpha"])
    with pytest.warns(UserWarning, match="Only RGB whole slide images"):
        load_image_data(path)


@pytest.mark.parametrize("lazy_loading", [False, True])
def test_whole_slide_image_ycbcr(tmp_path, lazy_loading):
    # The tile is not decoded, so its content does not matter.
    path = str(tmp_path / "ycbcr.svs")
    with tifffile.TiffWriter(path) as f:
        f.write(
            iter([b"tile"]), shape=(16, 16, 3), dtype="uint8", tile=(16, 16), photometric="rgb", compression=33003
        )
    with pytest.raises(ValueError, match="YCbCr"):
        load_image_data(path, lazy_loading=lazy_loading)


# Input paths and names.


def test_input_paths_and_names(tmp_path, raw):
    folder = tmp_path / "inputs"
    folder.mkdir()
    write_ome_zarr(str(folder / "b.ome.zarr"), raw)
    zarr.open_group(str(folder / "a.zarr"), mode="w").create_array("raw", data=raw)
    imageio.imwrite(folder / "c.tif", raw)
    (folder / "not_a_container").mkdir()

    # Without a pattern, a folder gives its files, but not its containers.
    assert get_input_paths(str(folder)) == [str(folder / "c.tif")]
    assert get_input_paths(str(folder), "*") == [str(folder / name) for name in ("a.zarr", "b.ome.zarr", "c.tif")]
    assert get_input_paths(str(folder), "*.zarr") == [str(folder / name) for name in ("a.zarr", "b.ome.zarr")]
    container = str(folder / "b.ome.zarr")
    assert get_input_paths(container, "*.tif") == [container]
    assert get_input_paths([container, str(folder / "c.tif")]) == [container, str(folder / "c.tif")]

    assert get_input_name(container) == "b"
    assert get_input_name(container + "/") == "b"
    assert get_input_name(str(folder / "a.zarr")) == "a"
    assert get_input_name("data/image.n5") == "image"
    assert get_input_name("data/image.tif") == "image"
    assert get_input_name("data/image.ome.tif") == "image.ome"

    check_unique_input_names(["data/a.tif", "data/b.tif", "other/c.ome.zarr"])
    with pytest.raises(ValueError, match="same name"):
        check_unique_input_names(["data/a.tif", "data/b.tif", "data/a.ome.zarr"])


# Outputs.


def _ome_attrs(path, key=""):
    group = zarr.open_group(path, mode="r")
    attrs = dict((group[key] if key else group).attrs)
    return attrs.get("ome", attrs)


def test_output_path():
    assert get_output_path("out") == "out.tif"
    assert get_output_path("out.tif") == "out.tif"
    assert get_output_path("out.png") == "out.png"
    assert get_output_path("out.ome.zarr") == "out.ome.zarr"


@pytest.mark.parametrize("write", [write_segmentation, write_label_image])
@pytest.mark.parametrize("shape", [SHAPE, (2,) + SHAPE, (3,) + SHAPE, (4,) + SHAPE, (5,) + SHAPE])
def test_write_tif_with_one_page_per_slice(tmp_path, write, shape):
    path = str(tmp_path / "segmentation.tif")
    segmentation = _data(0, shape).astype("uint32")
    write(path, segmentation)

    with tifffile.TiffFile(path) as f:
        assert len(f.pages) == (1 if len(shape) == 2 else shape[0])
        assert all(page.shape == SHAPE and page.photometric.name == "MINISBLACK" for page in f.pages)
    np.testing.assert_array_equal(load_image_data(path), segmentation)


def test_write_new_ome_zarr(tmp_path, labels):
    # A new file stores the segmentation as the root image, marked as a label image.
    path = str(tmp_path / "new" / "out.ome.zarr")
    write_segmentation(path, labels, label_name="cells")

    assert zarr.open_group(path, mode="r").metadata.zarr_format == 3
    attrs = _ome_attrs(path)
    assert attrs["version"] == "0.5"
    assert attrs["image-label"] == {"version": "0.5"}
    multiscale = attrs["multiscales"][0]
    assert multiscale["name"] == "cells"
    assert [axis["name"] for axis in multiscale["axes"]] == ["y", "x"]
    assert [dataset["path"] for dataset in multiscale["datasets"]] == ["s0"]
    np.testing.assert_array_equal(load_image_data(path), labels)
    np.testing.assert_array_equal(load_image_data(path, is_segmentation=True), labels)
    np.testing.assert_array_equal(load_output(path, "cells"), labels)


def _attrs(path, key=""):
    group = zarr.open_group(path, mode="r")
    return dict((group[key] if key else group).attrs)


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_write_provenance(tmp_path, raw, labels, version):
    from micro_sam._provenance import CONVENTION, make_step

    steps = [make_step("Segment", "Segmentation", "micro_sam.test", {"tile_shape": (16, 16)}, [])]

    # In an image, the label image holds the steps beside the ome-zarr metadata.
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, raw, version=version)
    write_segmentation(path, labels, label_name="result", provenance=steps)
    attrs = _attrs(path, "labels/result")
    assert attrs["provenance:steps"] == steps
    assert attrs["zarr_conventions"] == [CONVENTION]
    assert _ome_attrs(path, "labels/result")["multiscales"][0]["name"] == "result"
    assert "provenance:steps" not in _attrs(path)

    # A result that replaces another result does not keep the steps of this result.
    write_segmentation(path, labels, label_name="result", overwrite=True)
    assert "provenance:steps" not in _attrs(path, "labels/result")

    path = str(tmp_path / "new.ome.zarr")
    write_segmentation(path, labels, provenance=steps)
    assert _attrs(path)["provenance:steps"] == steps
    write_segmentation(path, labels, overwrite=True)
    attrs = _attrs(path)
    assert "provenance:steps" not in attrs and "zarr_conventions" not in attrs
    assert _ome_attrs(path)["multiscales"][0]["name"] == "segmentation"

    # An image file does not store the steps.
    write_segmentation(str(tmp_path / "out.tif"), labels, provenance=steps)


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_write_into_ome_zarr_image(tmp_path, raw, labels, version):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, raw, labels, version=version, n_scales=2)
    scale_keys = ["s0", "s1"] if version == "0.5" else ["0", "1"]
    segmentation = labels.astype("uint32") + 1
    write_segmentation(path, segmentation, label_name="result")

    assert zarr.open_group(path, mode="r").metadata.zarr_format == (3 if version == "0.5" else 2)
    assert _ome_attrs(path, "labels")["labels"] == ["cells", "result"]
    attrs = _ome_attrs(path, "labels/result")
    assert attrs["image-label"] == {"version": version, "source": {"image": "../../"}}

    # The label image has the scale levels of the image, with the same scales.
    datasets = attrs["multiscales"][0]["datasets"]
    assert [dataset["path"] for dataset in datasets] == scale_keys
    assert datasets[1]["coordinateTransformations"] == [{"type": "scale", "scale": [2.0, 2.0]}]
    group = zarr.open_group(path, mode="r")
    np.testing.assert_array_equal(group[f"labels/result/{scale_keys[0]}"][:], segmentation)
    np.testing.assert_array_equal(group[f"labels/result/{scale_keys[1]}"][:], segmentation[::2, ::2])

    np.testing.assert_array_equal(load_image_data(path, key="labels/cells"), labels)
    np.testing.assert_array_equal(load_image_data(path, key="labels/result"), segmentation)
    np.testing.assert_array_equal(load_image_data(path), raw)


def test_write_into_ome_zarr_image_from_lower_level(tmp_path, raw, labels):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, raw, n_scales=2)
    segmentation = labels[::2, ::2].astype("uint32")
    write_segmentation(path, segmentation, label_name="result")

    group = zarr.open_group(path, mode="r")
    np.testing.assert_array_equal(group["labels/result/s1"][:], segmentation)
    # Each pixel is repeated, so the upsampled level is not shifted against the image.
    np.testing.assert_array_equal(group["labels/result/s0"][:], segmentation.repeat(2, axis=0).repeat(2, axis=1))

    with pytest.raises(ValueError, match="shapes"):
        write_segmentation(path, labels[:10], label_name="other")


def test_write_into_ome_zarr_image_keeps_the_shards(tmp_path):
    path = str(tmp_path / "image.ome.zarr")
    root = zarr.open_group(path, mode="w")
    datasets = []
    # The last level is smaller than a chunk of the image.
    for level, shape in enumerate([(64, 64), (32, 32), (8, 8)]):
        root.create_array(f"s{level}", shape=shape, chunks=(16, 16), shards=(32, 32), dtype="uint8")
        scale = [{"type": "scale", "scale": [64 / shape[0]] * 2}]
        datasets.append({"path": f"s{level}", "coordinateTransformations": scale})
    axes = [{"name": name, "type": "space"} for name in "yx"]
    root.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": axes, "datasets": datasets}]}

    segmentation = _data(2, (64, 64)).astype("uint32")
    write_segmentation(path, segmentation, label_name="cells", num_workers=4)
    group = zarr.open_group(path, mode="r")["labels/cells"]
    assert (group["s0"].chunks, group["s0"].shards) == ((16, 16), (32, 32))
    assert (group["s1"].chunks, group["s1"].shards) == ((16, 16), (32, 32))
    assert (group["s2"].chunks, group["s2"].shards) == ((8, 8), (16, 16))
    np.testing.assert_array_equal(group["s0"][:], segmentation)
    np.testing.assert_array_equal(group["s1"][:], segmentation[::2, ::2])
    np.testing.assert_array_equal(group["s2"][:], segmentation[::8, ::8])


def test_write_into_ome_zarr_image_drops_the_channel_axis(tmp_path, labels):
    path = str(tmp_path / "image.ome.zarr")
    root = zarr.open_group(path, mode="w")
    root.create_array("0", data=np.zeros((3,) + SHAPE, dtype="uint8"))
    axes = [{"name": "c", "type": "channel"}] + [{"name": name, "type": "space", "unit": "micrometer"} for name in "yx"]
    transforms = [{"type": "scale", "scale": [1.0, 0.5, 0.25]}, {"type": "translation", "translation": [0, 1, 2]}]
    datasets = [{"path": "0", "coordinateTransformations": transforms}]
    root.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": axes, "datasets": datasets}]}

    write_segmentation(path, labels, label_name="cells")
    multiscale = _ome_attrs(path, "labels/cells")["multiscales"][0]
    assert multiscale["axes"] == axes[1:]
    assert multiscale["datasets"][0]["coordinateTransformations"] == [
        {"type": "scale", "scale": [0.5, 0.25]}, {"type": "translation", "translation": [1.0, 2.0]}
    ]
    np.testing.assert_array_equal(load_image_data(path, is_segmentation=True), labels)


def test_invalid_ome_zarr_outputs(tmp_path, raw, labels):
    path = str(tmp_path / "plain.ome.zarr")
    zarr.open_group(path, mode="w").create_array("raw", data=raw)
    with pytest.raises(ValueError, match="does not contain an ome-zarr image"):
        skip_existing_output(path, "cells", overwrite=False)

    path = str(tmp_path / "collection.ome.zarr")
    root = zarr.open_group(path, mode="w")
    root.attrs["ome"] = {"version": "0.5", "bioformats2raw.layout": 3}
    write_ome_zarr(os.path.join(path, "0"), raw)
    with pytest.raises(ValueError, match="does not contain an ome-zarr image"):
        write_segmentation(path, labels, label_name="cells")

    # A root label image only takes a result with its own name.
    path = str(tmp_path / "out.ome.zarr")
    write_segmentation(path, labels, label_name="cells")
    with pytest.raises(ValueError, match="root image is the label image 'cells'"):
        skip_existing_output(path, "nuclei", overwrite=False)


@pytest.mark.parametrize("nested", [False, True])
def test_unmarked_zarr_data_is_preserved(tmp_path, raw, labels, nested):
    path = str(tmp_path / "data.ome.zarr")
    if nested:
        write_ome_zarr(path, raw)
        group = zarr.open_group(path, mode="a").create_group("labels/cells")
    else:
        group = zarr.open_group(path, mode="w")
    group.attrs["sample"] = "original"
    group.create_array("s0", data=raw)
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="Cannot"):
            write_segmentation(path, labels, "cells", overwrite=overwrite)
    stored = zarr.open_group(path, mode="r")
    stored = stored["labels/cells"] if nested else stored
    assert stored.attrs["sample"] == "original"
    np.testing.assert_array_equal(stored["s0"][:], raw)


@pytest.mark.parametrize("output", ["out.ome.zarr", "image.ome.zarr"])
def test_incomplete_ome_zarr_output_is_replaced(tmp_path, raw, labels, output, monkeypatch):
    path = str(tmp_path / output)
    if output == "image.ome.zarr":
        write_ome_zarr(path, raw, n_scales=2)
    write_segmentation(path, labels, label_name="cells")

    # A write that fails before its metadata is written leaves a label image without metadata.
    def fail(*args, **kwargs):
        raise RuntimeError("The write failed.")

    with monkeypatch.context() as context:
        context.setattr("clearscale.OmeZarrGroup.from_single", fail)
        with pytest.raises(RuntimeError, match="The write failed."):
            write_segmentation(path, labels + 1, label_name="cells", overwrite=True)

    # The incomplete result is not stored, and the next write replaces it without 'overwrite'.
    assert not skip_existing_output(path, "cells", overwrite=False)
    write_segmentation(path, labels + 2, label_name="cells")
    assert skip_existing_output(path, "cells", overwrite=False)
    np.testing.assert_array_equal(load_output(path, "cells"), labels + 2)


@pytest.mark.parametrize("output", ["out.ome.zarr", "image.ome.zarr"])
def test_ome_zarr_output_rejects_a_time_axis(tmp_path, raw, labels, output):
    path = str(tmp_path / output)
    if output == "image.ome.zarr":
        write_ome_zarr(path, raw)
    write_segmentation(path, labels, label_name="cells")

    # The check runs before the stored result is replaced.
    with pytest.raises(ValueError, match="only 2d and 3d segmentations"):
        write_segmentation(path, np.zeros((2, 2) + SHAPE, dtype="uint32"), label_name="cells", overwrite=True)
    np.testing.assert_array_equal(load_output(path, "cells"), labels)


def test_label_name(tmp_path, raw):
    path = str(tmp_path / "my image.ome.zarr")
    write_ome_zarr(path, raw)
    assert get_label_name(path) == "my_image_segmentation"

    root = zarr.open_group(path, mode="a")
    ome = root.attrs["ome"]
    root.attrs["ome"] = {**ome, "multiscales": [{**ome["multiscales"][0], "name": "nuclei"}]}
    assert get_label_name(path) == "nuclei_segmentation"
    # The suffix keeps the default names of different results apart.
    assert get_label_name(path, suffix="pixel_classification") == "nuclei_pixel_classification"

    assert get_label_name(str(tmp_path / "a (1).tif")) == "a_1_segmentation"
    assert get_label_name(raw) == "segmentation"
    assert get_label_name(raw, suffix="object_classification") == "object_classification"
    assert get_label_name(path, label_name="cells", suffix="pixel_classification") == "cells"
    with pytest.raises(ValueError):
        get_label_name(path, label_name="a/b")


def test_load_output_at_the_scale_level_of_the_input(tmp_path, raw, labels):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, raw, n_scales=2)
    segmentation = labels[::2, ::2].astype("uint32")
    write_segmentation(path, segmentation, label_name="cells")

    # The result of a lower scale level of the same file has the shape of this level.
    np.testing.assert_array_equal(load_output(path, "cells", resolve_selection(path, "s1")), segmentation)
    np.testing.assert_array_equal(load_output(path, "cells", resolve_selection(path, None, {"s": 1})), segmentation)
    assert load_output(path, "cells", resolve_selection(path)).shape == SHAPE
    # Any other input gives the highest resolution.
    assert load_output(path, "cells").shape == SHAPE
    assert load_output(path, "cells", resolve_selection(raw)).shape == SHAPE
    other = str(tmp_path / "other.ome.zarr")
    write_ome_zarr(other, raw, n_scales=2)
    assert load_output(path, "cells", resolve_selection(other, "s1")).shape == SHAPE


@pytest.mark.parametrize("output", ["out.tif", "out.ome.zarr", "image.ome.zarr"])
def test_skip_and_overwrite_output(tmp_path, raw, labels, output, capsys):
    path = str(tmp_path / output)
    if output == "image.ome.zarr":
        write_ome_zarr(path, raw, n_scales=2)
    assert not skip_existing_output(path, "cells", overwrite=False)
    write_segmentation(path, labels, label_name="cells")

    assert skip_existing_output(path, "cells", overwrite=False)
    assert "already stored" in capsys.readouterr().out
    assert not skip_existing_output(path, "cells", overwrite=True)
    if output == "image.ome.zarr":
        assert not skip_existing_output(path, "nuclei", overwrite=False)

    with pytest.raises(FileExistsError):
        write_segmentation(path, labels, label_name="cells")
    write_segmentation(path, labels + 1, label_name="cells", overwrite=True)
    np.testing.assert_array_equal(load_output(path, "cells"), labels + 1)
    if output == "image.ome.zarr":
        assert _ome_attrs(path, "labels")["labels"] == ["cells"]
        np.testing.assert_array_equal(load_image_data(path, key="labels/cells/s1"), (labels + 1)[::2, ::2])


# The results of selections.


def test_write_selections_into_ome_zarr_image(tmp_path, capsys):
    path = str(tmp_path / "image.ome.zarr")
    raw = _data(0, shape=(3, 2, 6, 32, 32))
    write_ome_zarr(path, raw, n_scales=2, axes="tczyx")
    segmentation = np.random.default_rng(1).integers(0, 5, size=(4, 16, 32)).astype("uint32")
    segmentation[0, 0, 0] = 4

    def resolve(**selection):
        return resolve_selection(path, None, {"c": 0, **selection})

    first = resolve(t=1, z=slice(1, 5), y=slice(8, 24))
    assert not skip_existing_output(path, "cells", False, first)
    assert write_segmentation(path, segmentation, "cells", selection=first, unique_ids=True, provenance=[{}]) == 0

    # The label image has the time axis of the image. The selected part is stored at all scale levels.
    group = zarr.open_group(path, mode="r")["labels/cells"]
    expected = np.zeros((3, 6, 32, 32), dtype="uint32")
    expected[1, 1:5, 8:24] = segmentation
    np.testing.assert_array_equal(group["s0"][:], expected)
    np.testing.assert_array_equal(group["s1"][:], expected[:, ::2, ::2, ::2])
    region = {"t": [1, 2], "z": [1, 5], "y": [8, 24], "x": [0, 32]}
    assert group.attrs["micro_sam:regions"] == [{"scale": "s0", "region": region, "channels": [0]}]
    np.testing.assert_array_equal(load_output(path, "cells", first), segmentation)

    # Only a selection inside of a stored part at the same scale level is stored.
    assert skip_existing_output(path, "cells", False, first)
    assert skip_existing_output(path, "cells", False, resolve(t=1, z=2, y=slice(10, 20), x=slice(4, 8)))
    for selection in (
        resolve(t=0, z=slice(1, 5), y=slice(8, 24)), resolve(t=1, z=slice(0, 5), y=slice(8, 24)),
        resolve(s=1, t=1, z=slice(1, 2), y=slice(4, 12)), resolve(t=1),
    ):
        assert not skip_existing_output(path, "cells", False, selection)
    with pytest.raises(FileExistsError):
        write_segmentation(path, segmentation, "cells", selection=first)

    # The result of another time point is added. Its ids come after the stored ids.
    second = resolve(t=2, z=slice(1, 5), y=slice(8, 24))
    assert write_segmentation(path, segmentation, "cells", selection=second, unique_ids=True, provenance=[{}]) == 4
    group = zarr.open_group(path, mode="r")["labels/cells"]
    expected[2, 1:5, 8:24] = np.where(segmentation > 0, segmentation + 4, 0)
    np.testing.assert_array_equal(group["s0"][:], expected)
    assert len(group.attrs["micro_sam:regions"]) == 2 and group.attrs["micro_sam:max_id"] == 8
    assert len(group.attrs["provenance:steps"]) == 2

    # A 2d result of a lower scale level.
    plane = resolve(s=1, t=0, z=0)
    write_segmentation(path, segmentation[0, :, :16], "cells", selection=plane)
    group = zarr.open_group(path, mode="r")["labels/cells"]
    np.testing.assert_array_equal(group["s1"][0, 0], segmentation[0, :, :16])
    np.testing.assert_array_equal(group["s0"][0, :2], np.broadcast_to(
        np.repeat(np.repeat(segmentation[0, :, :16], 2, axis=0), 2, axis=1), (2, 32, 32)
    ))
    np.testing.assert_array_equal(group["s0"][1:], expected[1:])

    # The result of the full image replaces the label image.
    full = resolve_selection(path, None, {"t": 0, "c": 0})
    capsys.readouterr()
    assert not skip_existing_output(path, "nuclei", False, full)
    write_segmentation(path, expected[0], "nuclei", selection=full)
    write_segmentation(path, expected[0] + 1, "nuclei", selection=resolve(t=0), overwrite=True)
    group = zarr.open_group(path, mode="r")["labels/nuclei"]
    np.testing.assert_array_equal(group["s0"][0], expected[0] + 1)


@pytest.mark.parametrize("in_place", [True, False])
def test_stored_selection_checks_channel_order(tmp_path, labels, in_place):
    path = str(tmp_path / "image.ome.zarr")
    output = path if in_place else str(tmp_path / "result.ome.zarr")
    write_ome_zarr(path, _data(0, (3, *SHAPE)), axes="cyx", n_scales=2)
    first = resolve_selection(path, selection={"c": [0, 1]})
    other = resolve_selection(path, selection={"c": [1, 0]})
    write_segmentation(output, labels, "cells", selection=first)
    assert output_exists(output, "cells", resolve_selection(path, selection={"c": slice(0, 2)}))
    with pytest.raises(ValueError, match="channels|another selection"):
        skip_existing_output(output, "cells", False, other)
    write_segmentation(output, labels + 1, "cells", selection=other, overwrite=True)
    assert output_exists(output, "cells", other)
    np.testing.assert_array_equal(load_output(output, "cells", other), labels + 1)


@pytest.mark.parametrize("scale", [0, 1])
def test_overlapping_channel_selections_require_overwrite(tmp_path, labels, scale):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, (2, *SHAPE)), axes="cyx", n_scales=2)
    first = resolve_selection(path, selection={"c": 0, "y": slice(0, 16)})
    write_segmentation(path, labels[:16], "cells", selection=first)
    step = 2 ** scale
    separate = resolve_selection(path, selection={"s": scale, "c": 1, "y": slice(16 // step, None)})
    assert not output_exists(path, "cells", separate)
    overlap = resolve_selection(path, selection={"s": scale, "c": 1, "y": slice(8 // step, None)})
    data = labels[8::step, ::step]
    with pytest.raises(ValueError, match="channels"):
        write_segmentation(path, data, "cells", selection=overlap)
    np.testing.assert_array_equal(load_output(path, "cells", first), labels[:16])
    write_segmentation(path, data, "cells", selection=overlap, overwrite=True)
    assert output_exists(path, "cells", overlap)
    np.testing.assert_array_equal(load_output(path, "cells", overlap), data)


@pytest.mark.parametrize("scale", [0, 1])
def test_partial_overlap_keeps_channel_of_untouched_region(tmp_path, labels, scale):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, (2, *SHAPE)), axes="cyx", n_scales=2)
    first = resolve_selection(path, selection={"c": 0, "y": slice(0, 16)})
    write_segmentation(path, labels[:16], "cells", selection=first)
    step = 2 ** scale
    second = resolve_selection(path, selection={"s": scale, "c": 0, "y": slice(8 // step, 24 // step)})
    write_segmentation(path, labels[8:24:step, ::step], "cells", selection=second)

    assert not output_exists(path, "cells", first)
    rest = resolve_selection(path, selection={"c": 0, "y": slice(0, 8)})
    assert output_exists(path, "cells", rest)
    other = resolve_selection(path, selection={"c": 1, "y": slice(0, 8)})
    with pytest.raises(ValueError, match="channels"):
        write_segmentation(path, labels[:8] + 1, "cells", selection=other)
    np.testing.assert_array_equal(load_output(path, "cells", rest), labels[:8])


@pytest.mark.parametrize("known_channels", [True, False])
def test_rest_of_a_replaced_full_result_needs_overwrite(tmp_path, known_channels):
    """A part for another channel must not make the rest of a full label image count as empty."""
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, (3, 2, *SHAPE)), axes="tcyx", n_scales=2)
    full = resolve_selection(path, selection={"c": 0})
    write_segmentation(path, np.full((3, *SHAPE), 1, dtype="uint32"), "cells", selection=full)
    if not known_channels:  # Older results do not store the channels.
        del zarr.open_group(path, mode="a")["labels/cells"].attrs["micro_sam:regions"]

    part = np.full(SHAPE, 2, dtype="uint32")
    first = resolve_selection(path, selection={"t": 1, "c": 1})
    write_segmentation(path, part, "cells", selection=first, overwrite=True)
    assert output_exists(path, "cells", first)
    for t in (0, 2):
        for scale in (0, 1):
            other = resolve_selection(path, selection={"s": scale, "t": t, "c": 1})
            with pytest.raises(ValueError, match="channels"):
                output_exists(path, "cells", other)
        with pytest.raises(ValueError, match="channels"):
            write_segmentation(path, part, "cells", selection=resolve_selection(path, selection={"t": t, "c": 1}))
        if known_channels:
            assert output_exists(path, "cells", resolve_selection(path, selection={"t": t, "c": 0}))
    stored = zarr.open_group(path, mode="r")["labels/cells/s0"][:]
    np.testing.assert_array_equal(np.unique(stored[[0, 2]]), [1])
    np.testing.assert_array_equal(np.unique(stored[1]), [2])


def test_replaced_selection_is_not_stored(tmp_path):
    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, _data(0, shape=(4, 32, 32)), n_scales=2)

    def write(value, name, **selection):
        resolved = resolve_selection(path, None, selection)
        shape = tuple(stop - start for start, stop in resolved.region(resolved.kept_axes).values())
        write_segmentation(path, np.full(shape, value, dtype="uint32"), name, selection=resolved, overwrite=True)
        return resolved

    def is_stored(name, selection):
        return output_exists(path, name, selection)

    # A part is not stored anymore if another part replaces some of it, also from another scale level.
    first, other = write(1, "a", z=1, y=slice(0, 20)), write(2, "a", z=3)
    second = write(3, "a", z=1, y=slice(10, 32))
    assert [is_stored("a", part) for part in (first, second, other)] == [False, True, True]
    low_res = write(4, "a", s=1, z=0)
    assert [is_stored("a", part) for part in (second, low_res, other)] == [False, True, True]

    # It stays stored if the new part is inside of it, as for a label image that is stored in full.
    outer = write(1, "b", z=1)
    inner = write(2, "b", z=1, y=slice(0, 8))
    assert is_stored("b", outer) and is_stored("b", inner)


def test_write_selection_into_new_ome_zarr(tmp_path):
    path, output = str(tmp_path / "image.ome.zarr"), str(tmp_path / "result.ome.zarr")
    raw = _data(0, shape=(2, 6, 32, 32))
    write_ome_zarr(path, raw, n_scales=2, axes="czyx")
    segmentation = _data(1, shape=(2, 8, 16)).astype("uint32")
    selection = resolve_selection(path, None, {"s": 1, "c": 0, "z": slice(1, 3), "y": slice(4, 12)})
    write_segmentation(output, segmentation, "cells", selection=selection)

    # The label image has the pixel size of the input and the translation of the selected part.
    multiscale = _ome_attrs(output)["multiscales"][0]
    assert [axis["name"] for axis in multiscale["axes"]] == ["z", "y", "x"]
    assert multiscale["datasets"][0]["coordinateTransformations"] == [
        {"type": "scale", "scale": [2.0, 2.0, 2.0]}, {"type": "translation", "translation": [2.0, 8.0, 0.0]},
    ]
    assert skip_existing_output(output, "cells", False, selection)
    np.testing.assert_array_equal(load_output(output, "cells", selection), segmentation)
    with pytest.raises(ValueError, match="another selection"):
        skip_existing_output(output, "cells", False, resolve_selection(path, None, {"c": 1}))
    with pytest.raises(ValueError, match="selection of the input has the shape"):
        write_segmentation(output, segmentation[:, :4], "cells", selection=selection, overwrite=True)


# Remote ome-zarr files. A local http server takes the place of the remote storage.


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture
def server(tmp_path):
    """Serve the temporary folder over http. The fixture gives the URL of the folder."""
    pytest.importorskip("fsspec")
    pytest.importorskip("aiohttp")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(tmp_path)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def test_remote_paths():
    for url in ("s3://bucket/data/image.ome.zarr", "https://a.org/image.ome.zarr/", "HTTP://a.org/image.zarr?x=1"):
        assert is_remote(url) and is_container(url)
        assert get_input_paths(url) == [url]
        assert get_input_name(url) == "image"
    assert get_input_name("s3://bucket") == "bucket"
    for path in ("image.ome.zarr", "/data/s3/image.tif", "file:///image.ome.zarr", None, np.zeros(2)):
        assert not is_remote(path)

    # The access is anonymous. Only s3 has an option for it.
    assert _storage_options("s3://bucket/image.ome.zarr") == {"anon": True}

    assert is_same_path("image.tif", os.path.abspath("image.tif"))
    assert not is_same_path("s3://bucket/image.ome.zarr", "s3://bucket/image.ome.zarr")


def test_remote_timeout():
    pytest.importorskip("aiohttp")
    timeout = _storage_options("https://a.org/image.ome.zarr")["client_kwargs"]["timeout"]
    assert timeout.total is None and timeout.sock_connect == 300


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_remote_ome_zarr(tmp_path, server, raw, labels, version):
    write_ome_zarr(str(tmp_path / "image.ome.zarr"), raw, labels, version=version, n_scales=2)
    url = f"{server}/image.ome.zarr"
    full_res, low_res = ("s0", "s1") if version == "0.5" else ("0", "1")

    np.testing.assert_array_equal(load_image_data(url), raw)
    np.testing.assert_array_equal(load_image_data(url + "/"), raw)
    np.testing.assert_array_equal(load_image_data(url, key=low_res), raw[::2, ::2])
    np.testing.assert_array_equal(load_image_data(url, is_segmentation=True), labels)
    np.testing.assert_array_equal(load_image_data(url, key="labels"), labels)
    np.testing.assert_array_equal(load_image_data(url, key=f"labels/cells/{low_res}"), labels[::2, ::2])
    lazy = load_image_data(url, lazy_loading=True)
    assert isinstance(lazy, zarr.Array) and lazy.shape == SHAPE

    assert resolve_container_key(url) == full_res
    assert get_image_shape(url) == SHAPE
    assert get_image_shape(url, key=low_res) == (16, 16)
    assert get_label_name(url) == "image_segmentation"
    with pytest.raises(KeyError, match="does not exist"):
        load_image_data(url, key="missing")


def test_remote_data_must_be_ome_zarr(tmp_path, server, raw):
    root = zarr.open_group(str(tmp_path / "plain.zarr"), mode="w")
    root.create_array("raw", data=raw)
    with pytest.raises(ValueError, match="no ome-zarr metadata"):
        load_image_data(f"{server}/plain.zarr")
    with pytest.raises(ValueError, match="not a scale level"):
        load_image_data(f"{server}/plain.zarr", key="raw")
    with pytest.raises(ValueError, match="is a zarr array"):
        load_image_data(f"{server}/plain.zarr/raw")

    # An array in an ome-zarr file that is not a scale level of an image.
    write_ome_zarr(str(tmp_path / "image.ome.zarr"), raw)
    zarr.open_group(str(tmp_path / "image.ome.zarr"), mode="a").create_array("other", data=raw)
    with pytest.raises(ValueError, match="not a scale level"):
        load_image_data(f"{server}/image.ome.zarr", key="other")
    np.testing.assert_array_equal(load_image_data(f"{server}/image.ome.zarr", key="s0"), raw)

    imageio.imwrite(tmp_path / "image.tif", raw)
    for name in ("missing.ome.zarr", "image.tif"):
        with pytest.raises(ValueError, match="Cannot open"):
            load_image_data(f"{server}/{name}")
    # The server is not reachable.
    with pytest.raises(ValueError, match="Cannot open"):
        load_image_data("http://127.0.0.1:1/image.ome.zarr")


def test_remote_output_rules(tmp_path, labels):
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, automatic_tracking

    url = "https://example.invalid/image.ome.zarr"
    check_output(url, str(tmp_path / "seg.tif"))
    check_output(str(tmp_path / "image.tif"), None)
    check_output(np.zeros(2), None)

    # Remote data is read-only.
    for check in (
        lambda: check_output(None, url),
        lambda: output_exists(url, "cells"),
        lambda: skip_existing_output(url, "cells", overwrite=False),
        lambda: write_segmentation(url, labels, overwrite=True),
    ):
        with pytest.raises(ValueError, match="read-only"):
            check()

    # A remote input needs an output path. The check runs before the input is loaded.
    with pytest.raises(ValueError, match="needs an output path"):
        check_output(url, None)
    for function in (automatic_instance_segmentation, automatic_tracking):
        with pytest.raises(ValueError, match="needs an output path"):
            function(predictor=None, segmenter=None, input_path=url)
