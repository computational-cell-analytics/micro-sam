import os
import warnings

import pytest
import z5py
import zarr
import numpy as np
import imageio.v3 as imageio
from click.testing import CliRunner
from skimage.data import binary_blobs

from bioimage_cpp.segmentation import label

from micro_sam._test_util import write_container, write_ome_zarr
from micro_sam.v2.training.loaders import (
    default_sam2_dataset, default_sam2_loader, resolve_data_paths, split_train_val_files,
)

SHAPE_2D = (96, 96)
SHAPE_3D = (6, 96, 96)
PATCH_2D = (64, 64)


def _data(shape, seed):
    raw = binary_blobs(shape[-1], blob_size_fraction=0.15, n_dim=len(shape), rng=seed)
    raw = raw[tuple(slice(0, size) for size in shape)]
    labels = label(raw).astype("uint32")
    raw = (raw * 200 + np.random.default_rng(seed).integers(0, 50, size=shape)).astype("uint8")
    return raw, labels


@pytest.fixture(scope="module")
def data_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("training_data")
    for sub in ("tif_images", "tif_labels", "png_images", "png_labels", "rgb_images"):
        os.makedirs(folder / sub)
    for i in range(3):
        raw, labels = _data(SHAPE_2D, seed=i)
        imageio.imwrite(folder / "tif_images" / f"im{i}.tif", raw)
        imageio.imwrite(folder / "tif_labels" / f"im{i}.tif", labels)
        imageio.imwrite(folder / "png_images" / f"im{i}.png", raw)
        imageio.imwrite(folder / "png_labels" / f"im{i}.png", labels.astype("uint16"))
        imageio.imwrite(folder / "rgb_images" / f"im{i}.png", np.stack([raw] * 3, axis=-1))
    raw, labels = _data(SHAPE_3D, seed=7)
    imageio.imwrite(folder / "volume.tif", raw)
    imageio.imwrite(folder / "volume_labels.tif", labels)
    for name in ("data.h5", "data.zarr", "data.n5"):
        write_container(str(folder / name), raw, labels)
    write_ome_zarr(str(folder / "data.ome.zarr"), raw, labels, version="0.5")
    raw_2d, labels_2d = _data(SHAPE_2D, seed=11)
    write_ome_zarr(str(folder / "image.ome.zarr"), raw_2d, labels_2d, version="0.4")
    return folder


def _check_sample(dataset, mode, depth):
    x, y = dataset[0]
    assert x.shape == (3, depth) + PATCH_2D
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    n_channels = {"interactive": 1, "automatic": 5, "joint": 6, "semantic": 1}[mode]
    assert y.shape == (n_channels, depth) + PATCH_2D
    if mode in ("interactive", "joint"):
        instances = y[0]
        assert len(np.unique(instances.numpy())) > 1
        assert np.allclose(instances, instances.round())


@pytest.mark.parametrize("mode", ["interactive", "automatic", "joint", "semantic"])
def test_files_2d(data_folder, mode):
    images = sorted(str(p) for p in (data_folder / "tif_images").iterdir())
    labels = sorted(str(p) for p in (data_folder / "tif_labels").iterdir())
    dataset = default_sam2_dataset(images, None, labels, None, PATCH_2D, mode, num_classes=4)
    assert len(dataset) == 100
    _check_sample(dataset, mode, depth=1)


@pytest.mark.parametrize("image_folder", ["png_images", "rgb_images", "tif_images"])
def test_folder_with_pattern(data_folder, image_folder):
    pattern = "*.tif" if image_folder == "tif_images" else "*.png"
    label_folder, label_pattern = ("tif_labels", "*.tif") if image_folder == "tif_images" else ("png_labels", "*.png")
    dataset = default_sam2_dataset(
        str(data_folder / image_folder), pattern, str(data_folder / label_folder), label_pattern,
        (1,) + PATCH_2D, "interactive", is_train=False,
    )
    assert len(dataset) == 5
    _check_sample(dataset, "interactive", depth=1)


@pytest.mark.parametrize("name", ["data.h5", "data.zarr", "data.n5"])
@pytest.mark.parametrize("patch_shape", [PATCH_2D, (4,) + PATCH_2D])
def test_containers(data_folder, name, patch_shape):
    path = str(data_folder / name)
    dataset = default_sam2_dataset(path, "raw", path, "labels", patch_shape, "joint")
    _check_sample(dataset, "joint", depth=1 if len(patch_shape) == 2 else 4)


@pytest.mark.parametrize("patch_shape", [PATCH_2D, (4,) + PATCH_2D])
def test_ome_zarr(data_folder, patch_shape):
    # The groups select their full resolution scale, whose array name depends on the ome-zarr version:
    # 's0' for version 0.5 (data.ome.zarr) and '0' for version 0.4 (image.ome.zarr).
    path = str(data_folder / "data.ome.zarr")
    dataset = default_sam2_dataset(path, None, path, "labels/cells", patch_shape, "automatic")
    _check_sample(dataset, "automatic", depth=1 if len(patch_shape) == 2 else 4)

    # Without a label key, the single label image is selected.
    path = str(data_folder / "image.ome.zarr")
    dataset = default_sam2_dataset(path, None, path, None, PATCH_2D, "interactive")
    _check_sample(dataset, "interactive", depth=1)

    # An explicit scale is used as it is.
    scale = resolve_data_paths(path, None)[1]
    assert scale == "0"
    assert resolve_data_paths(path, scale)[1] == scale
    assert resolve_data_paths(path, "labels/cells")[1] == f"labels/cells/{scale}"
    assert resolve_data_paths(path, None, is_segmentation=True)[1] == f"labels/cells/{scale}"


def test_zarr_without_key(tmp_path):
    raw, labels = _data(SHAPE_2D, seed=0)
    raw_path, label_path = str(tmp_path / "raw.zarr"), str(tmp_path / "labels.n5")
    zarr.open_group(raw_path, mode="w").create_array("raw", data=raw)
    with z5py.File(label_path, "w") as f:
        f.create_dataset("labels", data=labels, chunks=labels.shape)
    dataset = default_sam2_dataset(raw_path, None, label_path, None, PATCH_2D, "automatic")
    _check_sample(dataset, "automatic", depth=1)

    path = str(tmp_path / "data.zarr")
    write_container(path, raw, labels)
    with pytest.raises(ValueError, match="2 arrays"):
        resolve_data_paths(path, None)


def test_remote_data_is_not_supported():
    for paths, key in (("s3://bucket/image.ome.zarr", None), (["a.tif", "https://a.org/image.ome.zarr"], "*.tif")):
        with pytest.raises(ValueError, match="does not support remote data"):
            resolve_data_paths(paths, key)


def test_tif_volume(data_folder):
    raw, labels = str(data_folder / "volume.tif"), str(data_folder / "volume_labels.tif")
    _check_sample(default_sam2_dataset(raw, None, labels, None, PATCH_2D, "semantic", num_classes=2), "semantic", 1)
    _check_sample(default_sam2_dataset(raw, None, labels, None, (4,) + PATCH_2D, "interactive"), "interactive", 4)


def test_semantic_labels_transform(data_folder):
    from micro_sam.v2.transforms.labels import semantic_labels

    path = str(data_folder / "data.h5")
    dataset = default_sam2_dataset(
        path, "raw", path, "labels", PATCH_2D, "semantic", num_classes=3, label_transform=semantic_labels,
    )
    _, y = dataset[0]
    assert set(np.unique(y.numpy())) <= {0, 1, 2}


def test_arrays():
    data = [_data(SHAPE_2D, seed=i) for i in range(2)]
    dataset = default_sam2_dataset([d[0] for d in data], None, [d[1] for d in data], None, PATCH_2D, "automatic")
    _check_sample(dataset, "automatic", depth=1)


@pytest.mark.parametrize("mode", ["interactive", "automatic", "joint", "semantic"])
@pytest.mark.parametrize("patch_shape", [PATCH_2D, (2,) + PATCH_2D])
def test_volume_arrays(mode, patch_shape):
    data = [_data(SHAPE_3D, seed=i) for i in range(2)]
    dataset = default_sam2_dataset(
        [d[0] for d in data], None, [d[1] for d in data], None, patch_shape, mode, num_classes=1000
    )
    _check_sample(dataset, mode, depth=1 if len(patch_shape) == 2 else 2)


@pytest.mark.parametrize("patch_shape", [PATCH_2D, (2,) + PATCH_2D])
@pytest.mark.parametrize("roi", [None, (slice(1, 5), slice(None), slice(8, 80))])
def test_volume_arrays_match_files(data_folder, patch_shape, roi):
    path = str(data_folder / "data.h5")
    kwargs = dict(patch_shape=patch_shape, mode="interactive", rois=roi)
    raw, labels = _data(SHAPE_3D, seed=7)
    from_arrays = default_sam2_dataset([raw], None, [labels], None, **kwargs)
    from_file = default_sam2_dataset(path, "raw", path, "labels", **kwargs)
    assert len(from_arrays) == len(from_file)

    # A small patch shape gives more patches than the default number of samples.
    kwargs["patch_shape"] = patch_shape[:-2] + (8, 8)
    from_arrays = default_sam2_dataset([raw], None, [labels], None, **kwargs)
    from_file = default_sam2_dataset(path, "raw", path, "labels", **kwargs)
    assert len(from_arrays) == len(from_file) > 100


@pytest.mark.parametrize("with_channels", [False, True])
def test_volume_array_values(with_channels):
    from micro_sam.v2.normalization import normalize_raw, normalize_raw_per_channel

    raw, labels = _data(SHAPE_3D, seed=7)
    roi = (slice(1, 5), slice(None), slice(None))
    if with_channels:  # Arrays have the channels first.
        raw = np.stack([raw, raw // 2, raw // 4])
        expected = normalize_raw_per_channel(raw[:, 1:5])
    else:
        expected = np.stack([normalize_raw(raw[1:5])] * 3)

    # The patch is the full region of interest and there is no augmentation, so the values can be compared.
    dataset = default_sam2_dataset(
        [raw], None, [labels], None, (4,) + SHAPE_2D, "interactive", rois=roi, with_channels=with_channels,
        transform=_no_augmentation,
    )
    x, y = dataset[0]
    np.testing.assert_allclose(x.numpy(), expected, atol=1e-5)
    np.testing.assert_array_equal(y[0].numpy() > 0, labels[1:5] > 0)


def test_volume_arrays_with_different_shapes():
    raw, labels = _data(SHAPE_3D, seed=7)
    with pytest.raises(ValueError, match="same shape"):
        default_sam2_dataset([raw], None, [labels[:-1]], None, (2,) + PATCH_2D, "interactive")


def _as_tif(folder, raw, labels):
    raw_path, label_path = str(folder / "raw.tif"), str(folder / "labels.tif")
    imageio.imwrite(raw_path, raw)
    imageio.imwrite(label_path, labels)
    return raw_path, label_path


@pytest.mark.parametrize("n_slices", [2, 3, 4])
@pytest.mark.parametrize("use_files", [False, True])
def test_thin_volumes(tmp_path, n_slices, use_files):
    raw, labels = _data((n_slices,) + SHAPE_2D, seed=7)
    raw, labels = _as_tif(tmp_path, raw, labels) if use_files else ([raw], [labels])
    for patch_shape, depth in ((PATCH_2D, 1), ((2,) + PATCH_2D, 2)):
        dataset = default_sam2_dataset(raw, None, labels, None, patch_shape, "interactive")
        _check_sample(dataset, "interactive", depth=depth)
        x, _ = dataset[0]
        # The slices are not channels, so all three channels hold the same grayscale image.
        assert np.allclose(x[0], x[1]) and np.allclose(x[0], x[2])


@pytest.mark.parametrize("n_channels", [2, 3, 4])
@pytest.mark.parametrize("channels_last", [False, True])
def test_images_with_channels(tmp_path, n_channels, channels_last):
    raw, labels = _data(SHAPE_2D, seed=7)
    noise = np.random.default_rng(0).integers(0, 50, size=(n_channels,) + SHAPE_2D)
    raw = (raw // 2 + noise).astype("uint8")
    raw = raw.transpose(1, 2, 0) if channels_last else raw
    raw, labels = _as_tif(tmp_path, raw, labels)
    dataset = default_sam2_dataset(raw, None, labels, None, PATCH_2D, "interactive")
    _check_sample(dataset, "interactive", depth=1)
    x, _ = dataset[0]
    assert not np.allclose(x[0], x[1])


def test_labels_with_channels(tmp_path):
    raw, labels = _data(SHAPE_2D, seed=7)
    raw, labels = _as_tif(tmp_path, np.stack([raw] * 3, axis=-1), np.stack([labels] * 3, axis=-1))
    with pytest.raises(NotImplementedError, match="Multi-channel labels"):
        default_sam2_dataset(raw, None, labels, None, PATCH_2D, "interactive")[0]


@pytest.mark.parametrize("n_channels", [2, 3, 4])
def test_channels_match_the_inference(n_channels):
    from micro_sam.v2.normalization import to_image

    # The channels have different intensity ranges. The patch is the full image, so that the training
    # and the inference normalize the same data.
    raw, labels = _data(SHAPE_2D, seed=3)
    # Arrays have the channels first.
    raw = np.stack([raw.astype("float32") * (channel + 1) + 1000 * channel for channel in range(n_channels)])
    dataset = default_sam2_dataset([raw], None, [labels], None, SHAPE_2D, "interactive")
    x, _ = dataset[0]
    assert x.shape == (3, 1) + SHAPE_2D

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The inference warns that it uses the first three of four channels.
        expected = to_image(raw.transpose(1, 2, 0)).transpose(2, 0, 1).astype("float32") / 255
    # The dataset flips and rotates the image, so compare the sorted values of each channel.
    actual = np.sort(x[:, 0].numpy().reshape(3, -1), axis=1)
    np.testing.assert_allclose(actual, np.sort(expected.reshape(3, -1), axis=1), atol=1 / 255, rtol=0)
    # Each channel uses its full range. A missing third channel is empty.
    for channel in range(min(n_channels, 3)):
        assert float(x[channel].min()) == 0.0 and float(x[channel].max()) == 1.0
    if n_channels == 2:
        assert not x[2].any()


def _no_augmentation(raw, labels):
    return raw, labels


@pytest.mark.parametrize("rgb_first", [True, False])
def test_folder_with_mixed_channels(tmp_path, rgb_first):
    from micro_sam.v2.normalization import normalize_raw, normalize_raw_per_channel

    gray, labels = _data(PATCH_2D, seed=0)
    rgb = np.stack([gray, gray // 2, gray // 4], axis=-1)
    images = [rgb, gray] if rgb_first else [gray, rgb]
    raw_paths, label_paths = [], []
    for i, image in enumerate(images):
        raw_paths.append(str(tmp_path / f"image{i}.tif"))
        label_paths.append(str(tmp_path / f"labels{i}.tif"))
        imageio.imwrite(raw_paths[-1], image)
        imageio.imwrite(label_paths[-1], labels)

    # The patch is the full image and there is no augmentation, so that the normalized images can be compared.
    dataset = default_sam2_dataset(
        raw_paths, None, label_paths, None, PATCH_2D, mode="interactive", n_samples=20, transform=_no_augmentation,
    )
    expected = [np.stack([normalize_raw(gray)] * 3), normalize_raw_per_channel(rgb.transpose(2, 0, 1))]
    found = set()
    for i in range(len(dataset)):
        x = dataset[i][0][:, 0].numpy()
        matches = [j for j, image in enumerate(expected) if np.allclose(x, image, atol=1e-5)]
        assert len(matches) == 1
        found.update(matches)
    assert found == {0, 1}


def test_loader(data_folder):
    path = str(data_folder / "data.h5")
    loader = default_sam2_loader(path, "raw", path, "labels", PATCH_2D, "interactive", batch_size=2, num_workers=0)
    x, y = next(iter(loader))
    assert x.shape == (2, 3, 1) + PATCH_2D and y.shape == (2, 1, 1) + PATCH_2D
    assert loader.shuffle


@pytest.mark.parametrize("patch_shape", [PATCH_2D, (2,) + PATCH_2D])
@pytest.mark.parametrize("as_list", [False, True])
def test_rois(data_folder, patch_shape, as_list):
    path = str(data_folder / "data.h5")
    roi = (slice(0, 4), slice(None), slice(None))
    dataset = default_sam2_dataset(
        path, "raw", path, "labels", patch_shape, "interactive", rois=[roi] if as_list else roi
    )
    assert dataset.ds.datasets[0].raw.shape == (4,) + SHAPE_3D[1:]
    assert dataset.ds.datasets[0].labels.shape == (4,) + SHAPE_3D[1:]
    _check_sample(dataset, "interactive", depth=1 if len(patch_shape) == 2 else 2)


def test_invalid_rois(data_folder):
    path = str(data_folder / "data.h5")
    roi = (slice(0, 4), slice(None), slice(None))
    with pytest.raises(ValueError, match="one region of interest per file"):
        default_sam2_dataset([path] * 2, "raw", [path] * 2, "labels", PATCH_2D, "interactive", rois=roi)
    images, labels = str(data_folder / "tif_images"), str(data_folder / "tif_labels")
    with pytest.raises(ValueError, match="not supported for 2d images"):
        default_sam2_dataset(images, "*.tif", labels, "*.tif", PATCH_2D, "interactive", rois=roi[:2])


def test_invalid_inputs(data_folder):
    path = str(data_folder / "data.h5")
    with pytest.raises(ValueError, match="training mode"):
        default_sam2_dataset(path, "raw", path, "labels", PATCH_2D, "instances")
    with pytest.raises(ValueError, match="num_classes"):
        default_sam2_dataset(path, "raw", path, "labels", PATCH_2D, "semantic")
    with pytest.raises(ValueError, match="needs volumes"):
        images = str(data_folder / "tif_images")
        default_sam2_dataset(images, "*.tif", images, "*.tif", (4,) + PATCH_2D, "interactive")
    with pytest.raises(ValueError, match="no files matching"):
        resolve_data_paths(str(data_folder), "*.jpg")


@pytest.mark.parametrize("kwargs, message", [
    ({}, "either 'input_path'"),
    ({"input_path": "data", "train_loader": [], "val_loader": []}, "either 'input_path'"),
    ({"train_loader": []}, "both 'train_loader'"),
])
def test_train_joint_sam2_data_arguments(kwargs, message):
    from micro_sam.v2.training import train_joint_sam2

    with pytest.raises(ValueError, match=message):
        train_joint_sam2("name", "hvit_t_cells", **kwargs)


def test_split_train_val_files():
    paths = [f"im{i}.tif" for i in range(20)]
    labels = [f"lab{i}.tif" for i in range(20)]
    train, train_labels, val, val_labels = split_train_val_files(paths, labels, val_fraction=0.1)
    assert len(val) == 2 and len(train) == 18
    assert sorted(train + val) == sorted(paths)
    assert [p.replace("im", "lab") for p in val] == val_labels
    with pytest.raises(ValueError, match="only one file"):
        split_train_val_files(paths[:1], labels[:1])


@pytest.fixture
def captured_training(monkeypatch):
    import micro_sam.v2.training as training

    calls = {}

    def capture(name):
        def fake(**kwargs):
            calls[name] = kwargs
        return fake

    for name in ("train_sam2", "train_automatic", "train_joint_sam2", "train_semantic"):
        monkeypatch.setattr(training, name, capture(name))
    return calls


@pytest.mark.parametrize("mode, trainer", [
    ("interactive", "train_sam2"), ("automatic", "train_automatic"),
    ("joint", "train_joint_sam2"), ("semantic", "train_semantic"),
])
def test_cli_train(data_folder, captured_training, mode, trainer):
    from micro_sam._cli import cli
    from micro_sam.v2.util import DEFAULT_MODEL

    args = [
        "train", "-i", str(data_folder / "tif_images"), "--image_key", "*.tif",
        "-l", str(data_folder / "tif_labels"), "--label_key", "*.tif", "--mode", mode,
        "--patch_shape", "64,64", "--n_iterations", "5", "--num_workers", "0", "--num_classes", "2",
        "-c", "model.pt",
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    kwargs = captured_training[trainer]
    assert kwargs["name"] == f"sam2_{mode}" and kwargs["model_type"] == DEFAULT_MODEL
    # All modes can start from a checkpoint.
    assert kwargs["checkpoint_path"] == "model.pt"
    assert kwargs["n_iterations"] == 5
    x, y = next(iter(kwargs["train_loader"]))
    assert x.shape == (1, 3, 1, 64, 64)
    # Without validation data, one of the three files is used for validation.
    assert "Training on 2 files and validating on 1 files." in result.output


def test_cli_train_containers(data_folder, captured_training):
    from micro_sam._cli import cli

    path = str(data_folder / "data.h5")
    args = [
        "train", "-i", path, "--image_key", "raw", "-l", path, "--label_key", "labels",
        "--val_images", str(data_folder / "data.n5"), "--val_labels", str(data_folder / "data.n5"),
        "--mode", "automatic", "--patch_shape", "4,64,64", "--num_workers", "0", "-m", "hvit_s_cells",
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    kwargs = captured_training["train_automatic"]
    assert kwargs["model_type"] == "hvit_s_cells" and "with_boundaries" not in kwargs
    x, y = next(iter(kwargs["val_loader"]))
    assert x.shape == (1, 3, 4, 64, 64) and y.shape == (1, 5, 4, 64, 64)


@pytest.mark.parametrize("extra_args, message", [
    (["--mode", "semantic"], "--num_classes"),
    (["--val_images", "a.tif"], "--val_labels"),
    (["--patch_shape", "64"], "--patch_shape"),
])
def test_cli_train_errors(data_folder, captured_training, extra_args, message):
    from micro_sam._cli import cli

    path = str(data_folder / "data.h5")
    args = ["train", "-i", path, "--image_key", "raw", "-l", path, "--label_key", "labels"] + extra_args
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert message in result.output
    assert not captured_training


def test_cli_train_single_file_needs_validation_data(data_folder, captured_training):
    from micro_sam._cli import cli

    path = str(data_folder / "data.h5")
    result = CliRunner().invoke(cli, ["train", "-i", path, "--image_key", "raw", "-l", path, "--label_key", "labels"])
    assert result.exit_code != 0
    assert "Pass separate validation data" in result.output
