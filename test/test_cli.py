import os
import sys
import platform
import unittest
import importlib
from shutil import rmtree
from subprocess import run

import z5py
import pytest
import numpy as np
import imageio.v3 as imageio
from click.testing import CliRunner
from skimage.data import binary_blobs

import micro_sam.util as util
from micro_sam._cli import cli


def _cli(*args):
    return run([sys.executable, "-m", "micro_sam._cli", *args])


class TestCLI(unittest.TestCase):
    model_type = "vit_t_lm" if util.VIT_T_SUPPORT else "vit_b_lm"
    tmp_folder = "tmp-files"

    def setUp(self):
        os.makedirs(self.tmp_folder, exist_ok=True)

    def tearDown(self):
        rmtree(self.tmp_folder)

    def _test_help(self, *args):
        result = CliRunner().invoke(cli, [*args, "--help"])
        self.assertEqual(result.exit_code, 0, result.output)

    def test_help(self):
        # One run in a new process checks the entry point.
        self.assertEqual(_cli("--help").returncode, 0)
        self._test_help("annotator")
        self._test_help("inference")
        for cmd in [
            ["annotator", "segmentation"], ["annotator", "tracking"], ["annotator", "batch"],
            ["annotator", "pixel-classification"], ["annotator", "object-classification"],
            ["inference", "segmentation"], ["inference", "semantic-segmentation"], ["inference", "tracking"],
            ["inference", "pixel-classification"], ["inference", "object-classification"],
            ["precompute-embeddings"], ["train"], ["train-generalist"], ["info"],
        ]:
            self._test_help(*cmd)

    @pytest.mark.v1
    def test_v1_help(self):
        self._test_help("v1")
        for cmd in ["train", "automatic_segmentation", "evaluate", "benchmark_sam"]:
            self._test_help("v1", cmd)

    @pytest.mark.skipif(platform.system() == "Windows", reason="CLI test is not working on windows.")
    def test_precompute_embeddings(self):
        # Create 2 images as testdata.
        n_images = 2
        for i in range(n_images):
            im_path = os.path.join(self.tmp_folder, f"image-{i}.tif")
            image_data = binary_blobs(512).astype("uint8") * 255
            imageio.imwrite(im_path, image_data)

        # Test precomputation with a single (2d) image.
        emb_path1 = os.path.join(self.tmp_folder, "embedddings1.zarr")
        _cli("precompute-embeddings", "-i", im_path, "-e", emb_path1, "-m", "hvit_t")
        self.assertTrue(os.path.exists(emb_path1))
        with z5py.File(emb_path1, "r") as f:
            self.assertIn("features", f)
            self.assertIn("high_res_feats", f)

        # Test precomputation with an image stack (loaded as a 3d volume).
        emb_path2 = os.path.join(self.tmp_folder, "embedddings2.zarr")
        _cli("precompute-embeddings", "-i", self.tmp_folder, "-e", emb_path2, "-m", "hvit_t", "-k", "*.tif")
        self.assertTrue(os.path.exists(emb_path2))
        with z5py.File(emb_path2, "r") as f:
            self.assertIn("features", f)
            self.assertEqual(f["features"].shape[0], n_images)

        # Test precomputation with a pattern to process multiple images.
        emb_path3 = os.path.join(self.tmp_folder, "embedddings3")
        _cli("precompute-embeddings", "-i", self.tmp_folder, "-e", emb_path3, "-m", "hvit_t", "--pattern", "*.tif")
        for i in range(n_images):
            self.assertTrue(os.path.exists(os.path.join(emb_path3, f"image-{i}.zarr")))

    @pytest.mark.skipif(platform.system() == "Windows", reason="CLI test is not working on windows.")
    def test_parse_shape_turns_tiling_off(self):
        from micro_sam._cli import _parse_shape

        self.assertIsNone(_parse_shape(None))  # not given, i.e. decide automatically
        self.assertEqual(_parse_shape("384,384"), (384, 384))
        self.assertEqual(_parse_shape("4, 384, 384"), (4, 384, 384))
        # 'none' / 'off' is the readable spelling of the all-zero 'run untiled' request.
        for value in ("none", "None", " off "):
            self.assertEqual(_parse_shape(value), (0, 0))
        self.assertEqual(_parse_shape("none", ndim=3), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()


def test_precompute_embeddings_forwards_the_tiling(monkeypatch):
    import micro_sam.precompute_state as precompute_state

    calls = []
    monkeypatch.setattr(precompute_state, "precompute_state", lambda *args, **kwargs: calls.append(kwargs))

    runner = CliRunner()
    for options, expected in [
        ([], (None, None)),  # resolved per image, like the other tools
        (["--tile_shape", "256,256", "--overlap", "32,32"], ((256, 256), (32, 32))),
        (["--tile_shape", "256", "256", "--overlap", "32", "32"], ((256, 256), (32, 32))),
        (["--tile_shape", "none", "--overlap", "none"], ((0, 0), (0, 0))),
        (["--tile_shape", "off"], ((0, 0), None)),
    ]:
        result = runner.invoke(cli, ["precompute-embeddings", "-i", "image.tif", "-e", "embeddings.zarr", *options])
        assert result.exit_code == 0, result.output
        assert (calls[-1]["tile_shape"], calls[-1]["halo"]) == expected


def _commands(group, prefix=()):
    for name, command in group.commands.items():
        if hasattr(command, "commands"):
            yield from _commands(command, prefix + (name,))
        else:
            yield prefix + (name,), command


def test_commands_share_the_tiling_options():
    """Each command with tiling must define its options with `micro_sam._cli._tiling_options`."""
    from micro_sam._cli import _Command, _ShapeType

    tiled = set()
    for name, command in _commands(cli):
        params = {param.name: param for param in command.params}
        if name[0] == "v1" or "tile_shape" not in params:  # The v1 commands forward their arguments unchanged.
            continue
        assert isinstance(command, _Command), name
        assert isinstance(params["tile_shape"].type, _ShapeType), name
        assert isinstance(params["halo"].type, _ShapeType), name
        tiled.add(name)
    assert {("annotator", "segmentation"), ("inference", "segmentation"), ("precompute-embeddings",)} <= tiled


@pytest.mark.parametrize(
    "options, expected",
    [
        (["--tile_shape", "384,384", "--overlap", "64,64"], ((384, 384), (64, 64))),
        (["--tile_shape", "384", "384", "--overlap", "64", "64"], ((384, 384), (64, 64))),
        (["--tile_shape", "none"], ((0, 0), None)),
        (["--tile_shape", "384"], None),
        (["--tile_shape", "abc"], None),
    ],
)
def test_annotator_tiling_options(monkeypatch, tmp_path, options, expected):
    annotator_module = importlib.import_module("micro_sam.sam_annotator.annotator")

    image_path = str(tmp_path / "image.tif")
    imageio.imwrite(image_path, np.zeros((8, 8), dtype="uint8"))
    calls = []
    monkeypatch.setattr(annotator_module, "annotator", lambda *args, **kwargs: calls.append(kwargs))
    result = CliRunner().invoke(cli, ["annotator", "segmentation", "-d", "cpu", *options, "-i", image_path])
    if expected is None:  # An invalid shape is a usage error.
        assert result.exit_code == 2, result.output
        assert "--tile_shape" in result.output and not calls
    else:
        assert result.exit_code == 0, result.output
        assert (calls[-1]["tile_shape"], calls[-1]["halo"]) == expected


def test_inference_tiling_options_accept_3d_shapes():
    options = ["--tile_shape", "4", "384", "384", "--overlap", "2", "64", "64"]
    command = cli.commands["inference"].commands["segmentation"]
    ctx = command.make_context("segmentation", ["-i", "volume.tif", "-o", "out.tif", *options])
    assert (ctx.params["tile_shape"], ctx.params["halo"]) == ((4, 384, 384), (2, 64, 64))


@pytest.mark.parametrize(
    "command, module, function, always",
    [
        (
            ["precompute-embeddings", "-e", "out.zarr", "--devices", "cpu"],
            "micro_sam.precompute_state", "precompute_state", False
        ),
        (["annotator", "segmentation", "-d", "cpu"], "micro_sam.sam_annotator.annotator", "annotator", False),
        (
            ["v1", "automatic_segmentation", "-o", "out.tif", "-d", "cpu"],
            "micro_sam.v1.automatic_segmentation", "main", True
        ),
    ],
)
@pytest.mark.parametrize("n_slices", [16, 17])
def test_commands_warn_on_cpu(monkeypatch, tmp_path, command, module, function, always, n_slices):
    image_path = str(tmp_path / "image.tif")
    imageio.imwrite(image_path, np.zeros((n_slices, 8, 8), dtype="uint8"))
    monkeypatch.setattr(importlib.import_module(module), function, lambda *args, **kwargs: None)
    monkeypatch.setattr(util, "get_gpu_setup_warning", lambda: None)
    result = CliRunner().invoke(cli, [*command, "-i", image_path])
    assert result.exit_code == 0, result.output
    assert ("runs on the CPU" in result.output) == (always or n_slices > 16)


def test_input_shapes(tmp_path):
    from micro_sam._cli import _input_shapes
    from micro_sam._test_util import write_ome_zarr

    path = str(tmp_path / "image.ome.zarr")
    write_ome_zarr(path, np.zeros((5, 2, 20, 16, 16), dtype="uint8"), axes="tczyx")
    assert list(_input_shapes([path], None)) == [(5, 20, 16, 16)]
    assert list(_input_shapes([path], None, {"t": 0, "z": slice(2, 6)})) == [(1, 4, 16, 16)]

    # An input that cannot be read must not stop the command, because the shapes are only for the CPU warning.
    broken_path = tmp_path / "broken.tif"
    broken_path.touch()
    assert list(_input_shapes([str(broken_path), str(tmp_path / "missing.tif"), path], None)) == [(5, 20, 16, 16)]


def test_v1_automatic_segmentation_forwards_the_tiling(monkeypatch):
    import micro_sam.v1.automatic_segmentation as v1_automatic_segmentation

    calls = []
    monkeypatch.setattr(v1_automatic_segmentation, "main", lambda argv: calls.append(argv))

    runner = CliRunner()
    command = ["v1", "automatic_segmentation", "-i", "image.tif", "-o", "out.tif"]
    tiling = ["--tile_shape", "384", "384", "--halo", "64", "64"]
    for options, expected in [([], []), (tiling, tiling)]:  # without options, the v1 command decides the tiling
        result = runner.invoke(cli, [*command, *options])
        assert result.exit_code == 0, result.output
        assert calls[-1] == ["--input_path", "image.tif", "--output_path", "out.tif", *expected]

    # The tile shape and the halo take exactly two values.
    result = runner.invoke(cli, [*command, "--tile_shape", "384"])
    assert result.exit_code != 0


@pytest.fixture
def container_folder(tmp_path):
    from micro_sam._test_util import write_ome_zarr

    data = binary_blobs(32, n_dim=2, rng=0).astype("uint8")
    folder = tmp_path / "images"
    folder.mkdir()
    for name in ("a", "b"):
        write_ome_zarr(str(folder / f"{name}.ome.zarr"), data, data)
    imageio.imwrite(folder / "c.tif", data)
    return folder


def test_inference_segmentation_resolves_containers(monkeypatch, tmp_path, container_folder):
    from click.testing import CliRunner

    from micro_sam._cli import cli
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    calls = []
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        automatic_segmentation, "automatic_instance_segmentation", lambda **kwargs: calls.append(kwargs)
    )

    runner = CliRunner()
    out = str(tmp_path / "out")
    command = ["inference", "segmentation", "-i", str(container_folder), "-o", out]
    result = runner.invoke(cli, [*command, "--pattern", "*"])
    assert result.exit_code == 0, result.output
    assert [call["input_path"] for call in calls] == [
        str(container_folder / name) for name in ("a.ome.zarr", "b.ome.zarr", "c.tif")
    ]
    assert [call["output_path"] for call in calls] == [os.path.join(out, f"{name}.tif") for name in "abc"]
    assert [call["label_name"] for call in calls] == [f"{name}_segmentation" for name in "abc"]

    # Without a pattern, a folder gives its image files, but not its containers.
    calls.clear()
    result = runner.invoke(cli, command)
    assert result.exit_code == 0, result.output
    assert [call["input_path"] for call in calls] == [str(container_folder / "c.tif")]

    # Two inputs with the same name would get the same result file.
    imageio.imwrite(container_folder / "a.tif", binary_blobs(32, rng=0).astype("uint8"))
    result = runner.invoke(cli, [*command, "--pattern", "*"])
    assert result.exit_code != 0 and "same name" in result.output
    os.remove(container_folder / "a.tif")

    calls.clear()
    path = str(container_folder / "a.ome.zarr")
    result = runner.invoke(cli, ["inference", "segmentation", "-i", path, "-o", out, "--pattern", "*.tif"])
    assert result.exit_code == 0, result.output
    assert [call["input_path"] for call in calls] == [path]


def test_inference_segmentation_ome_zarr_output(monkeypatch, tmp_path, container_folder):
    import click
    from click.testing import CliRunner

    from micro_sam._cli import cli, _resolve_output_paths
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    calls = []
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        automatic_segmentation, "automatic_instance_segmentation", lambda **kwargs: calls.append(kwargs)
    )

    path = str(container_folder / "a.ome.zarr")
    result = CliRunner().invoke(
        cli, ["inference", "segmentation", "-i", path, "-o", path, "--label_name", "cells", "--overwrite"]
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["output_path"] == path
    assert calls[0]["label_name"] == "cells" and calls[0]["overwrite"]

    output_path = str(tmp_path / "out" / "result.ome.zarr")
    assert _resolve_output_paths([path], output_path) == [output_path]
    assert os.path.isdir(tmp_path / "out")
    with pytest.raises(click.UsageError, match="single input"):
        _resolve_output_paths([path, path], output_path)


def test_inference_segmentation_remote_input(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from micro_sam._cli import cli
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    calls = []
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        automatic_segmentation, "automatic_instance_segmentation", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.chdir(tmp_path)

    # The label name is given, so that the command does not read the name of the image from the URL.
    url, out = "https://example.invalid/data/image.ome.zarr", str(tmp_path / "out.tif")
    command = ["inference", "segmentation", "-i", url, "-k", "s1", "--label_name", "cells"]
    result = CliRunner().invoke(cli, [*command, "-o", out])
    assert result.exit_code == 0, result.output
    assert [(call["input_path"], call["key"], call["output_path"]) for call in calls] == [(url, "s1", out)]

    # Remote data is read-only, and the URL must not become a local folder.
    calls.clear()
    result = CliRunner().invoke(cli, [*command, "-o", url])
    assert result.exit_code != 0 and "read-only" in result.output
    assert not calls and os.listdir(tmp_path) == []


def _fail_to_load_model(*args, **kwargs):
    raise AssertionError("The model must not be loaded if all results exist.")


def test_inference_segmentation_forwards_the_selection(monkeypatch, tmp_path, container_folder):
    from click.testing import CliRunner

    from micro_sam._cli import cli
    from micro_sam._selection import parse_selection
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    assert parse_selection(["s=1", "t=0", "c=0,2", "z=20:80", "y=:64", "x=-8:"]) == {
        "s": 1, "t": 0, "c": [0, 2], "z": slice(20, 80), "y": slice(None, 64), "x": slice(-8, None),
    }
    for invalid in (["z"], ["z=a"], ["z=0:8:2"], ["z=0", "z=1"]):
        with pytest.raises(ValueError):
            parse_selection(invalid)

    calls = []
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        automatic_segmentation, "automatic_instance_segmentation", lambda **kwargs: calls.append(kwargs)
    )

    path = str(container_folder / "a.ome.zarr")
    command = ["inference", "segmentation", "-i", path, "-o", path, "--label_name", "result"]
    result = CliRunner().invoke(cli, [*command, "--select", "y=4:20", "--select", "x=:16"])
    assert result.exit_code == 0, result.output
    selection = calls[0]["selection"]
    assert selection.region(("y", "x")) == {"y": (4, 20), "x": (0, 16)}

    # An invalid selection is found before the model is loaded.
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", _fail_to_load_model)
    for select, message in (("y=4:99", "out of bounds"), ("q=0", "has the axes"), ("y", "expected '<axis>=<value>'")):
        result = CliRunner().invoke(cli, [*command, "--select", select])
        assert result.exit_code != 0 and message in result.output, result.output
    result = CliRunner().invoke(cli, [
        "inference", "segmentation", "-i", str(container_folder / "c.tif"), "-o", str(tmp_path / "out.tif"),
        "--select", "y=4:20",
    ])
    assert result.exit_code != 0 and "needs the axis names" in result.output, result.output


def test_inference_segmentation_skips_existing_outputs_before_loading_the_model(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from micro_sam._cli import cli
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", _fail_to_load_model)
    image_path, output_path = str(tmp_path / "image.tif"), str(tmp_path / "seg.tif")
    imageio.imwrite(image_path, binary_blobs(32, rng=0).astype("uint8"))
    imageio.imwrite(output_path, binary_blobs(32, rng=1).astype("uint8"))

    result = CliRunner().invoke(cli, ["inference", "segmentation", "-i", image_path, "-o", output_path])
    assert result.exit_code == 0, result.output
    assert "already stored" in result.output


def test_inference_segmentation_views_a_stored_result(monkeypatch, tmp_path):
    from click.testing import CliRunner

    import micro_sam._cli as micro_sam_cli
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    viewed = []
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", _fail_to_load_model)
    monkeypatch.setattr(micro_sam_cli, "_view_result", lambda *args, **kwargs: viewed.append(args))
    image_path, output_path = str(tmp_path / "image.tif"), str(tmp_path / "seg.tif")
    stored = binary_blobs(32, rng=1).astype("uint8")
    imageio.imwrite(image_path, binary_blobs(32, rng=0).astype("uint8"))
    imageio.imwrite(output_path, stored)

    result = CliRunner().invoke(
        micro_sam_cli.cli, ["inference", "segmentation", "-i", image_path, "-o", output_path, "--view"]
    )
    assert result.exit_code == 0, result.output
    (path, key, segmentation), = viewed
    assert path == image_path and key is None
    np.testing.assert_array_equal(segmentation, stored)


def test_apg_ndim_override_applies_to_the_selected_image(tmp_path):
    from micro_sam._cli import _get_input_ndim
    from micro_sam._test_util import write_ome_zarr

    path = str(tmp_path / "data.ome.zarr")
    write_ome_zarr(path, np.zeros((2, 2, 6, 16, 16), dtype="uint8"), axes="tczyx")
    assert _get_input_ndim(path, None, 2, {"t": 0, "c": 1, "z": 2}) == 2
    assert _get_input_ndim(path, None, 3, {"t": 0, "c": 1}) == 3


def test_inference_segmentation_apg_reads_the_dimensionality_of_hdf5(monkeypatch, tmp_path):
    import h5py
    from click.testing import CliRunner

    from micro_sam._cli import cli
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    built = []
    monkeypatch.setattr(
        automatic_segmentation, "get_predictor_and_segmenter", lambda **kwargs: built.append(kwargs) or (None, None)
    )
    monkeypatch.setattr(automatic_segmentation, "automatic_instance_segmentation", lambda **kwargs: None)
    image_path = str(tmp_path / "volume.h5")
    with h5py.File(image_path, "w") as f:
        f.create_dataset("raw", data=np.zeros((4, 16, 16), dtype="uint8"))

    result = CliRunner().invoke(cli, [
        "inference", "segmentation", "-i", image_path, "-k", "raw", "-o", str(tmp_path / "seg.tif"), "--engine", "apg",
    ])
    assert result.exit_code == 0, result.output
    assert built[0]["ndim"] == 3


def test_v1_automatic_segmentation_skips_existing_outputs_before_loading_the_model(monkeypatch, tmp_path, capsys):
    import micro_sam.v1.automatic_segmentation as automatic_segmentation

    monkeypatch.setattr(automatic_segmentation, "get_sam_model", _fail_to_load_model)
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", _fail_to_load_model)
    image_path, output_path = str(tmp_path / "image.tif"), str(tmp_path / "seg.tif")
    imageio.imwrite(image_path, binary_blobs(32, rng=0).astype("uint8"))
    imageio.imwrite(output_path, binary_blobs(32, rng=1).astype("uint8"))

    automatic_segmentation.main(["-i", image_path, "-o", output_path])
    assert "already stored" in capsys.readouterr().out


def test_v1_automatic_segmentation_recomputes_a_partial_label_image(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from micro_sam._test_util import write_ome_zarr
    import micro_sam.v1.automatic_segmentation as automatic
    from micro_sam._io import resolve_selection, write_segmentation

    path = str(tmp_path / "image.ome.zarr")
    image = np.ones((32, 32), dtype="uint8")
    write_ome_zarr(path, image)
    crop = resolve_selection(path, selection={"y": slice(0, 16)})
    write_segmentation(path, image[:16], "cells", selection=crop)

    segmenter = SimpleNamespace(initialize=lambda **kwargs: None, generate=lambda: image.copy())
    monkeypatch.setattr(automatic, "precompute_image_embeddings", lambda **kwargs: None)
    monkeypatch.setattr(automatic, "get_predictor_and_segmenter", lambda **kwargs: (None, segmenter))
    automatic.main(["-i", path, "-o", path, "--label_name", "cells", "--mode", "amg"])

    # The second run must find the complete result without needing a predictor.
    result = automatic.automatic_instance_segmentation(None, None, path, path, label_name="cells")
    np.testing.assert_array_equal(result, image)


def test_inference_pixel_classification_skips_existing_outputs(monkeypatch, tmp_path, container_folder):
    from click.testing import CliRunner

    import micro_sam._cli as micro_sam_cli
    import micro_sam.pixel_classification as pixel_classification

    calls = []

    def _predict(**kwargs):
        calls.append(kwargs["images"])
        return [util.load_image_data(path, key=kwargs["image_key"]) for path in kwargs["images"]]

    loaded = []

    def _load_model(*args):
        loaded.append(args)
        return None, None, None, "hvit_t", None, None

    monkeypatch.setattr(micro_sam_cli, "_classifier_predictor", _load_model)
    monkeypatch.setattr(pixel_classification, "run_prediction_with_pixel_classifier", _predict)

    out = tmp_path / "out"
    out.mkdir()
    imageio.imwrite(out / "a.tif", imageio.imread(container_folder / "c.tif"))
    args = [
        "inference", "pixel-classification", "-i", str(container_folder), "--pattern", "*", "-o", str(out),
        "--classifier", "rf.joblib",
    ]
    runner = CliRunner()

    result = runner.invoke(micro_sam_cli.cli, args)
    assert result.exit_code == 0, result.output
    assert calls == [[str(container_folder / name) for name in ("b.ome.zarr", "c.tif")]]
    assert "already stored" in result.output

    # All results exist now, so nothing is computed and the model is not loaded.
    result = runner.invoke(micro_sam_cli.cli, args)
    assert result.exit_code == 0, result.output
    assert len(calls) == 1 and len(loaded) == 1

    result = runner.invoke(micro_sam_cli.cli, args + ["--overwrite"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 2 and len(calls[-1]) == 3

    path = str(container_folder / "a.ome.zarr")
    rf_path = tmp_path / "rf.joblib"
    rf_path.write_bytes(b"classifier")
    args = ["inference", "pixel-classification", "-i", path, "-o", path, "--classifier", str(rf_path)]
    result = runner.invoke(micro_sam_cli.cli, args)
    assert result.exit_code == 0, result.output
    # The default name has the postfix of the command, so it differs from the name of a segmentation.
    label_key = "labels/a_pixel_classification"
    np.testing.assert_array_equal(util.load_image_data(path, key=label_key), util.load_image_data(path))

    step, = z5py.File(path, mode="r")[label_key].attrs["provenance:steps"]
    assert step["name"] == "Pixel classification"
    assert step["parameters"]["model_type"] == "hvit_t"
    image, classifier = step["inputs"]
    assert image["path"] == "." and image["name"] == "image"
    assert classifier["id"] == "rf.joblib" and classifier["checksum"].startswith("xxh128:")


def test_inference_object_classification_resolves_containers(monkeypatch, tmp_path, container_folder):
    from click.testing import CliRunner

    import micro_sam._cli as micro_sam_cli
    import micro_sam.object_classification as object_classification

    calls = []

    def _predict(**kwargs):
        calls.append(kwargs)
        return [util.load_image_data(path, key=kwargs["segmentation_key"], is_segmentation=True)
                for path in kwargs["segmentations"]]

    monkeypatch.setattr(micro_sam_cli, "_classifier_predictor", lambda *args: (None, None, None, "hvit_t", None, None))
    monkeypatch.setattr(object_classification, "run_prediction_with_object_classifier", _predict)

    out = str(tmp_path / "out")
    result = CliRunner().invoke(micro_sam_cli.cli, [
        "inference", "object-classification", "-i", str(container_folder), "--pattern", "*.zarr",
        "-s", str(container_folder), "--segmentation_pattern", "*.zarr", "-o", out, "--classifier", "rf.joblib",
    ])
    assert result.exit_code == 0, result.output
    expected = [str(container_folder / name) for name in ("a.ome.zarr", "b.ome.zarr")]
    assert calls[0]["images"] == expected and calls[0]["segmentations"] == expected
    assert sorted(os.listdir(out)) == ["a.tif", "b.tif"]


def test_annotator_batch_forwards_the_keys(monkeypatch, tmp_path, container_folder):
    from click.testing import CliRunner

    import importlib
    from micro_sam._cli import cli

    # The package exports functions with the same names as these modules.
    batch_annotator = importlib.import_module("micro_sam.sam_annotator.batch_annotator")
    object_classifier = importlib.import_module("micro_sam.sam_annotator.object_classifier")

    calls = []
    monkeypatch.setattr(batch_annotator, "image_folder_annotator", lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(object_classifier, "batch_object_classifier", lambda *args, **kwargs: calls.append(args))

    runner = CliRunner()
    command = ["annotator", "batch", "-i", str(container_folder), "-o", str(tmp_path / "out")]
    result = runner.invoke(cli, [*command, "-k", "s0", "--segmentation_key", "labels/cells"])
    assert result.exit_code == 0, result.output
    assert (calls[-1]["key"], calls[-1]["segmentation_key"]) == ("s0", "labels/cells")

    result = runner.invoke(cli, [
        *command, "--task", "object-classification", "-p", "*.zarr",
        "--initial_segmentation_folder", str(container_folder), "--initial_segmentation_pattern", "*.zarr",
    ])
    assert result.exit_code == 0, result.output
    expected = [str(container_folder / name) for name in ("a.ome.zarr", "b.ome.zarr")]
    assert list(calls[-1][:2]) == [expected, expected]


def test_v1_automatic_segmentation_forwards_the_mask(monkeypatch):
    import micro_sam.v1.automatic_segmentation as v1_automatic_segmentation

    calls = []
    monkeypatch.setattr(v1_automatic_segmentation, "main", lambda argv: calls.append(argv))
    command = ["v1", "automatic_segmentation", "-i", "image.tif", "-o", "out.tif"]
    result = CliRunner().invoke(cli, [*command, "--mask_path", "mask.tif", "--mask_key", "data"])
    assert result.exit_code == 0, result.output
    assert calls[-1][-4:] == ["--mask_path", "mask.tif", "--mask_key", "data"]


def test_automatic_segmentation_pairs_masks_and_forwards_parameters(tmp_path, monkeypatch):
    import numpy as np
    import micro_sam.v2.automatic_segmentation as automatic_segmentation

    calls = []
    monkeypatch.setattr(automatic_segmentation, "get_predictor_and_segmenter", lambda **kwargs: (None, object()))
    monkeypatch.setattr(
        automatic_segmentation, "automatic_instance_segmentation", lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(util, "load_image_data", lambda path, key=None: np.zeros((8, 8), dtype="uint8"))
    for folder in ("images", "masks"):
        (tmp_path / folder).mkdir()
        for name in ("b.tif", "a.tif"):
            (tmp_path / folder / name).touch()

    runner = CliRunner()
    command = ["inference", "segmentation", "-i", str(tmp_path / "images"), "--pattern", "*.tif"]
    result = runner.invoke(cli, [
        *command, "-o", str(tmp_path / "out"), "--mask", str(tmp_path / "masks"), "--mask_pattern", "*.tif",
        "--mode", "dense", "--beta", "0.6", "--foreground_threshold=0.5",
    ])
    assert result.exit_code == 0, result.output
    assert [os.path.basename(call["mask_path"]) for call in calls] == ["a.tif", "b.tif"]
    assert [os.path.basename(call["output_path"]) for call in calls] == ["a.tif", "b.tif"]
    assert calls[0]["beta"] == 0.6 and calls[0]["foreground_threshold"] == 0.5 and calls[0]["mode"] == "dense"

    # Each input needs its own mask.
    result = runner.invoke(cli, [*command, "-o", str(tmp_path / "out"), "--mask", str(tmp_path / "masks" / "a.tif")])
    assert result.exit_code != 0 and "must match" in result.output
