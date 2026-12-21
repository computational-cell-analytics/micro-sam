import os
import sys
import platform
import unittest
from shutil import rmtree
from subprocess import run

import z5py
import pytest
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
            ["inference", "segmentation"], ["inference", "tracking"],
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
        (["--tile_shape", "none", "--overlap", "none"], ((0, 0), (0, 0))),
    ]:
        result = runner.invoke(cli, ["precompute-embeddings", "-i", "image.tif", "-e", "embeddings.zarr", *options])
        assert result.exit_code == 0, result.output
        assert (calls[-1]["tile_shape"], calls[-1]["halo"]) == expected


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
