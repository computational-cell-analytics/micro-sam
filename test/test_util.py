import os
import unittest
import warnings
from shutil import rmtree
from unittest import mock
from urllib.parse import urlparse

import numpy as np
import requests
import torch
import zarr

from requests.adapters import HTTPAdapter
from skimage.data import binary_blobs
from urllib3.util.retry import Retry
from skimage.measure import label
from micro_sam.util import VIT_T_SUPPORT, SamPredictor, get_cache_directory, get_sam_model, set_precomputed


class TestUtil(unittest.TestCase):
    model_type = "vit_t" if VIT_T_SUPPORT else "vit_b"
    tmp_folder = "tmp-files"

    def setUp(self):
        os.makedirs(self.tmp_folder, exist_ok=True)

    def tearDown(self):
        rmtree(self.tmp_folder)

    # Check that all models can be downloaded.
    def test_model_registry(self):
        from micro_sam.util import MICRO_SAM_URL, models

        # The model hosts can respond slowly or drop connections under load, so the requests are retried.
        retries = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retries))

        unavailable_hosts = set()

        def is_available(url):
            host = urlparse(url).netloc
            if host in unavailable_hosts:
                return False
            try:
                # Hypha rejects HEAD requests with HTTP 405. A streamed GET request fetches only the headers.
                with session.get(url, stream=True, allow_redirects=True, timeout=60) as response:
                    status_code = response.status_code
            except requests.RequestException:
                status_code = None
            if status_code is None or status_code >= 500:
                unavailable_hosts.add(host)
                return False
            self.assertLess(status_code, 400, f"The URL {url} returned HTTP {status_code}.")
            return True

        registry = models()
        for name in registry.registry.keys():
            urls = [registry.get_url(name)]
            # The models on Hypha have a copy on HuggingFace, see 'fetch_model_file'.
            if urls[0].startswith("https://hypha.aicell.io/"):
                urls.append(f"{MICRO_SAM_URL}/micro_sam/{name}.pt")
            unavailable_urls = [url for url in urls if not is_available(url)]
            self.assertLess(len(unavailable_urls), len(urls), f"The model '{name}' is not available: {urls}")
            if unavailable_urls:
                warnings.warn(f"The model '{name}' is not available from {unavailable_urls}.")

    def test_fetch_model_file_fallback(self):
        from micro_sam.util import MICRO_SAM_URL, fetch_model_file, models

        name = "vit_t_lm_decoder"
        hypha_url = models().urls[name]
        self.assertTrue(hypha_url.startswith("https://hypha.aicell.io/"))
        content = b"weights"
        known_hash = "9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"

        def make_download(hypha_result):
            def download(url, output_file, pooch):
                urls.append(url)
                result = hypha_result if url == hypha_url else content
                if isinstance(result, Exception):
                    raise result
                with open(output_file, "wb") as f:
                    f.write(result)
            return download

        # The fallback runs only if Hypha is not available or serves a wrong file.
        failure = requests.exceptions.ConnectionError("not available")
        for i, (hypha_result, n_hypha) in enumerate(((content, 1), (failure, 3), (b"wrong", 3))):
            urls, registry = [], models()
            registry.path = os.path.join(self.tmp_folder, f"models_{i}")
            registry.registry[name] = known_hash
            download = make_download(hypha_result)
            with mock.patch("pooch.core.choose_downloader", return_value=download), mock.patch("time.sleep"):
                path = fetch_model_file(registry, name)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), content)
            self.assertEqual(urls[:n_hypha], [hypha_url] * n_hypha)
            expected = [] if n_hypha == 1 else [f"{MICRO_SAM_URL}/micro_sam/{name}.pt"]
            self.assertEqual(urls[n_hypha:], expected)

    def test_get_sam_model(self):
        from micro_sam.util import get_sam_model

        def check_predictor(predictor):
            self.assertTrue(isinstance(predictor, SamPredictor))
            self.assertEqual(predictor.model_type, self.model_type)
            self.assertTrue(predictor._hash.startswith("xxh128"))

        # Check predictor with download.
        predictor = get_sam_model(model_type=self.model_type)
        check_predictor(predictor)

        # Check predictor with checkpoint path (using the cached model).
        checkpoint_path = os.path.join(get_cache_directory(), "models", self.model_type)
        predictor = get_sam_model(model_type=self.model_type, checkpoint_path=checkpoint_path)
        check_predictor(predictor)

        # Check predictor for one of our models.
        model_type = self.model_type + "_lm"
        predictor = get_sam_model(model_type=model_type)
        check_predictor(predictor)

    def test_compute_iou(self):
        from micro_sam.util import compute_iou

        x1, x2 = np.zeros((32, 32), dtype="uint32"), np.zeros((32, 32), dtype="uint32")
        x1[:16] = 1
        x2[16:] = 1

        self.assertTrue(np.isclose(compute_iou(x1, x1), 1.0))
        self.assertTrue(np.isclose(compute_iou(x1, x2), 0.0))

        n_samples = 10
        for _ in range(n_samples):
            x1, x2 = (np.random.rand(32, 32) > 0.5), (np.random.rand(32, 32) > 0.5)
            self.assertTrue(0.0 < compute_iou(x1, x2) < 1.0)

    def test_apply_nms_tiled_border_masks(self):
        from micro_sam.util import apply_nms

        predictions = [
            {
                "segmentation": torch.ones((4, 4), dtype=torch.bool),
                "bbox": [0, 0, 4, 4],
                "global_bbox": [0, 0, 4, 4],
                "predicted_iou": 1.0,
                "stability_score": 1.0,
            },
            {
                "segmentation": torch.ones((4, 2), dtype=torch.bool),
                "bbox": [0, 0, 2, 4],
                "global_bbox": [5, 0, 2, 4],
                "predicted_iou": 1.0,
                "stability_score": 1.0,
            },
        ]

        segmentation = apply_nms(predictions, min_size=0)

        self.assertEqual(segmentation.shape, (4, 7))
        self.assertEqual(segmentation.max(), 2)

    def _check_predictor_initialization(self, predictor, embeddings, i=None, tile_id=None):
        # We need to do a full reset of the predictor; the orginal_size and input_size
        # are not being reset.
        predictor.reset_image()
        predictor.input_size = None
        predictor.original_size = None

        set_precomputed(predictor, embeddings, i=i, tile_id=tile_id)
        self.assertTrue(predictor.is_image_set)
        self.assertEqual(predictor.features.shape, (1, 256, 64, 64))
        self.assertTrue(predictor.original_size is not None)
        self.assertTrue(predictor.input_size is not None)

        predictor.reset_image()
        predictor.input_size = None
        predictor.original_size = None

    def test_precompute_image_embeddings(self):
        from micro_sam.util import precompute_image_embeddings

        # Load model and create test data.
        predictor = get_sam_model(model_type=self.model_type)
        input_ = np.random.rand(512, 512).astype("float32")

        # Compute the image embeddings without save path.
        embeddings = precompute_image_embeddings(predictor, input_)
        self._check_predictor_initialization(predictor, embeddings)

        # Compute the image embeddings with save path.
        save_path = os.path.join(self.tmp_folder, "emebd.zarr")
        embeddings = precompute_image_embeddings(predictor, input_, save_path=save_path)
        self._check_predictor_initialization(predictor, embeddings)

        # Check the contents of the saved embeddings.
        self.assertTrue(os.path.exists(save_path))
        f = zarr.open(save_path, mode="r")
        self.assertIn("features", f)
        self.assertEqual(f["features"].shape, (1, 256, 64, 64))

        # Check that everything still works when we load the image embeddings from file.
        embeddings = precompute_image_embeddings(predictor, input_, save_path=save_path)
        self._check_predictor_initialization(predictor, embeddings)

    def test_precompute_image_embeddings_3d(self):
        from micro_sam.util import precompute_image_embeddings

        # Load model and create test data.
        predictor = get_sam_model(model_type=self.model_type)
        input_ = np.random.rand(3, 512, 512).astype("float32")

        # Compute the image embeddings without save path.
        # We run this test with a batch size of 2.
        embeddings = precompute_image_embeddings(predictor, input_, ndim=3, batch_size=2)
        for i in range(input_.shape[0]):
            self._check_predictor_initialization(predictor, embeddings, i=i)

        # Compute the image embeddings with save path.
        save_path = os.path.join(self.tmp_folder, "emebd.zarr")
        embeddings = precompute_image_embeddings(predictor, input_, save_path=save_path, ndim=3)
        for i in range(input_.shape[0]):
            self._check_predictor_initialization(predictor, embeddings, i=i)

        # Check the contents of the saved embeddings.
        self.assertTrue(os.path.exists(save_path))
        f = zarr.open(save_path, mode="r")
        self.assertIn("features", f)
        self.assertEqual(f["features"].shape, (3, 1, 256, 64, 64))

        # Check that everything still works when we load the image embeddings from file.
        embeddings = precompute_image_embeddings(predictor, input_, save_path=save_path, ndim=3)
        for i in range(input_.shape[0]):
            self._check_predictor_initialization(predictor, embeddings, i=i)

    def test_precompute_image_embeddings_tiled(self):
        from micro_sam.util import precompute_image_embeddings

        # Load model and create test data.
        predictor = get_sam_model(model_type=self.model_type)
        tile_shape, halo = (256, 256), (16, 16)
        input_ = np.random.rand(512, 512).astype("float32")

        # Compute the image embeddings without save path.
        # We run this test with a batch size of 2.
        embeddings = precompute_image_embeddings(predictor, input_, tile_shape=tile_shape, halo=halo, batch_size=2)
        for tile_id in range(4):
            self._check_predictor_initialization(predictor, embeddings, tile_id=tile_id)

        # Compute the image embeddings with save path.
        save_path = os.path.join(self.tmp_folder, "emebd.zarr")
        precompute_image_embeddings(predictor, input_, save_path=save_path, tile_shape=tile_shape, halo=halo)
        for tile_id in range(4):
            self._check_predictor_initialization(predictor, embeddings, tile_id=tile_id)

        # Check the contents of the saved embeddings.
        self.assertTrue(os.path.exists(save_path))
        f = zarr.open(save_path, mode="r")
        self.assertIn("features", f)
        self.assertEqual(len(f["features"]), 4)

        # Check that everything still works when we load the image embeddings from file.
        precompute_image_embeddings(predictor, input_, save_path=save_path, tile_shape=tile_shape, halo=halo)
        for tile_id in range(4):
            self._check_predictor_initialization(predictor, embeddings, tile_id=tile_id)

    def test_precompute_image_embeddings_tiled_3d(self):
        from micro_sam.util import precompute_image_embeddings

        # Load model and create test data.
        predictor = get_sam_model(model_type=self.model_type)
        tile_shape, halo = (256, 256), (16, 16)
        input_ = np.random.rand(2, 512, 512).astype("float32")

        # Compute the image embeddings without save path.
        # We run this test with a batch size of 2.
        embeddings = precompute_image_embeddings(predictor, input_, tile_shape=tile_shape, halo=halo, batch_size=2)
        for i in range(2):
            for tile_id in range(4):
                self._check_predictor_initialization(predictor, embeddings, i=i, tile_id=tile_id)

        # Compute the image embeddings with save path.
        save_path = os.path.join(self.tmp_folder, "emebd.zarr")
        embeddings = precompute_image_embeddings(
            predictor, input_, save_path=save_path, tile_shape=tile_shape, halo=halo
        )
        for i in range(2):
            for tile_id in range(4):
                self._check_predictor_initialization(predictor, embeddings, i=i, tile_id=tile_id)

        # Check the contents of the saved embeddings.
        self.assertTrue(os.path.exists(save_path))
        f = zarr.open(save_path, mode="r")
        self.assertIn("features", f)
        self.assertEqual(len(f["features"]), 4)

        # Check that everything still works when we load the image embeddings from file.
        embeddings = precompute_image_embeddings(
            predictor, input_, save_path=save_path, tile_shape=tile_shape, halo=halo
        )
        for i in range(2):
            for tile_id in range(4):
                self._check_predictor_initialization(predictor, embeddings, i=i, tile_id=tile_id)

    def test_segmentation_to_one_hot(self):
        from micro_sam.util import segmentation_to_one_hot

        labels = label(binary_blobs(256, blob_size_fraction=0.05, volume_fraction=0.15))
        label_ids = np.unique(labels)[1:]

        mask = segmentation_to_one_hot(labels.astype("int64"), label_ids).numpy()

        expected_mask = np.zeros((len(label_ids), 1) + labels.shape, dtype="float32")
        for idx, label_id in enumerate(label_ids):
            expected_mask[idx, 0, labels == label_id] = 1
        self.assertEqual(expected_mask.shape, mask.shape)

        self.assertTrue(np.allclose(mask, expected_mask))

    def test_get_device(self):
        from micro_sam.util import get_device

        # check that device without argument works
        get_device()

        # check passing device as string
        device = get_device("cpu")
        self.assertEqual(device, "cpu")

        # check passing device as torch.device works
        device = get_device(torch.device("cpu"))
        self.assertTrue(isinstance(device, torch.device))
        self.assertEqual(device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
