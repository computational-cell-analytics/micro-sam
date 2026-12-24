import os
import time
import tempfile
import unittest
import threading
from unittest import mock

import numpy as np

import torch

from bioimage_cpp.utils import Blocking

import micro_sam.v2.batched_inference as batched_inference
from micro_sam.v2.prompt_based_segmentation import TiledPromptableSegmentation3D
from micro_sam.v2.batched_inference import _run_batched_pipeline


class ArrayWithAttrs:
    def __init__(self, data, **attrs):
        self.data = np.asarray(data)
        self.attrs = attrs
        self.shape = self.data.shape

    def __array__(self, dtype=None):
        return np.asarray(self.data, dtype=dtype)

    def __getitem__(self, index):
        return self.data[index]


class Group(dict):
    def __init__(self, *args, **attrs):
        super().__init__(*args)
        self.attrs = attrs


class FakeVideoBackbone(torch.nn.Module):
    """Stand-in encoder whose positional encodings depend only on the input shape."""

    def __init__(self, channels=2, levels=2):
        super().__init__()
        self.channels = channels
        self.levels = levels
        self.forward_calls = 0

    def forward_image(self, batch):
        self.forward_calls += 1
        batch_size = batch.shape[0]
        height, width = batch.shape[-2:]
        pos_enc, fpn = [], []
        for level in range(self.levels):
            size = (height // (2 ** level), width // (2 ** level))
            grid = torch.arange(size[0] * size[1], dtype=torch.float32).reshape(1, 1, *size)
            pos_enc.append(grid.repeat(batch_size, self.channels, 1, 1))
            fpn.append(batch[:, :1, :size[0], :size[1]].repeat(1, self.channels, 1, 1).clone())
        return {"vision_features": fpn[0].clone(), "vision_pos_enc": pos_enc, "backbone_fpn": fpn}


class TestVolumeNormalization(unittest.TestCase):
    def test_rgb_bounds_are_channelwise_and_loadable(self):
        from micro_sam.v2.normalization import compute_percentile_bounds
        from micro_sam.v2.models._video_predictor import _load_frame_as_tensor

        volume = np.random.default_rng(0).random((3, 4, 8, 3)).astype("float32")
        bounds = batched_inference._volume_normalization_bounds(volume)
        expected = compute_percentile_bounds(volume, axis=(0, 1, 2))

        for bound, expected_bound in zip(bounds, expected):
            self.assertEqual(bound.shape, (1, 1, 3))
            np.testing.assert_array_equal(bound, expected_bound[0])

        frame = _load_frame_as_tensor(volume[0], image_size=8, bounds=bounds)
        self.assertEqual(frame.shape, (3, 8, 8))

    def test_grayscale_bounds_keep_their_frame_compatible_shape(self):
        volume = np.arange(3 * 4 * 8, dtype="float32").reshape(3, 4, 8)
        bounds = batched_inference._volume_normalization_bounds(volume)

        self.assertEqual(tuple(bound.shape for bound in bounds), ((1, 1, 1), (1, 1, 1)))

    def test_custom_normalization_replaces_the_percentiles(self):
        from micro_sam.v2.normalization import to_image
        from micro_sam.v2.models._video_predictor import _load_frame_as_tensor

        frame = np.random.default_rng(0).random((8, 8, 3)).astype("float32") * 100
        calls = []

        def normalization(data):
            calls.append(data.shape)
            # Values above 1 are clipped.
            return data / 50

        expected = np.clip(frame / 50, 0, 1)
        tensor = _load_frame_as_tensor(frame, image_size=8, bounds=None, normalization=normalization)
        np.testing.assert_allclose(tensor.numpy(), expected.transpose(2, 0, 1), atol=1e-6)

        # A grayscale frame is passed on as it is and repeated into the three channels afterwards.
        tensor = _load_frame_as_tensor(frame[..., 0], image_size=8, normalization=normalization)
        np.testing.assert_allclose(tensor.numpy(), np.stack([expected[..., 0]] * 3), atol=1e-6)

        image = to_image(frame, normalization=normalization)
        self.assertEqual(image.dtype, np.uint8)
        np.testing.assert_array_equal(image, np.round(expected * 255).astype("uint8"))
        self.assertEqual(calls, [(8, 8, 3), (8, 8), (8, 8, 3)])

    def test_custom_normalization_must_keep_the_shape(self):
        from micro_sam.v2.normalization import apply_normalization

        with self.assertRaisesRegex(ValueError, "keep the shape"):
            apply_normalization(lambda data: data[..., 0], np.zeros((4, 4, 3), dtype="float32"))

    def test_embeddings_are_not_stored_with_a_custom_normalization(self):
        with self.assertRaisesRegex(ValueError, "custom normalization"):
            batched_inference._compute_embeddings(
                np.zeros((8, 8), dtype="float32"), None, 2, None, None, Group(), None, False, None, None,
                normalization=lambda data: data,
            )

    def test_embedding_cache_distinguishes_normalization_bounds(self):
        from micro_sam.v2.util import precompute_image_embeddings

        predictor = FakeVideoBackbone()
        predictor.image_size = 8
        predictor.model_type = "hvit_t"
        predictor.model_name = "hvit_t"
        predictor.device = "cpu"
        volume = np.linspace(0.0, 1.0, 2 * 4 * 8, dtype="float32").reshape(2, 4, 8)
        bounds = (np.array([[[0.0]]], dtype="float32"), np.array([[[1.0]]], dtype="float32"))
        other_bounds = (np.array([[[0.0]]], dtype="float32"), np.array([[[2.0]]], dtype="float32"))

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "embeddings.zarr")
            first = precompute_image_embeddings(
                predictor, volume, save_path=save_path, ndim=3, batch_size=2, norm_bounds=bounds, verbose=False,
            )["features"].copy()
            first_calls = predictor.forward_calls
            cached = precompute_image_embeddings(
                predictor, volume, save_path=save_path, ndim=3, batch_size=2, norm_bounds=bounds, verbose=False,
            )["features"].copy()
            changed = precompute_image_embeddings(
                predictor, volume, save_path=save_path, ndim=3, batch_size=2,
                norm_bounds=other_bounds, verbose=False,
            )["features"].copy()

        self.assertEqual(predictor.forward_calls, first_calls + 1)
        np.testing.assert_array_equal(cached, first)
        self.assertFalse(np.array_equal(changed, first))

    def test_the_input_is_not_hashed_with_a_given_or_a_temporary_data_signature(self):
        from micro_sam.util import TEMPORARY_DATA_SIGNATURE, _open_embeddings
        from micro_sam.v2.util import precompute_image_embeddings

        def stored_signature(embeddings):
            return _open_embeddings(embeddings.path, mode="r").attrs["data_signature"]

        predictor = FakeVideoBackbone()
        predictor.image_size = 8
        predictor.model_type = predictor.model_name = "hvit_t"
        predictor.device = "cpu"
        volume = np.random.default_rng(0).random((2, 16, 16)).astype("float32")
        kwargs = dict(ndim=3, tile_shape=(2, 8, 8), halo=(0, 0, 0), batch_size=2, verbose=False)

        with mock.patch("micro_sam.util._compute_data_signature", side_effect=AssertionError("The input was hashed.")):
            with tempfile.TemporaryDirectory() as tmpdir:
                save_path = os.path.join(tmpdir, "embeddings.zarr")
                for _ in range(2):  # The second call checks the stored signature.
                    with precompute_image_embeddings(
                        predictor, volume, save_path=save_path, data_signature="given", **kwargs
                    ) as embeddings:
                        self.assertEqual(stored_signature(embeddings), "given")

            # Without a save path, lazy embeddings are in a temporary store.
            with precompute_image_embeddings(predictor, volume, lazy_loading=True, **kwargs) as embeddings:
                self.assertEqual(stored_signature(embeddings), TEMPORARY_DATA_SIGNATURE)

    def test_tiled_embeddings_skip_the_tiles_outside_of_the_mask(self):
        from micro_sam.v2.util import precompute_image_embeddings

        predictor = FakeVideoBackbone()
        predictor.image_size = 8
        predictor.model_type = predictor.model_name = "hvit_t"
        predictor.device = "cpu"
        volume = np.random.default_rng(0).random((2, 16, 16)).astype("float32")
        mask = np.zeros(volume.shape, dtype=bool)
        mask[1, :4, :4] = True
        kwargs = dict(ndim=3, tile_shape=(2, 8, 8), halo=(0, 0, 0), batch_size=2, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs["save_path"] = os.path.join(tmpdir, "embeddings.zarr")
            with precompute_image_embeddings(predictor, volume, mask=mask, **kwargs) as embeddings:
                self.assertEqual(sorted(embeddings["features"].keys()), ["0"])
            calls = predictor.forward_calls
            precompute_image_embeddings(predictor, volume, mask=mask, **kwargs).close()
            self.assertEqual(predictor.forward_calls, calls)

            # Embeddings with a mask lack tiles, so they are computed again without the mask.
            with self.assertWarnsRegex(UserWarning, "do not match"):
                with precompute_image_embeddings(predictor, volume, **kwargs) as embeddings:
                    self.assertEqual(sorted(embeddings["features"].keys()), ["0", "1", "2", "3"])


class TestSharedPositionalEncoding(unittest.TestCase):
    """The encodings are shape-determined, so only one copy is computed, stored and read back."""

    def test_forward_copies_one_encoding_per_batch(self):
        model = FakeVideoBackbone()
        items = [{"tensor": torch.full((1, 8, 8), float(index)), "original_size": (8, 8)} for index in range(3)]
        results = batched_inference._forward_video_batch(model, items, torch.device("cpu"))

        self.assertEqual(len(results), 3)
        for result in results:
            for level in result["pos_enc"]:
                self.assertEqual(level.shape[0], 1)
        # Every item shares the identical arrays, so nothing is copied per slice.
        for result in results[1:]:
            for shared, other in zip(results[0]["pos_enc"], result["pos_enc"]):
                self.assertIs(shared, other)
        # The features differ per item.
        self.assertFalse(np.array_equal(results[0]["fpn"][0], results[-1]["fpn"][0]))

    def test_shape_check_rejects_other_encodings(self):
        level, other_level = np.zeros((1, 2, 4, 4), dtype="float32"), np.zeros((1, 2, 8, 8), dtype="float32")
        batched_inference._check_pos_enc_shapes([level], [level])
        for computed, stored in [([other_level], [level]), ([level], [level, level])]:
            with self.assertRaises(RuntimeError):
                batched_inference._check_pos_enc_shapes(computed, stored)

    def test_shared_reader_ignores_the_slice_index(self):
        from micro_sam.v2.util import _shared_pos_enc

        level = np.arange(2 * 3 * 4, dtype="float32").reshape(1, 1, 2, 3, 4)
        np.testing.assert_array_equal(_shared_pos_enc(level), level[0])
        self.assertEqual(_shared_pos_enc(level).shape, (1, 2, 3, 4))


class TestBatchedPipeline(unittest.TestCase):
    def test_pipeline_batches_and_writes_all_jobs(self):
        outputs = {}
        progress = []
        progress_threads = []

        def predict(model, items, device):
            self.assertEqual(device, torch.device("cpu"))
            return [value + model for value in items]

        def update_progress(update):
            progress.append(update)
            progress_threads.append(threading.get_ident())

        _run_batched_pipeline(
            jobs=range(7),
            model_devices=[(3, torch.device("cpu"))],
            batch_sizes=[3],
            load_fn=lambda value: 2 * value,
            predict_fn=predict,
            write_fn=outputs.__setitem__,
            num_prefetch_workers=2,
            update_progress=update_progress,
        )

        self.assertEqual(outputs, {index: 2 * index + 3 for index in range(7)})
        self.assertEqual(sum(progress), 7)
        self.assertEqual(set(progress_threads), {threading.get_ident()})

    def test_pipeline_writes_with_multiple_workers(self):
        outputs = {}
        writer_threads = set()
        lock = threading.Lock()

        def predict(model, items, device):
            return [value + model for value in items]

        def write(job, prediction):
            # Slow writes so the queue actually spreads over the writers.
            time.sleep(0.01)
            with lock:
                outputs[job] = prediction
                writer_threads.add(threading.get_ident())

        _run_batched_pipeline(
            jobs=range(16),
            model_devices=[(3, torch.device("cpu"))],
            batch_sizes=[2],
            load_fn=lambda value: 2 * value,
            predict_fn=predict,
            write_fn=write,
            num_prefetch_workers=2,
            num_write_workers=3,
        )

        self.assertEqual(outputs, {index: 2 * index + 3 for index in range(16)})
        self.assertGreater(len(writer_threads), 1)
        self.assertLessEqual(len(writer_threads), 3)
        self.assertNotIn(threading.get_ident(), writer_threads)

    def test_pipeline_does_not_deadlock_when_prediction_fails(self):
        # Regression: the sentinels were sent with a blocking put. A consumer that failed while the
        # input queue was full left nobody to drain it, so the producer (and the join) hung forever.
        def predict(model, items, device):
            time.sleep(0.3)  # let the producers reach their sentinel put with a full queue
            raise RuntimeError("synthetic prediction failure")

        errors = []

        def run():
            try:
                _run_batched_pipeline(
                    jobs=range(3),
                    model_devices=[(3, torch.device("cpu"))],
                    batch_sizes=[1],
                    load_fn=lambda value: value,
                    predict_fn=predict,
                    write_fn=lambda job, prediction: None,
                    num_prefetch_workers=3,
                )
            except Exception as exc:  # noqa
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=30)

        self.assertFalse(thread.is_alive(), "the pipeline deadlocked after a worker failure")
        self.assertEqual([str(error) for error in errors], ["synthetic prediction failure"])

    def test_pipeline_does_not_deadlock_when_a_write_fails(self):
        # The symmetric case: the consumers' sentinels go to the writers, which can already be dead.
        def write(job, prediction):
            time.sleep(0.02)
            raise RuntimeError("synthetic write failure")

        errors = []

        def run():
            try:
                _run_batched_pipeline(
                    jobs=range(12),
                    model_devices=[(1, torch.device("cpu"))],
                    batch_sizes=[1],
                    load_fn=lambda value: value,
                    predict_fn=lambda model, items, device: list(items),
                    write_fn=write,
                    num_prefetch_workers=3,
                    num_write_workers=4,
                )
            except Exception as exc:  # noqa
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=30)

        self.assertFalse(thread.is_alive(), "the pipeline deadlocked after a write failure")
        self.assertEqual([str(error) for error in errors], ["synthetic write failure"])

    def test_pipeline_retries_ooming_batches(self):
        outputs = {}
        attempted_batch_sizes = []

        def predict(model, items, device):
            attempted_batch_sizes.append(len(items))
            if len(items) > 2:
                raise torch.cuda.OutOfMemoryError("synthetic test OOM")
            return [value + model for value in items]

        with self.assertWarnsRegex(RuntimeWarning, "retrying with smaller batches"):
            _run_batched_pipeline(
                jobs=range(7),
                model_devices=[(3, torch.device("cpu"))],
                batch_sizes=[4],
                load_fn=lambda value: 2 * value,
                predict_fn=predict,
                write_fn=outputs.__setitem__,
                num_prefetch_workers=2,
            )

        self.assertEqual(outputs, {index: 2 * index + 3 for index in range(7)})
        self.assertEqual(attempted_batch_sizes[0], 4)
        self.assertTrue(all(batch_size <= 2 for batch_size in attempted_batch_sizes[1:]))

    def test_pipeline_retries_singleton_after_cache_release(self):
        outputs = {}
        attempts = 0

        def predict(model, items, device):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise torch.cuda.OutOfMemoryError("synthetic fragmented-cache OOM")
            return [value + model for value in items]

        _run_batched_pipeline(
            jobs=[0], model_devices=[(3, torch.device("cpu"))], batch_sizes=[1],
            load_fn=lambda value: 2 * value, predict_fn=predict, write_fn=outputs.__setitem__,
        )

        self.assertEqual(outputs, {0: 3})
        self.assertEqual(attempts, 2)


class TestEncoderBatchSizes(unittest.TestCase):
    """The encoder batch size is looked up per device, capped by that device's share of the work."""

    def _batch_sizes(self, n_jobs, n_devices, batch_size=None):
        model = torch.nn.Linear(1, 1)
        model.model_type = "hvit_t"
        devices = [torch.device("cuda", index) for index in range(n_devices)]
        pairs = [(model, device) for device in devices]
        # The stand-in returns the cap it was given, so the assertions see the per-device share.
        with mock.patch.object(batched_inference, "_resolve_devices", return_value=devices), \
                mock.patch.object(batched_inference, "_prepare_models", return_value=pairs), \
                mock.patch.object(
                    batched_inference, "recommend_batch_size", side_effect=lambda model_type, device, n_jobs: n_jobs
                ):
            _, _, batch_sizes = batched_inference._prepare_encoder_pipeline(model, n_jobs, batch_size, None)
        return batch_sizes

    def test_each_device_is_capped_by_its_share_of_the_jobs(self):
        # Not [16, 16, 16, 16]: a consumer fills its batch before it runs, so a device that waits for
        # all of the jobs starves the others instead of overlapping with them.
        self.assertEqual(self._batch_sizes(n_jobs=16, n_devices=4), [4, 4, 4, 4])
        self.assertEqual(self._batch_sizes(n_jobs=10, n_devices=4), [3, 3, 3, 3])  # an uneven split rounds up
        # An explicit batch size is used on every device.
        self.assertEqual(self._batch_sizes(n_jobs=16, n_devices=2, batch_size=3), [3, 3])

    def test_the_batch_size_is_capped(self):
        # The image encoder fails on CUDA for 64 or more images of the full input size in half precision.
        limit = batched_inference.MAX_ENCODER_BATCH
        self.assertEqual(self._batch_sizes(n_jobs=1000, n_devices=2, batch_size=64), [limit, limit])
        self.assertEqual(self._batch_sizes(n_jobs=1000, n_devices=1), [limit])

    def test_an_invalid_batch_size_is_rejected_before_any_replica_is_created(self):
        model = torch.nn.Linear(1, 1)
        with mock.patch.object(batched_inference, "_prepare_models") as prepare:
            with self.assertRaisesRegex(ValueError, "batch_size must be positive"):
                batched_inference._prepare_encoder_pipeline(model, 16, 0, "cpu")
        prepare.assert_not_called()

    def test_replicas_are_released_when_the_lookup_fails(self):
        # The caller only releases what it receives, so a raise here would leak the replicas the
        # secondary devices already hold.
        model = torch.nn.Linear(1, 1)
        devices = [torch.device("cuda", index) for index in range(2)]
        pairs = [(model, device) for device in devices]
        with mock.patch.object(batched_inference, "_resolve_devices", return_value=devices), \
                mock.patch.object(batched_inference, "_prepare_models", return_value=pairs), \
                mock.patch.object(batched_inference, "recommend_batch_size", side_effect=RuntimeError("boom")), \
                mock.patch.object(batched_inference, "_release_model_replicas") as release:
            with self.assertRaisesRegex(RuntimeError, "boom"):
                batched_inference._prepare_encoder_pipeline(model, 16, None, None)
        release.assert_called_once_with(pairs)


class TestZBlocking(unittest.TestCase):
    """The Z block of the decoder: the defaults, the clamp to the volume and the selection by the free memory."""

    def test_clamp_z_blocking(self):
        from micro_sam.v2.util import DECODER_Z_BLOCK, DECODER_Z_HALO, clamp_z_blocking

        self.assertEqual(clamp_z_blocking(32), (DECODER_Z_BLOCK, DECODER_Z_HALO))
        self.assertEqual(clamp_z_blocking(32, 4, 1), (4, 1))
        # One block holds the volume, so it has no halo.
        self.assertEqual(clamp_z_blocking(6), (6, 0))
        self.assertEqual(clamp_z_blocking(6, 6, 2), (6, 0))
        with self.assertRaises(ValueError):
            clamp_z_blocking(6, 0, 2)
        with self.assertRaises(ValueError):
            clamp_z_blocking(6, 2, -1)

    def test_small_z_block_for_a_device_with_too_little_free_memory(self):
        from micro_sam.v2.util import DECODER_Z_BLOCK, DECODER_Z_HALO

        model = torch.nn.Linear(1, 1)  # on the CPU
        small = (batched_inference.SMALL_Z_BLOCK, batched_inference.SMALL_Z_HALO)
        with mock.patch.object(batched_inference, "_free_memory_gib", return_value=8.0):
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(batched_inference.resolve_z_blocking(model, 32), small)
            # The Z halo from the caller is kept. Only the Z block gets smaller.
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(batched_inference.resolve_z_blocking(model, 32, z_halo=5), (small[0], 5))
            # A Z block from the caller is used as it is.
            self.assertEqual(batched_inference.resolve_z_blocking(model, 32, z_block=10), (10, DECODER_Z_HALO))
            # A volume that fits in one small block has nothing to select.
            self.assertEqual(batched_inference.resolve_z_blocking(model, 4), (4, 0))
        for free in (64.0, None):  # Enough memory, or memory that cannot be read.
            with mock.patch.object(batched_inference, "_free_memory_gib", return_value=free):
                self.assertEqual(batched_inference.resolve_z_blocking(model, 32), (DECODER_Z_BLOCK, DECODER_Z_HALO))

    def test_free_memory_of_the_cpu_is_the_available_system_memory(self):
        from micro_sam.v2.util import _free_memory_gib

        free = _free_memory_gib("cpu")
        self.assertIsNotNone(free)
        self.assertGreater(free, 0)


class TestPredictionTarget(unittest.TestCase):
    """The writers of the prediction and the retry of the decoder after it runs out of memory."""

    def test_unaligned_chunks_get_a_single_writer(self):
        import zarr

        def limit(chunks, tile_shape, z_block=None, shape=(5, 8, 64, 64), **kwargs):
            prediction = zarr.create_array({}, shape=shape, chunks=chunks, dtype="float32", **kwargs)
            target = batched_inference._PredictionTarget(None, prediction, 1024, z_block=z_block)
            return target.limit_write_workers(4, tile_shape)

        self.assertEqual(limit((5, 2, 16, 16), (32, 32), z_block=4), 4)
        # One block covers the full axis, so its chunk can have any size.
        self.assertEqual(limit((5, 8, 48, 48), (64, 64), z_block=8), 4)
        self.assertEqual(limit((5, 48, 48), (64, 64), shape=(5, 64, 64)), 4)
        with self.assertWarnsRegex(RuntimeWarning, "not aligned with the chunks"):
            self.assertEqual(limit((5, 2, 48, 48), (32, 32), z_block=4), 1)
        with self.assertWarnsRegex(RuntimeWarning, "not aligned with the chunks"):
            self.assertEqual(limit((5, 8, 16, 16), None, z_block=4), 1)
        with self.assertWarnsRegex(RuntimeWarning, "not aligned with the chunks"):
            self.assertEqual(limit((5, 16, 16), (32, 32), shape=(5, 64, 64), shards=(5, 64, 64)), 1)

        # A numpy array has no chunks.
        target = batched_inference._PredictionTarget(None, np.zeros((5, 64, 64), dtype="float32"), 1024)
        self.assertEqual(target.limit_write_workers(4, (24, 24)), 4)

    def test_decoder_retries_with_smaller_z_blocks(self):
        n_slices, depths = 8, []

        def decode(device, levels, image, original_size, n_z=None):
            depths.append(n_z)
            if n_z > 5:
                raise RuntimeError("CUDA out of memory.")
            return np.broadcast_to(image[:, 0].numpy()[None, None], (1, 5, n_z, 4, 4)).copy()

        image = torch.arange(n_slices, dtype=torch.float32)[:, None, None, None].expand(n_slices, 3, 4, 4)
        for z_halo, begin, end in ((1, 1, 7), (0, 0, 8)):
            target = batched_inference._PredictionTarget(None, None, 1024, z_block=end - begin, z_halo=z_halo)
            target.decode = decode
            with self.assertWarnsRegex(RuntimeWarning, "ran out of memory"):
                prediction, max_slices = target.decode_z_block(
                    torch.device("cpu"), [image], image, (4, 4), begin, end, end - begin,
                )
            # Each slice comes from its own position, without the context slices.
            np.testing.assert_array_equal(prediction[0, :, 0, 0], np.arange(begin, end))
            self.assertEqual(prediction.shape, (5, end - begin, 4, 4))
            self.assertLess(max_slices, end - begin)

            # The next block uses the reduced size from the start.
            depths.clear()
            target.decode_z_block(torch.device("cpu"), [image], image, (4, 4), begin, end, max_slices)
            self.assertLessEqual(max(depths), 5)

    def test_mask_zeroes_the_foreground_and_skips_z_blocks(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[:2] = True
        target = batched_inference._PredictionTarget(None, np.zeros((5, 4, 4), dtype="float32"), 1024, mask=mask)
        target.write((slice(None), slice(2, 4)), np.ones((5, 4, 2), dtype="float32"))
        np.testing.assert_array_equal(target.prediction[0, :, 2:], mask[:, 2:])
        np.testing.assert_array_equal(target.prediction[1:, :, 2:], 1)

        # Only tile 0 has mask foreground, in the Z context of the Z blocks [0, 2) and [2, 4): the context of
        # a block reaches one slice beyond it.
        streams = batched_inference._z_streams(
            10, 2, 1, [0, 1], 1, in_mask=lambda tile_id, context_begin, context_end: tile_id == 0 and context_begin < 3,
        )
        streams = [(s.tile_id, s.begin, s.end, s.context_begin, s.context_end) for s in streams]
        self.assertEqual(streams, [(0, 0, 4, 0, 5)])

    def test_decoder_raises_other_errors(self):
        target = batched_inference._PredictionTarget(None, None, 1024, z_block=4, z_halo=1)
        target.decode = mock.Mock(side_effect=RuntimeError("boom"))
        image = torch.zeros(4, 3, 4, 4)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            target.decode_z_block(torch.device("cpu"), [image], image, (4, 4), 0, 4, 4)
        self.assertEqual(target.decode.call_count, 1)


class TestPaddedTiles(unittest.TestCase):
    """The image encoder gets each tile in its full size. Prompts and masks refer to the tile inside of the image."""

    def test_tile_size_crop_and_tile_with_halo(self):
        from micro_sam.v2.transforms.resize import TileSize

        shape, tile_shape, halo = (300, 500), (256, 256), (32, 32)
        tiling = Blocking([0, 0], list(shape), list(tile_shape))
        image = np.arange(shape[0] * shape[1], dtype="float32").reshape(shape)
        for tile_id in range(tiling.number_of_blocks):
            outer, padding, _, _ = batched_inference.padded_tile(tiling, tile_shape, halo, tile_id)
            self.assertEqual(batched_inference.tile_with_halo(tiling, halo, tile_id), outer)
            size = TileSize(image[outer].shape, padding)
            self.assertEqual(size.padded, (320, 320))
            # The crop of the padded tile is the tile inside of the image.
            np.testing.assert_array_equal(batched_inference.pad_tile(image[outer], padding)[size.crop], image[outer])

    def test_each_tile_is_padded_to_the_full_size(self):
        shape, tile_shape, halo = (300, 500), (256, 256), (32, 32)
        tiling = Blocking([0, 0], list(shape), list(tile_shape))
        image = np.arange(shape[0] * shape[1], dtype="float32").reshape(shape)
        covered = np.zeros(shape, dtype=int)
        for tile_id in range(tiling.number_of_blocks):
            outer, padding, inner, local = batched_inference.padded_tile(tiling, tile_shape, halo, tile_id)
            tile = batched_inference.pad_tile(image[outer], padding)
            self.assertEqual(tile.shape, (320, 320))
            # The inner block of the padded tile is the inner block of the image.
            np.testing.assert_array_equal(tile[local], image[inner])
            covered[inner] += 1
        self.assertTrue((covered == 1).all())

        # The first tile has its halo padded before the image, the last tile is padded after the image.
        _, padding, _, _ = batched_inference.padded_tile(tiling, tile_shape, halo, 0)
        self.assertEqual(padding, ((32, 0), (32, 0)))
        outer, padding, _, local = batched_inference.padded_tile(tiling, tile_shape, halo, tiling.number_of_blocks - 1)
        self.assertEqual(outer, (slice(224, 300), slice(224, 500)))
        self.assertEqual(padding, ((0, 244), (0, 44)))
        self.assertEqual(local, (slice(32, 76), slice(32, 276)))

        # An RGB tile is padded in y and x only, and a tile without padding is returned as it is.
        rgb = np.zeros((76, 276, 3), dtype="uint8")
        self.assertEqual(batched_inference.pad_tile(rgb, padding).shape, (320, 320, 3))
        self.assertIs(batched_inference.pad_tile(rgb, ((0, 0), (0, 0))), rgb)

    def test_transforms_map_prompts_and_masks_to_the_padded_tile(self):
        from micro_sam.v2.transforms.resize import ResizeLongestSideTransforms, TileSize, padded_frame

        size = TileSize((76, 276), ((32, 212), (32, 12)))
        self.assertEqual(tuple(size), (76, 276))
        self.assertEqual((size.padded, size.offset), ((320, 320), (32, 32)))
        self.assertEqual(padded_frame(size), ((320, 320), (32, 32)))
        self.assertEqual(padded_frame((76, 276)), ((76, 276), (0, 0)))

        transforms = ResizeLongestSideTransforms(resolution=640, mask_threshold=0.0)
        # A point (x, y) of the tile inside of the image is shifted by the padding, then scaled.
        points = transforms.transform_coords(torch.tensor([[[10.0, 20.0]]]), normalize=True, orig_hw=size)
        torch.testing.assert_close(points, torch.tensor([[[84.0, 104.0]]]))
        boxes = transforms.transform_boxes(torch.tensor([[0.0, 0.0, 276.0, 76.0]]), normalize=True, orig_hw=size)
        torch.testing.assert_close(boxes, torch.tensor([[[64.0, 64.0], [616.0, 216.0]]]))

        # A mask of the padded tile is cropped to the tile inside of the image.
        low_res = torch.full((1, 1, 160, 160), -1.0)
        low_res[..., 16:54, 16:154] = 1.0   # The tile inside of the image, at a quarter of the resolution.
        masks = transforms.postprocess_masks(low_res, size)
        self.assertEqual(tuple(masks.shape), (1, 1, 76, 276))
        self.assertGreater(float((masks > 0).float().mean()), 0.95)

    def test_tile_features_in_image(self):
        from micro_sam.v2.transforms.resize import TileSize
        from micro_sam.v2.util import tile_features_in_image

        # A feature map of a 512 x 512 tile that holds the position of each cell.
        n = 64
        y, x = np.meshgrid((np.arange(n) + 0.5) * 8, (np.arange(n) + 0.5) * 8, indexing="ij")
        features = np.stack([y, x]).astype("float32")
        size = TileSize((448, 320), ((64, 0), (0, 192)))
        selected = tile_features_in_image(features, size)
        # The result is square, with the content at the top left: 448 x 320 pixels are 56 x 40 cells.
        self.assertEqual(selected.shape, (2, 56, 56))
        np.testing.assert_allclose(selected[0, :, 0], 64 + (np.arange(56) + 0.5) * 8, atol=1e-3)
        np.testing.assert_allclose(selected[1, 0, :40], (np.arange(40) + 0.5) * 8, atol=1e-3)
        self.assertTrue((selected[:, :, 40:] == 0).all())
        self.assertIs(tile_features_in_image(features, TileSize((512, 512), ((0, 0), (0, 0)))), features)


class TestResolveDevices(unittest.TestCase):
    def test_fans_out_over_all_visible_cuda_devices(self):
        model = torch.nn.Linear(1, 1)
        with mock.patch.object(batched_inference, "_model_device", return_value=torch.device("cuda", 0)), \
                mock.patch.object(torch.cuda, "device_count", return_value=2), \
                mock.patch.object(torch.cuda, "is_available", return_value=True):
            devices = batched_inference._resolve_devices(model, None)
        self.assertEqual(devices, [torch.device("cuda", 0), torch.device("cuda", 1)])

    def test_cpu_model_stays_single_device(self):
        model = torch.nn.Linear(1, 1)
        self.assertEqual(batched_inference._resolve_devices(model, None), [torch.device("cpu")])

    def test_explicit_devices_are_used(self):
        model = torch.nn.Linear(1, 1)
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            devices = batched_inference._resolve_devices(model, ["cuda:0", "cuda:1"])
        self.assertEqual(devices, [torch.device("cuda", 0), torch.device("cuda", 1)])

    def test_bare_cuda_pins_to_the_current_device(self):
        """The GUI's explicit CUDA choice must not allocate on GPUs the user did not select."""
        model = torch.nn.Linear(1, 1)
        with mock.patch.object(torch.cuda, "device_count", return_value=2), \
                mock.patch.object(torch.cuda, "current_device", return_value=1), \
                mock.patch.object(torch.cuda, "is_available", return_value=True):
            devices = batched_inference._resolve_devices(model, "cuda")
        self.assertEqual(devices, [torch.device("cuda", 1)])

    def test_bare_cuda_without_cuda_reports_the_missing_backend(self):
        model = torch.nn.Linear(1, 1)
        with mock.patch.object(torch.cuda, "device_count", return_value=0), \
                mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                batched_inference._resolve_devices(model, "cuda")

    def test_rejects_empty_and_duplicate_devices(self):
        model = torch.nn.Linear(1, 1)
        with self.assertRaises(ValueError):
            batched_inference._resolve_devices(model, [])
        with self.assertRaises(ValueError):
            batched_inference._resolve_devices(model, ["cpu", "cpu"])


class TestReleaseModelReplicas(unittest.TestCase):
    def test_empties_the_mps_cache(self):
        pairs = [(torch.nn.Linear(1, 1), torch.device("mps"))]
        with mock.patch.object(torch.mps, "empty_cache") as mps_empty, \
                mock.patch.object(torch.cuda, "empty_cache") as cuda_empty:
            batched_inference._release_model_replicas(pairs)
        self.assertEqual(pairs, [])
        mps_empty.assert_called_once()
        cuda_empty.assert_not_called()

    def test_leaves_the_caches_alone_on_cpu(self):
        pairs = [(torch.nn.Linear(1, 1), torch.device("cpu"))]
        with mock.patch.object(torch.mps, "empty_cache") as mps_empty, \
                mock.patch.object(torch.cuda, "empty_cache") as cuda_empty:
            batched_inference._release_model_replicas(pairs)
        mps_empty.assert_not_called()
        cuda_empty.assert_not_called()

    def test_collects_garbage_only_for_replicas(self):
        model, cpu = torch.nn.Linear(1, 1), torch.device("cpu")
        replica = torch.nn.Linear(1, 1)
        with mock.patch.object(batched_inference.gc, "collect") as collect:
            pairs = [(model, cpu)]
            batched_inference._release_model_replicas(pairs, source_model=model)
            self.assertEqual(pairs, [])
            collect.assert_not_called()

            # A replica next to the original model, and a replica alone.
            batched_inference._release_model_replicas([(model, cpu), (replica, cpu)], source_model=model)
            batched_inference._release_model_replicas([(replica, cpu)], source_model=model)
            self.assertEqual(collect.call_count, 2)

            # Without the source model, the garbage collection always runs.
            batched_inference._release_model_replicas([(model, cpu)])
            self.assertEqual(collect.call_count, 3)

    def test_clears_the_cuda_cache_only_for_replicas(self):
        model, cuda = torch.nn.Linear(1, 1), torch.device("cuda:0")
        with mock.patch.object(torch.cuda, "empty_cache") as empty_cache:
            batched_inference._release_model_replicas([(model, cuda)], source_model=model)
            empty_cache.assert_not_called()
            batched_inference._release_model_replicas([(torch.nn.Linear(1, 1), cuda)], source_model=model)
            batched_inference._release_model_replicas([(model, cuda)])
            self.assertEqual(empty_cache.call_count, 2)


class TestPrepareModels(unittest.TestCase):
    def test_reuses_original_for_source_device_and_leaves_it_in_place(self):
        model = torch.nn.Linear(2, 2)
        source = batched_inference._model_device(model)
        pairs = batched_inference._prepare_models(model, [source])
        self.assertEqual(len(pairs), 1)
        self.assertIs(pairs[0][0], model)
        self.assertEqual(batched_inference._model_device(model), source)

    def test_replicas_are_deep_copied_off_the_source_device(self):
        # F4: the deepcopy must run while the model is on CPU, so a second copy never lands on the
        # source device. We spoof a two-CUDA setup without hardware by stubbing device moves.
        from copy import deepcopy as real_deepcopy

        model = torch.nn.Linear(2, 2)
        source = torch.device("cuda", 0)
        events = []

        def fake_to(self, device, *args, **kwargs):
            events.append(("to", str(device)))
            return self

        def fake_deepcopy(obj):
            events.append(("deepcopy", None))
            return real_deepcopy(obj)

        with mock.patch.object(batched_inference, "_model_device", return_value=source), \
                mock.patch.object(torch.nn.Module, "to", fake_to), \
                mock.patch.object(batched_inference, "deepcopy", fake_deepcopy):
            batched_inference._prepare_models(model, [source, torch.device("cuda", 1)])

        # Move to CPU first, then deepcopy there, and restore the original to the source device.
        self.assertEqual(events[0], ("to", "cpu"))
        self.assertEqual(events[1], ("deepcopy", None))
        self.assertIn(("to", "cuda:0"), events)


class FakeInteractiveTile:
    def __init__(self, value):
        self.value = value

    def predict(self, update_progress=None, **kwargs):
        if update_progress is not None:
            update_progress(2)
        return np.full((2, 4, 4), self.value, dtype="uint64")


class TestInteractiveTileScheduling(unittest.TestCase):
    def test_active_tile_columns_are_stitched_after_device_jobs(self):
        segmenter = TiledPromptableSegmentation3D.__new__(TiledPromptableSegmentation3D)
        segmenter.shape = (2, 8, 8)
        segmenter.halo = (0, 0)
        segmenter.tiling = Blocking([0, 0], [8, 8], [4, 4])
        segmenter.extend_over_tiles = False
        segmenter._predictor_devices = [(None, torch.device("cpu")), (None, torch.device("cpu"))]
        segmenter._active_worker = threading.local()
        segmenter._tile_workers = {tile_id: tile_id % 2 for tile_id in range(4)}
        segmenter._segmenters = {
            (tile_id, tile_id % 2): FakeInteractiveTile(tile_id + 1)
            for tile_id in range(4)
        }
        progress = []
        progress_threads = []

        def update_progress(value):
            progress.append(value)
            progress_threads.append(threading.get_ident())

        output = segmenter.predict(update_progress=update_progress)

        self.assertTrue(np.all(output[:, :4, :4] == 1))
        self.assertTrue(np.all(output[:, :4, 4:] == 2))
        self.assertTrue(np.all(output[:, 4:, :4] == 3))
        self.assertTrue(np.all(output[:, 4:, 4:] == 4))
        self.assertEqual(sum(progress), 8)
        self.assertEqual(set(progress_threads), {threading.get_ident()})


class TestTileDeviceAffinity(unittest.TestCase):
    def _segmenter(self, n_devices):
        segmenter = TiledPromptableSegmentation3D.__new__(TiledPromptableSegmentation3D)
        segmenter._predictor_devices = [(None, torch.device("cpu"))] * n_devices
        segmenter._tile_workers = {}
        segmenter._segmenters = {}
        segmenter._active_worker = threading.local()
        return segmenter

    def test_sparse_tiles_are_spread_over_devices(self):
        # Regression: 'tile_id % n_devices' mapped the tiles 0, 2, 4, 6 to the same device.
        segmenter = self._segmenter(2)
        barrier = threading.Barrier(2, timeout=30)

        def job(tile_id):
            barrier.wait()  # Only returns if both workers really run at the same time.
            return tile_id

        results = segmenter.map_tiles([0, 2, 4, 6], job)
        self.assertEqual([tile_id for tile_id, _ in results], [0, 2, 4, 6])
        self.assertEqual(set(segmenter._tile_workers.values()), {0, 1})

    def test_tile_affinity_is_kept_across_jobs(self):
        # The tile state lives on one device, so its assignment must not change between jobs.
        segmenter = self._segmenter(3)
        segmenter.map_tiles([3, 6], lambda tile_id: tile_id)
        assignment = dict(segmenter._tile_workers)
        self.assertEqual(sorted(assignment), [3, 6])

        segmenter.map_tiles([6, 3, 9], lambda tile_id: tile_id)
        for tile_id, worker_id in assignment.items():
            self.assertEqual(segmenter._worker_id(tile_id), worker_id)
        self.assertIn(9, segmenter._tile_workers)

    def test_results_keep_the_job_order_however_the_devices_finish(self):
        # The merge breaks score ties by record order, so a run must not depend on the schedule.
        segmenter = self._segmenter(4)
        delays = {0: 0.05, 1: 0.0, 2: 0.03, 3: 0.0}

        def job(index):
            time.sleep(delays[index])
            return index

        results = segmenter.map_tile_jobs(sorted(delays), job)
        self.assertEqual(results, [0, 1, 2, 3])

    def test_one_tile_can_run_on_several_devices_at_once(self):
        # The propagation cuts a tile's passes into jobs, so two devices hold the same tile.
        segmenter = self._segmenter(2)
        built = []
        barrier = threading.Barrier(2, timeout=30)

        def get_segmenter(tile_id):
            key = (tile_id, segmenter._worker_id(tile_id))
            if key not in segmenter._segmenters:
                segmenter._segmenters[key] = key
                built.append(key)
            return segmenter._segmenters[key]

        segmenter._get_segmenter = get_segmenter

        def job(_):
            barrier.wait()
            return get_segmenter(7)

        self.assertEqual(sorted(segmenter.map_tile_jobs([0, 1], job)), [(7, 0), (7, 1)])
        self.assertEqual(sorted(built), [(7, 0), (7, 1)])


if __name__ == "__main__":
    unittest.main()
