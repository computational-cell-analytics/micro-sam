import unittest
from unittest.mock import MagicMock, patch

import pytest
import numpy as np
from skimage.draw import disk
from scipy.ndimage import shift

import torch

from bioimage_cpp.segmentation import label as connected_components

import micro_sam.util as util

pytestmark = pytest.mark.v1  # SAM1 test module, runs in the 'v1' CI suite.

try:
    from trackastra.model import Trackastra  # noqa
    WITH_TRACKASTRA = True
except ImportError:
    WITH_TRACKASTRA = False


class TestAutomaticSegmentation(unittest.TestCase):
    model_type_ais = "vit_t_lm" if util.VIT_T_SUPPORT else "vit_b_lm"
    tile_shape = (256, 512)
    halo = (64, 64)

    # create an input 2d image with three objects
    @staticmethod
    def _get_2d_inputs(shape):
        mask = np.zeros(shape, dtype="uint8")

        def write_object(center, radius):
            circle = disk(center, radius, shape=shape)
            mask[circle] = 1

        center = tuple(sh // 4 for sh in shape)
        write_object(center, radius=29)

        center = tuple(sh // 2 for sh in shape)
        write_object(center, radius=33)

        center = tuple(3 * sh // 4 for sh in shape)
        write_object(center, radius=35)

        image = mask * 255
        mask = connected_components(mask)
        return mask, image

    # create an input 2d image with three objects and stack them together
    @classmethod
    def _get_3d_inputs(cls, shape):
        mask, image = cls._get_2d_inputs(shape[-2:])

        # Create volumes by stacking the input image and respective mask with small shifts.
        labels, volume = [mask], [image]
        for _ in range(shape[0] - 1):
            shift_vector = (np.random.randint(1, 4), np.random.randint(1, 4))
            labels.append(shift(mask, shift=shift_vector, order=0, mode="constant", cval=0))
            volume.append(shift(image, shift=shift_vector, order=0, mode="constant", cval=0))

        volume = np.stack(volume)
        labels = np.stack(labels)
        return labels, volume

    @classmethod
    def setUpClass(cls):
        # Input 2d data for normal and tiled segmentation.
        cls.mask, cls.image = cls._get_2d_inputs(shape=(256, 256))
        cls.large_mask, cls.large_image = cls._get_2d_inputs(shape=(512, 512))

        # Input 3d data.
        cls.labels, cls.volume = cls._get_3d_inputs(shape=(3, 256, 256))

    def tearDown(self):
        # Release all unoccupied cached memory (eg. tiling requires a lot of memory)
        device = util.get_device(None)
        if device == "cuda":
            import torch.cuda
            torch.cuda.empty_cache()
        elif device == "mps":
            import torch.mps
            torch.mps.empty_cache()

    def test_default_mode_for_other_decoder(self):
        from micro_sam.v1.automatic_segmentation import get_predictor_and_segmenter
        from micro_sam.v1.instance_segmentation import AutomaticMaskGenerator, has_instance_decoder

        # A decoder with two output channels, like the one of 'vit_b_medical_imaging'.
        state = {"decoder_state": {"out_conv.weight": torch.zeros(2, 64, 1, 1)}}
        self.assertFalse(has_instance_decoder(state))
        self.assertFalse(has_instance_decoder({}))
        self.assertTrue(
            has_instance_decoder({"decoder_state": {"out_conv.weight": torch.zeros(3, 64, 1, 1)}})
        )

        predictor = MagicMock(device="cpu")
        _, segmenter = get_predictor_and_segmenter("vit_b", predictor=predictor, state=state)
        self.assertIsInstance(segmenter, AutomaticMaskGenerator)
        with self.assertRaisesRegex(RuntimeError, "does not contain a decoder"):
            get_predictor_and_segmenter("vit_b", predictor=predictor, state=state, segmentation_mode="ais")

    def test_segmentation_is_zero_outside_of_the_mask(self):
        import micro_sam.v1.automatic_segmentation as automatic_segmentation
        import micro_sam.v1.multi_dimensional_segmentation as multi_dimensional_segmentation

        calls = []
        segmenter = MagicMock()
        segmenter.initialize.side_effect = lambda *args, **kwargs: calls.append(kwargs)
        segmenter.generate.side_effect = lambda **kwargs: np.ones((32, 32), dtype="uint32")
        mask = np.zeros((2, 32, 32), dtype=bool)
        mask[1, :, :10] = True

        fake_precompute = MagicMock(return_value=None)
        with patch.object(automatic_segmentation, "precompute_image_embeddings", fake_precompute), \
                patch.object(multi_dimensional_segmentation, "precompute_image_embeddings", fake_precompute):
            # The segmenter without tiling gets no mask, but the result is masked.
            instances = automatic_segmentation.automatic_instance_segmentation(
                predictor=None, segmenter=segmenter, input_path=np.zeros((32, 32), dtype="uint8"), ndim=2,
                mask_path=mask[1], verbose=False,
            )
            self.assertNotIn("mask", calls[0])
            np.testing.assert_array_equal(instances > 0, mask[1])

            # The slice without mask foreground is not segmented.
            calls.clear()
            instances = automatic_segmentation.automatic_instance_segmentation(
                predictor=None, segmenter=segmenter, input_path=np.zeros((2, 32, 32), dtype="uint8"), ndim=3,
                mask_path=mask, verbose=False,
            )
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(instances > 0, mask)

    def test_tiled_instance_segmentation_with_decoder_2d(self):
        from micro_sam.v1.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

        mask, image = self.large_mask, self.large_image
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=self.model_type_ais, segmentation_mode="ais", is_tiled=True
        )
        instances = automatic_instance_segmentation(
            predictor=predictor, segmenter=segmenter, input_path=image,
            ndim=2, tile_shape=self.tile_shape, halo=self.halo,
            batch_size=1,
        )
        self.assertEqual(mask.shape, instances.shape)
        self.assertGreater(instances.max(), 0)

    def test_instance_segmentation_with_decoder_3d(self):
        from micro_sam.v1.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

        labels, volume = self.labels, self.volume
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=self.model_type_ais, segmentation_mode="ais", is_tiled=False
        )
        instances = automatic_instance_segmentation(predictor=predictor, segmenter=segmenter, input_path=volume, ndim=3)
        self.assertEqual(labels.shape, instances.shape)
        self.assertGreater(instances.max(), 0)

    @unittest.skipUnless(WITH_TRACKASTRA, "Needs trackastra")
    def test_automatic_tracking(self):
        from micro_sam.v1.automatic_segmentation import automatic_tracking, get_predictor_and_segmenter

        labels, volume = self.labels, self.volume
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=self.model_type_ais, segmentation_mode="ais", is_tiled=False
        )
        instances, _ = automatic_tracking(predictor=predictor, segmenter=segmenter, input_path=volume)
        self.assertEqual(labels.shape, instances.shape)
        self.assertGreater(instances.max(), 0)


if __name__ == "__main__":
    unittest.main()
