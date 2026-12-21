import types
import unittest
from copy import deepcopy

import pytest
import numpy as np
from skimage.draw import disk

from elf.evaluation.matching import matching

from bioimage_cpp.segmentation import label

import micro_sam.util as util
from micro_sam.v1.util import get_sam_model, precompute_image_embeddings
from micro_sam.v1.instance_segmentation import get_predictor_and_decoder

pytestmark = pytest.mark.v1  # SAM1 test module, runs in the 'v1' CI suite.


class TestInstanceSegmentation(unittest.TestCase):
    model_type = "vit_t" if util.VIT_T_SUPPORT else "vit_b"
    model_type_ais = "vit_t_lm" if util.VIT_T_SUPPORT else "vit_b_lm"

    # create an input image with three objects
    @staticmethod
    def _get_input(shape=(256, 256)):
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
        mask = label(mask)
        return mask, image

    @classmethod
    def setUpClass(cls):
        cls.mask, cls.image = cls._get_input()

    def _get_model(self, image, model_type, checkpoint=None, with_decoder=None):
        if with_decoder:
            predictor, decoder = get_predictor_and_decoder(model_type=model_type, checkpoint_path=checkpoint)
        else:
            predictor = get_sam_model(model_type=model_type, checkpoint_path=checkpoint)
        image_embeddings = precompute_image_embeddings(predictor, image, verbose=False)

        if with_decoder:
            return predictor, decoder, image_embeddings
        else:
            return predictor, image_embeddings

    def _test_instance_segmentation(self, amg_class, create_kwargs={}, generate_kwargs={}, with_decoder=False):
        mask, image = self.mask, self.image

        if with_decoder:
            predictor, decoder, image_embeddings = self._get_model(image, self.model_type_ais, with_decoder=True)
            create_kwargs = deepcopy(create_kwargs)
            create_kwargs.update({"decoder": decoder})
        else:
            predictor, image_embeddings = self._get_model(image, self.model_type)

        amg = amg_class(predictor, **create_kwargs)
        amg.initialize(image, image_embeddings=image_embeddings, verbose=False)

        predicted = amg.generate(**generate_kwargs)
        self.assertGreater(matching(predicted, mask, threshold=0.75)["segmentation_accuracy"], 0.99)

        # Check that regenerating the segmentation works.
        predicted2 = amg.generate(**generate_kwargs)
        self.assertTrue(np.array_equal(predicted, predicted2))

        # Check that serializing and reserializing the state works.
        state = amg.get_state()
        amg = amg_class(predictor, **create_kwargs)
        amg.set_state(state)
        predicted3 = amg.generate(**generate_kwargs)
        self.assertTrue(np.array_equal(predicted, predicted3))

    def test_automatic_mask_generator(self):
        from micro_sam.v1.instance_segmentation import AutomaticMaskGenerator
        create_kwargs = dict(points_per_side=10, points_per_batch=16)
        # VIT_B predicts a mask over two objects, which leaves a few stray pixels after merging.
        generate_kwargs = dict(min_mask_region_area=100)
        self._test_instance_segmentation(
            AutomaticMaskGenerator, create_kwargs=create_kwargs, generate_kwargs=generate_kwargs
        )

    def test_automatic_prompt_generator(self):
        from micro_sam.v1.instance_segmentation import AutomaticPromptGenerator
        generate_kwargs = dict(foreground_threshold=0.8, min_size=100)
        self._test_instance_segmentation(AutomaticPromptGenerator, generate_kwargs=generate_kwargs, with_decoder=True)


def test_autoseg_base_hierarchy_and_contract():
    """AutoSegBase is the common ABC for both the grid (AMG) and decoder-based families. Every leaf
    generator is a subclass exposing the shared contract, and the abstract bases cannot be built."""
    from micro_sam.util import AutoSegBase
    from micro_sam.v1.instance_segmentation import (
        AMGBase, AutomaticMaskGenerator, TiledAutomaticMaskGenerator,
        InstanceSegmentationWithDecoder, TiledInstanceSegmentationWithDecoder,
        AutomaticPromptGenerator, TiledAutomaticPromptGenerator,
    )

    # Both family bases descend from the common interface.
    assert issubclass(AMGBase, AutoSegBase)
    assert issubclass(InstanceSegmentationWithDecoder, AutoSegBase)

    # Every concrete generator is an AutoSegBase and exposes the full contract.
    contract = ("is_initialized", "initialize", "generate", "get_state", "set_state", "clear_state")
    leaves = [
        AutomaticMaskGenerator, TiledAutomaticMaskGenerator,
        InstanceSegmentationWithDecoder, TiledInstanceSegmentationWithDecoder,
        AutomaticPromptGenerator, TiledAutomaticPromptGenerator,
    ]
    import inspect
    for cls in leaves:
        assert issubclass(cls, AutoSegBase)
        assert all(hasattr(cls, member) for member in contract)
        assert not inspect.isabstract(cls)  # every leaf implements the full contract -> instantiable

    # The abstract bases cannot be instantiated (initialize / generate stay abstract).
    assert inspect.isabstract(AutoSegBase) and inspect.isabstract(AMGBase)
    with pytest.raises(TypeError):
        AutoSegBase()
    with pytest.raises(TypeError):
        AMGBase()

    # A concrete decoder segmenter constructs without model work and is an AutoSegBase.
    seg = InstanceSegmentationWithDecoder(predictor=None, decoder=None)
    assert isinstance(seg, AutoSegBase) and seg.is_initialized is False


@pytest.mark.parametrize(
    "device, expected", [("mps", 16), ("mps:0", 16), ("cpu", 64), ("cuda", 64), ("cuda:1", 64)],
)
def test_automatic_mask_generator_points_per_batch_by_device(device, expected):
    """MPS needs the smaller batch for performance, including when the device carries an index."""
    import torch
    from micro_sam.v1.instance_segmentation import AutomaticMaskGenerator

    predictor = types.SimpleNamespace(device=torch.device(device))
    amg = AutomaticMaskGenerator(predictor)

    assert amg._points_per_batch == expected


def test_tiled_automatic_mask_generator_without_tiles_in_the_mask():
    """A mask without foreground leaves no tiles, so the generator has no crops."""
    from micro_sam.v1.instance_segmentation import TiledAutomaticMaskGenerator

    amg = TiledAutomaticMaskGenerator.__new__(TiledAutomaticMaskGenerator)
    amg._is_initialized, amg._crop_list, amg._crop_boxes, amg._original_size = True, [], [], (16, 24)

    segmentation = amg.generate()
    assert segmentation.shape == (16, 24) and segmentation.dtype == np.uint32 and segmentation.max() == 0
    assert amg.generate(output_mode="binary_mask") == []


if __name__ == "__main__":
    unittest.main()
