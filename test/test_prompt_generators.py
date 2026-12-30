import unittest

import pytest
import numpy as np

from skimage.data import binary_blobs
from skimage.transform import AffineTransform, warp

import torch

from bioimage_cpp.segmentation import label

from micro_sam.util import segmentation_to_one_hot

pytestmark = pytest.mark.v1  # SAM1 test module, runs in the 'v1' CI suite.


class TestPromptGenerators(unittest.TestCase):

    def _debug(self, mask, coordinates=None, labels=None, box=None, deformed_mask=None):
        import napari

        v = napari.Viewer()
        v.add_image(mask)

        if box is not None:
            v.add_shapes([np.array([[box[0], box[1]], [box[2], box[3]]])], shape_type="rectangle")

        if coordinates is not None:
            assert labels is not None
            coordinates = np.stack(coordinates).T
            labels = labels.numpy()
            prompts = v.add_points(
                data=coordinates,
                name="prompts",
                properties={"label": labels},
                border_color="label",
                border_color_cycle=["#00FF00", "#FF0000"],
                symbol="o",
                face_color="transparent",
                border_width=0.5,
                size=5,
                ndim=2
            )  # this function helps to view the (colored) background/foreground points
            prompts.border_color_mode = "cycle"

        if deformed_mask is not None:
            v.add_labels(deformed_mask.astype("uint8"), name="deformed mask / prediction")

        napari.run()

    def _get_labels(self, n_objects):

        def label_generator():
            labels = label(binary_blobs(256))

            ids, sizes = np.unique(labels, return_counts=True)
            ids, sizes = ids[1:], sizes[1:]
            keep_ids = ids[np.argsort(sizes)[::-1][:n_objects]]
            keep_ids.sort()

            return labels, keep_ids

        # ensure that we have n_objects
        labels, keep_ids = label_generator()
        while len(keep_ids) < n_objects:
            labels, keep_ids = label_generator()
        return labels, keep_ids

    def test_point_prompt_generator(self):
        from micro_sam.prompt_generators import PointAndBoxPromptGenerator
        from micro_sam.util import get_centers_and_bounding_boxes

        n_objects = 8
        labels, label_ids = self._get_labels(n_objects)
        centers, boxes = get_centers_and_bounding_boxes(labels)

        test_point_pairs = [(1, 0), (1, 1), (4, 3), (2, 4), (3, 9), (13, 27)]
        for (n_pos, n_neg) in test_point_pairs:
            generator = PointAndBoxPromptGenerator(n_pos, n_neg, dilation_strength=4)

            label_centers = [centers[label_id] for label_id in label_ids]
            label_boxes = [boxes[label_id] for label_id in label_ids]
            label_mask = segmentation_to_one_hot(labels.astype("int64"), label_ids)

            point_coordinates, point_labels, _, _ = generator(label_mask, label_boxes, label_centers)

            n_points = n_pos + n_neg
            self.assertEqual(point_coordinates.shape, (n_objects, n_points, 2))
            self.assertEqual(point_labels.shape, (n_objects, n_points))

            for mask, coords, this_labels in zip(label_mask, point_coordinates, point_labels):
                mask = mask[0].numpy()
                # we need to reverse the coordinates here to match the different convention
                coords_ = (coords[:, 1].numpy(), coords[:, 0].numpy())
                expected_labels = mask[coords_]
                agree = (this_labels.numpy() == expected_labels)

                # DEBUG: check the points in napari if they don't match
                debug = True
                if not agree.all() and debug:
                    print(n_pos, n_neg)
                    self._debug(mask, coords_, this_labels)

                self.assertTrue(agree.all())

    def test_negative_points_without_enough_background(self):
        from micro_sam.prompt_generators import PointAndBoxPromptGenerator

        masks = torch.ones((2, 1, 8, 8))
        masks[1, 0, 2, 3] = 0
        generator = PointAndBoxPromptGenerator(1, 3, dilation_strength=1)
        points, labels, _, _ = generator(masks, [(0, 0, 8, 8)] * 2)

        self.assertEqual(points.shape, (2, 4, 2))
        self.assertEqual(labels.tolist(), [[1, -1, -1, -1], [1, 0, 0, 0]])
        self.assertEqual(points[1, 1:].tolist(), [[3, 2]] * 3)

    def test_box_prompt_generator(self):
        from micro_sam.prompt_generators import PointAndBoxPromptGenerator
        from micro_sam.util import get_centers_and_bounding_boxes

        generator = PointAndBoxPromptGenerator(0, 0, dilation_strength=0, get_point_prompts=False, get_box_prompts=True)

        n_objects = 8
        labels, label_ids = self._get_labels(n_objects)
        _, boxes = get_centers_and_bounding_boxes(labels)

        label_boxes = [boxes[label_id] for label_id in label_ids]
        label_mask = segmentation_to_one_hot(labels.astype("int64"), label_ids)

        _, _, boxes, _ = generator(label_mask, label_boxes)
        self.assertTrue(boxes.shape, (n_objects, 4))

        for mask, box in zip(label_mask, boxes):
            coords = torch.where(mask[0])
            expected_box = [coo.min() for coo in coords] + [coo.max() + 1 for coo in coords]
            # convert the box back to YX axis order
            box = box.numpy()
            computed_box = [box[1], box[0], box[3], box[2]]
            self.assertEqual(expected_box, computed_box)

    def test_iterative_prompt_generator(self):
        from micro_sam.prompt_generators import IterativePromptGenerator

        def _deform_labels(labels):
            scale = np.random.uniform(low=0.9, high=1.1, size=2)
            translation = np.random.rand(2) * 5
            trafo = AffineTransform(scale=scale, translation=translation)
            deformed_labels = warp(labels, trafo.inverse, order=0, preserve_range=True).astype(labels.dtype)
            return deformed_labels

        n_tries = 25  # try five times overall to stress test this
        n_objects = 8  # use 8 objects per try
        n_points = 2  # we expect two labels for each object, one positive, one negative

        prompt_gen = IterativePromptGenerator()

        for _ in range(n_tries):
            labels, keep_ids = self._get_labels(n_objects)
            deformed_labels = _deform_labels(labels)

            label_mask = segmentation_to_one_hot(labels.astype("int64"), keep_ids)
            predicted_mask = segmentation_to_one_hot(deformed_labels.astype("int64"), keep_ids)

            point_coordinates, point_labels, _, _ = prompt_gen(label_mask, predicted_mask)

            self.assertEqual(point_coordinates.shape, (n_objects, n_points, 2))
            self.assertEqual(point_labels.shape, (n_objects, n_points))

            for mask, pred_mask, coords, this_labels in zip(
                label_mask, predicted_mask, point_coordinates, point_labels
            ):
                mask, pred_mask = mask[0].numpy(), pred_mask[0].numpy()

                # we need to reverse the coordinates here to match the different convention
                coords_ = (coords[:, 1].numpy(), coords[:, 0].numpy())
                expected_labels = mask[coords_]
                agree = (this_labels.numpy() == expected_labels)

                # the label and prediction should be different for all selected points
                diff = (mask != pred_mask)[coords_]

                # DEBUG: check the points in napari if they don't match
                debug = False
                if not (agree.all() and diff.all()) and debug:
                    self._debug(mask, coords_, this_labels, deformed_mask=pred_mask)

                self.assertTrue(agree.all())

                # Positive and negative prompts correct false-negative and false-positive regions, respectively.
                has_false_negatives = ((mask - pred_mask) > 0).any()
                has_false_positives = ((pred_mask - mask) > 0).any()

                if has_false_negatives:
                    self.assertTrue(diff[0])
                if has_false_positives:
                    self.assertTrue(diff[1])


if __name__ == "__main__":
    unittest.main()
