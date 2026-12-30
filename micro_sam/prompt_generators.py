"""
Classes for generating prompts from ground-truth segmentation masks.
For training or evaluation of prompt-based segmentation.
"""

from typing import List, Optional, Tuple

import numpy as np
from kornia import morphology
from scipy.ndimage import distance_transform_edt, label as connected_components

import torch


class PromptGeneratorBase:
    """PromptGeneratorBase is an interface to implement specific prompt generators.
    """
    def __call__(
        self,
        segmentation: torch.Tensor,
        prediction: Optional[torch.Tensor] = None,
        bbox_coordinates: Optional[List[tuple]] = None,
        center_coordinates: Optional[List[np.ndarray]] = None
    ) -> Tuple[
        Optional[torch.Tensor],  # the point coordinates
        Optional[torch.Tensor],  # the point labels
        Optional[torch.Tensor],  # the bounding boxes
        Optional[torch.Tensor],  # the mask prompts
    ]:
        """Return the point prompts given segmentation masks and optional other inputs.

        Args:
            segmentation: The object masks derived from instance segmentation groundtruth.
                Expects a float tensor of shape NUM_OBJECTS x 1 x H x W.
                The first axis corresponds to the binary object masks.
            prediction: The predicted object masks corresponding to the segmentation.
                Expects the same shape as the segmentation
            bbox_coordinates: Precomputed bounding boxes for the segmentation.
                Expects a list of length NUM_OBJECTS.
            center_coordinates: Precomputed center coordinates for the segmentation.
                Expects a list of length NUM_OBJECTS.

        Returns:
            The point prompt coordinates. Int tensor of shape NUM_OBJECTS x NUM_POINTS x 2.
                The point coordinates are retuned in XY axis order. This means they are reversed compared
                to the standard YX axis order used by numpy.
            The point prompt labels. Int tensor of shape NUM_OBJECTS x NUM_POINTS.
            The box prompts. Int tensor of shape NUM_OBJECTS x 4.
                The box coordinates are retunred as MIN_X, MIN_Y, MAX_X, MAX_Y.
            The mask prompts. Float tensor of shape NUM_OBJECTS x 1 x H' x W'.
                With H' = W'= 256.
        """
        raise NotImplementedError(
            "PromptGeneratorBase is just a class template. "
            "Use a child class that implements the specific generator instead"
        )


class PointAndBoxPromptGenerator(PromptGeneratorBase):
    """Generate point and/or box prompts from an instance segmentation.

    You can use this class to derive prompts from an instance segmentation, either for
    evaluation purposes or for training Segment Anything on custom data.
    In order to use this generator you need to precompute the bounding boxes and center
    coordiantes of the instance segmentation, using e.g. `util.get_centers_and_bounding_boxes`.

    Here's an example for how to use this class:
    ```python
    # Initialize generator for 1 positive and 4 negative point prompts.
    prompt_generator = PointAndBoxPromptGenerator(1, 4, dilation_strength=8)

    # Precompute the bounding boxes for the given segmentation
    bounding_boxes, _ = util.get_centers_and_bounding_boxes(segmentation)

    # generate point prompts for the objects with ids 1, 2 and 3
    seg_ids = (1, 2, 3)
    object_mask = np.stack([segmentation == seg_id for seg_id in seg_ids])[:, None]
    this_bounding_boxes = [bounding_boxes[seg_id] for seg_id in seg_ids]
    point_coords, point_labels, _, _ = prompt_generator(object_mask, this_bounding_boxes)
    ```

    Args:
        n_positive_points: The number of positive point prompts to generate per mask.
        n_negative_points: The number of negative point prompts to generate per mask.
        dilation_strength: The factor by which the mask is dilated before generating prompts.
        get_point_prompts: Whether to generate point prompts. By default, set to 'True'.
        get_box_prompts: Whether to generate box prompts. By default, set to 'False'.
    """
    def __init__(
        self,
        n_positive_points: int,
        n_negative_points: int,
        dilation_strength: int,
        get_point_prompts: bool = True,
        get_box_prompts: bool = False
    ) -> None:
        self.n_positive_points = n_positive_points
        self.n_negative_points = n_negative_points
        self.dilation_strength = dilation_strength
        self.get_box_prompts = get_box_prompts
        self.get_point_prompts = get_point_prompts

        if self.get_point_prompts is False and self.get_box_prompts is False:
            raise ValueError("You need to request box prompts, point prompts or both.")

    def _sample_positive_points(self, object_mask, center_coordinates, coord_list, label_list):
        if center_coordinates is not None:
            # getting the center coordinate as the first positive point (OPTIONAL)
            coord_list.append(tuple(map(int, center_coordinates)))  # to get int coords instead of float

            # getting the additional positive points by randomly sampling points
            # from this mask except the center coordinate
            n_positive_remaining = self.n_positive_points - 1

        else:
            # need to sample "self.n_positive_points" number of points
            n_positive_remaining = self.n_positive_points

        if n_positive_remaining > 0:
            object_coordinates = torch.where(object_mask)
            n_coordinates = len(object_coordinates[0])

            # randomly sampling n_positive_remaining_points from these coordinates
            indices = np.random.choice(
                n_coordinates, size=n_positive_remaining,
                # Allow replacing if we can't sample enough coordinates otherwise
                replace=True if n_positive_remaining > n_coordinates else False,
            )
            coord_list.extend([[object_coordinates[0][idx], object_coordinates[1][idx]] for idx in indices])

        label_list.extend([1] * self.n_positive_points)
        assert len(coord_list) == len(label_list) == self.n_positive_points
        return coord_list, label_list

    def _sample_negative_points(self, object_mask, bbox_coordinates, coord_list, label_list):
        if self.n_negative_points == 0:
            return coord_list, label_list

        # getting the negative points
        # for this we do the opposite and we set the mask to the bounding box - the object mask
        # we need to dilate the object mask before doing this: we use kornia.morphology.dilation for this
        dilated_object = object_mask[None, None]
        kernel = torch.ones(3, 3, device=object_mask.device)
        for _ in range(self.dilation_strength):
            dilated_object = morphology.dilation(dilated_object, kernel, engine="convolution")
        dilated_object = dilated_object.squeeze()

        background_mask = torch.zeros(object_mask.shape, device=object_mask.device)
        _ds = self.dilation_strength
        background_mask[
            max(bbox_coordinates[0] - _ds, 0): min(bbox_coordinates[2] + _ds, object_mask.shape[-2]),
            max(bbox_coordinates[1] - _ds, 0): min(bbox_coordinates[3] + _ds, object_mask.shape[-1])
        ] = 1
        background_mask = torch.abs(background_mask - dilated_object)

        # the valid background coordinates
        background_coordinates = torch.where(background_mask)
        n_coordinates = len(background_coordinates[0])

        # randomly sample the negative points from these coordinates
        indices = np.random.choice(
            n_coordinates, replace=False,
            size=min(self.n_negative_points, n_coordinates)  # handles the cases with insufficient bg pixels
        )
        coord_list.extend([[background_coordinates[0][idx], background_coordinates[1][idx]] for idx in indices])
        label_list.extend([0] * len(indices))

        return coord_list, label_list

    def _ensure_num_points(self, object_mask, coord_list, label_list):
        num_points = self.n_positive_points + self.n_negative_points

        # fill up to the necessary number of points if we did not sample enough of them
        if len(coord_list) != num_points:
            # to stay consistent, we add random points in the background of an object
            # if there's no neg region around the object - usually happens with small rois
            needed_points = num_points - len(coord_list)
            more_neg_points = torch.where(object_mask == 0)
            if len(more_neg_points[0]) == 0:
                # The object fills the crop. SAM ignores points with label -1.
                coord_list.extend([(0, 0)] * needed_points)
                label_list.extend([-1] * needed_points)
            else:
                replace = needed_points > len(more_neg_points[0])
                indices = np.random.choice(len(more_neg_points[0]), size=needed_points, replace=replace)
                coord_list.extend([(more_neg_points[0][idx], more_neg_points[1][idx]) for idx in indices])
                label_list.extend([0] * needed_points)

        assert len(coord_list) == len(label_list) == num_points
        return coord_list, label_list

    # Can we batch this properly?
    def _sample_points(self, segmentation, bbox_coordinates, center_coordinates):
        all_coords, all_labels = [], []

        center_coordinates = [None] * len(segmentation) if center_coordinates is None else center_coordinates
        for object_mask, bbox_coords, center_coords in zip(segmentation, bbox_coordinates, center_coordinates):
            coord_list, label_list = [], []
            coord_list, label_list = self._sample_positive_points(object_mask[0], center_coords, coord_list, label_list)
            coord_list, label_list = self._sample_negative_points(object_mask[0], bbox_coords, coord_list, label_list)
            coord_list, label_list = self._ensure_num_points(object_mask[0], coord_list, label_list)

            all_coords.append(coord_list)
            all_labels.append(label_list)

        return all_coords, all_labels

    def __call__(
        self,
        segmentation: torch.Tensor,
        bbox_coordinates: List[Tuple],
        center_coordinates: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        None
    ]:
        """Generate the prompts for one object in the segmentation.

        Args:
            The groundtruth segmentation. Expects a float tensor of shape NUM_OBJECTS x 1 x H x W.
            bbox_coordinates: The precomputed bounding boxes of particular object in the segmentation.
            center_coordinates: The precomputed center coordinates of particular object in the segmentation.
                If passed, these coordinates will be used as the first positive point prompt.
                If not passed a random point from within the object mask will be used.

        Returns:
            Coordinates of point prompts. Returns None, if get_point_prompts is false.
            Point prompt labels. Missing negatives are padded with -1 when the object fills the crop.
                Returns None if get_point_prompts is false.
            Bounding box prompts. Returns None, if get_box_prompts is false.
        """
        if self.get_point_prompts:
            coord_list, label_list = self._sample_points(segmentation, bbox_coordinates, center_coordinates)
            # change the axis convention of the point coordinates to match the expected coordinate order of SAM
            coord_list = torch.tensor(coord_list)
            coord_list = torch.flip(coord_list, dims=(-1,))
            label_list = torch.tensor(label_list)
        else:
            coord_list, label_list = None, None

        if self.get_box_prompts:
            # change the axis convention of the box coordinates to match the expected coordinate order of SAM
            bbox_list = np.array(bbox_coordinates)[:, [1, 0, 3, 2]]
            bbox_list = torch.from_numpy(bbox_list)
        else:
            bbox_list = None

        return coord_list, label_list, bbox_list, None


class IterativePromptGenerator(PromptGeneratorBase):
    """Generate point prompts from an instance segmentation iteratively.
    """
    def _get_positive_points(self, pos_region, overlap_region, is_3d):
        positive_locations = [torch.where(pos_reg) for pos_reg in pos_region]
        # we may have objects without a positive region (= missing true foreground)
        # in this case we just sample a positive point where the model was already correct
        positive_locations = [
            torch.where(ovlp_reg) if len(pos_loc[0]) == 0 else pos_loc
            for pos_loc, ovlp_reg in zip(positive_locations, overlap_region)
        ]
        # we sample one positive location for each object in the batch
        sampled_indices = [np.random.choice(len(pos_loc[0])) for pos_loc in positive_locations]
        # get the corresponding coordinates (NOTE: we flip the axis order here due to the expected order of SAM)
        if is_3d:
            pos_coordinates = [
                [pos_loc[-1][idx], pos_loc[-2][idx], pos_loc[-3][idx]]
                for pos_loc, idx in zip(positive_locations, sampled_indices)
            ]
        else:
            pos_coordinates = [
                [pos_loc[-1][idx], pos_loc[-2][idx]] for pos_loc, idx in zip(positive_locations, sampled_indices)
            ]

        # make sure that we still have the correct batch size
        assert len(pos_coordinates) == pos_region.shape[0]
        pos_labels = [1] * len(pos_coordinates)

        return pos_coordinates, pos_labels

    def _get_negative_locations_in_obj_bbox(self, true_object, custom_df=3):
        true_loc = torch.where(true_object)
        spatial_locs = true_loc[1:]
        spatial_shape = true_object.shape[1:]
        slices = tuple(
            slice(max(int(torch.min(loc)) - custom_df, 0), min(int(torch.max(loc)) + 1 + custom_df, dim))
            for loc, dim in zip(spatial_locs, spatial_shape)
        )

        # custom dilation factor to perform dilation by expanding the pixels of bbox
        bbox_mask = torch.zeros_like(true_object).squeeze(0)
        bbox_mask[slices] = 1
        bbox_mask = bbox_mask[None].to(true_object.device)
        background_mask = torch.abs(bbox_mask - true_object)
        return torch.where(background_mask)

    def _get_negative_points(self, neg_region, true_object, is_3d):
        # we have a valid negative region (i.e. a valid region where the model could not generate prediction)
        negative_locations = [torch.where(neg_reg) for neg_reg in neg_region]
        # we may have objects without a negative region (= no rectifications required)
        # in this case we sample a negative point in outer periphery of the object inside the bounding box.
        negative_locations = [
            self._get_negative_locations_in_obj_bbox(true_obj) if len(neg_loc[0]) == 0 else neg_loc
            for neg_loc, true_obj in zip(negative_locations, true_object)
        ]
        # there is a chance that the object is small to not return a decent-sized bounding box
        # hence we might not find points sometimes there as well. therefore, we sample points from true background.
        negative_locations = [
            torch.where(true_obj == 0) if len(neg_loc[0]) == 0 else neg_loc
            for neg_loc, true_obj in zip(negative_locations, true_object)
        ]
        # we sample one negative location for each object in the batch
        sampled_indices = [np.random.choice(len(neg_loc[0])) for neg_loc in negative_locations]
        # get the corresponding coordinates (NOTE: we flip the axis order here due to the expected order of SAM)
        if is_3d:
            neg_coordinates = [
                [neg_loc[-1][idx], neg_loc[-2][idx], neg_loc[-3][idx]]
                for neg_loc, idx in zip(negative_locations, sampled_indices)
            ]
        else:
            neg_coordinates = [
                [neg_loc[-1][idx], neg_loc[-2][idx]] for neg_loc, idx in zip(negative_locations, sampled_indices)
            ]

        # make sure that we still have the correct batch size
        assert len(neg_coordinates) == neg_region.shape[0]
        neg_labels = [0] * len(neg_coordinates)

        return neg_coordinates, neg_labels

    def __call__(
        self,
        segmentation: torch.Tensor,
        prediction: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor, None, None]:
        """Generate the prompts for each object iteratively in the segmentation.

        Args:
            segmentation: The groundtruth segmentation.
                Expects a float tensor of shape (NUM_OBJECTS x 1 x H x W) or (NUM_OBJECTS x 1 x Z x H x W).
            prediction: The predicted objects. Epects a float tensor of the same shape as the segmentation.

        Returns:
            The updated point prompt coordinates.
            The updated point prompt labels.
        """
        device = prediction.device
        assert segmentation.shape == prediction.shape, \
            "The segmentation and prediction tensors should have the same shape."

        if segmentation.ndim == 5:  # masks in 3d must be tensors of shape NUM_OBJECTS x 1 x Z x H x W
            is_3d = True
        elif segmentation.ndim == 4:  # masks in 2d must be tensors of shape NUM_OBJECTS x 1 x H x W
            is_3d = False
        else:
            raise ValueError("The segmentation and prediction tensors should have either '4' or '5' dimensions.")

        true_object = segmentation.to(device)
        expected_diff = (prediction - true_object)
        neg_region = (expected_diff == 1).to(torch.float32)
        pos_region = (expected_diff == -1)
        overlap_region = torch.logical_and(prediction == 1, true_object == 1).to(torch.float32)

        pos_coordinates, pos_labels = self._get_positive_points(pos_region, overlap_region, is_3d)
        neg_coordinates, neg_labels = self._get_negative_points(neg_region, true_object, is_3d)
        assert len(pos_coordinates) == len(pos_labels) == len(neg_coordinates) == len(neg_labels)

        pos_coordinates = torch.tensor(pos_coordinates)[:, None]
        neg_coordinates = torch.tensor(neg_coordinates)[:, None]
        pos_labels, neg_labels = torch.tensor(pos_labels)[:, None], torch.tensor(neg_labels)[:, None]

        net_coords = torch.cat([pos_coordinates, neg_coordinates], dim=1)
        net_labels = torch.cat([pos_labels, neg_labels], dim=1)

        return net_coords, net_labels, None, None


def _error_center(error):
    regions, n_regions = connected_components(error)
    if n_regions == 0:
        return None
    largest = regions == np.bincount(regions.ravel())[1:].argmax() + 1
    distances = distance_transform_edt(np.pad(largest, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(distances.argmax(), distances.shape)
    return [float(x), float(y)]


def get_error_centers(
    true_mask: np.ndarray, predicted_mask: np.ndarray
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    """Get the correction clicks of the 'center' protocol for one object in 2d.

    The positive click is the center of the largest missed region and the negative click the center of the
    largest added region, like the 'center' click sampling of RITM and SAM2. The center is the point with the
    largest distance to the region border.

    Args:
        true_mask: The ground-truth mask of the object.
        predicted_mask: The predicted mask of the object.

    Returns:
        The positive click as (x, y), or None if nothing is missed.
        The negative click as (x, y), or None if nothing is added.
    """
    # Both error regions lie within the bounding box of the object and its prediction, so only this crop is
    # searched. The crop keeps the raster order of the pixels, so the centers are the same.
    union = true_mask | predicted_mask
    if not union.any():
        return None, None
    rows, cols = np.where(union.any(axis=1))[0], np.where(union.any(axis=0))[0]
    crop = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    true_crop, predicted_crop = true_mask[crop], predicted_mask[crop]
    pos = _error_center(true_crop & ~predicted_crop)
    neg = _error_center(predicted_crop & ~true_crop)
    pos = None if pos is None else [pos[0] + cols[0], pos[1] + rows[0]]
    neg = None if neg is None else [neg[0] + cols[0], neg[1] + rows[0]]
    return pos, neg


class CenterIterativePromptGenerator(PromptGeneratorBase):
    """Generate point prompts at the centers of the prediction errors iteratively, for 2d evaluation.

    Each object gets the clicks of `get_error_centers`. A missing error type gets a padding point with the
    label -1, which the model ignores.
    """

    def __call__(
        self,
        segmentation: torch.Tensor,
        prediction: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor, None, None]:
        """Generate the prompts for each object iteratively in the segmentation.

        Args:
            segmentation: The groundtruth segmentation. Expects a float tensor of shape (NUM_OBJECTS x 1 x H x W).
            prediction: The predicted objects. Expects a float tensor of the same shape as the segmentation.

        Returns:
            The point prompt coordinates, of shape (NUM_OBJECTS x 2 x 2).
            The point prompt labels, of shape (NUM_OBJECTS x 2).
        """
        assert segmentation.shape == prediction.shape, \
            "The segmentation and prediction tensors should have the same shape."
        if segmentation.ndim != 4:
            raise ValueError("The segmentation and prediction tensors should have '4' dimensions.")

        true_objects = segmentation.bool().cpu().numpy()[:, 0]
        predicted_objects = prediction.bool().cpu().numpy()[:, 0]
        coordinates, labels = [], []
        for true_object, predicted_object in zip(true_objects, predicted_objects):
            pos, neg = get_error_centers(true_object, predicted_object)
            coordinates.append([pos or [0.0, 0.0], neg or [0.0, 0.0]])
            labels.append([1 if pos else -1, 0 if neg else -1])

        return torch.tensor(coordinates), torch.tensor(labels), None, None
