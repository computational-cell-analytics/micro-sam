import pytest
import numpy as np

import torch

from micro_sam.v2.transforms.resize import (
    ResizeLongestSideTransforms,
    resize_longest_side_and_pad_numpy,
    resize_longest_side_and_pad_spatial_numpy,
    resize_longest_side_and_pad_tensor,
)


@pytest.mark.parametrize("shape, content", [((4, 9), (4, 8)), ((9, 4), (8, 4)), ((1, 20), (1, 8)), ((20, 1), (8, 1))])
def test_prompts_follow_resized_content(shape, content):
    height, width = shape
    new_h, new_w = content
    image = np.ones(shape, dtype="float32")
    _, tensor_shape = resize_longest_side_and_pad_tensor(torch.from_numpy(image)[None, None], 8)
    _, image_shape = resize_longest_side_and_pad_numpy(image[..., None], 8)
    _, label_shape = resize_longest_side_and_pad_spatial_numpy(image, 8, is_label=True)
    assert tensor_shape == image_shape == label_shape == content

    transform = ResizeLongestSideTransforms(8, mask_threshold=0.0)
    box = torch.tensor([[0., 0., width, height]])
    expected = torch.tensor([[[0., 0.], [new_w, new_h]]])
    torch.testing.assert_close(transform.transform_boxes(box, normalize=True, orig_hw=shape), expected)
    points = torch.tensor([[width / 2, height / 2]], dtype=torch.float64)
    center = points.clone()
    result = transform.transform_coords(points, normalize=True, orig_hw=shape)
    torch.testing.assert_close(result, points.new_tensor([[new_w / 2, new_h / 2]]))
    torch.testing.assert_close(points, center)


def test_integer_points_and_normalized_inputs():
    transform = ResizeLongestSideTransforms(8, mask_threshold=0.0)
    points = torch.tensor([[3, 2]])
    actual = transform.transform_coords(points, normalize=True, orig_hw=(4, 9))
    torch.testing.assert_close(actual, torch.tensor([[8 / 3, 2.0]]))
    torch.testing.assert_close(points, torch.tensor([[3, 2]]))
    relative = torch.tensor([[0.25, 0.5]])
    torch.testing.assert_close(transform.transform_coords(relative), torch.tensor([[2.0, 4.0]]))
