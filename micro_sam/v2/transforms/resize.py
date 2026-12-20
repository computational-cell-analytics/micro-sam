"""Shared resize-longest-side transforms for SAM2 training and inference."""

from typing import Iterable, Tuple

import numpy as np

import torch
import torch.nn.functional as F


class TileSize(tuple):
    """The size (height, width) of a tile whose image embeddings come from the padded tile.

    The image encoder gets each tile with its halo in the full size, so that each tile has the same
    magnification. The part of this full tile that lies outside of the image is padded by reflection, see
    `micro_sam.v2.batched_inference.padded_tile` and `pad_tile`. The size is the size of the part inside of
    the image.
    Prompts and masks of a tile refer to this part. `ResizeLongestSideTransforms` maps them to the padded tile.

    Args:
        size: The size (height, width) of the part of the tile inside of the image.
        padding: The number of padded pixels (before, after) for y and for x.
    """

    def __new__(cls, size, padding):
        self = super().__new__(cls, (int(size[0]), int(size[1])))
        self.padding = tuple((int(before), int(after)) for before, after in padding)
        return self

    def __getnewargs__(self):
        return tuple(self), self.padding

    @property
    def padded(self) -> Tuple[int, int]:
        """The size (height, width) of the padded tile."""
        return tuple(size + before + after for size, (before, after) in zip(self, self.padding))

    @property
    def offset(self) -> Tuple[int, int]:
        """The position (y, x) of the part inside of the image in the padded tile."""
        return tuple(before for before, _ in self.padding)

    @property
    def crop(self) -> Tuple[slice, slice]:
        """The slices (y, x) that crop the padded tile to the part inside of the image."""
        return tuple(slice(offset, offset + size) for offset, size in zip(self.offset, self))


def padded_frame(size) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Get the size (height, width) that the image encoder got for an image or a tile, and the position (y, x)
    of the image content in it. For a size without padding this is the size itself and (0, 0)."""
    if isinstance(size, TileSize):
        return size.padded, size.offset
    return (int(size[0]), int(size[1])), (0, 0)


def get_preprocess_shape(old_h: int, old_w: int, target_length: int) -> Tuple[int, int]:
    """Return the aspect-preserving shape whose longest side is ``target_length``."""
    scale = float(target_length) / max(old_h, old_w)
    # A narrow edge tile must still contribute at least one pixel on its short axis.
    return max(1, int(old_h * scale + 0.5)), max(1, int(old_w * scale + 0.5))


def resize_longest_side_and_pad_tensor(
    x: torch.Tensor, target_length: int, mode: str = "bilinear", antialias: bool = True,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Resize trailing YX dimensions isotropically and zero-pad bottom/right.

    Supports BCHW and BCZYX tensors. The Z dimension is never resized.
    Padding is applied in image space, before any caller-side normalization.
    """
    old_h, old_w = x.shape[-2:]
    new_h, new_w = get_preprocess_shape(old_h, old_w, target_length)

    kwargs = {}
    if mode in ("linear", "bilinear", "bicubic", "trilinear"):
        kwargs["align_corners"] = False
    if mode == "bilinear":
        kwargs["antialias"] = antialias

    if x.ndim == 4:
        x = F.interpolate(x, size=(new_h, new_w), mode=mode, **kwargs)
    elif x.ndim == 5:
        batch, channels, depth, _, _ = x.shape
        planes = x.permute(0, 2, 1, 3, 4).reshape(batch * depth, channels, old_h, old_w)
        planes = F.interpolate(planes, size=(new_h, new_w), mode=mode, **kwargs)
        x = planes.reshape(batch, depth, channels, new_h, new_w).permute(0, 2, 1, 3, 4)
    else:
        raise ValueError(f"Expected BCHW or BCZYX input, got shape {tuple(x.shape)}.")

    return F.pad(x, (0, target_length - new_w, 0, target_length - new_h)), (new_h, new_w)


def resize_longest_side_and_pad_numpy(image: np.ndarray, target_length: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Resize a channels-last image isotropically and zero-pad bottom/right."""
    from skimage.transform import resize

    old_h, old_w = image.shape[:2]
    new_h, new_w = get_preprocess_shape(old_h, old_w, target_length)
    output_shape = (new_h, new_w) + image.shape[2:]
    image = resize(image, output_shape=output_shape, order=1, anti_aliasing=True, preserve_range=True)
    pad_width = ((0, target_length - new_h), (0, target_length - new_w)) + ((0, 0),) * (image.ndim - 2)
    return np.pad(image, pad_width), (new_h, new_w)


def resize_longest_side_and_pad_spatial_numpy(
    data: np.ndarray, target_length: int, is_label: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Resize trailing YX dimensions and zero-pad bottom/right."""
    from skimage.transform import resize

    old_h, old_w = data.shape[-2:]
    new_h, new_w = get_preprocess_shape(old_h, old_w, target_length)
    kwargs = {"order": 0, "anti_aliasing": False} if is_label else {}
    output_shape = data.shape[:-2] + (new_h, new_w)
    data = resize(data, output_shape=output_shape, preserve_range=True, **kwargs).astype(data.dtype)
    pad_width = ((0, 0),) * (data.ndim - 2) + (
        (0, target_length - new_h), (0, target_length - new_w),
    )
    return np.pad(data, pad_width), (new_h, new_w)


class ResizeLongestSideAndPad(torch.nn.Module):
    """Resize a CHW tensor and pad it to a square."""

    def __init__(self, resolution: int):
        super().__init__()
        self.resolution = resolution

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batched = image.ndim == 4
        if not batched:
            image = image.unsqueeze(0)
        image = resize_longest_side_and_pad_tensor(image, self.resolution)[0]
        return image if batched else image[0]


def get_connected_components(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Label the 8-connected components of a binary mask and return the component area for each pixel.

    Uses the compiled SAM2 extension for CUDA tensors if it is available. Otherwise, uses bioimage-cpp.
    The compiled extension is missing in pip installations and in CPU builds of SAM2.

    Args:
        mask: The binary mask of shape (N, 1, H, W).

    Returns:
        The component labels of shape (N, 1, H, W), 0 for the background.
        The area of the component of each foreground pixel of shape (N, 1, H, W), 0 for the background.
    """
    if mask.is_cuda:
        try:
            from sam2 import _C
            return _C.get_connected_componnets(mask.to(torch.uint8).contiguous())
        except ImportError:
            pass

    from bioimage_cpp.segmentation import label

    masks = mask.detach().cpu().numpy().astype(bool)
    labels = np.zeros(masks.shape, dtype="int32")
    areas = np.zeros(masks.shape, dtype="int32")
    for i in range(masks.shape[0]):
        labels[i, 0] = label(masks[i, 0], connectivity=2)
        component_areas = np.bincount(labels[i, 0].ravel())
        component_areas[0] = 0
        areas[i, 0] = component_areas[labels[i, 0]]
    return torch.from_numpy(labels).to(mask.device), torch.from_numpy(areas).to(mask.device)


class ResizeLongestSideTransforms(torch.nn.Module):
    """Drop-in replacement for ``SAM2Transforms`` using resize-longest + padding."""

    def __init__(self, resolution, mask_threshold, max_hole_area=0.0, max_sprinkle_area=0.0):
        super().__init__()
        from torchvision.transforms import Normalize, ToTensor

        self.resolution = resolution
        self.mask_threshold = mask_threshold
        self.max_hole_area = max_hole_area
        self.max_sprinkle_area = max_sprinkle_area
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.to_tensor = ToTensor()
        self.transforms = torch.nn.Sequential(ResizeLongestSideAndPad(resolution), Normalize(self.mean, self.std))

    def _transform_image(self, image):
        return self.transforms(self.to_tensor(image))

    def __call__(self, image):
        return self._transform_image(image)

    def forward_batch(self, image_list: Iterable):
        return torch.stack([self._transform_image(image) for image in image_list], dim=0)

    def transform_coords(self, coords: torch.Tensor, normalize=False, orig_hw=None) -> torch.Tensor:
        coords = coords.clone()
        if normalize:
            if orig_hw is None:
                raise ValueError("orig_hw is required when normalizing prompt coordinates.")
            # The resize rounds the short side to a whole pixel, so each axis needs its own scale.
            # The coordinates of a padded tile refer to its part inside of the image, see `TileSize`.
            (old_h, old_w), (offset_y, offset_x) = padded_frame(orig_hw)
            new_h, new_w = get_preprocess_shape(old_h, old_w, self.resolution)
            if not coords.is_floating_point():
                coords = coords.float()
            coords[..., 0] = (coords[..., 0] + offset_x) * (new_w / old_w)
            coords[..., 1] = (coords[..., 1] + offset_y) * (new_h / old_h)
        else:
            coords *= self.resolution
        return coords

    def transform_boxes(self, boxes: torch.Tensor, normalize=False, orig_hw=None) -> torch.Tensor:
        return self.transform_coords(boxes.reshape(-1, 2, 2), normalize=normalize, orig_hw=orig_hw)

    def postprocess_masks(self, masks: torch.Tensor, orig_hw) -> torch.Tensor:
        """Upsample, remove the padding, and restore the original shape."""
        masks = masks.float()
        flat = masks.flatten(0, 1).unsqueeze(1)
        if self.max_hole_area > 0:
            labels, areas = get_connected_components(flat <= self.mask_threshold)
            masks = torch.where(
                ((labels > 0) & (areas <= self.max_hole_area)).reshape_as(masks),
                self.mask_threshold + 10.0,
                masks,
            )
        if self.max_sprinkle_area > 0:
            labels, areas = get_connected_components(flat > self.mask_threshold)
            masks = torch.where(
                ((labels > 0) & (areas <= self.max_sprinkle_area)).reshape_as(masks),
                self.mask_threshold - 10.0,
                masks,
            )

        # The masks of a padded tile are cropped to its part inside of the image, see `TileSize`.
        padded_hw, (offset_y, offset_x) = padded_frame(orig_hw)
        new_h, new_w = get_preprocess_shape(padded_hw[0], padded_hw[1], self.resolution)
        masks = F.interpolate(masks.float(), (self.resolution, self.resolution), mode="bilinear", align_corners=False)
        masks = masks[..., :new_h, :new_w]
        masks = F.interpolate(masks, padded_hw, mode="bilinear", align_corners=False)
        return masks[..., offset_y:offset_y + int(orig_hw[0]), offset_x:offset_x + int(orig_hw[1])]
