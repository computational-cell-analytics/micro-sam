"""Common normalization for SAM2 raw microscopy inputs."""

from typing import Callable, Optional, Tuple, Union

import numpy as np

# Persist the preprocessing (normalization + resize) policy in embedding caches so incompatible
# features are not silently reused. Both image and video paths use the per-channel percentile
# normalization used in training. Images are quantized to uint8 for the image predictor; videos
# stay float32 and use whole-volume percentile bounds.
# v3 pads each tile by reflection to its full size, see `micro_sam.v2.batched_inference.padded_tile`.
# v4 computes the percentiles once over the whole image instead of once per tile.
IMAGE_PREPROCESSING = "percentile_2_98_per_channel_uint8_v4"
# v2 stores one shared positional encoding per volume / tile instead of one per slice. v3 computes
# the percentiles once over the whole volume instead of once per slice or tile crop. v4 pads each tile by
# reflection to its full size, see `micro_sam.v2.batched_inference.padded_tile`.
VIDEO_PREPROCESSING = "percentile_2_98_per_channel_torch_resize_v4"
# The (lower, upper) percentiles of the training.
DEFAULT_PERCENTILES = (2.0, 98.0)


def compute_percentile_bounds(
    raw: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
    axis: Optional[Union[int, Tuple[int, ...]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """The (lower, upper) percentile values that `normalize_raw` maps to 0 and 1.

    Compute this once over a whole volume and pass it to every slice or tile the volume is later
    split into (via `normalize_raw`'s `bounds` argument), so they all share one normalization
    instead of each one estimating its own percentiles from a smaller, biased sample.

    Args:
        raw: The input data.
        lower_percentile: The percentile that is mapped to 0.
        upper_percentile: The percentile that is mapped to 1.
        axis: The axis or axes to compute the percentiles over. By default they are computed over the
            full data. Pass the spatial axes to normalize each channel independently.

    Returns:
        The (lower, upper) percentile values, each with `axis` reduced to size 1.
    """
    # float32 throughout, matching 'normalize_raw's contract - a boolean 'raw' otherwise crashes
    # inside numpy's percentile interpolation, which subtracts two boolean values.
    raw = np.asarray(raw, dtype="float32")
    # One call for both percentiles, so that the data is partitioned only once.
    # A list of percentiles returns float64, which would change the rounding in 'normalize_raw'.
    bounds = np.percentile(raw, [lower_percentile, upper_percentile], axis=axis, keepdims=True).astype("float32")
    return bounds[0], bounds[1]


def normalize_raw(
    raw: np.ndarray,
    axis: Optional[Union[int, Tuple[int, ...]]] = None,
    output_dtype: Union[str, np.dtype] = "float32",
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    eps: float = 1e-7,
) -> np.ndarray:
    """Percentile-normalize raw image data to the value range of the output dtype.

    The lower and upper percentiles are mapped to the bounds of the output range and values outside of
    them are clipped. The output range is derived from the output dtype: [0, 1] for floating dtypes and
    the full representable range for integer dtypes. The data is normalized in float32 regardless of its
    input dtype and is only cast to the output dtype afterwards.

    Args:
        raw: The raw image data. May be of any floating or integer dtype.
        axis: The axis or axes to compute the percentiles over. Ignored if `bounds` is given. By
            default they are computed over the full data. Pass the spatial axes to normalize each
            channel independently.
        output_dtype: The dtype of the returned data. Must be a floating or an 8- or 16-bit integer dtype.
            Floating dtypes are normalized to [0, 1], integer dtypes to their full representable range.
        lower_percentile: The percentile that is mapped to the lower bound of the output range.
        upper_percentile: The percentile that is mapped to the upper bound of the output range.
        bounds: Precomputed (lower, upper) percentile values, e.g. from `compute_percentile_bounds`
            run on a whole volume. Skips computing percentiles from `raw` itself when given.
        eps: Added to the percentile range to keep constant input from dividing by zero.

    Returns:
        The normalized image data in the output dtype.

    Raises:
        ValueError: If the output dtype is neither a floating nor an 8- or 16-bit integer dtype.
    """
    output_dtype = np.dtype(output_dtype)
    is_small_int = np.issubdtype(output_dtype, np.integer) and output_dtype.itemsize <= 2  # 8- or 16-bit integers
    if not (np.issubdtype(output_dtype, np.floating) or is_small_int):
        raise ValueError(
            f"Invalid output dtype '{output_dtype}'. Expect a floating dtype or an 8- or 16-bit integer dtype."
        )

    raw = np.asarray(raw)
    if raw.size == 0:
        return raw.astype(output_dtype, copy=False)

    v_lower, v_upper = bounds if bounds is not None else compute_percentile_bounds(
        raw, lower_percentile, upper_percentile, axis=axis,
    )
    normalized = (raw.astype("float32") - v_lower) / (v_upper - v_lower + eps)
    normalized = np.clip(normalized, 0.0, 1.0)

    # Integer dtypes are mapped to their full range. Round so that the cast does not bias values downwards.
    if is_small_int:
        info = np.iinfo(output_dtype)
        normalized = np.round(normalized * (float(info.max) - float(info.min)) + float(info.min))

    return normalized.astype(output_dtype, copy=False)


def normalize_raw_per_channel(raw: np.ndarray) -> np.ndarray:
    """Percentile-normalize each channel of channel-first raw data to [0, 1], see `normalize_raw`.

    This matches the normalization of `to_image`, which the inference applies to images with channels.
    Raw data with shape (Y, X) has no channels and is normalized as a whole.

    Args:
        raw: The raw data with shape (Y, X), (C, Y, X) or (C, Z, Y, X).

    Returns:
        The normalized data in float32.
    """
    axis = None if np.ndim(raw) == 2 else tuple(range(1, np.ndim(raw)))
    return normalize_raw(raw, axis=axis)


def resolve_percentiles(percentiles: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """Check the percentiles of a normalization. The percentiles of the training are returned as None.

    Args:
        percentiles: The (lower, upper) percentiles, or None for the percentiles of the training.

    Returns:
        The percentiles as floats. None for the percentiles of the training (2nd and 98th).

    Raises:
        ValueError: If the percentiles are not two increasing values between 0 and 100.
    """
    if percentiles is None:
        return None
    if len(percentiles) != 2 or not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError(f"Expected (lower, upper) percentiles with 0 <= lower < upper <= 100, got {percentiles}.")
    percentiles = (float(percentiles[0]), float(percentiles[1]))
    return None if percentiles == DEFAULT_PERCENTILES else percentiles


def preprocessing_tag(tag: str, percentiles: Optional[Tuple[float, float]] = None) -> str:
    """The preprocessing tag for a normalization between other percentiles than the ones of the training.

    Args:
        tag: IMAGE_PREPROCESSING or VIDEO_PREPROCESSING.
        percentiles: The (lower, upper) percentiles, or None for the percentiles of the training.

    Returns:
        The tag. It is unchanged for the percentiles of the training.
    """
    percentiles = resolve_percentiles(percentiles)
    return tag if percentiles is None else f"{tag}_p{percentiles[0]:g}_{percentiles[1]:g}"


def apply_normalization(normalization: Callable[[np.ndarray], np.ndarray], image: np.ndarray) -> np.ndarray:
    """Normalize an image, a tile or a slice with a custom function.

    Args:
        normalization: The function. It gets the data as it is read from the input, with shape (Y, X) or
            (Y, X, C), and returns it with the same shape, normalized to the range from 0 to 1.
        image: The image, the tile or the slice.

    Returns:
        The normalized data in float32, clipped to the range from 0 to 1.

    Raises:
        ValueError: If the function changes the shape of the data.
    """
    image = np.asarray(image)
    normalized = np.asarray(normalization(image), dtype="float32")
    if normalized.shape != image.shape:
        raise ValueError(
            f"The custom normalization must keep the shape of its input. Got {normalized.shape} for {image.shape}."
        )
    return np.clip(normalized, 0.0, 1.0)


def to_image(
    image: np.ndarray,
    percentiles: Optional[Tuple[float, float]] = None,
    normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Map a 2D or channel-last image to percentile-normalized, channel-last uint8 RGB.

    Match the training normalization: map each channel's 2nd and 98th percentiles to 0 and 255,
    clipping intensities outside that range. Pass the `bounds` of the whole image for an image tile.

    Args:
        image: The input image. Either 2D or channel-last with up to three channels.
        percentiles: The (lower, upper) percentiles to use instead of the 2nd and 98th.
        normalization: A function that normalizes the image instead of the percentiles, see `apply_normalization`.
        bounds: The (lower, upper) percentile values to use instead of the ones of `image`, see
            `micro_sam.v2.batched_inference._image_normalization_bounds`.

    Returns:
        The channel-last uint8 RGB image, with each channel normalized independently.
    """
    from micro_sam.util import _ensure_rgb
    if normalization is not None:
        return _ensure_rgb(np.round(apply_normalization(normalization, image) * 255).astype("uint8"))
    lower, upper = resolve_percentiles(percentiles) or DEFAULT_PERCENTILES
    return normalize_raw(
        _ensure_rgb(image), axis=(0, 1), output_dtype="uint8",
        lower_percentile=lower, upper_percentile=upper, bounds=bounds,
    )
