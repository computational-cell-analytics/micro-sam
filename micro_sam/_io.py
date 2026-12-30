"""Resolve, open and write data, including folder containers (zarr, n5 and ome-zarr).

A folder container is a directory that holds zarr or n5 data. Without a key, these rules select the array:
- ome-zarr: the highest resolution of the image at the root. For a segmentation, the single label image in 'labels/',
  or the root image if the file has no 'labels' group.
- zarr and n5: the single array in the container.
In all other cases, the caller must give a key.

A key of an ome-zarr file is one of:
- The path of an image, for example '1' for a series or 'labels/cells' for a label image.
- The name of an image in its ome-zarr metadata, if no path matches. The name must be unique in the file.
- The full path of an array, for example 's2' or 'labels/cells/s2'.
A file with several images needs a key. An image is loaded at its highest resolution, or at the scale level
that the entry 's' of a selection gives. 's' is not valid together with the full path of an array.

A selection loads a part of an ome-zarr image, see `micro_sam._selection`.
The result of a part is stored at the place of this part, see `write_segmentation`.

An output path that ends with '.ome.zarr' stores a result as an ome-zarr label image:
- In an existing ome-zarr image, as 'labels/<name>', with the same scale levels as the image.
- In a new file, as the root image, with a single scale level.
Any other output path stores a result as an image file, by default a tif.

A whole slide image (svs, ndpi or scn) is read by pyramid level with tifffile. The key selects the level:
'0' is the full resolution and is used without a key. Each higher level has a lower resolution.
Only RGB slides are supported. A level is loaded into memory in full, unless it is loaded lazily,
see `load_wsi_data`.

An input can be a remote ome-zarr file, given as a URL with the protocol 's3', 'http' or 'https':
- Remote data must be ome-zarr. A zarr file without ome-zarr metadata is not supported.
- The access is anonymous.
- Remote data is read-only: an output path must be local.
zarr reads remote data with the optional packages fsspec and aiohttp (http) or s3fs (s3).

clearscale reads and writes the ome-zarr metadata. z5py writes the data.
"""

import os
import re
import json
import warnings
from glob import glob
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

import clearscale as cs
import numpy as np
import z5py
import zarr
import tifffile
import imageio.v3 as imageio
from elf.io import open_file
from zarr.abc.store import OffsetByteRequest, RangeByteRequest
from zarr.storage import WrapperStore

from ._provenance import write_provenance
from ._selection import SCALE_AXIS, ResolvedSelection, Selection, normalize_index

CONTAINER_EXTENSIONS = (".ome.zarr", ".zarr", ".zr", ".n5")
ZARR_METADATA_FILES = ("zarr.json", ".zgroup", ".zarray")
MAX_LISTED_KEYS = 10
DEFAULT_LABEL_NAME = "segmentation"
ROOT_SCALE_KEY = "s0"
REMOTE_PROTOCOLS = ("s3://", "http://", "https://")
WSI_EXTENSIONS = (".svs", ".ndpi", ".scn")
# The TIFF compression of Aperio slides with JPEG 2000 data in YCbCr. tifffile does not convert it to RGB.
APERIO_JP2000_YCBCR = 33003
# The time in seconds to wait for a connection to an http server, and for data from it.
REMOTE_TIMEOUT = 300
# The parts of a label image that are stored, see `write_segmentation`. A label image without this attribute
# is stored in full.
REGIONS_KEY = "micro_sam:regions"
MAX_ID_KEY = "micro_sam:max_id"
INCOMPLETE_KEY = "micro_sam:incomplete_label"

PathLike = Union[str, os.PathLike]


def is_remote(path) -> bool:
    """Check if a path is a remote URL.

    Args:
        path: The path to check. Only a string can be a URL: a `pathlib.Path` does not keep the '//' of a URL.

    Returns:
        Whether the path is a URL with the protocol 's3', 'http' or 'https'.
    """
    return isinstance(path, str) and path.lower().startswith(REMOTE_PROTOCOLS)


def _storage_options(path: str) -> Optional[Dict[str, Any]]:
    # s3fs needs 'anon' to read a public bucket without credentials. The http file system rejects this option.
    if path.lower().startswith("s3://"):
        return {"anon": True}
    # zarr requests the chunks of a region in parallel. A server can then take longer than the 30 s that aiohttp
    # allows by default to accept a connection, and the read fails. aiohttp also limits a request to 300 s in total.
    import aiohttp
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=REMOTE_TIMEOUT, sock_read=REMOTE_TIMEOUT)
    return {"client_kwargs": {"timeout": timeout}}


def is_same_path(path: PathLike, other: PathLike) -> bool:
    """Check if two paths point to the same local file. A remote URL is never the same as another path.

    Args:
        path: The first path.
        other: The second path.

    Returns:
        Whether the paths point to the same local file.
    """
    if is_remote(path) or is_remote(other):
        return False
    return os.path.realpath(str(path)) == os.path.realpath(str(other))


def check_output(input_path, output_path) -> None:
    """Check an output path against the rules for remote data.

    Args:
        input_path: The input path or array.
        output_path: The output path, or None if the result is not stored.

    Raises:
        ValueError: If the output path is remote, or if the input is remote and there is no output path.
    """
    if is_remote(output_path):
        raise ValueError(
            f"Cannot store the result in '{output_path}': remote data is read-only. Use a local output path."
        )
    if is_remote(input_path) and output_path is None:
        raise ValueError(f"The remote input '{input_path}' needs an output path. Pass a local output path.")


def _is_n5(path: PathLike) -> bool:
    if Path(path).suffix.lower() == ".n5":
        return True
    attributes_file = os.path.join(path, "attributes.json")
    if not os.path.isfile(attributes_file):
        return False
    try:
        with open(attributes_file) as f:
            return "n5" in json.load(f)
    except (OSError, ValueError):
        return False


def is_container(path) -> bool:
    """Check if a path is a folder container (zarr, ome-zarr or n5) or a remote URL.

    Args:
        path: The path to check. A remote URL is not accessed here: `open_container` and
            `resolve_container_key` check that it holds ome-zarr data.

    Returns:
        Whether the path is a folder container or a remote URL.
    """
    if is_remote(path):
        return True
    if not isinstance(path, (str, os.PathLike)) or not os.path.isdir(path):
        return False
    if str(path).rstrip("/").lower().endswith(CONTAINER_EXTENSIONS):
        return True
    if any(os.path.exists(os.path.join(path, name)) for name in ZARR_METADATA_FILES):
        return True
    return _is_n5(path)


def _open_remote(path: str):
    try:
        return zarr.open(path, mode="r", storage_options=_storage_options(path))
    except ImportError as e:
        raise ImportError(
            f"Cannot open '{path}': remote data needs the packages 'fsspec' and 'aiohttp' for an http URL, "
            f"or 'fsspec' and 's3fs' for an s3 URL ({e})."
        ) from e
    # A missing file raises a zarr error. A failed connection or a denied access raises an OSError.
    except (zarr.errors.BaseZarrError, OSError) as e:
        raise ValueError(f"Cannot open '{path}' as an ome-zarr file: {e}") from e


def open_container(path: PathLike):
    """Open a folder container or a remote ome-zarr file in read mode.

    Args:
        path: The path to the container, or the URL of the remote ome-zarr file.

    Returns:
        The root group, or the array if the path points to a zarr array.

    Raises:
        ValueError: If a remote URL cannot be opened.
    """
    if is_remote(path):
        return _open_remote(path)
    if _is_n5(path):
        return z5py.N5File(str(path), mode="r")
    return zarr.open(str(path), mode="r")


def _is_array(node) -> bool:
    return isinstance(node, (zarr.Array, z5py.Dataset))


def _join(prefix: str, name: str) -> str:
    return f"{prefix}/{name}" if prefix else name


def _list_arrays(group, prefix: str) -> List[str]:
    keys = []
    for name in sorted(group.keys()):
        child = group[name]
        if _is_array(child):
            keys.append(_join(prefix, name))
        else:
            keys.extend(_list_arrays(child, _join(prefix, name)))
    return keys


def _format_keys(keys: Sequence[str]) -> str:
    listed = ", ".join(f"'{key}'" for key in keys[:MAX_LISTED_KEYS])
    return listed + (", ..." if len(keys) > MAX_LISTED_KEYS else "")


def _list_images(group, prefix: str = "") -> List[Tuple[str, cs.Multiscale]]:
    """Find the images in an ome-zarr group and in the groups of its plate, well or series layout.

    Returns:
        The key of the group and the multiscale metadata of each image. Label images are not included.
    """
    ome = cs.OmeZarrGroup.from_group(group)
    images = [(prefix, multiscale) for multiscale in ome.multiscales]
    if ome.kind in (cs.GroupKind.BF2RAW, cs.GroupKind.BF2RAW_OME):
        # The metadata of this layout does not list the series. Each series is a group next to the group 'OME'.
        names = [name for name in sorted(group.keys()) if name != "OME"]
    else:
        names = [child.path for child in ome.children if child.child_type != "label_multiscale"]
    for name in names:
        if name in group and not _is_array(group[name]):
            images.extend(_list_images(group[name], _join(prefix, name)))
    return images


def _describe_images(images: List[Tuple[str, cs.Multiscale]]) -> str:
    keys = [key or "<root>" for key, _ in images]
    return _format_keys([
        f"{key} (name: {multiscale.ome.name})" if multiscale.ome.name else key
        for key, (_, multiscale) in zip(keys, images)
    ])


def _find_image_by_name(path, root, name: str) -> str:
    """Find the key of the image group with the given name in its ome-zarr metadata."""
    images = [] if _is_array(root) else _list_images(root)
    keys = [key for key, multiscale in images if multiscale.ome.name == name]
    if len(keys) == 1:
        return keys[0]
    if keys:
        raise KeyError(
            f"The key '{name}' is the name of {len(keys)} images in '{path}' ({_format_keys(keys)}). "
            "Pass the path of the image."
        )
    message = f"The key '{name}' does not exist in '{path}'."
    if any(key or multiscale.ome.name for key, multiscale in images):
        message += (
            " It is not a path and not the name of an image. "
            f"The file has these images: {_describe_images(images)}."
        )
    raise KeyError(message)


def _select_scale(location: str, multiscale: cs.Multiscale, scale: Optional[int]) -> str:
    # The ome-zarr specification orders the scale levels from the highest to the lowest resolution.
    keys = list(multiscale)
    if scale is None:
        return keys[0]
    if not 0 <= scale < len(keys):
        raise ValueError(
            f"The scale level s={scale} does not exist: {location} has {len(keys)} scale level(s), "
            f"so 's' must be in the range 0 to {len(keys) - 1}."
        )
    return keys[scale]


def _resolve_group(path, group, prefix: str, resolve_labels: bool, scale: Optional[int] = None) -> str:
    location = f"'{path}'" if not prefix else f"'{prefix}' in '{path}'"
    ome = cs.OmeZarrGroup.from_group(group)

    if ome.kind is None:  # A zarr or n5 group without ome-zarr metadata.
        if is_remote(path):
            raise ValueError(f"{location} has no ome-zarr metadata. Remote data must be an ome-zarr file.")
        if scale is not None:
            raise ValueError(
                f"{location} has no ome-zarr metadata, so it has no scale levels. "
                f"Remove '{SCALE_AXIS}' from the selection."
            )
        keys = _list_arrays(group, prefix)
        if len(keys) != 1:
            found = f"{len(keys)} arrays ({_format_keys(keys)})" if keys else "no arrays"
            raise ValueError(f"{location} contains {found}. Pass the key of the array you want to load.")
        return keys[0]

    if ome.kind is cs.GroupKind.INVALID:
        reasons = "; ".join(obj.error for obj in ome.invalid_objects)
        raise ValueError(f"{location} has invalid ome-zarr metadata: {reasons}")

    if ome.kind is cs.GroupKind.LABELS:
        names = [child.path for child in ome.children]
        if len(names) != 1:
            raise ValueError(
                f"{location} contains {len(names)} label images ({_format_keys(names)}). "
                "Pass the key of the label image you want to load, e.g. 'labels/<name>'."
            )
        return _resolve_group(path, group[names[0]], _join(prefix, names[0]), resolve_labels=False, scale=scale)

    if ome.kind is cs.GroupKind.MULTISCALE:
        multiscale = ome.multiscales[0]
        # Without a 'labels' group, the image itself is the segmentation.
        if resolve_labels and multiscale.ome.image_label is None and "labels" in group:
            return _resolve_group(path, group["labels"], _join(prefix, "labels"), resolve_labels=False, scale=scale)
        return _join(prefix, _select_scale(location, multiscale, scale))

    if len(ome.multiscales) > 1:
        names = [ms.ome.name or str(i) for i, ms in enumerate(ome.multiscales)]
        raise ValueError(
            f"{location} contains {len(ome.multiscales)} multiscale images ({_format_keys(names)}). "
            "Pass the key of the scale you want to load."
        )

    images = _list_images(group, prefix)
    if images:
        raise ValueError(
            f"{location} is an ome-zarr file without an image at this location. It contains {len(images)} "
            f"image(s): {_describe_images(images)}. Pass the path or the name of the image as key."
        )
    children = sorted(group.keys())
    raise ValueError(
        f"{location} is an ome-zarr file without an image at this location "
        f"(it contains: {_format_keys(children)}). Pass the key of the image you want to load."
    )


def _check_remote_array(path, root, key: str) -> None:
    """Check that a remote array is a scale level of an ome-zarr image."""
    group_key, _, name = key.rpartition("/")
    group = root[group_key] if group_key else root
    multiscales = () if _is_array(group) else cs.OmeZarrGroup.from_group(group).multiscales
    if not any(name in multiscale for multiscale in multiscales):
        raise ValueError(
            f"The key '{key}' in '{path}' is not a scale level of an ome-zarr image. "
            "Remote data must be an ome-zarr file."
        )


def _resolve_key(
    path, root, key: Optional[str], is_segmentation: bool, scale: Optional[int] = None
) -> Optional[str]:
    key = key.strip("/") if key else None
    if is_remote(path) and _is_array(root):
        raise ValueError(
            f"'{path}' is a zarr array. Remote data must be an ome-zarr file: "
            "pass the URL of the ome-zarr file, and select the array with the key."
        )
    if _is_array(root):
        if scale is not None:
            raise ValueError(
                f"'{path}' is an array, so it has no scale levels. Remove '{SCALE_AXIS}' from the selection."
            )
        if key is not None:
            raise KeyError(f"The key '{key}' does not exist in '{path}'.")
        return None
    if key is None:
        return _resolve_group(path, root, "", resolve_labels=is_segmentation, scale=scale)
    if key not in root:
        key = _find_image_by_name(path, root, key)
    node = root[key] if key else root
    if not _is_array(node):
        return _resolve_group(path, node, key, resolve_labels=False, scale=scale)
    if scale is not None:
        raise ValueError(
            f"The key '{key}' is the full path of an array in '{path}', so '{SCALE_AXIS}' cannot select the "
            f"scale level. Pass the key of the image, or remove '{SCALE_AXIS}' from the selection."
        )
    if is_remote(path):
        _check_remote_array(path, root, key)
    return key


def resolve_container_key(
    path: PathLike, key: Optional[str] = None, is_segmentation: bool = False, scale: Optional[int] = None,
) -> Optional[str]:
    """Resolve the key of the array to load from a folder container or a remote ome-zarr file.

    Args:
        path: The path to the container, or the URL of the remote ome-zarr file. For remote data,
            the array must be a scale level of an ome-zarr image.
        key: The internal key. If it points to an array, it is used as given. If it points to an ome-zarr image
            or label group, the highest resolution is selected. If it points to another group, the group must
            contain a single array. If it is not a path in an ome-zarr file, it is the name of an image
            in the ome-zarr metadata. If None, the rules of this module select the array.
        is_segmentation: Whether to load a segmentation. Without a key, this selects the single label image of an
            ome-zarr file instead of the image, if the file has a 'labels' group.
        scale: The index of the scale level of an ome-zarr image. By default the highest resolution.
            It is not valid if the key points to an array.

    Returns:
        The key of the array, or None if the path points to an array.
    """
    return _resolve_key(path, open_container(path), key, is_segmentation, scale=scale)


def load_container_data(
    path: PathLike, key: Optional[str] = None, lazy_loading: bool = False, is_segmentation: bool = False,
):
    """Load an array from a folder container or a remote ome-zarr file.

    Args:
        path: The path to the container, or the URL of the remote ome-zarr file.
        key: The internal key, see `resolve_container_key`.
        lazy_loading: Whether to return the array without loading it into memory.
        is_segmentation: Whether to load a segmentation, see `resolve_container_key`.

    Returns:
        The array data.
    """
    root = open_container(path)
    key = _resolve_key(path, root, key, is_segmentation)
    data = root if key is None else root[key]
    return data if lazy_loading else data[:]


def _find_multiscale(root, array_key: Optional[str]) -> Optional[Tuple[str, cs.Multiscale, str]]:
    """Find the ome-zarr image that has the array as a scale level.

    Returns:
        The key of the image group, its multiscale metadata and the name of the scale level.
        None if the array is not a scale level of an ome-zarr image.
    """
    if array_key is None:
        return None
    group_key, _, name = array_key.rpartition("/")
    for multiscale in cs.OmeZarrGroup.from_group(root[group_key] if group_key else root).multiscales:
        if name in multiscale:
            return group_key, multiscale, name
    return None


def resolve_selection(
    path: Any, key: Optional[str] = None, selection: Optional[Union[Selection, ResolvedSelection]] = None,
    is_segmentation: bool = False, strict: bool = True, singleton_axes: Sequence[str] = (),
) -> Optional[ResolvedSelection]:
    """Resolve a selection against the scale level of an ome-zarr image.

    Args:
        path: The input: a path, the URL of a remote ome-zarr file, or an array.
        key: The internal key, see `resolve_container_key`.
        selection: The selection, see `micro_sam._selection`. Without a selection, the full array
            of the key is selected. A resolved selection is returned as it is.
        is_segmentation: Whether to load a segmentation, see `resolve_container_key`.
        strict: Whether a selection for an input that is not an ome-zarr image is an error.
            If False, this input has no resolved selection.
        singleton_axes: Singleton axes of the source image that an aligned label image may omit.

    Returns:
        The resolved selection, or None if the input is not an ome-zarr image.

    Raises:
        ValueError: If the selection is not valid for the input.
    """
    def no_axes():
        if selection and strict:
            name = f"'{path}'" if isinstance(path, (str, os.PathLike)) else "an array"
            raise ValueError(
                f"A selection needs the axis names of an ome-zarr image, but the input is {name}. "
                "Use an ome-zarr file, or crop the data before you pass it."
            )
        return None

    if isinstance(selection, ResolvedSelection):
        return selection
    if not isinstance(path, (str, os.PathLike)) or not is_container(path):
        return no_axes()
    entries = dict(selection or {})
    scale_index = entries.pop(SCALE_AXIS, None)
    if scale_index is not None and (isinstance(scale_index, bool) or not isinstance(scale_index, Integral)):
        raise ValueError(
            f"Invalid selection {scale_index!r} for '{SCALE_AXIS}': the scale level is one integer index."
        )

    root = open_container(path)
    # The scale is only resolved for an ome-zarr image, so that any other input is found first.
    found = _find_multiscale(root, _resolve_key(path, root, key, is_segmentation))
    if found is None:
        return no_axes()
    if scale_index is not None:
        scale_index = int(scale_index)
        found = _find_multiscale(root, _resolve_key(path, root, key, is_segmentation, scale=scale_index))
    group_key, multiscale, scale_key = found
    array_key = _join(group_key, scale_key)

    axes = tuple(multiscale.axes)
    if SCALE_AXIS in axes and scale_index is not None:
        raise ValueError(
            f"The image in '{path}' has an axis with the name '{SCALE_AXIS}'. "
            f"The scale level of this image cannot be selected with '{SCALE_AXIS}': pass the full path of the array."
        )
    unknown = [axis for axis in entries if axis not in axes and axis not in singleton_axes]
    if unknown:
        raise ValueError(
            f"The selection has the axes {unknown}, but the image in '{path}' has the axes {list(axes)}."
        )

    scale = multiscale[scale_key]
    axis_types = tuple(scale.ome_zarr_axes[axis].type for axis in axes)
    shape = tuple(root[array_key].shape)
    index = tuple(
        normalize_index(axis, entries.get(axis, slice(None)), size, axis_type == "channel")
        for axis, size, axis_type in zip(axes, shape, axis_types)
    )
    is_array_key = key is not None and key.strip("/") == array_key
    scale_level = list(multiscale).index(scale_key)
    return ResolvedSelection(
        path=path, group_key=group_key, scale_key=scale_key,
        scale_index=None if is_array_key else scale_level, scale_level=scale_level,
        axes=axes, axis_types=axis_types, shape=shape, index=index, is_explicit=bool(selection), scale=scale,
    )


def load_selection(selection: ResolvedSelection) -> np.ndarray:
    """Load the data of a resolved selection into memory.

    Args:
        selection: The resolved selection, see `resolve_selection`.

    Returns:
        The data with the axes `selection.kept_axes`. A channel axis is moved to the last position.
    """
    array = open_container(selection.path)[selection.array_key]
    # A list of channels is read as the range that contains them.
    data = array[tuple(
        slice(min(index), max(index) + 1) if isinstance(index, tuple) else index for index in selection.index
    )]
    kept = [position for position, index in enumerate(selection.index) if not isinstance(index, int)]
    for axis, position in enumerate(kept):
        index = selection.index[position]
        if isinstance(index, tuple):
            data = np.take(data, [channel - min(index) for channel in index], axis=axis)
        if selection.axis_types[position] == "channel":
            data = np.moveaxis(data, axis, -1)
    return data


def is_wsi(path) -> bool:
    """Check if a path is a local whole slide image: an svs, ndpi or scn file.

    Args:
        path: The path to check.

    Returns:
        Whether the path is a whole slide image.
    """
    return isinstance(path, (str, os.PathLike)) and not is_remote(path) and str(path).lower().endswith(WSI_EXTENSIONS)


def _get_wsi_level(
    f: tifffile.TiffFile, path: PathLike, key: Optional[str],
) -> Tuple[tifffile.TiffPageSeries, int]:
    """Get the main image of a whole slide image and the index of the pyramid level for a key.

    The main image is the largest image in the file, not its label, macro or thumbnail image.
    """
    series = max(f.series, key=lambda series: series.size)
    levels = [str(level) for level in range(len(series.levels))]
    key = "0" if key is None else str(key)
    if key not in levels:
        raise KeyError(f"'{path}' has no pyramid level '{key}'. Its levels are {_format_keys(levels)}.")
    return series, int(key)


class _ByteRangeStore(WrapperStore):
    """Serve a byte range request from the full chunk of the wrapped store.

    zarr >= 3.5 reads a part of an uncompressed chunk with a byte range request.
    The zarr store of tifffile gives uncompressed chunks, but it does not support byte range requests.
    """

    async def get(self, key, prototype, byte_range=None):
        buffer = await self._store.get(key, prototype)
        if buffer is None or byte_range is None:
            return buffer
        if isinstance(byte_range, RangeByteRequest):
            return buffer[byte_range.start:byte_range.end]
        if isinstance(byte_range, OffsetByteRequest):
            return buffer[byte_range.offset:]
        return buffer[max(len(buffer) - byte_range.suffix, 0):]

    async def get_partial_values(self, prototype, key_ranges):
        return [await self.get(key, prototype, byte_range) for key, byte_range in key_ranges]


def load_wsi_data(path: PathLike, key: Optional[str] = None, lazy_loading: bool = False):
    """Load a pyramid level of a whole slide image.

    Only the main image of the slide is read: the largest image in the file, not its label, macro or thumbnail image.
    Only RGB slides with the axes (y, x, channel) are supported. Any other slide gives a warning.

    Args:
        path: The path to the whole slide image.
        key: The pyramid level: '0' is the full resolution, and each higher level has a lower resolution.
            If None, the full resolution is loaded.
        lazy_loading: Whether to return the level as a zarr array that reads the tiles on demand.
            The array keeps the file open until it is deleted.

    Returns:
        The image data, with the axes (y, x, channel).

    Raises:
        ValueError: If the slide stores JPEG 2000 data in the YCbCr color space.
    """
    with tifffile.TiffFile(path) as f:
        series, level = _get_wsi_level(f, path, key)
        shape = tuple(series.levels[level].shape)
        if len(shape) != 3 or shape[-1] != 3:
            warnings.warn(
                f"'{path}' has the shape {shape}. Only RGB whole slide images with the shape (Y, X, 3) are "
                "supported. Any other data can be read with wrong axes, or be loaded into memory in full."
            )
        if series.levels[level].keyframe.compression == APERIO_JP2000_YCBCR:
            raise ValueError(
                f"'{path}' stores JPEG 2000 data in the YCbCr color space (TIFF compression {APERIO_JP2000_YCBCR}), "
                "which is not supported. Convert the slide to RGB first."
            )
        if not lazy_loading:
            return series.asarray(level=level)
        # The store opens the file again when it reads a tile.
        store = series.aszarr(level=level)
    return zarr.open(_ByteRangeStore(store), mode="r")


def get_image_shape(path: PathLike, key: Optional[str] = None) -> Tuple[int, ...]:
    """Get the shape of image data without loading it.

    Args:
        path: The path to the image file or container.
        key: The internal key for containers or a wildcard for an image stack, as for `util.load_image_data`.

    Returns:
        The shape of the image data.
    """
    if is_container(path):
        return tuple(load_container_data(path, key, lazy_loading=True).shape)
    if is_wsi(path):
        with tifffile.TiffFile(path) as f:
            series, level = _get_wsi_level(f, path, key)
            return tuple(series.levels[level].shape)
    if key is None and str(path).lower().endswith((".tif", ".tiff")):
        # For a stack, 'improps' only gives the shape of the first page.
        with tifffile.TiffFile(path) as f:
            return tuple(f.series[0].shape)
    if key is None:
        return tuple(imageio.improps(path).shape)
    with open_file(path, mode="r") as f:
        return tuple(f[key].shape)


def iter_input_shapes(
    paths: Iterable[PathLike], key: Optional[str] = None, selection: Optional[Selection] = None
) -> Iterator[Tuple[int, ...]]:
    """Yield the shapes of the inputs without loading them, for the CPU warning.

    This skips an input that cannot be read. The error is reported when the input is loaded.

    Args:
        paths: The paths to the inputs.
        key: The internal key for containers or a wildcard for image stacks.
        selection: The selection along the axes of OME-Zarr inputs, see `resolve_selection`.
    """
    for path in paths:
        try:
            resolved = resolve_selection(path, key, selection)
            if resolved is None:
                shape = get_image_shape(path, key=key)
            else:
                shape = tuple(stop - start for start, stop in resolved.region(resolved.label_axes).values())
        except Exception:
            continue
        yield shape


def get_input_paths(paths: Union[PathLike, Sequence[PathLike]], pattern: Optional[str] = None) -> List[str]:
    """Get the input paths from files, containers and folders.

    Args:
        paths: The input path(s). A file, a container or a remote URL is one input.
            Any other folder is searched with `pattern`.
        pattern: The glob pattern for searching folders. It selects files and containers.
            By default all files are selected, but no containers: a folder can also hold zarr files
            that are not inputs, for example cached embeddings.

    Returns:
        The input paths. The matches of a folder are sorted.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]

    input_paths = []
    for path in paths:
        path = str(path)
        if os.path.isfile(path) or is_container(path):
            input_paths.append(path)
        else:
            hits = glob(os.path.join(path, "*" if pattern is None else pattern))
            input_paths.extend(sorted(
                hit for hit in hits if os.path.isfile(hit) or (pattern is not None and is_container(hit))
            ))
    return input_paths


def get_input_name(path: PathLike) -> str:
    """Get the name of an input without its extension, e.g. 'image' for 'image.tif' or 'image.ome.zarr'.

    Args:
        path: The input path.

    Returns:
        The input name.
    """
    path = str(path)
    if is_remote(path):
        # Without the query of the URL. The URL of a bucket has no path: the name of the bucket is used.
        url = urlsplit(path)
        path = url.path.rstrip("/") or url.netloc
    name = Path(path.rstrip("/")).name
    for extension in CONTAINER_EXTENSIONS:
        if name.lower().endswith(extension):
            return name[:-len(extension)]
    return Path(name).stem


def check_unique_input_names(paths: Sequence[PathLike]) -> None:
    """Check that the inputs have different names. The name of an input gives the name of its result.

    Args:
        paths: The input paths.

    Raises:
        ValueError: If two inputs have the same name, for example 'a.tif' and 'a.ome.zarr'.
    """
    inputs_per_name = {}
    for path in paths:
        inputs_per_name.setdefault(get_input_name(path), []).append(str(path))
    duplicates = [inputs for inputs in inputs_per_name.values() if len(inputs) > 1]
    if duplicates:
        listed = "; ".join(_format_keys(inputs) for inputs in duplicates)
        raise ValueError(
            f"These inputs have the same name and would get the same result name: {listed}. "
            "Select the inputs with a pattern, or process them separately."
        )


def is_ome_zarr_path(path: PathLike) -> bool:
    """Check if a path has the ome-zarr extension '.ome.zarr'.

    Args:
        path: The path to check. It does not have to exist.

    Returns:
        Whether the path has the ome-zarr extension.
    """
    return str(path).rstrip("/").lower().endswith(".ome.zarr")


def get_output_path(path: PathLike) -> str:
    """Get the path to store a result: add the extension '.tif' to a path without an extension.

    Args:
        path: The output path.

    Returns:
        The output path with an extension.
    """
    path = str(path)
    if is_ome_zarr_path(path) or os.path.splitext(path)[1]:
        return path
    return f"{path}.tif"


def _normalize_name(name: Optional[str]) -> str:
    return re.sub(r"[^\w.-]+", "_", name or "").strip("_")


def _get_image_name(path: PathLike, key: Optional[str]) -> Optional[str]:
    root = open_container(path)
    if _is_array(root):
        return None
    group_key = _resolve_key(path, root, key, is_segmentation=False).rpartition("/")[0]
    multiscales = cs.OmeZarrGroup.from_group(root[group_key] if group_key else root).multiscales
    return multiscales[0].ome.name if multiscales else None


def get_label_name(
    input_path: Union[PathLike, np.ndarray], key: Optional[str] = None, label_name: Optional[str] = None,
    suffix: str = DEFAULT_LABEL_NAME,
) -> str:
    """Get the name of the label image for an ome-zarr output.

    Args:
        input_path: The input path or array.
        key: The key of the input data, see `resolve_container_key`.
        label_name: The name given by the user. If None, the name is derived from the input: '<name>_<suffix>',
            with the name of the image for an ome-zarr input, otherwise the normalized name of the input file.
            An array input has the name '<suffix>'.
        suffix: The kind of result, for example 'segmentation'. It keeps the default names of different results
            for the same input apart.

    Returns:
        The name of the label image.
    """
    if label_name is not None:
        if not label_name or "/" in label_name:
            raise ValueError(f"Invalid label name '{label_name}': it must not be empty or contain a '/'.")
        return label_name
    if not isinstance(input_path, (str, os.PathLike)):
        return suffix

    image_name = _get_image_name(input_path, key) if is_container(input_path) else None
    for name in (image_name, get_input_name(input_path)):
        name = _normalize_name(name)
        if name:
            return f"{name}_{suffix}"
    return suffix


def describe_output(output_path: PathLike, label_name: str) -> str:
    """Describe where a result is stored, for messages to the user.

    Args:
        output_path: The output path.
        label_name: The name of the label image for an ome-zarr output.

    Returns:
        The description.
    """
    path = os.path.abspath(str(output_path))
    return f"the label image '{label_name}' in '{path}'" if is_ome_zarr_path(output_path) else f"'{path}'"


def _get_ome_zarr_target(
    output_path: str, label_name: str
) -> Tuple[Optional[str], Optional[cs.OmeZarrGroup], bool]:
    """Find where to store a label image in an ome-zarr output.

    The next write replaces a group only if our writer marked it as incomplete.

    Returns:
        The key of the label image: 'labels/<label_name>' in an image, or None for a root label image.
        The ome-zarr metadata of the root, or None if the file must be created.
        Whether the label image is stored.
    """
    if not os.path.exists(output_path):
        return None, None, False
    try:
        container = open_container(output_path)
        root = None if _is_array(container) else cs.OmeZarrGroup.from_group(container)
    except zarr.errors.BaseZarrError as e:
        raise ValueError(f"Cannot store the result in '{output_path}': it is not a zarr file ({e}).")

    if root is not None and root.kind is None and container.attrs.get(INCOMPLETE_KEY) == label_name:
        return None, None, False
    if root is None or root.kind is not cs.GroupKind.MULTISCALE:
        raise ValueError(
            f"Cannot store the result in '{output_path}': it exists, but it does not contain an ome-zarr image "
            "at the root. Use an ome-zarr image or a new file as output."
        )
    if root.version not in cs.ome_zarr.SUPPORTED_VERSIONS_WRITE:
        raise ValueError(
            f"Cannot store the result in '{output_path}': ome-zarr version {root.version} is not supported."
        )

    multiscale = root.multiscales[0]
    if multiscale.ome.image_label is None:
        key = f"labels/{label_name}"
        if key not in container:
            return key, root, False
        group = container[key]
        if not _is_array(group):
            if group.attrs.get(INCOMPLETE_KEY) == label_name:
                return key, root, False
            metadata = cs.OmeZarrGroup.from_group(group)
            if metadata.kind is cs.GroupKind.MULTISCALE and metadata.multiscales[0].ome.image_label is not None:
                return key, root, True
        raise ValueError(f"Cannot replace '{key}' in '{output_path}': it is not an ome-zarr label image.")
    if multiscale.ome.name == label_name:
        return None, root, True
    raise ValueError(
        f"Cannot store the label image '{label_name}' in '{output_path}': its root image is the label image "
        f"'{multiscale.ome.name}'. Use another output path, or the label name '{multiscale.ome.name}'."
    )


def _is_source(selection: Optional[ResolvedSelection], output_path: PathLike) -> bool:
    """Whether the output file is the file of the selection, with the image of the selection at its root."""
    return selection is not None and selection.group_key == "" and is_same_path(selection.path, output_path)


def _region_record(selection: ResolvedSelection, axes: Sequence[str]) -> Dict[str, Any]:
    region = {axis: list(bounds) for axis, bounds in selection.region(axes).items()}
    record = {"scale": selection.scale_key, "region": region}
    if selection.channels is not None:
        record["channels"] = selection.channels
    return record


def _contains(record: Dict[str, Any], request: Dict[str, Any]) -> bool:
    region = record["region"]
    return record["scale"] == request["scale"] and all(
        axis in region and region[axis][0] <= start and stop <= region[axis][1]
        for axis, (start, stop) in request["region"].items()
    )


def _scaled_bounds(start: int, stop: int, size: int, new_size: int) -> Tuple[int, int]:
    # The smallest i with i * size // new_size >= bound is ceil(bound * new_size / size).
    return -(-start * new_size // size), -(-stop * new_size // size)


def _overlaps(record: Dict[str, Any], written: Dict[str, Dict[str, Tuple[int, int]]]) -> bool:
    """Whether a stored part overlaps the region that was written at its scale level."""
    region = written.get(record["scale"])
    return region is not None and all(
        max(start, region[axis][0]) < min(stop, region[axis][1]) for axis, (start, stop) in record["region"].items()
    )


def _subtract(record: Dict[str, Any], written: Dict[str, Dict[str, Tuple[int, int]]]) -> List[Dict[str, Any]]:
    """Get the parts of a stored part that are outside of the overlapping region that was written."""
    region = written[record["scale"]]
    rest, inside = [], dict(record["region"])
    for axis, (start, stop) in record["region"].items():
        lower, upper = max(start, region[axis][0]), min(stop, region[axis][1])
        for bounds in ([start, lower], [upper, stop]):
            if bounds[0] < bounds[1]:
                rest.append({**record, "region": {**inside, axis: bounds}})
        inside[axis] = [lower, upper]
    return rest


def _stored_label_axes(group, selection: ResolvedSelection) -> Tuple[str, ...]:
    """Get the axes of a stored label image. Check that it can store a part of the image of the selection."""
    axes = tuple(cs.OmeZarrGroup.from_group(group).multiscales[0].axes)
    missing = [axis for axis in selection.label_axes if axis not in axes and selection.size(axis) > 1]
    if missing or not set(axes) <= set(selection.label_axes):
        raise ValueError(
            f"The stored label image has the axes {list(axes)}. It cannot store a result for the image "
            f"with the axes {list(selection.axes)}. Use another label name, or replace the label image."
        )
    return axes


def _region_is_stored(output_path: str, key: Optional[str], selection: Optional[ResolvedSelection]) -> bool:
    """Check if a stored label image holds the result for a selection.

    A label image in the image of the selection holds the result if it is stored in full, or if one of its
    stored parts contains the selection at the same scale level.
    A root label image holds one result: it must be the result for the same selection.
    """
    if selection is None:
        return True
    container = open_container(output_path)
    group = container[key] if key else container
    regions = group.attrs.get(REGIONS_KEY)

    if key is not None:
        if not _is_source(selection, output_path):
            return True
        axes = _stored_label_axes(group, selection)
        request = _region_record(selection, axes)
        if regions is None:
            # A full result from an older writer has no channel information.
            regions = [{"scale": request["scale"], "region": request["region"]}]
        # A partial write also replaces the overlap at the other scale levels.
        written = {selection.scale_key: request["region"]}
        for record in regions:
            if record.get("channels") == request.get("channels"):
                continue
            scale = record["scale"]
            if scale not in written:
                written[scale] = {
                    axis: _scaled_bounds(*request["region"][axis], selection.size(axis), size)
                    for axis, size in zip(axes, group[scale].shape)
                }
            if _overlaps(record, written):
                raise ValueError(
                    f"'{key}' in '{output_path}' has different or unknown input channels. "
                    "Use another label name or explicitly overwrite the result."
                )
        return any(_contains(record, request) for record in regions)

    request = [_region_record(selection, selection.label_axes)] if selection.is_explicit else None
    if regions != request:
        raise ValueError(
            f"'{output_path}' holds the result for another selection of the input. "
            "Use another output path, or replace the result with 'overwrite=True' (python) or '--overwrite' (CLI)."
        )
    return True


def output_exists(output_path: PathLike, label_name: str, selection: Optional[ResolvedSelection] = None) -> bool:
    """Check if a result is already stored.

    Args:
        output_path: The output path.
        label_name: The name of the label image for an ome-zarr output.
        selection: The resolved selection of the input, see `resolve_selection`. A label image in the input
            file can store the results of several selections: the result is stored if the label image is
            stored in full, or if one of its stored parts contains the selection at the same scale level.

    Returns:
        Whether the output file exists, or the label image is stored with its metadata in the ome-zarr output.

    Raises:
        ValueError: If the ome-zarr output exists, but cannot store the label image, if a new ome-zarr output
            holds the result for another selection, or if the output is remote.
    """
    check_output(None, output_path)
    if not is_ome_zarr_path(output_path):
        return os.path.exists(output_path)
    key, _, exists = _get_ome_zarr_target(str(output_path), label_name)
    return exists and _region_is_stored(str(output_path), key, selection)


def skip_existing_output(
    output_path: PathLike, label_name: str, overwrite: bool, selection: Optional[ResolvedSelection] = None,
) -> bool:
    """Check if a result is already stored and must not be replaced. Print an info in this case.

    Args:
        output_path: The output path.
        label_name: The name of the label image for an ome-zarr output.
        overwrite: Whether to replace a stored result.
        selection: The resolved selection of the input, see `output_exists`.

    Returns:
        Whether to skip the computation of this result.
    """
    if overwrite or not output_exists(output_path, label_name, selection):
        return False
    print(
        f"The result is already stored in {describe_output(output_path, label_name)}. Skipping it. "
        "Pass 'overwrite=True' (python) or '--overwrite' (CLI) to replace it."
    )
    return True


def load_output(
    output_path: PathLike, label_name: str, selection: Optional[ResolvedSelection] = None, ndim: Optional[int] = None,
) -> np.ndarray:
    """Load a stored result.

    A label image in an ome-zarr image has the scale levels of the image. If the input is this image,
    the selected part is loaded at the scale level of the input, so that the result has the shape of the input.
    In all other cases the highest resolution is loaded in full.

    Args:
        output_path: The output path.
        label_name: The name of the label image for an ome-zarr output.
        selection: The resolved selection of the input, see `resolve_selection`.
        ndim: The requested spatial dimensionality. A single-slice volume keeps its Z axis for 3d.

    Returns:
        The result.
    """
    if not is_ome_zarr_path(output_path):
        return imageio.imread(output_path)
    label_key, _, _ = _get_ome_zarr_target(str(output_path), label_name)
    if label_key is not None and _is_source(selection, output_path):
        root = open_container(output_path)
        scale_key = f"{label_key}/{selection.scale_key}"
        if scale_key in root and _is_array(root[scale_key]):
            axes = _stored_label_axes(root[label_key], selection)
            labels = root[scale_key][tuple(selection.index[selection.axes.index(axis)] for axis in axes)]
            if ndim is None and not selection.is_explicit:
                # Without a selection or dimensionality override, preserve the stored shape.
                return labels
            # Match the singleton axes removed by prepare_annotation_image on the first run.
            labels = np.squeeze(labels)
            return labels[None] if ndim == 3 and labels.ndim == 2 else labels
    return load_container_data(output_path, key=label_key)


def _default_chunks(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    ndim = len(shape)
    return tuple(min(size, 256 if axis >= ndim - 2 else 32) for axis, size in enumerate(shape))


def _spatial_axes(multiscale: cs.Multiscale, ndim: int) -> List[str]:
    """The axes of an image that a segmentation with `ndim` dimensions keeps: no channel axis and no singleton axes."""
    scale = multiscale.first_value
    axes = [axis for axis in multiscale.axes if scale.ome_zarr_axes[axis].type != "channel"]
    if len(axes) > ndim:
        axes = [axis for axis in axes if scale.shape[axis] != 1]
    if len(axes) != ndim:
        raise ValueError(
            f"The segmentation has {ndim} dimensions, but the image has the axes {list(multiscale.axes)}."
        )
    return axes


def _new_label_axes(selection: ResolvedSelection, ndim: int) -> Tuple[str, ...]:
    """The axes of a new label image in the image of a selection, for a segmentation with `ndim` dimensions.

    The label image has no channel axis and no singleton axes of the image. It keeps the singleton axes
    if the segmentation has them. An axis that the selection reduces to one index is not a singleton axis:
    the label image keeps it, so that it can store the results for the other indices.
    """
    axes = selection.label_axes
    return axes if len(axes) == ndim else tuple(axis for axis in axes if selection.size(axis) > 1)


def _cropped_axes(selection: ResolvedSelection, ndim: int) -> List[str]:
    """The axes of a segmentation with `ndim` dimensions for the data of a selection."""
    axes = [axis for axis in selection.label_axes if axis in selection.kept_axes]
    if len(axes) > ndim:
        region = selection.region(axes)
        axes = [axis for axis in axes if region[axis][1] - region[axis][0] > 1]
    if len(axes) != ndim:
        raise ValueError(
            f"The segmentation has {ndim} dimensions, but the selection of the input has the axes {axes}."
        )
    return axes


def _match_region_shape(segmentation: np.ndarray, shape: Tuple[int, ...], path: str) -> np.ndarray:
    """Bring a segmentation to the shape of its region. Only singleton axes can differ."""
    if tuple(size for size in segmentation.shape if size != 1) != tuple(size for size in shape if size != 1):
        raise ValueError(
            f"The segmentation has the shape {segmentation.shape}, but the selection of the input "
            f"has the shape {shape} in '{path}'."
        )
    return segmentation.reshape(shape)


def _resize_region(
    data: np.ndarray, bounds: Sequence[Tuple[int, int]], shape: Tuple[int, ...], new_shape: Tuple[int, ...],
) -> Tuple[List[int], Optional[np.ndarray]]:
    """Resize a region of a segmentation with nearest neighbor sampling, which keeps the label ids.

    The index `i` of the resized array takes the index `i * size // new_size` of the array, for each axis.
    Downsampling takes the first pixel of each block. Upsampling repeats each pixel.
    The resized region holds the indices that take their value from the region. It can be empty.

    Args:
        data: The data of the region.
        bounds: The range (start, stop) of the region for each axis of the array.
        shape: The full shape of the array.
        new_shape: The full shape of the resized array.

    Returns:
        The start of the resized region for each axis, and its data or None if it is empty.
    """
    starts, indices = [], []
    for (start, stop), size, new_size in zip(bounds, shape, new_shape):
        new_start, new_stop = _scaled_bounds(start, stop, size, new_size)
        starts.append(new_start)
        indices.append(np.arange(new_start, new_stop) * size // new_size - start)
    if any(len(index) == 0 for index in indices):
        return starts, None
    return starts, data[np.ix_(*indices)]


def _write_root_label_image(
    path: str, root: Optional[cs.OmeZarrGroup], segmentation: np.ndarray, label_name: str, n_threads: int,
    selection: Optional[ResolvedSelection],
) -> z5py.Group:
    if selection is None or not selection.is_explicit:
        axes = "zyx"[-segmentation.ndim:]
        scale = cs.Scale(dict(zip(axes, segmentation.shape)))
    else:
        # The label image keeps the pixel size of the input. Its translation is the start of the selection.
        axes = _cropped_axes(selection, segmentation.ndim)
        region = selection.region(axes)
        _match_region_shape(segmentation, tuple(stop - start for start, stop in region.values()), path)
        source = selection.scale.with_axes(axes)
        translation = {axis: source.translation[axis] + region[axis][0] * source.pixel_size[axis] for axis in axes}
        scale = cs.Scale(
            dict(zip(axes, segmentation.shape)), pixel_size=source.pixel_size, unit=source.unit,
            translation=translation, ome_zarr_axes=source.ome_zarr_axes,
        )

    # A new file uses ome-zarr 0.5 (zarr v3). An existing label image keeps its version.
    if not os.path.exists(path):
        f, version = z5py.File(path, mode="x", zarr_format=3), "0.5"
    else:
        f = z5py.File(path, mode="a")
        if root is None and f.attrs.get(INCOMPLETE_KEY) != label_name:
            raise ValueError(f"Cannot replace an unrecognized zarr group at '{path}'.")
        version = root.version if root is not None else (
            "0.4" if os.path.exists(os.path.join(path, ".zgroup")) else "0.5"
        )
    f.attrs[INCOMPLETE_KEY] = label_name
    if root is not None:
        # The metadata is removed first and written last, so that a write that fails leaves no stored result.
        cs.OmeZarrGroup().update_attrs(f, version=version)
        for key in root.multiscales[0]:
            del f[key]
    elif ROOT_SCALE_KEY in f:
        del f[ROOT_SCALE_KEY]
    if REGIONS_KEY in f.attrs:
        del f.attrs[REGIONS_KEY]

    multiscale = cs.Multiscale.from_single(scale, scale_key=ROOT_SCALE_KEY)
    multiscale.ome.name = label_name
    multiscale.ome.image_label = cs.ome_zarr.ImageLabel()

    f.create_dataset(
        ROOT_SCALE_KEY, data=segmentation, chunks=_default_chunks(segmentation.shape), n_threads=n_threads
    )
    if selection is not None and selection.is_explicit:
        f.attrs[REGIONS_KEY] = [_region_record(selection, selection.label_axes)]
    cs.OmeZarrGroup.from_single(multiscale).update_attrs(f, version=version)
    del f.attrs[INCOMPLETE_KEY]
    return f


def _add_id_offset(segmentation: np.ndarray, offset: int, dtype: np.dtype, path: str) -> np.ndarray:
    max_id = int(segmentation.max()) + offset
    if max_id > np.iinfo(dtype).max:
        raise ValueError(
            f"Cannot store the segmentation in '{path}': the label id {max_id} does not fit "
            f"in the data type '{dtype}' of the label image."
        )
    segmentation = segmentation.astype(dtype)
    if offset:
        segmentation[segmentation != 0] += np.asarray(offset, dtype=dtype)
    return segmentation


def _write_labels_image(
    path: str, image: cs.OmeZarrGroup, segmentation: np.ndarray, label_name: str, n_threads: int,
    selection: Optional[ResolvedSelection], unique_ids: bool, is_stored: bool,
) -> Tuple[z5py.Group, bool, int]:
    """Write a segmentation to the label image 'labels/<label_name>' of an ome-zarr image.

    Returns:
        The group of the label image.
        Whether the segmentation was added to a stored label image. Otherwise the label image is new.
        The offset that was added to the label ids.
    """
    multiscale = image.multiscales[0]
    f = z5py.File(path, mode="a")
    labels = f.require_group("labels")
    group = labels[label_name] if is_stored else None

    if _is_source(selection, path):
        scale_key = selection.scale_key
        full_axes = _new_label_axes(selection, segmentation.ndim)
        if group is not None and not selection.is_full(full_axes):
            axes = _stored_label_axes(group, selection)
        else:
            axes = full_axes
        bounds = list(selection.region(axes).values())
        segmentation = _match_region_shape(segmentation, tuple(stop - start for start, stop in bounds), path)
        shapes = {key: tuple(scale.shape[axis] for axis in axes) for key, scale in multiscale.items()}
    else:
        # The input is not this image: the segmentation must have the shape of one of the scale levels.
        axes = _spatial_axes(multiscale, segmentation.ndim)
        shapes = {key: tuple(scale.shape[axis] for axis in axes) for key, scale in multiscale.items()}
        if segmentation.shape not in shapes.values():
            raise ValueError(
                f"The segmentation has the shape {segmentation.shape}, but the scale levels of the image in "
                f"'{path}' have the shapes {list(shapes.values())} for the axes {axes}."
            )
        scale_key = next(key for key, shape in shapes.items() if shape == segmentation.shape)
        bounds = [(0, size) for size in segmentation.shape]
    is_full = segmentation.shape == shapes[scale_key]

    add_to_stored = group is not None and not is_full
    if add_to_stored:
        regions = group.attrs[REGIONS_KEY] if REGIONS_KEY in group.attrs else None
        if MAX_ID_KEY in group.attrs:
            stored_max_id = group.attrs[MAX_ID_KEY]
        else:
            stored_max_id = int(group[next(iter(multiscale))][:].max())
        offset = stored_max_id if unique_ids else 0
        segmentation = _add_id_offset(segmentation, offset, group[scale_key].dtype, path)
    else:
        # A full segmentation replaces the label image. This also removes the incomplete result of a write
        # that failed.
        if label_name in labels:
            if not is_stored and labels[label_name].attrs.get(INCOMPLETE_KEY) != label_name:
                raise ValueError(f"Cannot replace an unrecognized group at 'labels/{label_name}'.")
            del labels[label_name]
        group = labels.create_group(label_name)
        group.attrs[INCOMPLETE_KEY] = label_name
        regions, stored_max_id, offset = (None if is_full else []), 0, 0

    written = {}  # The region that is written at each scale level.
    axis_indices = [multiscale.axes.index(axis) for axis in axes]
    for key, shape in shapes.items():
        starts, data = _resize_region(segmentation, bounds, shapes[scale_key], shape)
        if add_to_stored:
            dataset = group[key]
        else:
            image_chunks, image_shards = f[key].chunks, f[key].shards
            # z5py limits the chunks to the shape. The shards keep the number of chunks per shard of the image.
            chunks = tuple(min(image_chunks[index], size) for index, size in zip(axis_indices, shape))
            shards = None if image_shards is None else tuple(
                chunk * (image_shards[index] // image_chunks[index]) for index, chunk in zip(axis_indices, chunks)
            )
            if is_full:
                group.create_dataset(key, data=data, chunks=chunks, shards=shards, n_threads=n_threads)
                continue
            dataset = group.create_dataset(
                key, shape=shape, dtype=segmentation.dtype, chunks=chunks, shards=shards, n_threads=n_threads
            )
        if data is not None:
            dataset.n_threads = n_threads
            dataset[tuple(slice(start, start + size) for start, size in zip(starts, data.shape))] = data
            written[key] = {axis: (start, start + size) for axis, start, size in zip(axes, starts, data.shape)}

    # The metadata is written after the data, so that a write that fails leaves no stored result.
    if not add_to_stored:
        # The spec requires the same scale levels for a label image as for its image.
        label_multiscale = cs.Multiscale({key: scale.with_axes(axes) for key, scale in multiscale.items()})
        label_multiscale.ome.name = label_name
        label_multiscale.ome.image_label = cs.ome_zarr.ImageLabel(source="../../")
        cs.OmeZarrGroup.from_single(label_multiscale).update_attrs(group, version=image.version)

        children = cs.OmeZarrGroup.from_group(labels).children
        if label_name not in [child.path for child in children]:
            children += (cs.ChildRef("label_multiscale", label_name),)
        cs.OmeZarrGroup(children=children).update_attrs(labels, version=image.version)

    if is_full and _is_source(selection, path) and selection.channels is not None:
        # A full result covers all levels, but only for the input channels it was computed from.
        group.attrs[REGIONS_KEY] = [
            {
                "scale": key, "channels": selection.channels,
                "region": {axis: [0, size] for axis, size in zip(axes, shape)},
            } for key, shape in shapes.items()
        ]
    if not is_full:
        # A label image without the regions is stored in full. It stays so if a part of it is replaced.
        if regions is None and selection.channels is not None:
            # The new part has channels, but the channels of the stored result are unknown.
            regions = [
                {"scale": key, "region": {axis: [0, size] for axis, size in zip(axes, shape)}}
                for key, shape in shapes.items()
            ]
        if regions is not None:
            record = _region_record(selection, axes)
            kept = []
            for part in regions:
                same_channels = part.get("channels") == record.get("channels")
                if not _overlaps(part, written) or (same_channels and _contains(part, record)):
                    kept.append(part)
                else:
                    # Preserve the channels of every untouched piece, even after a same-channel overlap.
                    kept.extend(_subtract(part, written))
            group.attrs[REGIONS_KEY] = kept + [record] if record not in kept else kept
        group.attrs[MAX_ID_KEY] = max(stored_max_id, int(segmentation.max()))
    if not add_to_stored:
        del group.attrs[INCOMPLETE_KEY]
    return group, add_to_stored, offset


def write_label_image(path: PathLike, labels: np.ndarray) -> None:
    """Save a label image as an image file.

    A tif file gets one page per slice or frame. By default, a stack with three or four slices is stored
    as one RGB image. The photometric tag prevents this in tifffile. imageio >= 2.38 also sets the planar
    configuration of such a stack, unless it is given.

    Args:
        path: The path of the image file.
        labels: The label image.
    """
    imageio.imwrite(path, labels, compression="zlib", photometric="minisblack", planarconfig=None)


def write_segmentation(
    output_path: PathLike,
    segmentation: np.ndarray,
    label_name: str = DEFAULT_LABEL_NAME,
    overwrite: bool = False,
    num_workers: Optional[int] = None,
    provenance: Optional[List[Dict[str, Any]]] = None,
    selection: Optional[ResolvedSelection] = None,
    unique_ids: bool = False,
) -> int:
    """Store a segmentation as an image file or as a label image in an ome-zarr file.

    An output path that ends with '.ome.zarr' stores the segmentation as an ome-zarr label image:
    - In an existing ome-zarr image, for example the input image, as 'labels/<label_name>'. The label image has the
      same scale levels, chunks and shards as the image: the segmentation must have the shape of one level without
      the channel axis, and the other levels are computed with nearest neighbor resizing.
    - In a new file, as the root image, with a single scale level and ome-zarr version 0.5.
    Any other output path stores the segmentation with imageio, a tif with zlib compression.

    A selection of the input gives the place of the segmentation:
    - In the image of the selection, the segmentation is stored in the selected part of the label image,
      at all scale levels. The label image records its stored parts. The rest of the label image is kept,
      so that it can store the results of several selections, for example one per time point.
    - In a new ome-zarr file, the segmentation is stored as it is. The label image gets the pixel size
      of the input and the translation of the selected part.
    - An image file stores the segmentation as it is.

    Args:
        output_path: The output path. It must be local.
        segmentation: The segmentation. An ome-zarr output supports 2d and 3d segmentations.
            A segmentation with a time axis is not supported. With a selection, the label image
            in the image of the selection has a time axis if the image has one.
        label_name: The name of the label image for an ome-zarr output, see `get_label_name`.
        overwrite: Whether to replace a stored result. The writer automatically retries results that it
            marked incomplete. The result of a selection replaces only the selected part of a label image
            in the image of the selection.
        num_workers: The number of threads to write the chunks of an ome-zarr label image.
            By default the number of CPUs.
        provenance: The steps that produced the segmentation, see `micro_sam._provenance.make_step`.
            They are stored in the attributes of an ome-zarr label image. Other outputs do not store them.
            The steps of a part are added to the steps of the label image.
        selection: The resolved selection of the input, see `resolve_selection`.
        unique_ids: Whether to keep the label ids unique if the segmentation is added to a stored label image.
            The maximum id of the label image is then added to the ids of the segmentation.

    Returns:
        The offset that was added to the label ids of the segmentation. It is 0 without `unique_ids`.
    """
    check_output(None, output_path)
    output_path = str(output_path)
    is_ome_zarr = is_ome_zarr_path(output_path)
    if is_ome_zarr:
        segmentation = np.asarray(segmentation)
        if segmentation.ndim not in (2, 3):
            raise ValueError(
                f"Cannot store a segmentation with {segmentation.ndim} dimensions in '{output_path}': an ome-zarr "
                "output supports only 2d and 3d segmentations. A time axis is not supported."
            )
        key, root, is_stored = _get_ome_zarr_target(output_path, label_name)
        # The result of another selection can be added to a stored label image.
        exists = is_stored and not overwrite and _region_is_stored(output_path, key, selection)
    else:
        exists = os.path.exists(output_path)
    if exists and not overwrite:
        raise FileExistsError(f"{describe_output(output_path, label_name)} exists already. Pass overwrite=True.")

    output_dir = os.path.dirname(output_path.rstrip("/"))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if not is_ome_zarr:
        write_label_image(output_path, segmentation)
        return 0

    n_threads = num_workers or os.cpu_count() or 1
    if key is None:
        group = _write_root_label_image(output_path, root, segmentation, label_name, n_threads, selection)
        write_provenance(group, provenance)
        return 0
    group, added, offset = _write_labels_image(
        output_path, root, segmentation, label_name, n_threads, selection, unique_ids, is_stored
    )
    # The steps of a label image that is replaced are removed.
    write_provenance(group, provenance, append=added)
    return offset
