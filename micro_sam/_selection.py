"""Select a part of an ome-zarr image by axis name.

A selection maps the name of an axis to an index:
- An integer selects one index. The axis is dropped.
- A slice selects a half-open range. The axis is kept. A step is not supported.
- A list of integers selects channels. It is only valid for the channel axis.
An axis without an entry is loaded in full. A negative index counts from the end of the axis.
An index outside of the axis is an error.

The entry 's' is not an axis. It selects the scale level by its index in the ome-zarr metadata.

All indices are pixel coordinates at the selected scale level.
"""

import numbers
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

SCALE_AXIS = "s"

AxisIndex = Union[int, slice, Tuple[int, ...]]
Selection = Mapping[str, Union[int, slice, Sequence[int]]]


def _parse_int(text: str, token: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"Invalid selection '{token}': '{text}' is not an integer.") from None


def parse_selection(tokens: Sequence[str]) -> Dict[str, Union[int, slice, List[int]]]:
    """Parse the text form of a selection, for example from the CLI.

    Each token has the form '<axis>=<value>'. The value is one of:
    - '<index>': one index, for example 't=0'.
    - '<start>:<stop>': a half-open range, for example 'z=20:80'. An empty bound selects up to the end of the axis.
    - '<index>,<index>,...': a list of channels, for example 'c=0,2'.

    Args:
        tokens: The tokens.

    Returns:
        The selection.

    Raises:
        ValueError: If a token is invalid or an axis is given twice.
    """
    selection = {}
    for token in tokens:
        axis, separator, value = (part.strip() for part in token.partition("="))
        if not separator or not axis or not value:
            raise ValueError(f"Invalid selection '{token}': expected '<axis>=<value>', for example 'z=20:80'.")
        if axis in selection:
            raise ValueError(f"The selection has two entries for the axis '{axis}'.")
        if ":" in value:
            bounds = value.split(":")
            if len(bounds) != 2:
                raise ValueError(f"Invalid selection '{token}': a range is '<start>:<stop>'. A step is not supported.")
            selection[axis] = slice(*(_parse_int(bound, token) if bound.strip() else None for bound in bounds))
        elif "," in value:
            selection[axis] = [_parse_int(index, token) for index in value.split(",") if index.strip()]
        else:
            selection[axis] = _parse_int(value, token)
    return selection


def _normalize_int(axis: str, value: int, size: int) -> int:
    index = value + size if value < 0 else value
    if not 0 <= index < size:
        raise ValueError(f"The index {value} is out of bounds for the axis '{axis}' with size {size}.")
    return index


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def normalize_index(axis: str, value: Any, size: int, is_channel: bool) -> AxisIndex:
    """Bring the selection of one axis to its normal form and check it against the size of the axis.

    Args:
        axis: The name of the axis.
        value: The selection of the axis.
        size: The size of the axis.
        is_channel: Whether the axis is the channel axis.

    Returns:
        An index in [0, size), a slice with explicit bounds in [0, size], or a tuple of indices in [0, size).

    Raises:
        ValueError: If the value has no valid form, or if it is out of bounds.
    """
    if _is_int(value):
        return _normalize_int(axis, int(value), size)

    if isinstance(value, slice):
        if value.step not in (None, 1):
            raise ValueError(f"The selection of the axis '{axis}' has a step. A step is not supported.")
        if not all(bound is None or _is_int(bound) for bound in (value.start, value.stop)):
            raise ValueError(f"The selection of the axis '{axis}' must have integer bounds.")
        start = 0 if value.start is None else int(value.start)
        stop = size if value.stop is None else int(value.stop)
        start, stop = (bound + size if bound < 0 else bound for bound in (start, stop))
        if not 0 <= start < stop <= size:
            raise ValueError(
                f"The range {value.start}:{value.stop} is empty or out of bounds "
                f"for the axis '{axis}' with size {size}."
            )
        return slice(start, stop)

    is_list = isinstance(value, Sequence) and not isinstance(value, (str, bytes))
    if is_list and len(value) > 0 and all(_is_int(index) for index in value):
        if not is_channel:
            raise ValueError(
                f"The axis '{axis}' has a list of indices. A list is only valid for the channel axis: "
                "use one index or a range."
            )
        return tuple(_normalize_int(axis, int(index), size) for index in value)

    raise ValueError(
        f"Invalid selection {value!r} for the axis '{axis}': expected an integer, a slice or a list of integers."
    )


@dataclass(frozen=True)
class ResolvedSelection:
    """A selection that is resolved against one scale level of an ome-zarr image.

    It goes from the read to the write, so that a result is stored at the place of its input.
    """
    path: Any
    """The path or URL of the ome-zarr file."""
    group_key: str
    """The key of the image group. It is empty for the image at the root."""
    scale_key: str
    """The name of the array of the scale level in the image group."""
    scale_index: Optional[int]
    """The index of the scale level, or None if the key of the input is the full path of the array."""
    scale_level: int
    """The index of the scale level, also if the key of the input is the full path of the array."""
    axes: Tuple[str, ...]
    axis_types: Tuple[Optional[str], ...]
    shape: Tuple[int, ...]
    """The full shape of the array of the scale level."""
    index: Tuple[AxisIndex, ...]
    """The normalized selection of each axis, see `normalize_index`."""
    is_explicit: bool
    """Whether the user gave a selection. Otherwise every axis is selected in full, at the scale of the key."""
    scale: Any = field(default=None, repr=False, compare=False)
    """The `clearscale.Scale` of the scale level. It holds the pixel size, the unit and the translation."""

    @property
    def array_key(self) -> str:
        return f"{self.group_key}/{self.scale_key}" if self.group_key else self.scale_key

    def _extent(self, position: int) -> int:
        index = self.index[position]
        if isinstance(index, slice):
            return index.stop - index.start
        return len(index) if isinstance(index, tuple) else 1

    def _positions(self, axis_type: str) -> List[int]:
        return [position for position, this_type in enumerate(self.axis_types) if this_type == axis_type]

    @property
    def ndim(self) -> int:
        """The number of space axes with more than one pixel in the selection."""
        return sum(self._extent(position) > 1 for position in self._positions("space"))

    @property
    def time_extent(self) -> int:
        """The number of selected time points. It is 1 without a time axis."""
        positions = self._positions("time")
        return self._extent(positions[0]) if positions else 1

    @property
    def n_channels(self) -> int:
        """The number of selected channels. It is 1 without a channel axis."""
        positions = self._positions("channel")
        return self._extent(positions[0]) if positions else 1

    @property
    def channels(self) -> Optional[List[int]]:
        """The ordered input channels, for distinguishing results from a multichannel image."""
        positions = self._positions("channel")
        if not positions or self.shape[positions[0]] == 1:
            return None
        index = self.index[positions[0]]
        if isinstance(index, slice):
            return list(range(index.start, index.stop))
        return [index] if isinstance(index, int) else list(index)

    @property
    def kept_axes(self) -> Tuple[str, ...]:
        """The axes of the selected data: the axes that are not selected with one index."""
        return tuple(axis for axis, index in zip(self.axes, self.index) if not isinstance(index, int))

    @property
    def label_axes(self) -> Tuple[str, ...]:
        """The axes that a label image of this image can have: all axes except the channel axis."""
        return tuple(axis for axis, axis_type in zip(self.axes, self.axis_types) if axis_type != "channel")

    def size(self, axis: str) -> int:
        """The full size of an axis at the scale level."""
        return self.shape[self.axes.index(axis)]

    def region(self, axes: Sequence[str]) -> Dict[str, Tuple[int, int]]:
        """The selected range (start, stop) of each of the given axes. A list of channels has no range.

        Args:
            axes: The axes.

        Returns:
            The range of each axis.
        """
        region = {}
        for axis in axes:
            index = self.index[self.axes.index(axis)]
            if isinstance(index, tuple):
                raise ValueError(f"The axis '{axis}' is selected with a list of indices. It has no range.")
            region[axis] = (index.start, index.stop) if isinstance(index, slice) else (index, index + 1)
        return region

    def is_full(self, axes: Sequence[str]) -> bool:
        """Whether the selection covers the given axes in full.

        Args:
            axes: The axes.

        Returns:
            Whether each of the axes is selected in full.
        """
        return all(bounds == (0, self.size(axis)) for axis, bounds in self.region(axes).items())

    def label_selection(self) -> Dict[str, Any]:
        """The selection for a segmentation or mask of this image: the same selection without the channel axis."""
        if not self.is_explicit:
            return {}
        label_axes = self.label_axes
        selection = {axis: index for axis, index in zip(self.axes, self.index) if axis in label_axes}
        if self.scale_index is not None:
            selection[SCALE_AXIS] = self.scale_index
        return selection

    def to_json(self) -> Dict[str, Any]:
        """The selection as a JSON object: an index, a range '<start>:<stop>' or a list of indices per axis."""
        record = {} if self.scale_index is None else {SCALE_AXIS: self.scale_index}
        for axis, index in zip(self.axes, self.index):
            if isinstance(index, slice):
                record[axis] = f"{index.start}:{index.stop}"
            else:
                record[axis] = list(index) if isinstance(index, tuple) else index
        return record
