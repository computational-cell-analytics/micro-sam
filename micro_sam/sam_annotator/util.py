import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from skimage import draw

import napari

from .. import util
from ._state import AnnotatorState

# Green and Red
LABEL_COLOR_CYCLE = ["#00FF00", "#FF0000"]
"""@private"""

SCRIBBLE_SHAPE_TYPES = ("path", "line")
"""Napari shape types interpreted as sparse scribble prompts."""

SCRIBBLE_DRAW_MODES = ("add_path", "add_polyline", "add_line")
"""Napari Shapes modes that create open scribble prompts."""


#
# Misc helper functions
#


# The image normalization is shared with the headless entry points, so the GUI and the CLI read the
# same array the same way. It lives in 'micro_sam.util', which does not import napari.
prepare_annotation_image = util.prepare_annotation_image


def _validate_sam2_model_type(model_type: str, tool: str) -> None:
    """Check that the segmentation and tracking tools support the model.

    Only the classification tools support other models and the backbones without a segmentation decoder.

    Args:
        model_type: The name of the model.
        tool: The name of the annotation tool, for example 'segmentation' or 'tracking'.

    Raises:
        ValueError: If the tool does not support the model.
    """
    from ..v2.util import CLASSIFICATION_BACKBONES

    if not model_type.startswith("hvit_"):
        raise ValueError(
            f"The {tool} annotator does not support the model '{model_type}'. Use a (µ)SAM2 model ('hvit_*')."
        )
    if model_type.startswith(CLASSIFICATION_BACKBONES):
        raise ValueError(
            f"The {tool} annotator does not support the model '{model_type}'. Only the classification tools support it."
        )


def _add_image_layer(viewer, image, rgb):
    """Add the image that the tool works on. The viewer can already contain other image layers.

    Args:
        viewer: The napari viewer.
        image: The image data.
        rgb: Whether the last axis of the image is a color axis.

    Returns:
        The image layer.
    """
    layer = viewer.add_image(image, name="image", rgb=rgb)
    # napari changes the name if the viewer already contains a layer with this name.
    AnnotatorState().image_name = layer.name
    return layer


def _replace_image_layer(viewer, image_layer, data, rgb):
    """Replace an image layer with a layer that holds the prepared data.

    The new layer has the name, the position and the scale of the old layer. The active layer stays the same.

    Args:
        viewer: The napari viewer.
        image_layer: The image layer to replace.
        data: The prepared image data, see `prepare_annotation_image`.
        rgb: Whether the last axis of the data is a color axis.

    Returns:
        The new image layer.
    """
    name, index = image_layer.name, viewer.layers.index(image_layer.name)
    ndim = data.ndim - 1 if rgb else data.ndim
    scale = tuple(image_layer.scale)
    if len(scale) != ndim:  # The prepared data does not have the singleton axes of the layer.
        scale = tuple(value for value, size in zip(scale, image_layer.data.shape) if size != 1)
    if len(scale) != ndim:
        scale = None

    active = viewer.layers.selection.active
    del viewer.layers[name]
    new_layer = viewer.add_image(data, name=name, rgb=rgb, scale=scale)
    viewer.layers.move(len(viewer.layers) - 1, index)
    viewer.layers.selection.active = new_layer if active is image_layer else active
    viewer.reset_view()
    return new_layer


def _set_current_property(layer, name, value):
    """Set the value of a property for the next prompt. The selected prompts keep their values."""
    current_properties = layer.current_properties
    current_properties[name] = np.array([value])
    # Napari would otherwise write every current property to the selected prompts.
    with layer.block_update_properties():
        layer.current_properties = current_properties


def _set_property_of_prompts(layer, name, value, indices):
    """Set the value of one property for the given prompts."""
    values = np.asarray(layer.properties.get(name, []), dtype=object).copy()
    indices = [index for index in indices if index < len(values)]
    # The lengths differ while napari removes a prompt.
    if len(values) != len(layer.data) or all(values[index] == value for index in indices):
        return

    values[indices] = value
    current_properties = layer.current_properties
    layer.properties = {**layer.properties, name: values}
    # The assignment to 'properties' resets the current properties.
    with layer.block_update_properties():
        layer.current_properties = current_properties
    layer.refresh_colors()


def set_track_property(layer, name, value, viewer=None):
    """Set the track id or the track state for the next prompt.

    The selected prompts also take the new value if their layer is active and one of them is in the
    current frame. Otherwise the function clears the selection, because napari keeps a finished prompt
    selected. For example, the mother keeps its division when the user starts to track a daughter.

    Args:
        layer: The prompt layer.
        name: The name of the property, 'track_id' or 'state'.
        value: The new value.
        viewer: The napari viewer. Without it, all selected prompts take the new value.
    """
    selected = [index for index in layer.selected_data if index < len(layer.data)]
    set_selected = relabels_selection(layer, viewer)
    if set_selected and viewer is not None:
        frame = current_slice(viewer, layer)
        set_selected = any(int(np.round(np.atleast_2d(layer.data[index])[0, 0])) == frame for index in selected)
    if selected and not set_selected:
        layer.selected_data = set()

    _set_current_property(layer, name, value)
    if selected and set_selected:
        _set_property_of_prompts(layer, name, value, selected)


def set_prompt_label(layer, new_label, relabel_selected: bool = True):
    """Set the current prompt label and relabel selected shapes consistently.

    The function updates the selected points and open shapes in all modes. Napari updates selected
    shapes only in the select and pan/zoom modes. So the prompt menu and the ``T`` key have the same
    effect on both layer types. The other properties keep their values.

    Args:
        layer: The prompt layer.
        new_label: The label to set as the drawing default.
        relabel_selected: Whether the layer's selected scribbles also take the new label. Pass False
            for a layer the user is not working in: napari leaves a freshly drawn scribble selected,
            so a polarity change aimed at another layer would otherwise silently relabel it.
    """
    if isinstance(layer, napari.layers.Shapes):
        # Napari may briefly retain a selected shape index after the corresponding geometry and
        # feature row have been removed. Setting current_properties in that state tries to update a
        # missing pandas row. Drop these stale indices before applying the new drawing label.
        valid_selection = {
            index for index in layer.selected_data if 0 <= index < len(layer.data)
        }
        if valid_selection != layer.selected_data:
            layer.selected_data = valid_selection

    is_shapes = isinstance(layer, napari.layers.Shapes)
    if not relabel_selected and layer.selected_data:
        # Napari keeps the last prompt selected, so a later change would still reach it.
        layer.selected_data = set()

    _set_current_property(layer, "label", new_label)
    if relabel_selected and layer.selected_data:
        selected = list(layer.selected_data)
        if is_shapes:
            shape_types = layer.shape_type
            selected = [index for index in selected if shape_types[index] in SCRIBBLE_SHAPE_TYPES]
        _set_property_of_prompts(layer, "label", new_label, selected)

    layer.refresh()
    if isinstance(layer, napari.layers.Shapes):
        # During layer reset/teardown napari can briefly clear shape geometry before shrinking the
        # feature table. Refreshing mapped colors in that transient state raises because the color
        # array and ShapeList have different lengths. The subsequent data/features event will
        # refresh once they are aligned again.
        n_shapes = len(layer.data)
        if any(len(values) != n_shapes for values in layer.properties.values()):
            return
    layer.refresh_colors()


def relabels_selection(layer, viewer) -> bool:
    """Whether a polarity change may also relabel this layer's selected scribbles.

    Only the layer the user is working in may: napari leaves a freshly drawn scribble selected, so a
    polarity change aimed at another layer would otherwise reach back and relabel it. Without a viewer
    to ask, the caller already knows which layer is active and this stays permissive.

    Args:
        layer: The prompt layer about to take a new label.
        viewer: The napari viewer, or None when the active layer cannot be determined.

    Returns:
        Whether the layer's selected scribbles should take the new label too.
    """
    if viewer is None:
        return True
    # Compare by name: napari hands out layers wrapped in a public-only proxy, so the active layer is
    # not always the same object as the one in 'viewer.layers'.
    active = viewer.layers.selection.active
    return active is not None and layer.name == active.name


def toggle_label(active_prompts, *linked_prompts):
    """Toggle the positive/negative label of the active prompt layer, and follow with the linked ones.

    The polarity itself is global: it becomes the drawing default for every prompt layer, so the shared
    prompt menu keeps describing all of them. Only the active layer also relabels its selected
    scribbles - napari leaves a freshly drawn scribble selected, so flipping the polarity for the next
    point would otherwise reach back and relabel it.

    Args:
        active_prompts: The prompt layer the toggle came from, and the source of the current label.
        linked_prompts: The other prompt layers, which follow the new drawing default.
    """
    current_label = active_prompts.current_properties["label"][0]
    new_label = "negative" if current_label == "positive" else "positive"
    set_prompt_label(active_prompts, new_label)
    for layer in linked_prompts:
        set_prompt_label(layer, new_label, relabel_selected=False)


def normalize_prompt_shape_labels(layer_or_event):
    """Keep closed shape prompts positive while preserving labels for open scribbles.

    The shared Shapes layer uses its ``label`` property for edge coloring. Boxes and dense mask
    shapes do not support negative semantics, so they are normalized to positive after creation.
    The function then restores the current drawing defaults. A box that you draw does not change
    the label for the next point or scribble. In the tracking annotator it also keeps the current
    ``track_id``.
    """
    layer = layer_or_event if hasattr(layer_or_event, "shape_type") else layer_or_event.source
    shape_types = list(layer.shape_type)
    labels = np.asarray(layer.properties.get("label", []), dtype=object)
    if len(shape_types) != len(labels):
        return

    normalized = labels.copy()
    for index, shape_type in enumerate(shape_types):
        if shape_type not in SCRIBBLE_SHAPE_TYPES:
            normalized[index] = "positive"
    if np.array_equal(labels, normalized):
        return

    # Save the drawing defaults first. An assignment to 'layer.properties' resets the current
    # value of every column. This would otherwise drop the current 'track_id' on the tracking layer.
    current_properties = dict(layer.current_properties)
    properties = dict(layer.properties)
    properties["label"] = normalized
    layer.properties = properties
    with layer.block_update_properties():
        layer.current_properties = current_properties
    layer.refresh_colors()


def sync_prompt_shape_current_color(layer_or_event):
    """Synchronize the Shapes drawing color with the current scribble label and tool."""
    layer = layer_or_event if hasattr(layer_or_event, "shape_type") else layer_or_event.source
    label = layer.current_properties.get("label", np.array(["positive"]))[0]
    is_scribble_tool = layer.mode in SCRIBBLE_DRAW_MODES
    color_index = 1 if is_scribble_tool and label == "negative" else 0
    layer.current_edge_color = LABEL_COLOR_CYCLE[color_index]


def current_slice(viewer: napari.Viewer, layer) -> int:
    """@private

    The index of the slice that the viewer shows, in the data coordinates of a layer. The viewer
    position is in world coordinates, which differ from the index when the layer has a scale.
    """
    return int(round(layer.world_to_data(viewer.dims.point)[0]))


def remove_prompts(layer, indices: List[int]) -> None:
    """Remove prompts from a layer.

    The function also ends a drawing that the user did not finish.

    Args:
        layer: The prompt layer.
        indices: The indices of the prompts to remove.
    """
    if indices and isinstance(layer, napari.layers.Shapes) and layer.mode.startswith("add_"):
        # A change of the mode ends an unfinished drawing, which napari cannot remove.
        mode = layer.mode
        layer.mode = "pan_zoom"
        layer.mode = mode
        # napari already removes a drawing with too few vertices.
        indices = [index for index in indices if index < len(layer.data)]
    layer.remove(indices)
    layer.refresh()


def clear_annotations(viewer: napari.Viewer, clear_segmentations=True) -> None:
    """@private"""
    # Do not select the prompts to remove them: the menus follow the selection and can reset it.
    for name in ("point_prompts", "prompts"):
        if name in viewer.layers:
            layer = viewer.layers[name]
            remove_prompts(layer, list(range(len(layer.data))))
    if not clear_segmentations:
        return
    viewer.layers["current_object"].data = np.zeros(viewer.layers["current_object"].data.shape, dtype="uint32")
    viewer.layers["current_object"].refresh()


def remove_prompts_outside_image(viewer: napari.Viewer) -> int:
    """Remove the prompts that lie completely outside of the image, for example from a click next to it.

    The function keeps a shape that is only partly outside. The conversion to prompts clips it to the image.

    Args:
        viewer: The napari viewer.

    Returns:
        The number of removed prompts.
    """
    shape = np.array(viewer.layers["current_object"].data.shape)
    n_removed = 0
    for name in ("point_prompts", "prompts"):
        layer = viewer.layers[name]
        outside = []
        for index, data in enumerate(layer.data):
            coordinates = np.round(np.atleast_2d(data))
            if np.any(coordinates.max(axis=0) < 0) or np.any(coordinates.min(axis=0) >= shape):
                outside.append(index)
        if outside:
            remove_prompts(layer, outside)
        n_removed += len(outside)
    return n_removed


def parse_label_ids(text: str) -> List[int]:
    """Parse label ids from text, for example '3, 7 12-15'.

    Args:
        text: The label ids, separated by commas or spaces. A range 'a-b' includes both ends.

    Returns:
        The sorted label ids, without the background id 0.

    Raises:
        ValueError: If the text contains an invalid id or range.
    """
    label_ids = set()
    for token in text.replace(",", " ").split():
        start, sep, stop = token.partition("-")
        if not start.isdigit() or (sep and not stop.isdigit()):
            raise ValueError(f"'{token}' is not a valid id or range.")
        start, stop = int(start), int(stop) if sep else int(start)
        if stop < start:
            raise ValueError(f"The range '{token}' is empty.")
        label_ids.update(range(start, stop + 1))
    label_ids.discard(0)
    return sorted(label_ids)


def remove_label_ids(layer: napari.layers.Labels, label_ids: List[int]) -> np.ndarray:
    """Set all pixels of the given label ids in a label layer to 0.

    The change goes into the edit history of the layer, so napari's undo restores it.

    Args:
        layer: The label layer.
        label_ids: The label ids to remove.

    Returns:
        The label ids that were present in the layer and were removed.
    """
    mask = np.isin(layer.data, label_ids)
    removed_ids = np.unique(layer.data[mask])
    if removed_ids.size > 0:
        layer.data_setitem(np.nonzero(mask), 0)
    return removed_ids


def clear_annotations_slice(viewer: napari.Viewer, i: int, clear_segmentations=True) -> None:
    """@private"""
    for name in ("point_prompts", "prompts"):
        if name in viewer.layers:
            layer = viewer.layers[name]
            # Otherwise a later label change would relabel the selected prompts of the other slices.
            layer.selected_data = set()
            in_slice = [index for index, data in enumerate(layer.data) if (np.atleast_2d(data)[:, 0] == i).all()]
            remove_prompts(layer, in_slice)
    if not clear_segmentations:
        return
    viewer.layers["current_object"].data[i] = 0
    viewer.layers["current_object"].refresh()


def merge_label_layers(layers: List[napari.layers.Labels], shape: Tuple[int, ...]) -> np.ndarray:
    """Merge the label layers of the mask inputs into one segmentation.

    The function merges the objects that have the same id in several layers.

    Args:
        layers: The label layers.
        shape: The shape of the image.

    Returns:
        The merged segmentation.
    """
    merged = np.zeros(shape, dtype="uint32")
    for layer in layers:
        labels = np.asarray(layer.data)
        if labels.shape != tuple(shape):
            raise ValueError(
                f"The layer '{layer.name}' has the shape {labels.shape}, but the image has the shape {tuple(shape)}. "
                "Use a layer with the shape of the image."
            )
        if np.any((merged != 0) & (labels != 0) & (merged != labels)):
            raise ValueError(
                f"The layer '{layer.name}' has objects that overlap objects with a different id. "
                "Remove the overlap, or give the objects the same id."
            )
        merged[merged == 0] = labels[merged == 0]
    return merged


#
# Helper functions to extract prompts from napari layers.
#


def _keep_states(layer, exclude_states) -> np.ndarray:
    """Return a boolean array that is False for the prompts with an excluded track-state."""
    if exclude_states is None or "state" not in layer.properties:
        return np.ones(len(layer.data), dtype=bool)
    return ~np.isin(np.asarray(layer.properties["state"], dtype=str), list(exclude_states))


def point_layer_to_prompts(
    layer: napari.layers.Points, i=None, track_id=None, with_stop_annotation=True, exclude_states=None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract point prompts for SAM from a napari point layer.

    Args:
        layer: The point layer from which to extract the prompts.
        i: Index for the data (required for 3d or timeseries data). A 3d timeseries takes (t, z).
        track_id: Id of the current track (required for tracking data).
        with_stop_annotation: Whether a single negative point will be interpreted
            as stop annotation or just returned as normal prompt.
        exclude_states: Track-states to drop (e.g. ('division',)); such points mark a lineage
            event rather than a segmentation prompt and must not be fed to the predictor.

    Returns:
        The point coordinates for the prompts.
        The labels (positive or negative / 1 or 0) for the prompts.
    """

    points = layer.data
    labels = layer.properties["label"]
    assert len(points) == len(labels)

    # Drop points tagged with an excluded track-state (division markers are not prompts).
    keep = _keep_states(layer, exclude_states)

    if i is None:
        assert points.shape[1] == 2, f"{points.shape}"
        this_points, this_labels = points[keep], labels[keep]
    else:
        index = np.atleast_1d(i)
        assert points.shape[1] == 2 + len(index), f"{points.shape}"
        mask = (np.round(points[:, :len(index)]) == index).all(axis=1) & keep
        this_points = points[mask][:, len(index):]
        this_labels = labels[mask]
    assert len(this_points) == len(this_labels)

    if track_id is not None:
        assert i is not None
        track_ids = np.array(list(map(int, layer.properties["track_id"])))[mask]
        track_id_mask = track_ids == track_id
        this_labels, this_points = this_labels[track_id_mask], this_points[track_id_mask]
    assert len(this_points) == len(this_labels)

    this_labels = np.array([1 if label == "positive" else 0 for label in this_labels])
    # a single point with a negative label is interpreted as 'stop' signal
    # in this case we return None
    if with_stop_annotation and (len(this_points) == 1 and this_labels[0] == 0):
        return None

    return this_points, this_labels


def _scribble_geometry(vertices, image_shape, spacing):
    """Return normalized stroke geometry and bend information for adaptive sampling."""
    vertices = np.asarray(vertices, dtype="float64")
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) == 0:
        raise ValueError("A scribble must have shape (N, 2) with at least one vertex.")

    image_shape = np.asarray(image_shape, dtype="float64")
    if image_shape.shape != (2,) or np.any(image_shape <= 0):
        raise ValueError(f"Invalid 2D image shape: {tuple(image_shape)}.")

    # SAM2 embeds prompts in a square 1024-pixel input frame. Measuring the stroke there makes the
    # sampling density independent of the source image resolution and aspect ratio.
    model_vertices = vertices * (1024.0 / image_shape)

    # Remove consecutive duplicate vertices before measuring length or curvature. Freehand paths
    # may contain these when the mouse briefly stops moving.
    if len(model_vertices) > 1:
        keep = np.concatenate([[True], np.linalg.norm(np.diff(model_vertices, axis=0), axis=1) > 0])
        model_vertices = model_vertices[keep]

    segment_lengths = np.linalg.norm(np.diff(model_vertices, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = float(cumulative[-1])

    # Ramer-Douglas-Peucker simplification removes freehand jitter before curvature is measured.
    # The retained inner vertices are meaningful bends that we try to preserve in the samples.
    bend_indices = np.empty((0,), dtype="int64")
    bend_angles = np.empty((0,), dtype="float64")
    if len(model_vertices) > 2 and total_length > 0:
        tolerance = spacing / 4.0
        retained = {0, len(model_vertices) - 1}
        pending = [(0, len(model_vertices) - 1)]
        while pending:
            start, stop = pending.pop()
            if stop <= start + 1:
                continue
            start_point, stop_point = model_vertices[start], model_vertices[stop]
            direction = stop_point - start_point
            relative = model_vertices[start + 1:stop] - start_point
            length_squared = float(np.dot(direction, direction))
            if length_squared == 0:
                distances = np.linalg.norm(relative, axis=1)
            else:
                fractions = np.clip(relative @ direction / length_squared, 0.0, 1.0)
                projections = start_point + fractions[:, None] * direction
                distances = np.linalg.norm(model_vertices[start + 1:stop] - projections, axis=1)
            split = int(np.argmax(distances)) + start + 1
            if distances[split - start - 1] > tolerance:
                retained.add(split)
                pending.extend([(start, split), (split, stop)])

        retained = np.asarray(sorted(retained), dtype="int64")
        simplified = model_vertices[retained]
        if len(simplified) > 2:
            incoming = simplified[1:-1] - simplified[:-2]
            outgoing = simplified[2:] - simplified[1:-1]
            cosine = np.sum(incoming * outgoing, axis=1) / (
                np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
            )
            bend_indices = retained[1:-1]
            bend_angles = np.arccos(np.clip(cosine, -1.0, 1.0))

    return model_vertices, image_shape, cumulative, total_length, bend_indices, bend_angles


def _scribble_sample_count(vertices, image_shape, spacing):
    """Determine the sample demand from a stroke's length and simplified curvature."""
    geometry = _scribble_geometry(vertices, image_shape, spacing)
    total_length, bend_angles = geometry[3], geometry[5]
    if total_length == 0:
        return 1, total_length

    length_samples = max(2, int(np.ceil(total_length / spacing)) + 1)
    # Add one sample per 90 degrees of accumulated, de-jittered turning. This gives compact curved
    # strokes more representation without letting every raw freehand vertex consume the budget.
    curvature_samples = int(np.ceil(bend_angles.sum() / (np.pi / 2.0))) if len(bend_angles) else 0
    return length_samples + curvature_samples, total_length


def _allocate_scribble_samples(desired_counts, lengths, max_points):
    """Share a global sample budget fairly, favouring strokes with greater demand."""
    desired_counts = np.asarray(desired_counts, dtype="int64")
    lengths = np.asarray(lengths, dtype="float64")
    if len(desired_counts) == 0:
        return desired_counts

    # Every stroke must influence the prediction. If there are more strokes than the configured
    # budget, expand it just enough to retain one representative point from each instead of
    # silently dropping annotations.
    budget = max(int(max_points), len(desired_counts))
    if desired_counts.sum() <= budget:
        return desired_counts

    allocated = np.ones_like(desired_counts)
    remaining = budget - len(allocated)

    # Preserve both endpoints where the budget permits, prioritizing longer strokes if it does not.
    endpoint_candidates = np.flatnonzero(desired_counts > 1)
    endpoint_candidates = endpoint_candidates[np.argsort(-lengths[endpoint_candidates], kind="stable")]
    n_endpoints = min(remaining, len(endpoint_candidates))
    allocated[endpoint_candidates[:n_endpoints]] += 1
    remaining -= n_endpoints
    if remaining == 0:
        return allocated

    # Allocate the rest proportionally to each stroke's unmet length/curvature demand. Largest
    # remainders make the result deterministic while using the complete budget.
    demand = desired_counts - allocated
    quotas = remaining * demand / demand.sum()
    additions = np.floor(quotas).astype("int64")
    allocated += additions
    remaining -= int(additions.sum())
    if remaining:
        residual = quotas - additions
        candidates = np.flatnonzero(demand > additions)
        candidates = candidates[np.argsort(-residual[candidates], kind="stable")]
        allocated[candidates[:remaining]] += 1
    return allocated


def _resample_scribble(vertices, image_shape, spacing, n_points):
    """Resample one stroke while preserving endpoints and its strongest bends."""
    model_vertices, image_shape, cumulative, total_length, bend_indices, bend_angles = (
        _scribble_geometry(vertices, image_shape, spacing)
    )
    if total_length == 0:
        return model_vertices[:1] * (image_shape / 1024.0)
    if n_points == 1:
        sample_distances = np.array([total_length / 2.0])
    else:
        n_bends = min(max(0, n_points - 2), len(bend_indices))
        if n_bends:
            strongest = np.argsort(-bend_angles, kind="stable")[:n_bends]
            mandatory = np.concatenate([[0.0], cumulative[bend_indices[strongest]], [total_length]])
            mandatory = np.unique(mandatory)
        else:
            mandatory = np.array([0.0, total_length])

        n_extra = n_points - len(mandatory)
        if n_extra > 0:
            interval_lengths = np.diff(mandatory)
            quotas = n_extra * interval_lengths / total_length
            per_interval = np.floor(quotas).astype("int64")
            remainder = n_extra - int(per_interval.sum())
            if remainder:
                order = np.argsort(-(quotas - per_interval), kind="stable")
                per_interval[order[:remainder]] += 1

            extra_distances = []
            for start, stop, count in zip(mandatory[:-1], mandatory[1:], per_interval):
                if count:
                    extra_distances.extend(np.linspace(start, stop, count + 2)[1:-1])
            sample_distances = np.sort(np.concatenate([mandatory, extra_distances]))
        else:
            sample_distances = mandatory

    segment_ids = np.searchsorted(cumulative, sample_distances, side="right") - 1
    segment_ids = np.clip(segment_ids, 0, len(model_vertices) - 2)

    local_lengths = sample_distances - cumulative[segment_ids]
    segment_lengths = np.diff(cumulative)
    fractions = np.divide(
        local_lengths,
        segment_lengths[segment_ids],
        out=np.zeros_like(local_lengths),
        where=segment_lengths[segment_ids] > 0,
    )
    sampled_model = model_vertices[segment_ids] + fractions[:, None] * (
        model_vertices[segment_ids + 1] - model_vertices[segment_ids]
    )
    return sampled_model * (image_shape / 1024.0)


def scribble_layer_to_prompts(
    layer: napari.layers.Shapes,
    image_shape: Tuple[int, int],
    i=None,
    spacing: float = 32.0,
    max_points_per_stroke: Optional[int] = None,
    max_points: int = 64,
    deduplication_distance: float = 4.0,
    track_id=None,
    exclude_states=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert positive/negative open strokes into sparse SAM point prompts.

    Napari stores both its freehand path and click-defined polyline tools as ``path`` shapes; a
    two-vertex stroke is stored as ``line``. Each accepted stroke is resampled uniformly by arc
    length in SAM's normalized 1024-pixel input space. A global prompt budget is shared according
    to stroke length and simplified curvature, and nearby same-label samples from overlapping
    strokes are collapsed. This keeps prompt density stable across source resolutions without
    undersampling every long stroke at the same per-stroke cutoff.

    Args:
        layer: The shared ``prompts`` Shapes layer. Non-scribble shapes are ignored.
        image_shape: The ``(height, width)`` of the image or volume slice.
        i: Slice index for a 3D layer. Must be omitted for a 2D layer.
        spacing: Approximate spacing between samples in SAM's 1024-pixel input space.
        max_points_per_stroke: Optional compatibility cap for each stroke. By default there is no
            per-stroke cap and ``max_points`` governs all strokes together.
        max_points: Target maximum number of samples across all accepted scribbles. If there are
            more strokes than this limit, it expands to retain one representative per stroke.
        deduplication_distance: Distance in normalized model pixels below which samples from
            overlapping strokes with the same label are considered duplicates.
        track_id: Id of the current track. Required for tracking data. When given, the function
            converts only the strokes whose ``track_id`` property matches.
        exclude_states: The track-states to drop. See `point_layer_to_prompts`.

    Returns:
        Sampled coordinates in ``(y, x)`` order and SAM labels (positive ``1``, negative ``0``).
    """
    if spacing <= 0:
        raise ValueError("'spacing' must be positive.")
    if max_points_per_stroke is not None and max_points_per_stroke <= 0:
        raise ValueError("'max_points_per_stroke' must be positive.")
    if max_points <= 0:
        raise ValueError("'max_points' must be positive.")
    if deduplication_distance < 0:
        raise ValueError("'deduplication_distance' must be non-negative.")

    shape_data = layer.data
    shape_types = layer.shape_type
    stroke_labels = layer.properties.get("label", [])
    if not (len(shape_data) == len(shape_types) == len(stroke_labels)):
        raise AssertionError("Scribble shapes, shape types and labels must have matching lengths.")

    if track_id is None:
        stroke_track_ids = [None] * len(shape_data)
    else:
        stroke_track_ids = list(map(int, layer.properties["track_id"]))
        if len(stroke_track_ids) != len(shape_data):
            raise AssertionError("Scribble shapes and track ids must have matching lengths.")

    strokes = []
    for vertices, shape_type, stroke_label, stroke_track_id, keep in zip(
        shape_data, shape_types, stroke_labels, stroke_track_ids, _keep_states(layer, exclude_states)
    ):
        if not keep or (track_id is not None and stroke_track_id != track_id):
            continue
        if shape_type in ("rectangle", "ellipse", "polygon"):
            continue
        if shape_type not in SCRIBBLE_SHAPE_TYPES:
            warnings.warn(
                f"Shape type {shape_type} is not a scribble and will be ignored. "
                "Use path, polyline or line in the 'prompts' layer.",
                stacklevel=2,
            )
            continue
        if stroke_label not in ("positive", "negative"):
            warnings.warn(f"Unknown scribble label {stroke_label!r}; the stroke will be ignored.", stacklevel=2)
            continue

        vertices = np.asarray(vertices)
        if i is None:
            if vertices.ndim != 2 or vertices.shape[1] != 2:
                raise ValueError("2D scribble vertices must have shape (N, 2).")
            vertices_yx = vertices
        else:
            index = np.atleast_1d(i)
            if vertices.ndim != 2 or vertices.shape[1] != 2 + len(index):
                raise ValueError(f"The scribble vertices must have the shape (N, {2 + len(index)}).")
            stroke_slices = np.round(vertices[:, :len(index)]).astype(int)
            if not np.all(stroke_slices == index):
                continue
            vertices_yx = vertices[:, len(index):]

        desired_count, length = _scribble_sample_count(vertices_yx, image_shape, spacing)
        if max_points_per_stroke is not None:
            desired_count = min(desired_count, max_points_per_stroke)
        strokes.append((vertices_yx, stroke_label, desired_count, length))

    if not strokes:
        return np.empty((0, 2), dtype="float64"), np.empty((0,), dtype="int64")

    sample_counts = _allocate_scribble_samples(
        [stroke[2] for stroke in strokes], [stroke[3] for stroke in strokes], max_points
    )
    image_shape_array = np.asarray(image_shape, dtype="float64")
    points, labels = [], []
    previous_model_points = {0: [], 1: []}
    for (vertices_yx, stroke_label, _, _), sample_count in zip(strokes, sample_counts):
        sampled = _resample_scribble(vertices_yx, image_shape=image_shape, spacing=spacing, n_points=sample_count)
        # A stroke can leave the image. Only its samples in the image are valid prompts.
        rounded = np.round(sampled)
        sampled = sampled[np.all((rounded >= 0) & (rounded < image_shape_array), axis=1)]
        sam_label = 1 if stroke_label == "positive" else 0
        current_model_points = []
        for point in sampled:
            model_point = point * (1024.0 / image_shape_array)
            # Deduplicate only against earlier strokes so both endpoints of a very short individual
            # stroke survive. Opposite-label conflicts are intentionally retained.
            previous = previous_model_points[sam_label]
            if previous and (
                np.min(np.linalg.norm(np.asarray(previous) - model_point, axis=1)) <= deduplication_distance
            ):
                continue
            if current_model_points and np.min(
                np.linalg.norm(np.asarray(current_model_points) - model_point, axis=1)
            ) == 0:
                continue
            current_model_points.append(model_point)
            points.append(point)
            labels.append(sam_label)
        previous_model_points[sam_label].extend(current_model_points)

    return np.asarray(points).reshape(-1, 2), np.asarray(labels, dtype="int64")


def get_scribble_slices(layer: napari.layers.Shapes, track_id=None) -> np.ndarray:
    """Return the sorted z-slices that contain open scribble shapes in a 3D Shapes layer.

    When ``track_id`` is given, the function considers only scribbles whose ``track_id`` property matches.
    """
    shape_data = layer.data
    shape_types = layer.shape_type
    if len(shape_data) != len(shape_types):
        raise AssertionError("Scribble shapes and shape types must have matching lengths.")

    if track_id is None:
        stroke_track_ids = [None] * len(shape_data)
    else:
        stroke_track_ids = list(map(int, layer.properties["track_id"]))

    slices = []
    for vertices, shape_type, stroke_track_id in zip(shape_data, shape_types, stroke_track_ids):
        if shape_type not in SCRIBBLE_SHAPE_TYPES:
            continue
        if track_id is not None and stroke_track_id != track_id:
            continue
        vertices = np.asarray(vertices)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            continue
        stroke_slices = np.round(vertices[:, 0]).astype(int)
        if not np.all(stroke_slices == stroke_slices[0]):
            warnings.warn("A 3D scribble must stay on one z-slice and will be ignored.", stacklevel=2)
            continue
        slices.append(stroke_slices[0])

    return np.unique(slices).astype("int64") if slices else np.empty((0,), dtype="int64")


def prompted_planes(point_layer: napari.layers.Points, shape_layer: napari.layers.Shapes) -> List[Tuple[int, int]]:
    """Return the sorted planes (t, z) of a 3d timeseries that hold a point or a shape prompt."""
    planes = {tuple(plane) for plane in np.round(point_layer.data[:, :2]).astype(int).tolist()}
    planes.update(tuple(np.round(data[0, :2]).astype(int).tolist()) for data in shape_layer.data)
    return sorted(planes)


def merge_point_prompts(*prompt_sets):
    """Merge ``(points, labels)`` prompt tuples, preserving an empty ``(0, 2)`` convention."""
    point_arrays, label_arrays = [], []
    for points, labels in prompt_sets:
        points = np.asarray(points).reshape(-1, 2)
        labels = np.asarray(labels).reshape(-1)
        if len(points) != len(labels):
            raise AssertionError("The number of prompt coordinates and labels must match.")
        if len(points):
            point_arrays.append(points)
            label_arrays.append(labels)
    if not point_arrays:
        return np.empty((0, 2), dtype="float64"), np.empty((0,), dtype="int64")
    return np.concatenate(point_arrays), np.concatenate(label_arrays)


@dataclass
class FramePrompts:
    """Every prompt annotated on a single frame (or on a 2d image), read from the napari layers.

    Attributes:
        points: The point prompts, including the points a scribble expands into, in (y, x) order.
        labels: The label (1 positive, 0 negative) of each point.
        boxes: The box prompts, one per rectangle, ellipse and polygon.
        masks: The filled mask of each box, or None for a rectangle. Index-aligned with `boxes`.
        is_stop: Whether the frame's sole segmentation cue is a stop annotation (a lone negative point).
        have_scribbles: Whether the frame carries any scribble.
    """
    points: np.ndarray
    labels: np.ndarray
    boxes: List[np.ndarray]
    masks: List[Optional[np.ndarray]]
    is_stop: bool
    have_scribbles: bool

    def split_shapes(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Separate the rectangles (box prompts) from the shapes carrying a filled mask."""
        boxes = [box for box, mask in zip(self.boxes, self.masks) if mask is None]
        masks = [mask for mask in self.masks if mask is not None]
        return boxes, masks


def collect_frame_prompts(
    point_layer: napari.layers.Points,
    shape_layer: napari.layers.Shapes,
    shape: Tuple[int, int],
    i=None,
    track_id=None,
    exclude_states=None,
    with_stop_annotation: bool = True,
) -> FramePrompts:
    """Read every prompt of one frame from the annotation layers.

    The single place prompts are extracted, so the interactive, volumetric and tracking entry points
    cannot drift apart. Scribbles and shapes are resolved first, so a lone negative point only counts
    as a stop annotation when it is the frame's sole segmentation cue - beside a scribble, box or
    mask it is a correction of that object. The points a scribble expands into are merged into the
    point prompts.

    Args:
        point_layer: The napari point layer.
        shape_layer: The napari shape layer, holding both the shape and the scribble prompts.
        shape: The image shape (in-plane, without the frame axis).
        i: Index for the data (required for 3d or timeseries data).
        track_id: Id of the current track (required for tracking data).
        exclude_states: Track-states to drop, e.g. ('division',). See `point_layer_to_prompts`.
        with_stop_annotation: Whether a lone negative point may be read as a stop annotation.

    Returns:
        The prompts of the frame.
    """
    scribble_points, scribble_labels = scribble_layer_to_prompts(
        shape_layer, image_shape=shape, i=i, track_id=track_id, exclude_states=exclude_states,
    )
    have_scribbles = len(scribble_points) > 0
    boxes, masks = shape_layer_to_prompts(shape_layer, shape, i=i, track_id=track_id, exclude_states=exclude_states)

    prompts = point_layer_to_prompts(
        point_layer, i=i, track_id=track_id, exclude_states=exclude_states,
        with_stop_annotation=with_stop_annotation and not have_scribbles and not boxes,
    )
    if prompts is None:
        return FramePrompts(
            points=np.empty((0, 2), dtype="float64"), labels=np.empty((0,), dtype="int64"),
            boxes=boxes, masks=masks, is_stop=True, have_scribbles=have_scribbles,
        )

    points, labels = merge_point_prompts(prompts, (scribble_points, scribble_labels))
    return FramePrompts(
        points=points, labels=labels, boxes=boxes, masks=masks,
        is_stop=False, have_scribbles=have_scribbles,
    )


def shape_layer_to_prompts(
    layer: napari.layers.Shapes, shape: Tuple[int, int], i=None, track_id=None, exclude_states=None,
) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
    """Extract prompts for SAM from a napari shape layer.

    Extracts the bounding box for 'rectangle' shapes and the bounding box and corresponding mask
    for 'ellipse' and 'polygon' shapes.

    Args:
        prompt_layer: The napari shape layer.
        shape: The image shape.
        i: Index for the data (required for 3d or timeseries data).
        track_id: Id of the current track (required for tracking data).
        exclude_states: The track-states to drop. See `point_layer_to_prompts`.

    Returns:
        The box prompts.
        The mask prompts.
    """

    def _to_prompts(shape_data, shape_types):
        boxes, masks = [], []

        for data, type_ in zip(shape_data, shape_types):

            if type_ == "rectangle":
                boxes.append(data)
                masks.append(None)

            elif type_ == "ellipse":
                # Napari stores the corners of the box around the ellipse, which is not axis-aligned if it was rotated.
                center = np.mean(data, axis=0)
                axis_r, axis_c = (data[2] - data[1]) / 2, (data[1] - data[0]) / 2
                extent = np.sqrt(axis_r ** 2 + axis_c ** 2)
                boxes.append(np.stack([center - extent, center + extent]))
                rr, cc = draw.ellipse(
                    center[0], center[1], np.linalg.norm(axis_r), np.linalg.norm(axis_c),
                    shape=shape, rotation=np.arctan2(-axis_c[0], axis_c[1]),
                )
                mask = np.zeros(shape, dtype=bool)
                mask[rr, cc] = 1
                masks.append(mask)

            elif type_ == "polygon":
                boxes.append(data)
                rr, cc = draw.polygon(data[:, 0], data[:, 1], shape=shape)
                mask = np.zeros(shape, dtype=bool)
                mask[rr, cc] = 1
                masks.append(mask)

            elif type_ in SCRIBBLE_SHAPE_TYPES:
                continue

            else:
                warnings.warn(f"Shape type {type_} is not supported and will be ignored.")

        # Map to the correct box format and clip the boxes to the image.
        boxes = [
            np.concatenate([np.clip(box.min(axis=0), 0, shape), np.clip(box.max(axis=0), 0, shape)]) for box in boxes
        ]
        return boxes, masks

    shape_data, shape_types = layer.data, layer.shape_type
    assert len(shape_data) == len(shape_types)
    if len(shape_data) == 0:
        return [], []

    keep = _keep_states(layer, exclude_states)
    if i is None:
        shape_data = [data for data, this_keep in zip(shape_data, keep) if this_keep]
        shape_types = [shape_type for shape_type, this_keep in zip(shape_types, keep) if this_keep]
    else:
        index = np.atleast_1d(i)
        if track_id is None:
            prompt_selection = [
                j for j, data in enumerate(shape_data) if keep[j] and (np.round(data[:, :len(index)]) == index).all()
            ]
        else:
            track_ids = np.array(list(map(int, layer.properties["track_id"])))
            prompt_selection = [
                j for j, (data, this_track_id) in enumerate(zip(shape_data, track_ids))
                if keep[j] and (np.round(data[:, :len(index)]) == index).all() and this_track_id == track_id
            ]

        shape_data = [shape_data[j][:, len(index):] for j in prompt_selection]
        shape_types = [shape_types[j] for j in prompt_selection]

    boxes, masks = _to_prompts(shape_data, shape_types)
    return boxes, masks


def show_feature_pca(
    viewer: napari.Viewer, pca: np.ndarray, image_layer: napari.layers.Image, image_shape: Tuple[int, ...]
) -> None:
    """Show the feature PCA as an RGB layer directly above the image layer.

    Args:
        viewer: The napari viewer.
        pca: The feature PCA, of shape (*grid_shape, 3), see `micro_sam.visualization.compute_feature_pca`.
        image_layer: The image layer of the embeddings.
        image_shape: The spatial shape of the image.
    """
    # Each grid pixel covers a block of image pixels, so it is scaled up and placed on the block center.
    ndim = pca.ndim - 1
    layer_scale, layer_translate = np.asarray(image_layer.scale[-ndim:]), np.asarray(image_layer.translate[-ndim:])
    grid_scale = np.asarray(image_shape[-ndim:]) / np.asarray(pca.shape[:ndim])
    scale = layer_scale * grid_scale
    translate = layer_translate + layer_scale * (grid_scale - 1) / 2

    # The new layer goes directly above the image, below the annotation layers, and the active layer stays.
    active = viewer.layers.selection.active
    name = "features"
    if name in viewer.layers:
        viewer.layers.remove(name)
    layer = viewer.add_image(pca, name=name, rgb=True, scale=scale, translate=translate, contrast_limits=(0, 1))
    viewer.layers.move(viewer.layers.index(layer), viewer.layers.index(image_layer) + 1)
    if active is not None and active in viewer.layers:
        viewer.layers.selection.active = active


def _sync_embedding_widget(
    widget, model_type, save_path, checkpoint_path, device, tile_shape, halo, disable_tiling_when_none=False,
):

    # VFM families (DINO / UNI / SAM3) live in the classification widget's advanced tier. Let the widget
    # place the selection. The SAM family/size parsing below is skipped for these names: it parses the
    # size positionally (vit_<size>), which does not apply and even index-errors on short names ('sam3').
    from ..models.vfm import is_vfm_model
    is_vfm = is_vfm_model(model_type)
    if is_vfm and hasattr(widget, "set_model_family_size"):
        family, size = widget._family_and_size_for_model(model_type)
        widget.set_model_family_size(family, size)

    if not is_vfm:
        # Update the index for model family, eg. 'Natural Images (SAM)', 'Light Microscopy', etc.
        supported_dropdown_maps = {
            "lm": "Light Microscopy",
            "em_organelles": "Electron Microscopy",
            "medical_imaging": "Medical Imaging",
            "histopathology": "Histopathology",
        }

        if model_type.startswith("hvit"):  # SAM2 models, eg. 'hvit_t'.
            # Finetuned SAM2 families carry a suffix (e.g. 'hvit_t_cells' -> 'Microscopy'); the plain
            # backbones ('hvit_t', ...) are natural-image models.
            model_family = widget._family_for_sam2_model(model_type)
        elif hasattr(widget, "_advanced_family_suffixes"):
            # ClassificationEmbeddingWidget uses its own advanced SAM1 family labels.
            model_family = next(
                (label for label, suffix in widget._advanced_family_suffixes.items() if suffix == ""),
                "Natural Images (SAM1)",
            )
            for label, suffix in widget._advanced_family_suffixes.items():
                if suffix and model_type.endswith(suffix):
                    model_family = label
                    break
        else:
            model_family = "Natural Images (SAM)"  # No suffix match: stick to 'Natural Images (SAM)'.
            for k, v in supported_dropdown_maps.items():
                if model_type.endswith(k):
                    model_family = v
                    break

        # Update the index for model size, eg. 'base', 'tiny', etc.
        size_map = {"t": "tiny", "s": "small", "b": "base", "l": "large", "h": "huge"}
        size_idx = 5 if model_type.startswith("hvit") else 4
        model_size = size_map.get(model_type[size_idx])

        index = widget.model_family_dropdown.findText(model_family)
        if index >= 0:
            widget.model_family_dropdown.setCurrentIndex(index)
            if model_size is not None:
                index = widget.model_size_dropdown.findText(model_size)
                if index >= 0:
                    widget.model_size_dropdown.setCurrentIndex(index)
        elif hasattr(widget, "set_model_family_size") and model_size is not None:
            widget.set_model_family_size(model_family, model_size)

    if save_path is not None and isinstance(save_path, str):
        widget.embeddings_save_path_param.setText(str(save_path))

    if checkpoint_path is not None:
        widget.custom_weights_param.setText(str(checkpoint_path))

    if device is not None:
        device_str = str(device)
        widget.device = device_str
        index = widget.device_dropdown.findText(device_str)
        if index >= 0:
            widget.device_dropdown.setCurrentIndex(index)

    # By default, keep tiling as it is when nothing is passed: the caller may not know the settings (e.g. an
    # old classifier spec without them), and the widget has already applied its own defaults.
    _sync_tiling_widget(widget, tile_shape, halo, disable_when_none=disable_tiling_when_none)


def _sync_widgets_after_embeddings(
    state, model_type, save_path, checkpoint_path, device, tile_shape, halo, cache_state=None, embedding_widget=None,
):
    """Show the settings of the computed embeddings and of the loaded model in the widgets.

    The embedding widget calls this function after a computation. The functions that start a tool call it
    after they computed the embeddings and created the widgets. Both starts thus show the same settings.

    Args:
        state: The annotator state. It holds the widgets, the predictor and the decoder.
        model_type: The name of the model that the embeddings were computed with.
        save_path: The path of the embeddings, or None.
        checkpoint_path: The path of the custom weights, or None.
        device: The device of the model, or None to keep the device selection.
        tile_shape: The in-plane tile shape, None if the embeddings are computed without tiling.
        halo: The in-plane tile overlap, None if the embeddings are computed without tiling.
        cache_state: The value for the 'cache automatic segmentation state' option. None keeps the option.
        embedding_widget: The embedding widget. By default the embedding widget of the state.

    Returns:
        The name of the loaded model. With custom weights, this is the model type of the predictor.
    """
    if checkpoint_path:
        model_type = state.predictor.model_type

    if embedding_widget is None:
        embedding_widget = state.widgets["embeddings"]
    _sync_embedding_widget(
        embedding_widget, model_type=model_type, save_path=save_path, checkpoint_path=checkpoint_path,
        device=device, tile_shape=tile_shape, halo=halo, disable_tiling_when_none=True,
    )
    cache_state_checkbox = getattr(embedding_widget, "cache_state_checkbox", None)
    if cache_state is not None and cache_state_checkbox is not None:
        cache_state_checkbox.setChecked(bool(cache_state))

    # The model selects the modes and the default parameters of the automatic segmentation.
    # The automatic segmentation needs the decoder.
    if "autosegment" in state.widgets:
        _sync_autosegment_widget(
            state.widgets["autosegment"], model_type, checkpoint_path, update_decoder=state.decoder is not None,
        )

    # The 'Batched' control depends on the tiling of the embeddings.
    for widget in state.widgets.values():
        update_batched = getattr(widget, "_update_batched_visibility", None)
        if callable(update_batched):
            update_batched()
        # The cached volume segmentation comes from the previous embeddings.
        segment_widget = getattr(widget, "_segment_widget", None)
        if segment_widget is not None:
            segment_widget.reset_last_volume_run()

    return model_type


def _sync_tiling_widget(widget, tile_shape, halo, disable_when_none=True):
    """Show the tiling settings the embeddings were actually computed with in the embedding widget.

    Args:
        widget: The embedding widget.
        tile_shape: The in-plane tile shape, None if the embeddings are computed without tiling.
        halo: The in-plane tile overlap, None if the embeddings are computed without tiling.
        disable_when_none: Whether `tile_shape=None` switches the tiling dropdown off. This is what
            the annotation tools want, so the widget never claims a tiling that was not used. Pass
            False where None just means 'unknown, leave the widget alone'.
    """
    if tile_shape is not None:
        widget.tile_x_param.setValue(tile_shape[0])
        widget.tile_y_param.setValue(tile_shape[1])
        # Enable tiling so the loaded tile shape is used and shown.
        widget.tiling_dropdown.setCurrentText("yes")
    elif disable_when_none:
        widget.tiling_dropdown.setCurrentText("no")

    if halo is not None:
        widget.halo_x_param.setValue(halo[0])
        widget.halo_y_param.setValue(halo[1])


# Read parameters from checkpoint path if it is given instead.
def _sync_autosegment_widget(widget, model_type, checkpoint_path, update_decoder=None):
    # The automatic segmentation widget builds its parameters from the backend defaults for the
    # loaded model and mode (see 'AutoSegmentWidget._make_settings_widget'), so the things to sync
    # here are which model is loaded and whether it can drive the widget at all.
    if update_decoder is not None:
        widget._reset_segmentation_mode(update_decoder, model_type=model_type)
