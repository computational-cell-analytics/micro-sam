import platform

import pytest
import numpy as np

from napari.layers.shapes._shapes_mouse_bindings import initiate_polygon_draw

from micro_sam.sam_annotator.annotator import Annotator
from micro_sam.sam_annotator.util import (
    toggle_label, clear_annotations, clear_annotations_slice, remove_prompts_outside_image
)


pytestmark = pytest.mark.skipif(platform.system() == "Windows", reason="GUI tests require working OpenGL.")


@pytest.mark.gui
def test_toggle_label_after_clear(make_napari_viewer):
    viewer = make_napari_viewer()
    points = viewer.add_points(
        [[10, 20]], name="point_prompts", properties={"label": ["positive"]},
        property_choices={"label": ["positive", "negative"]},
    )
    points.selected_data = {0}
    clear_annotations(viewer, clear_segmentations=False)
    assert not points.selected_data
    assert len(points.data) == 0
    toggle_label(points)
    points.add([30, 40])
    assert points.properties["label"].tolist() == ["negative"]


@pytest.mark.gui
def test_clear_slice_preserves_point_properties(make_napari_viewer):
    viewer = make_napari_viewer()
    points = viewer.add_points(
        [[0, 10, 20], [1, 30, 40], [2, 50, 60]], name="point_prompts",
        properties={"label": ["positive", "negative", "positive"], "track_id": ["1", "2", "3"]},
        property_choices={"label": ["positive", "negative"], "track_id": ["1", "2", "3"]},
    )
    points.selected_data = {2}
    clear_annotations_slice(viewer, 0, clear_segmentations=False)
    assert not points.selected_data
    np.testing.assert_array_equal(points.data, [[1, 30, 40], [2, 50, 60]])
    assert points.properties["label"].tolist() == ["negative", "positive"]
    assert points.properties["track_id"].tolist() == ["2", "3"]
    toggle_label(points)


@pytest.mark.gui
@pytest.mark.parametrize("single_slice", [False, True])
def test_clear_after_label_change_in_another_layer(make_napari_viewer_proxy, single_slice):
    """The clear functions remove the prompts if the label changed and no prompt layer is active."""
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((4, 32, 32), dtype="uint8"))
    Annotator(viewer, ndim=3)
    points, shapes = viewer.layers["point_prompts"], viewer.layers["prompts"]
    points.add(np.array([[1, 4, 4]]))
    shapes.add(np.array([[1, 4, 4], [1, 12, 12]]), shape_type="path")
    points.selected_data, shapes.selected_data = set(), set()
    toggle_label(points, shapes)
    viewer.layers.selection.active = viewer.layers["current_object"]

    if single_slice:
        clear_annotations_slice(viewer, 1)
    else:
        clear_annotations(viewer)

    assert len(points.data) == len(shapes.data) == 0
    # The label for the next prompt does not change.
    assert points.current_properties["label"][0] == shapes.current_properties["label"][0] == "negative"
    viewer.close()


@pytest.mark.gui
@pytest.mark.parametrize("clear", ["all", "slice", "outside"])
def test_clear_during_unfinished_drawing(make_napari_viewer_proxy, clear):
    """The clear functions end an unfinished drawing. The same tool can then draw again."""
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((4, 32, 32), dtype="uint8"))
    Annotator(viewer, ndim=3)
    shapes, current_object = viewer.layers["prompts"], viewer.layers["current_object"]
    toggle_label(shapes, viewer.layers["point_prompts"])

    for mode in ("add_path", "add_path", "add_polyline", "add_polygon", "add_polygon_lasso"):
        shapes.mode = mode
        current_object.data[1, 4:12, 4:12] = 1
        initiate_polygon_draw(shapes, (1, -50, -50) if clear == "outside" else (1, 4, 4))
        assert len(shapes.data) == 1

        if clear == "all":
            clear_annotations(viewer)
        elif clear == "slice":
            clear_annotations_slice(viewer, 1)
        else:
            assert remove_prompts_outside_image(viewer) == 1

        assert len(shapes.data) == 0
        assert shapes.mode == mode
        assert shapes.current_properties["label"][0] == "negative"
        assert (current_object.data.max() == 0) == (clear != "outside")
    viewer.close()
