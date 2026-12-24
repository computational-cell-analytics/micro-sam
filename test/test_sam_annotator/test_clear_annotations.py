import platform

import pytest
import numpy as np

from micro_sam.sam_annotator.annotator import Annotator
from micro_sam.sam_annotator.util import toggle_label, clear_annotations, clear_annotations_slice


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
