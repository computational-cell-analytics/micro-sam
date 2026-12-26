"""Clearing the annotations must not leave the previous prompt driving the next segmentation."""

import platform

import pytest
import numpy as np

import torch

from micro_sam._test_util import DEFAULT_TEST_MODEL
from micro_sam.sam_annotator.annotator import annotator
from micro_sam.sam_annotator._state import AnnotatorState

# Two well-separated squares at known positions. A dense random texture (e.g. 'binary_blobs') is not
# usable here: SAM2 then segments some nearby component, which need not contain the clicked pixel.
FIRST_OBJECT = (48, 88)
SECOND_OBJECT = (168, 208)


def two_objects_2d(size=256):
    image = np.zeros((size, size), dtype="float32")
    image[FIRST_OBJECT[0]:FIRST_OBJECT[1], FIRST_OBJECT[0]:FIRST_OBJECT[1]] = 1.0
    image[SECOND_OBJECT[0]:SECOND_OBJECT[1], SECOND_OBJECT[0]:SECOND_OBJECT[1]] = 1.0
    return image


def two_objects_3d(width=256, depth=4, height=256):
    volume = np.zeros((depth, height, width), dtype="float32")
    for lo, hi in (FIRST_OBJECT, SECOND_OBJECT):
        volume[:, lo:hi, lo:hi] = 1.0
    return volume


def center(bounds):
    return (bounds[0] + bounds[1]) // 2


def interactive_widget():
    return AnnotatorState().widgets["interactive"]


def add_positive_point(viewer, *position):
    layer = viewer.layers["point_prompts"]
    points = np.concatenate([np.asarray(layer.data).reshape(-1, len(position)), [position]]).astype("float64")
    labels = list(layer.properties.get("label", [])) + ["positive"]
    layer.data = points
    layer.properties = {"label": np.array(labels, dtype=object)}
    layer.refresh()


def check_cleared_prompt(viewer, wait_for_job, plane=()):
    """Segment both objects one after the other. The second segmentation must not follow the first point."""
    widget = interactive_widget()
    current_object = viewer.layers["current_object"]
    first, second = (plane + 2 * (center(bounds),) for bounds in (FIRST_OBJECT, SECOND_OBJECT))
    for point, other in ((first, second), (second, first)):
        add_positive_point(viewer, *point)
        widget.segment()
        wait_for_job()
        assert current_object.data[point] > 0, "the segmentation does not cover the point"
        assert current_object.data[other] == 0, "the segmentation covers the other object"

        widget.clear()
        assert len(viewer.layers["point_prompts"].data) == 0
        assert current_object.data[plane].max() == 0


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_clear_annotations_drops_the_previous_prompt(make_napari_viewer_proxy, wait_for_job):
    viewer = annotator(
        two_objects_2d(), model_type=DEFAULT_TEST_MODEL, viewer=make_napari_viewer_proxy(),
        device="cpu", return_viewer=True,
    )
    check_cleared_prompt(viewer, wait_for_job)
    viewer.close()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_clear_annotations_drops_the_previous_prompt_3d(make_napari_viewer_proxy, wait_for_job):
    """The 3d segmentation keeps a persistent SAM2 state, so a cleared prompt must not survive."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    viewer = annotator(
        two_objects_3d(), model_type=DEFAULT_TEST_MODEL, viewer=make_napari_viewer_proxy(),
        device=device, ndim=3, return_viewer=True,
    )
    viewer.dims.set_point(0, 1)
    for apply_to_volume in (False, True):
        interactive_widget()._segment_widget.apply_to_volume = apply_to_volume
        check_cleared_prompt(viewer, wait_for_job, plane=(1,))
    viewer.close()
