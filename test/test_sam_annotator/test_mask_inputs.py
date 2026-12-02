"""Label layers, for example from Cellpose, as mask inputs for the interactive segmentation."""

import platform
from types import SimpleNamespace

import pytest
import numpy as np
from napari.layers import Labels

from micro_sam.v2.util import DEFAULT_MODEL
from micro_sam.sam_annotator import _widgets
from micro_sam.sam_annotator import util as vutil
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.annotator import annotator

SQUARES = {7: (48, 88), 300: (168, 208)}


def test_merge_label_layers():
    first = np.zeros((8, 8), dtype="uint32")
    first[1:3, 1:3] = 5
    second = np.zeros((8, 8), dtype="uint32")
    second[2:4, 2:4] = 5
    second[6:8, 6:8] = 9
    merged = vutil.merge_label_layers([Labels(first), Labels(second)], (8, 8))
    np.testing.assert_array_equal(merged, np.where(first > 0, first, second))

    second[1, 1] = 9
    with pytest.raises(ValueError, match="overlap"):
        vutil.merge_label_layers([Labels(first), Labels(second)], (8, 8))
    with pytest.raises(ValueError, match="shape"):
        vutil.merge_label_layers([Labels(first)], (8, 9))


def test_refine_masks_keeps_the_ids_and_refines_each_object(monkeypatch):
    from micro_sam.v2 import prompt_based_segmentation

    masks = np.zeros((16, 16), dtype="uint32")
    masks[2:5, 3:6] = 300
    masks[8:12, 8:10] = 7
    monkeypatch.setattr(_widgets, "AnnotatorState", lambda: SimpleNamespace(
        predictor=object(), image_embeddings={"input_size": (16, 16)},
    ))
    calls = []

    def _predict(predictor, boxes, masks):
        calls.append((boxes[0].tolist(), masks[0].copy()))
        return masks[0].astype("uint8")

    monkeypatch.setattr(prompt_based_segmentation, "promptable_segmentation_2d", _predict)
    seg = _widgets._refine_masks(masks)

    np.testing.assert_array_equal(seg, masks)
    assert [box for box, _ in calls] == [[8, 8, 12, 10], [2, 3, 5, 6]]
    np.testing.assert_array_equal(calls[0][1], masks == 7)


def test_refine_masks_refines_each_slice_of_a_3d_object(monkeypatch):
    masks = np.zeros((4, 16, 16), dtype="uint32")
    masks[1:3, 2:5, 3:6] = 2
    frames = []

    def _segment_slice(frame_idx, boxes, masks):
        frames.append(frame_idx)
        return masks[0]

    segmenter = SimpleNamespace(segment_slice=_segment_slice)
    monkeypatch.setattr(_widgets, "AnnotatorState", lambda: SimpleNamespace(interactive_segmenter=segmenter))
    seg = _widgets._refine_masks(masks)

    assert frames == [1, 2]
    np.testing.assert_array_equal(seg, masks)


def squares_image(size=256):
    image = np.zeros((size, size), dtype="float32")
    labels = np.zeros((size, size), dtype="uint32")
    for object_id, (lo, hi) in SQUARES.items():
        image[lo:hi, lo:hi] = 1.0
        # An input mask that is too large, which the refinement fits to the object.
        labels[lo - 4:hi + 4, lo - 4:hi + 4] = object_id
    return image, labels


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_mask_inputs_2d(make_napari_viewer_proxy):
    image, labels = squares_image()
    viewer = annotator(
        image, model_type=DEFAULT_MODEL, viewer=make_napari_viewer_proxy(), device="cpu", return_viewer=True,
    )
    viewer.add_labels(labels, name="cellpose")
    widget = AnnotatorState().widgets["interactive"]
    assert widget._mask_layer_names() == ["cellpose"]
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])

    widget.use_masks_unchanged()
    np.testing.assert_array_equal(viewer.layers["current_object"].data, labels)

    widget.segment()
    seg = viewer.layers["current_object"].data
    for object_id, (lo, hi) in SQUARES.items():
        target = np.zeros(seg.shape, dtype=bool)
        target[lo:hi, lo:hi] = True
        assert iou(seg == object_id, target) > 0.8
    assert set(np.unique(seg)) == {0, 7, 300}
    viewer.close()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_mask_inputs_3d(make_napari_viewer_proxy):
    image, labels = squares_image()
    volume = np.stack([image] * 4)
    masks = np.zeros(volume.shape, dtype="uint32")
    masks[1:3] = labels
    viewer = annotator(
        volume, model_type=DEFAULT_MODEL, viewer=make_napari_viewer_proxy(), device="cpu", ndim=3,
        return_viewer=True,
    )
    viewer.add_labels(masks, name="cellpose")
    widget = AnnotatorState().widgets["interactive"]
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])

    widget.segment()
    seg = viewer.layers["current_object"].data
    assert not seg[0].any() and not seg[3].any()
    for z in (1, 2):
        for object_id, (lo, hi) in SQUARES.items():
            target = np.zeros(seg.shape[1:], dtype=bool)
            target[lo:hi, lo:hi] = True
            assert iou(seg[z] == object_id, target) > 0.8
    viewer.close()
