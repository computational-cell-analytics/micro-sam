"""Label layers, for example from Cellpose, as mask inputs for the interactive segmentation."""

import platform
from types import SimpleNamespace

import pytest
import numpy as np

from napari.layers import Labels

from micro_sam._test_util import DEFAULT_TEST_MODEL
from micro_sam.sam_annotator.annotator import annotator
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator import _widgets, util as vutil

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


def test_checkable_combobox_summary(qtbot):
    box = _widgets.CheckableComboBox(["a", "b", "c"], labels=["A", "B", "C"], noun="layers")
    qtbot.addWidget(box)
    assert box.summary() == "all layers"
    box.set_selected(["c", "a"])
    assert box.summary() == "A, C"
    box.set_selected([])
    assert box.summary() == "no layers"
    box = _widgets.CheckableComboBox(["a", "b", "c", "d"], noun="layers")
    qtbot.addWidget(box)
    box.set_selected(["a", "b", "c"])
    assert box.summary() == "3 of 4 layers"


def test_assign_prompts():
    boxes = {(1, None): [0, 0, 10, 10], (2, None): [2, 2, 5, 5], (3, None): [20, 20, 30, 30]}
    points, labels = np.array([[3, 3], [8, 8], [15, 26]]), np.array([0, 1, 1])
    user_box = np.array([18, 18, 26, 26])
    assigned = _widgets._assign_prompts(boxes, {None: (points, labels, [user_box])})
    assert {key: value[0].tolist() for key, value in assigned.items()} == {
        (2, None): [[3, 3]], (1, None): [[8, 8]], (3, None): [[15, 26]],
    }
    np.testing.assert_array_equal(assigned[(2, None)][1], [0])
    assert assigned[(3, None)][2] == [user_box]


def _fake_2d_predictor(monkeypatch):
    from micro_sam.v2 import prompt_based_segmentation

    monkeypatch.setattr(_widgets, "AnnotatorState", lambda: SimpleNamespace(
        predictor=object(), image_embeddings={"input_size": (16, 16)},
    ))
    calls = []

    def _predict(predictor, points, labels, boxes, masks):
        calls.append((points.tolist(), boxes[0].tolist()))
        return masks[0].astype("uint8")

    monkeypatch.setattr(prompt_based_segmentation, "promptable_segmentation_2d", _predict)
    return calls


def test_refine_masks_keeps_the_ids_and_routes_the_prompts(monkeypatch):
    calls = _fake_2d_predictor(monkeypatch)
    masks = np.zeros((16, 16), dtype="uint32")
    masks[2:5, 3:6] = 300
    masks[8:12, 8:10] = 7
    prompts = {None: (np.array([[3, 4], [13, 9]]), np.array([0, 1]), [np.array([1, 2, 6, 7])])}
    seg = _widgets._refine_masks(masks, prompts)

    np.testing.assert_array_equal(seg, masks)
    # The positive point below object 7 extends its box. The drawn box replaces the box of object 300.
    assert calls == [([[13, 9]], [8, 8, 14, 10]), ([[3, 4]], [1, 2, 6, 7])]


def test_refine_masks_of_one_object_keeps_the_others(monkeypatch):
    calls = _fake_2d_predictor(monkeypatch)
    masks = np.zeros((16, 16), dtype="uint32")
    masks[2:5, 3:6] = 300
    masks[8:12, 8:10] = 7
    current = np.zeros_like(masks)
    current[1:6, 1:7] = 300
    current[0, 0] = 7
    prompts = {None: (np.array([[3, 4]]), np.array([0]), [])}
    seg = _widgets._refine_masks(masks, prompts, object_id=7, seg=current)

    assert calls == [([[3, 4]], [8, 8, 12, 10])]
    expected = current.copy()
    expected[0, 0] = 0
    expected[masks == 7] = 7
    np.testing.assert_array_equal(seg, expected)


def test_refine_masks_refines_each_slice_of_a_3d_object(monkeypatch):
    masks = np.zeros((4, 16, 16), dtype="uint32")
    masks[1:3, 2:5, 3:6] = 2
    frames = []

    def _segment_slice(frame_idx, points, labels, boxes, masks):
        frames.append((frame_idx, points.tolist()))
        return masks[0]

    segmenter = SimpleNamespace(segment_slice=_segment_slice)
    monkeypatch.setattr(_widgets, "AnnotatorState", lambda: SimpleNamespace(interactive_segmenter=segmenter))
    prompts = {2: (np.array([[3, 4]]), np.array([0]), []), 3: (np.array([[3, 4]]), np.array([0]), [])}
    seg = _widgets._refine_masks(masks, prompts)

    # SAM2 gets the points as (x, y). The point in slice 3 has no object to correct.
    assert frames == [(1, []), (2, [[4, 3]])]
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
def test_mask_inputs_2d(make_napari_viewer_proxy, wait_for_job):
    image, labels = squares_image()
    viewer = annotator(
        image, model_type=DEFAULT_TEST_MODEL, viewer=make_napari_viewer_proxy(), device="cpu", return_viewer=True,
    )
    viewer.add_labels(labels, name="cellpose")
    widget = AnnotatorState().widgets["interactive"]
    assert widget._mask_layer_names() == ["auto_segmentation", "committed_objects", "cellpose"]
    widget.mask_refinement_checkbox.setChecked(True)
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])

    widget.keep_masks()
    np.testing.assert_array_equal(viewer.layers["current_object"].data, labels)

    widget.segment()
    wait_for_job()
    seg = viewer.layers["current_object"].data
    for object_id, (lo, hi) in SQUARES.items():
        target = np.zeros(seg.shape, dtype=bool)
        target[lo:hi, lo:hi] = True
        assert iou(seg == object_id, target) > 0.8
    assert set(np.unique(seg)) == {0, 7, 300}

    # Commit writes the refined objects back to the label layer.
    seg = seg.copy()
    AnnotatorState().widgets["commit"](viewer)
    np.testing.assert_array_equal(viewer.layers["cellpose"].data, seg)
    assert viewer.layers["committed_objects"].data.max() > 0
    viewer.close()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_mask_inputs_3d(make_napari_viewer_proxy, wait_for_job):
    image, labels = squares_image()
    volume = np.stack([image] * 4)
    masks = np.zeros(volume.shape, dtype="uint32")
    masks[1:3] = labels
    viewer = annotator(
        volume, model_type=DEFAULT_TEST_MODEL, viewer=make_napari_viewer_proxy(), device="cpu", ndim=3,
        return_viewer=True,
    )
    viewer.add_labels(masks, name="cellpose")
    widget = AnnotatorState().widgets["interactive"]
    widget.mask_refinement_checkbox.setChecked(True)
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])

    widget.segment()
    wait_for_job()
    seg = viewer.layers["current_object"].data
    assert not seg[0].any() and not seg[3].any()
    for z in (1, 2):
        for object_id, (lo, hi) in SQUARES.items():
            target = np.zeros(seg.shape[1:], dtype=bool)
            target[lo:hi, lo:hi] = True
            assert iou(seg[z] == object_id, target) > 0.8
    viewer.close()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_mask_inputs_prompt_splits_a_merged_object(make_napari_viewer_proxy, wait_for_job):
    image, labels = squares_image()
    # A second object right of object 7, which the input mask of object 7 wrongly includes.
    image[48:88, 96:124] = 1.0
    labels[44:92, 44:128] = 7
    viewer = annotator(
        image, model_type=DEFAULT_TEST_MODEL, viewer=make_napari_viewer_proxy(), device="cpu", return_viewer=True,
    )
    viewer.add_labels(labels, name="cellpose")
    widget = AnnotatorState().widgets["interactive"]
    widget.mask_refinement_checkbox.setChecked(True)
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])
    target = np.zeros(image.shape, dtype=bool)
    target[48:88, 48:88] = True

    def segment():
        widget.segment()
        wait_for_job()
        seg = viewer.layers["current_object"].data
        return iou(seg == 7, target), seg == 300

    for prompt in ("negative_point", "box"):
        widget.clear()
        widget.mask_object_id_param.setValue(0)
        score, object_300 = segment()
        assert score < 0.8

        if prompt == "negative_point":
            viewer.layers["point_prompts"].data = np.array([[68.0, 110.0]])
            viewer.layers["point_prompts"].properties = {"label": np.array(["negative"], dtype=object)}
            widget.mask_object_id_param.setValue(7)
        else:
            viewer.layers["prompts"].add(np.array([[46.0, 46.0], [46.0, 90.0], [90.0, 90.0], [90.0, 46.0]]))
        score, new_object_300 = segment()
        assert score > 0.8, prompt
        np.testing.assert_array_equal(new_object_300, object_300)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_a_new_object_id_with_the_same_prompts_restores_the_last_object(
    make_napari_viewer_proxy, monkeypatch, wait_for_job
):
    from micro_sam.sam_annotator.annotator import Annotator

    def _refine_masks(masks, prompts, object_id, seg, *args):
        seg = seg.copy()
        seg[seg == object_id] = 0
        seg[100:110, 10 * object_id:10 * object_id + 10] = object_id
        return seg

    monkeypatch.setattr(_widgets, "_validate_embeddings", lambda viewer: False)
    monkeypatch.setattr(_widgets, "_refine_masks", _refine_masks)
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((256, 256), dtype="float32"))
    widget = Annotator(viewer)._widgets["interactive"]
    labels = np.zeros((256, 256), dtype="uint32")
    labels[10:20, 10:20] = 5
    labels[50:60, 50:60] = 7
    viewer.add_labels(labels, name="cellpose")
    widget.mask_refinement_checkbox.setChecked(True)
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])
    widget.keep_masks()
    current = viewer.layers["current_object"]

    viewer.layers["point_prompts"].data = np.array([[15.0, 15.0]])
    widget.mask_object_id_param.setValue(5)
    widget.segment()
    wait_for_job()
    assert not (current.data[labels == 5] == 5).any()

    # The same prompts with the right id: object 5 goes back to its mask.
    widget.mask_object_id_param.setValue(7)
    widget.segment()
    wait_for_job()
    np.testing.assert_array_equal(current.data == 5, labels == 5)
    refined_7 = current.data == 7

    # New prompts with another id: object 7 keeps its refinement.
    viewer.layers["point_prompts"].data = np.array([[12.0, 12.0]])
    widget.mask_object_id_param.setValue(5)
    widget.segment()
    wait_for_job()
    np.testing.assert_array_equal(current.data == 7, refined_7)

    # With an id, only this object is copied unchanged.
    refined_5 = current.data == 5
    widget.mask_object_id_param.setValue(7)
    widget.keep_masks()
    np.testing.assert_array_equal(current.data == 7, labels == 7)
    np.testing.assert_array_equal(current.data == 5, refined_5)
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_pick_mode_selects_the_object_id(make_napari_viewer_proxy, qtbot):
    from micro_sam.sam_annotator.annotator import Annotator

    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((256, 256), dtype="float32"))
    widget = Annotator(viewer)._widgets["interactive"]
    labels = np.zeros((256, 256), dtype="uint32")
    labels[50:60, 50:60] = 7
    layer = viewer.add_labels(labels, name="cellpose")
    layer.mode = "paint"
    active = viewer.layers["point_prompts"]
    viewer.layers.selection.active = active
    widget.mask_refinement_checkbox.setChecked(True)
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["cellpose"])

    widget.mask_pick_button.setChecked(True)
    assert viewer.layers.selection.active == layer
    assert layer.mode == "pan_zoom"
    event = SimpleNamespace(position=(55.0, 55.0), view_direction=None, dims_displayed=[0, 1])
    widget._pick_mask_object(layer, event)
    qtbot.waitUntil(lambda: not widget.mask_pick_button.isChecked())

    assert widget.mask_object_id_param.value() == 7
    assert widget._pick_mask_object not in layer.mouse_drag_callbacks
    assert layer.mode == "paint"
    assert viewer.layers.selection.active == active
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(platform.system() == "Windows", reason="GUI test does not work on Windows.")
def test_refining_the_committed_objects_replaces_them(make_napari_viewer_proxy, monkeypatch, wait_for_job):
    from micro_sam.sam_annotator.annotator import Annotator

    def _refine_masks(masks, prompts, object_id, seg, *args):
        return np.roll(masks, 2, axis=1)

    monkeypatch.setattr(_widgets, "_validate_embeddings", lambda viewer: False)
    monkeypatch.setattr(_widgets, "_refine_masks", _refine_masks)
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros((256, 256), dtype="float32"))
    annotator = Annotator(viewer)
    widget = annotator._widgets["interactive"]
    labels = np.zeros((256, 256), dtype="uint32")
    labels[10:20, 10:20] = 5
    labels[50:60, 50:60] = 7
    viewer.layers["committed_objects"].data = labels
    widget.mask_refinement_checkbox.setChecked(True)
    widget.mask_layers.update_items()
    widget.mask_layers.set_selected(["committed_objects"])

    widget.segment()
    wait_for_job()
    AnnotatorState().widgets["commit"](viewer)
    np.testing.assert_array_equal(viewer.layers["committed_objects"].data, np.roll(labels, 2, axis=1))
    viewer.close()
