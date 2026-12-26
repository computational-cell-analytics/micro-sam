import threading
from types import SimpleNamespace

import pytest
import numpy as np
from scipy.ndimage import gaussian_filter

import torch

from bioimage_cpp.utils import Blocking

from micro_sam.v2.prompt_based_segmentation import (
    PromptableSegmentation3D,
    ReplicatedPromptableSegmentation3D,
    TiledPromptableSegmentation3D,
    _find_hand_offs,
    _get_view_shape,
    assign_negative_points,
    promptable_segmentation_2d,
    tiled_promptable_segmentation_2d,
)


class FakeTileSegmenter:
    def add_point_prompts(self, **kwargs):
        pass

    def add_box_prompts(self, **kwargs):
        pass

    def get_progress_total(self, z_range=None):
        return 8 if z_range is None else z_range[1] - z_range[0] + 1

    def _anchor_per_object(self):
        return {}


def test_promptable_segmentation_2d_normalizes_raw(monkeypatch):
    from micro_sam.v2.normalization import to_image

    class RecordingImagePredictor:
        device = "cpu"  # 'encode_image' reads it to pick the encoder precision.
        _features = None

        def set_image(self, image):
            self.image = image
            self._orig_hw = [image.shape[:2]]

        def predict(self, **kwargs):
            masks = np.ones((1, *self.image.shape[:2]), dtype=bool)
            return masks, np.ones(1), None

    monkeypatch.setattr("micro_sam.v2.util.configure_image_predictor", lambda predictor: predictor)
    predictor = RecordingImagePredictor()
    raw = np.arange(24, dtype="uint16").reshape(3, 8) * 1000

    promptable_segmentation_2d(predictor, image=raw, points=np.array([[2, 2]]), labels=np.array([1]))

    assert np.array_equal(predictor.image, to_image(raw))
    assert predictor.image.dtype == np.uint8
    assert predictor.image.shape == (3, 8, 3)


class FakeImagePredictor:
    """A stand-in SAM2 image predictor that records every 'predict' call and mimics its shapes."""

    def __init__(self, shape=(16, 16)):
        self._orig_hw = [shape]
        self.model = SimpleNamespace(image_size=64)
        self.mask_threshold = 0.0
        self._transforms = None
        self.calls = []

    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None, multimask_output=False):
        self.calls.append({
            "point_coords": point_coords, "point_labels": point_labels,
            "box": box, "mask_input": mask_input,
        })
        if box is not None:
            n_objects = len(np.asarray(box))
        elif point_coords is not None:
            coords = np.asarray(point_coords)
            n_objects = coords.shape[0] if coords.ndim == 3 else 1
        else:
            n_objects = 1

        height, width = self._orig_hw[0]
        masks = np.ones((n_objects, 1, height, width), dtype="float32")
        if n_objects == 1:  # SAM2 squeezes the batch axis, so one object comes back as (C, H, W).
            masks = masks[0]
        return masks, np.ones(n_objects), np.ones((n_objects, 1, 256, 256), dtype="float32")


def box_calls_of(predictor):
    return [call for call in predictor.calls if call["box"] is not None]


@pytest.mark.parametrize("n_points, n_boxes", ((1, 1), (3, 1), (1, 2)))
def test_batched_2d_rectangle_is_not_conditioned_on_the_point_prediction(n_points, n_boxes):
    """A rectangle has no mask prompt, so combining it with points must not feed it one."""
    predictor = FakeImagePredictor()
    points = np.array([[2 + i, 3] for i in range(n_points)])
    boxes = [np.array([1, 1, 8, 8]), np.array([9, 9, 14, 14])][:n_boxes]

    seg = promptable_segmentation_2d(
        predictor, points=points, labels=np.ones(n_points, dtype=int),
        boxes=boxes, masks=[None] * n_boxes, batched=True,
    )

    assert seg.max() == n_points + n_boxes  # There is one object for each positive point and each box.
    box_calls = box_calls_of(predictor)
    assert box_calls and all(call["mask_input"] is None for call in box_calls)


def test_batched_2d_mask_prompt_survives_point_prompts():
    """A polygon / ellipse cue must still reach its own box when positive points are also present."""
    predictor = FakeImagePredictor()
    mask = np.zeros((16, 16), dtype="uint8")
    mask[2:6, 2:6] = 1

    promptable_segmentation_2d(
        predictor, points=np.array([[10, 10]]), labels=np.array([1]),
        boxes=[np.array([2, 2, 6, 6])], masks=[mask], batched=True,
    )

    box_calls = box_calls_of(predictor)
    assert len(box_calls) == 1
    # The cue comes from the drawn mask (mostly background, so negative logits), not from the
    # all-foreground point prediction.
    assert box_calls[0]["mask_input"].min() < 0


def test_negative_points_go_to_the_objects_near_to_them():
    # The objects are two points and two overlapping boxes.
    positives, boxes = [[2, 2], [2, 30]], [[10, 0, 20, 12], [10, 8, 20, 20]]
    negatives = [[4, 3], [3, 27], [15, 2], [15, 10]]

    assigned = assign_negative_points(negatives, positives, boxes, (32, 32))

    # The last point lies in both boxes, so it corrects both.
    assert [a.tolist() for a in assigned] == [[[4, 3]], [[3, 27]], [[15, 2], [15, 10]], [[15, 10]]]
    assert [len(a) for a in assign_negative_points([], positives, boxes, (32, 32))] == [0, 0, 0, 0]
    assert assign_negative_points(negatives, [], [], (32, 32)) == []


def test_negative_point_corrects_an_object_that_leaks_into_its_neighbour():
    # The negative point is nearest to the second object, but the first one is within the radius.
    positives, negatives = [[50, 50], [50, 59], [50, 90]], [[50, 58]]

    assert [len(a) for a in assign_negative_points(negatives, positives, [], (100, 100))] == [1, 1, 0]
    # The radius depends on what the model sees at once, which is a tile for tiled embeddings.
    view_shape = _get_view_shape((100, 100), (30, 30), (10, 10))
    assert view_shape == (50, 50)
    assert [len(a) for a in assign_negative_points(negatives, positives, [], view_shape)] == [0, 1, 0]


def test_batched_2d_negative_point_corrects_only_the_near_object():
    predictor = FakeImagePredictor()

    seg = promptable_segmentation_2d(
        predictor, points=np.array([[2, 3], [2, 12], [3, 13]]), labels=np.array([1, 1, 0]),
        boxes=[np.array([8, 1, 14, 8])], masks=[None], batched=True,
    )

    point_calls = [call for call in predictor.calls if call["box"] is None]
    assert [call["point_labels"].tolist() for call in point_calls] == [[[1]], [[1, 0]]]
    assert point_calls[1]["point_coords"].tolist() == [[[12, 2], [13, 3]]]
    assert box_calls_of(predictor)[0]["point_labels"] is None
    # The box is the last object, so it overwrites the points.
    assert (seg == 3).all()


def test_batched_2d_overlap_respects_object_order_across_batches():
    predictor = FakeImagePredictor()
    points = np.array([[2, 3], [2, 12], [12, 3], [3, 13]])
    seg = promptable_segmentation_2d(predictor, points=points, labels=np.array([1, 1, 1, 0]), batched=True)

    # Only object 2 has a negative point, so it is predicted after objects 1 and 3.
    assert [call["point_labels"].tolist() for call in predictor.calls] == [[[1], [1]], [[1, 0]]]
    assert (seg == 3).all()


def test_points_with_multiple_boxes_are_rejected():
    """SAM2 cannot broadcast one point batch over several boxes, so this is skipped, not crashed."""
    predictor = FakeImagePredictor()

    seg = promptable_segmentation_2d(
        predictor, points=np.array([[2, 3]]), labels=np.array([1]),
        boxes=[np.array([1, 1, 8, 8]), np.array([9, 9, 14, 14])], masks=[None, None], batched=False,
    )

    assert seg is None
    assert predictor.calls == []


def test_hand_off_goes_to_the_neighbour_once():
    tiling, halo = Blocking([0, 0], [16, 32], [16, 16]), (0, 4)
    # Tile 0 covers x in [0, 20); its object reaches 3 pixels into the inner block of tile 1.
    seg = np.zeros((1, 16, 20), dtype="uint32")
    seg[0, 4:12, 10:19] = 7

    done = {(7, 0)}
    hand_offs = _find_hand_offs(tiling, halo, 0, seg, done, min_size=1)
    assert len(hand_offs) == 1
    neighbour, object_id, zs, (point,) = hand_offs[0]
    assert (neighbour, object_id, zs) == (1, 7, [0])
    # The outer block of tile 1 starts at x = 12, so the point lies in its inner block, which starts at x = 4.
    assert 4 <= point[0] < 12 and 4 <= point[1] < 7
    assert (7, 1) in done
    assert _find_hand_offs(tiling, halo, 0, seg, done, min_size=1) == []


class RecordingTileSegmenter(FakeTileSegmenter):
    """Records the (object id, frame, y, x, label) point prompts of a tile, skipping a repeated one."""

    def __init__(self):
        self.points = []

    def add_point_prompts(self, frame_ids, points, point_labels, object_id, **kwargs):
        for frame_id, (y, x), label, obj_id in zip(frame_ids, points, point_labels, object_id):
            prompt = (obj_id, frame_id, int(y), int(x), int(label))
            if prompt not in self.points:
                self.points.append(prompt)

    def _anchor_per_object(self):
        anchors = {}
        for obj_id, frame_id, *_ in self.points:
            anchors[obj_id] = min(anchors.get(obj_id, frame_id), frame_id)
        return anchors


@pytest.mark.parametrize("all_slices", (False, True))
def test_hand_off_skips_an_overlap_below_the_minimal_size(all_slices):
    tiling, halo = Blocking([0, 0], [16, 32], [16, 16]), (0, 4)
    # The object covers 8 x 3 pixels of the inner block of tile 1 on slice 0, and 8 x 1 pixels on slice 1.
    seg = np.zeros((2, 16, 20), dtype="uint32")
    seg[0, 4:12, 10:19] = 7
    seg[1, 4:12, 10:17] = 7

    assert _find_hand_offs(tiling, halo, 0, seg, {(7, 0)}, all_slices=all_slices, min_size=25) == []
    (hand_off,) = _find_hand_offs(tiling, halo, 0, seg, {(7, 0)}, all_slices=all_slices, min_size=24)
    assert hand_off[2] == [0]


def test_tiled_2d_batched_box_is_segmented_in_every_tile_it_overlaps(monkeypatch):
    predictor, tiles = FakeImagePredictor(shape=(8, 8)), []
    monkeypatch.setattr("micro_sam.v2.util.set_precomputed", lambda *args, tile_id: tiles.append(tile_id))
    monkeypatch.setattr(
        "micro_sam.v2.prompt_based_segmentation._get_image_predictor_devices",
        lambda predictor_, devices: [(predictor, torch.device("cpu"))],
    )
    features = SimpleNamespace(attrs={"shape": (8, 16), "tile_shape": (8, 8), "halo": (0, 0)})

    seg = tiled_promptable_segmentation_2d(
        predictor, {"features": features}, boxes=[np.array([2, 2, 6, 12])], masks=[None], batched=True,
        extend_over_tiles=False,
    )

    assert sorted(tiles) == [0, 1]
    assert (seg == 1).all()


def test_tiled_2d_batched_negative_point_ignores_a_farther_object_of_its_tile(monkeypatch):
    predictor = FakeImagePredictor(shape=(8, 12))
    monkeypatch.setattr("micro_sam.v2.util.set_precomputed", lambda *args, tile_id: None)
    monkeypatch.setattr(
        "micro_sam.v2.prompt_based_segmentation._get_image_predictor_devices",
        lambda predictor_, devices: [(predictor, torch.device("cpu"))],
    )
    features = SimpleNamespace(attrs={"shape": (8, 16), "tile_shape": (8, 8), "halo": (0, 4)})

    # The negative point lies in the outer block of both tiles, but its nearest object is in tile 1.
    tiled_promptable_segmentation_2d(
        predictor, {"features": features}, points=np.array([[4, 1], [4, 10], [4, 9]]), labels=np.array([1, 1, 0]),
        batched=True, extend_over_tiles=False,
    )

    assert [call["point_labels"].tolist() for call in predictor.calls] == [[[1]], [[1, 0]]]


def make_tiled_segmenter(halo=(0, 0), tile_segmenter=FakeTileSegmenter):
    segmenter_cls = TiledPromptableSegmentation3D
    segmenter = segmenter_cls.__new__(segmenter_cls)
    segmenter.shape = (8, 16, 16)
    segmenter.halo = halo
    segmenter.tiling = Blocking([0, 0], [16, 16], [8, 8])
    segmenter._segmenters = {}
    segmenter._negative_points = set()

    def get_segmenter(tile_id):
        return segmenter._segmenters.setdefault((tile_id, 0), tile_segmenter())

    segmenter._get_segmenter = get_segmenter
    return segmenter


@pytest.mark.parametrize(
    "device, offload",
    [("mps", False), (torch.device("mps"), False), (torch.device("mps", 0), False), (torch.device("cuda", 0), True)],
)
def test_promptable_segmentation_3d_offloads_on_cuda_but_not_on_mps(device, offload, monkeypatch):
    # Offloading gives wrong masks on MPS, so it must stay off for each spelling of the device.
    monkeypatch.setattr("micro_sam.v2.util._get_device", lambda device=None: device)
    monkeypatch.setattr(PromptableSegmentation3D, "init_predictor", lambda self: None)
    segmenter = PromptableSegmentation3D(
        predictor=None, volume=np.zeros((4, 8, 8), dtype="uint8"), volume_embeddings=None, device=device,
    )

    assert segmenter.offload_state_to_cpu is offload


def test_promptable_segmentation_3d_progress_total():
    segmenter = PromptableSegmentation3D.__new__(PromptableSegmentation3D)
    segmenter.volume = np.zeros((8, 16, 16), dtype="uint8")
    segmenter._clear_pushed_prompts()  # normally done in '__init__', which '__new__' skips

    assert segmenter.get_progress_total() == 8
    assert segmenter.get_progress_total((2, 5)) == 4


def test_tiled_promptable_segmentation_3d_progress_total():
    segmenter = make_tiled_segmenter()
    assert segmenter.get_progress_total() == 0

    segmenter.add_point_prompts(frame_ids=0, points=[[1, 1]], point_labels=[1])
    assert segmenter.get_progress_total() == 8
    assert segmenter.get_progress_total((2, 5)) == 4

    # The box lies in the tile of the point and in its right neighbour.
    segmenter.add_box_prompts(frame_ids=0, boxes=[np.array([1, 1, 7, 9])])
    assert segmenter.active_tiles == [0, 1]
    assert segmenter.get_progress_total() == 16
    assert segmenter.get_progress_total((2, 5)) == 8


def test_tiled_negative_point_waits_for_a_positive_prompt_in_its_tile():
    # Tile 0 has the outer block [0, 10) x [0, 10) and tile 1 the outer block [0, 10) x [6, 16).
    segmenter = make_tiled_segmenter(halo=(2, 2), tile_segmenter=RecordingTileSegmenter)
    segmenter.add_point_prompts(frame_ids=[0, 2, 2], points=[[3, 3], [3, 9], [3, 13]], point_labels=[1, 0, 0])

    # Tile 1 has only negative points, so it stays free for the hand-off of the object.
    assert segmenter.active_tiles == [0]
    assert segmenter._segmenters[(0, 0)].points == [(1, 0, 3, 3, 1), (1, 2, 3, 9, 0)]
    assert segmenter._negative_points == {(1, 2, 3.0, 9.0), (1, 2, 3.0, 13.0)}

    segmenter.add_point_prompts(frame_ids=4, points=[[3, 12]], point_labels=[1])
    assert segmenter.active_tiles == [0, 1]
    # The points are local to the outer block of tile 1, which starts at x = 6.
    assert segmenter._segmenters[(1, 0)].points == [(1, 4, 3, 6, 1), (1, 2, 3, 3, 0), (1, 2, 3, 7, 0)]
    assert segmenter._segmenters[(0, 0)].points == [(1, 0, 3, 3, 1), (1, 2, 3, 9, 0)]


def test_tiled_negative_point_goes_only_to_its_object():
    segmenter = make_tiled_segmenter(halo=(2, 2), tile_segmenter=RecordingTileSegmenter)
    segmenter.add_point_prompts(
        frame_ids=0, points=[[3, 3], [3, 12], [3, 9]], point_labels=[1, 1, 0], object_id=[1, 2, 2],
    )

    assert segmenter._segmenters[(0, 0)].points == [(1, 0, 3, 3, 1)]
    assert segmenter._segmenters[(1, 0)].points == [(2, 0, 3, 6, 1), (2, 0, 3, 3, 0)]


def test_tiled_mask_prompt_skips_tiles_without_mask_pixels():
    class RecordingMaskTile(FakeTileSegmenter):
        def add_mask_prompts(self, masks, **kwargs):
            self.mask, = masks

    # The bounding box of the L-shaped mask touches all four tiles, but tile 1 holds it only in its halo.
    mask = np.zeros((16, 16), dtype=bool)
    mask[1:15, 1:7] = True
    mask[12:15, 1:15] = True
    segmenter = make_tiled_segmenter(halo=(2, 2), tile_segmenter=RecordingMaskTile)
    segmenter.add_mask_prompts(frame_ids=0, masks=[mask])

    assert segmenter.active_tiles == [0, 2, 3]
    assert np.array_equal(segmenter._segmenters[(0, 0)].mask, mask[:10, :10])
    assert np.array_equal(segmenter._segmenters[(2, 0)].mask, mask[6:, :10])
    assert np.array_equal(segmenter._segmenters[(3, 0)].mask, mask[6:, 6:])


def test_tiled_segment_slice_skips_absent_masks():
    class MaskTile:
        def segment_slice(self, frame_idx, masks, **kwargs):
            mask, = masks
            return mask

    segmenter = make_tiled_segmenter(tile_segmenter=MaskTile)
    segmenter.extend_over_tiles = False
    segmenter.map_tiles = lambda tiles, predict: [(tile, predict(tile)) for tile in tiles]
    mask = np.eye(16, dtype=bool)
    np.testing.assert_array_equal(segmenter.segment_slice(0, masks=[None, mask]), mask)


class PromptedTile:
    """A tile whose object 1 reaches into the inner block of its right neighbour on every slice."""

    def predict(self, **kwargs):
        seg = np.zeros((4, 8, 10), dtype="uint64")
        seg[:, 2:6, 4:10] = 1
        return seg

    def _anchor_per_object(self):
        return {1: 0}


class HandOffTile:
    """Tracks the handed-off object on the slices 0 to 2, and records the prompts and the passes."""

    def __init__(self):
        self.points = []
        self.n_propagations = 0

    def _image_style_predict(self, frame_idx, points=None, labels=None):
        seg = np.zeros((8, 10), dtype="uint32")
        seg[2:6, :6] = 1
        return seg

    def add_mask_prompts(self, **kwargs):
        pass

    def add_point_prompts(self, frame_ids, points, point_labels, object_id):
        self.points.extend(zip(object_id, frame_ids, points.tolist(), point_labels.tolist()))

    def propagate_prompts(self, update_progress=None, **kwargs):
        self.n_propagations += 1
        masks = np.zeros((4, 1, 8, 10), dtype=bool)
        masks[:3, :, 2:6, :6] = True
        # An early stop: the last slice is not reported.
        if update_progress is not None:
            update_progress(3)
        return {frame_id: {1: mask} for frame_id, mask in enumerate(masks)}

    def reset_tracking(self):
        pass

    def release(self):
        pass


def make_hand_off_segmenter(monkeypatch, negative_points):
    # Tile 0 has the outer block x in [0, 10) and tile 1 the outer block x in [6, 16).
    segmenter = TiledPromptableSegmentation3D.__new__(TiledPromptableSegmentation3D)
    segmenter.shape = (4, 8, 16)
    segmenter.halo = (0, 2)
    segmenter.tiling = Blocking([0, 0], [8, 16], [8, 8])
    segmenter.extend_over_tiles = True
    segmenter.propagate_hand_offs = True
    segmenter.min_hand_off_size = 1
    segmenter._predictor_devices = [(None, torch.device("cpu"))]
    segmenter._active_worker = threading.local()
    segmenter._tile_workers = {0: 0}
    segmenter._segmenters = {(0, 0): PromptedTile()}
    segmenter._hand_off_segmenters = {}
    segmenter._negative_points = set(negative_points)
    hand_off_tiles = {}
    monkeypatch.setattr(
        segmenter, "_build_segmenter", lambda tile_id, worker_id: hand_off_tiles.setdefault(tile_id, HandOffTile())
    )
    return segmenter, hand_off_tiles


def test_hand_off_is_corrected_by_negative_points_on_other_slices(monkeypatch):
    # Slice 2 is tracked, slice 3 is not, and object 2 is another object.
    negative_points = {(1, 2, 4.0, 12.0), (1, 3, 4.0, 12.0), (2, 1, 4.0, 12.0)}
    segmenter, hand_off_tiles = make_hand_off_segmenter(monkeypatch, negative_points)

    segmentation = segmenter.predict()

    hand_off = hand_off_tiles[1]
    assert hand_off.points == [(1, 2, [4.0, 6.0], 0)]
    assert hand_off.n_propagations == 2
    assert segmentation[:3, 2:6, 8:12].all() and not segmentation[3, :, 8:].any()


@pytest.mark.parametrize("negative_points, n_propagations", [(set(), 1), ({(1, 2, 4.0, 12.0)}, 2)])
def test_hand_off_progress_matches_the_extended_total(monkeypatch, negative_points, n_propagations):
    # 4 slices per pass. A negative point on another slice than the seed slice adds a second pass.
    segmenter, hand_off_tiles = make_hand_off_segmenter(monkeypatch, negative_points)
    steps, extensions = [], []

    segmenter.predict(update_progress=steps.append, extend_progress=extensions.append)

    assert hand_off_tiles[1].n_propagations == n_propagations
    assert len(hand_off_tiles[1].points) == len(negative_points)
    assert extensions == [4 * n_propagations]
    assert sum(steps) == 4 * n_propagations


class RecordingPredictor:
    """A stand-in SAM2 predictor that records every 'add_new_points_or_box' call."""

    def __init__(self):
        self.image_size = 32
        self.calls = []
        self.mask_calls = []
        self.active_objects = set()

    def add_new_points_or_box(
        self, inference_state, frame_idx, obj_id, clear_old_points=False, points=None, labels=None, box=None
    ):
        self.active_objects.add(obj_id)
        self.calls.append({
            "frame_idx": frame_idx, "obj_id": obj_id, "clear_old_points": clear_old_points,
            "points": None if points is None else np.asarray(points).tolist(),
            "labels": None if labels is None else np.asarray(labels).tolist(),
            "box": None if box is None else np.asarray(box).tolist(),
        })
        return None, [obj_id], torch.zeros((1, 1, 32, 32))

    def add_new_mask(self, inference_state, frame_idx, obj_id, mask):
        self.active_objects.add(obj_id)
        self.mask_calls.append({"frame_idx": frame_idx, "obj_id": obj_id, "mask": mask})

    def reset_state(self, inference_state):
        self.active_objects.clear()


def make_recording_segmenter():
    segmenter = PromptableSegmentation3D.__new__(PromptableSegmentation3D)
    segmenter.predictor = RecordingPredictor()
    segmenter.volume = np.zeros((8, 32, 32), dtype="uint8")
    segmenter.inference_state = {}
    segmenter._pushed_points = {}
    segmenter._pushed_boxes = {}
    segmenter._pushed_masks = {}
    segmenter._prompt_history = []
    segmenter._prompt_signatures = set()
    return segmenter


def test_image_style_slice_uses_rounded_prompt_coordinates(monkeypatch):
    segmenter = make_recording_segmenter()
    segmenter.volume = np.zeros((1, 4, 9), dtype="uint8")
    segmenter.inference_state = {"device": "cpu"}
    segmenter._image_style_trafo = None
    segmenter.predictor.image_size = 8
    monkeypatch.setattr(segmenter, "_image_features_for_frame", lambda frame_idx: (None, None))

    class PromptEncoder:
        def __call__(self, points, boxes, masks):
            coords, labels = points
            torch.testing.assert_close(coords, torch.tensor([[[0., 0.], [8., 4.], [4., 2.]]]))
            assert labels.tolist() == [[2, 3, 1]]
            return None, None

        def get_dense_pe(self):
            return None

    segmenter.predictor.sam_prompt_encoder = PromptEncoder()
    segmenter.predictor.sam_mask_decoder = lambda **kwargs: (torch.ones(1, 1, 8, 8), None, None, None)
    mask = segmenter._image_style_predict(0, box=[0, 0, 9, 4], points=[[4.5, 2]], labels=[1])
    assert mask.shape == (4, 9)


def add_points(segmenter, frame_ids, points, labels=None, object_id=1):
    labels = [1] * len(points) if labels is None else labels
    segmenter.add_point_prompts(frame_ids, np.array(points), np.array(labels), object_id=object_id)


def test_each_new_point_prompt_is_pushed_once():
    segmenter = make_recording_segmenter()
    add_points(segmenter, 3, [[10, 12], [20, 22]], [1, 0])
    # This call repeats both points and adds a new one.
    add_points(segmenter, 3, [[10, 12], [20, 22], [5, 6]], [1, 0, 1])
    # The same point is a new prompt on another slice and for another object.
    add_points(segmenter, [4, 3], [[10, 12], [10, 12]], object_id=[1, 2])

    calls = segmenter.predictor.calls
    assert not any(call["clear_old_points"] for call in calls)
    # SAM2 gets the points in (x, y) order.
    assert [(call["obj_id"], call["frame_idx"], call["points"], call["labels"]) for call in calls] == [
        (1, 3, [[12, 10]], [1]), (1, 3, [[22, 20]], [0]), (1, 3, [[6, 5]], [1]),
        (1, 4, [[12, 10]], [1]), (2, 3, [[12, 10]], [1]),
    ]


def test_box_and_point_prompts_combine_in_any_order():
    segmenter = make_recording_segmenter()
    add_points(segmenter, 3, [[10, 12]], [0])
    for _ in range(2):  # The segmenter skips the second identical box.
        segmenter.add_box_prompts(frame_ids=3, boxes=[np.array([2, 4, 20, 22])])
    add_points(segmenter, 3, [[14, 16]], [0])

    # The box clears the points in SAM2, so the segmenter adds the first point again.
    calls = segmenter.predictor.calls
    assert [(call["points"], call["box"], call["clear_old_points"]) for call in calls] == [
        ([[12, 10]], None, False), (None, [[4, 2, 22, 20]], True), ([[12, 10]], None, False), ([[16, 14]], None, False),
    ]


@pytest.mark.parametrize("reset", ("reset_predictor", "reset_tracking"))
def test_reset_clears_pushed_prompts(reset):
    segmenter = make_recording_segmenter()
    add_points(segmenter, 3, [[10, 12]])
    segmenter.add_box_prompts(frame_ids=4, boxes=[np.array([2, 2, 20, 20])])
    getattr(segmenter, reset)()

    assert segmenter._pushed_points == {} and segmenter._pushed_boxes == {}
    assert segmenter._prompt_history == []
    assert segmenter.predictor.active_objects == set()
    # After a reset, the segmenter pushes the same point again.
    segmenter.predictor.calls.clear()
    add_points(segmenter, 3, [[10, 12]])
    assert len(segmenter.predictor.calls) == 1


def test_sync_prompt_state_replays_only_after_a_prompt_is_gone():
    segmenter = make_recording_segmenter()

    def sync_and_add(points, labels):
        segmenter.predictor.calls.clear()
        segmenter.sync_prompt_state({("point", 3, y, x, label) for (y, x), label in zip(points, labels)})
        add_points(segmenter, 3, points, labels)
        return [(call["points"][0], call["labels"][0]) for call in segmenter.predictor.calls]

    assert sync_and_add([[10, 12]], [1]) == [([12, 10], 1)]
    assert sync_and_add([[10, 12], [20, 22]], [1, 1]) == [([22, 20], 1)]  # Only the new point is a new prompt.
    assert sync_and_add([[10, 12]], [1]) == [([12, 10], 1)]  # A deleted point rebuilds the state.
    assert sync_and_add([[10, 12]], [0]) == [([12, 10], 0)]  # A new label also rebuilds the state.
    assert segmenter._pushed_points == {(1, 3): {(10, 12, 0)}}


def test_grouped_propagation_restores_all_prompts_before_a_deletion(monkeypatch):
    segmenter = make_recording_segmenter()
    kept = ("point", 1, 10, 12, 1)
    deleted = ("point", 5, 20, 22, 1)
    segmenter.sync_prompt_state({kept, deleted})
    segmenter.add_point_prompts(
        frame_ids=[1, 5], points=np.array([[10, 12], [20, 22]]), point_labels=np.array([1, 1]),
        object_id=[1, 2],
    )

    propagated_objects = []

    def propagate_group(*args, **kwargs):
        propagated_objects.append(set(segmenter.predictor.active_objects))
        return {}

    monkeypatch.setattr(segmenter, "_propagate_both_directions", propagate_group)
    segmenter.propagate_prompts()

    assert propagated_objects == [{1}, {2}]
    assert segmenter.predictor.active_objects == {1, 2}
    assert set(segmenter._pushed_points) == {(1, 1), (2, 5)}
    assert segmenter._prompt_signatures == {kept, deleted}

    segmenter.sync_prompt_state({kept})
    segmenter.add_point_prompts(frame_ids=1, points=np.array([[10, 12]]), point_labels=np.array([1]), object_id=1)

    assert segmenter.predictor.active_objects == {1}


class MemoryPredictor(RecordingPredictor):
    """A stand-in predictor with the tracking state of SAM2, for an object on the slices 'present'.

    As in SAM2, a slice that was not tracked yet is segmented from its own points, without memory. So negative
    points alone give an empty mask there. On a tracked slice, they correct the mask and the object stays.
    """

    def __init__(self, state, present=range(8)):
        super().__init__()
        self.state = state
        self.present = set(present)
        self.empty = set()
        self.events = []
        self.reset_state(state)

    def reset_state(self, inference_state):
        super().reset_state(inference_state)
        self.empty.clear()
        inference_state.update(obj_id_to_idx={}, frames_tracked_per_obj={})

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, **kwargs):
        super().add_new_points_or_box(inference_state, frame_idx, obj_id, **kwargs)
        index = inference_state["obj_id_to_idx"].setdefault(obj_id, len(inference_state["obj_id_to_idx"]))
        tracked = inference_state["frames_tracked_per_obj"].setdefault(index, {})
        if frame_idx not in tracked and not np.any(kwargs["labels"]):
            self.empty.add((obj_id, frame_idx))
        self.events.append((obj_id, frame_idx))

    def propagate_in_video(self, inference_state, reverse=False, release_stale_mask_memory=False, verbose=True):
        if reverse:
            return
        self.events.append("propagate")
        object_ids = list(inference_state["obj_id_to_idx"])
        for frame_idx in range(8):
            logits = torch.full((len(object_ids), 1, 32, 32), -1.0)
            for index, obj_id in enumerate(object_ids):
                inference_state["frames_tracked_per_obj"][index][frame_idx] = {"reverse": False}
                if frame_idx in self.present and (obj_id, frame_idx) not in self.empty:
                    logits[index] = 1.0
            yield frame_idx, object_ids, logits


def make_memory_segmenter(**kwargs):
    segmenter = make_recording_segmenter()
    segmenter.predictor = MemoryPredictor(segmenter.inference_state, **kwargs)
    return segmenter


def test_negative_only_slice_is_corrected_after_a_first_propagation():
    segmenter = make_memory_segmenter()
    signatures = {"signature"}
    segmenter.sync_prompt_state(signatures)
    add_points(segmenter, [2, 4, 6], [[10, 12]] * 3, [1, 0, 1])
    assert segmenter.get_progress_total() == 16

    segmenter.predictor.events.clear()
    seg = segmenter.predict()

    # The segmenter adds the correction to the tracked object, so the object stays on the corrected slice.
    assert segmenter.predictor.events == [(1, 2), (1, 6), "propagate", (1, 4), "propagate"]
    assert seg.any(axis=(1, 2)).all()
    assert set(segmenter._pushed_points) == {(1, 2), (1, 4), (1, 6)}
    assert segmenter._prompt_signatures == signatures


def test_correction_of_a_tracked_slice_propagates_once():
    segmenter = make_memory_segmenter()
    add_points(segmenter, [2, 6], [[10, 12]] * 2)
    segmenter.predict()

    segmenter.predictor.events.clear()
    add_points(segmenter, 4, [[10, 12]], [0])
    assert segmenter.get_progress_total() == 8
    seg = segmenter.predict()

    assert segmenter.predictor.events == [(1, 4), "propagate"]
    assert seg[4].any()


def test_correction_is_skipped_on_a_slice_that_is_not_reached():
    segmenter = make_memory_segmenter(present=range(1, 4))
    add_points(segmenter, [2, 7], [[10, 12]] * 2, [1, 0])

    segmenter.predictor.events.clear()
    seg = segmenter.predict(early_stop_patience=2)

    assert segmenter.predictor.events == [(1, 2), "propagate"]
    assert np.flatnonzero(seg.any(axis=(1, 2))).tolist() == [1, 2, 3]


def test_correction_applies_to_its_object_in_grouped_propagation():
    segmenter = make_memory_segmenter()
    add_points(segmenter, [1, 3], [[10, 12]] * 2, [1, 0])
    add_points(segmenter, 2, [[10, 12]], object_id=2)
    assert segmenter.get_progress_total() == 24

    segmenter.predictor.events.clear()
    segments = segmenter.propagate_prompts()

    # The last three events restore all prompts for the next round.
    assert segmenter.predictor.events == [
        (1, 1), "propagate", (1, 3), "propagate", (2, 2), "propagate", (1, 1), (1, 3), (2, 2),
    ]
    assert all(segments[frame_id][object_id].any() for frame_id in range(8) for object_id in (1, 2))


def test_negative_points_without_a_positive_prompt_are_propagated_once():
    segmenter = make_memory_segmenter()
    add_points(segmenter, 4, [[10, 12]], [0])
    segmenter.predictor.events.clear()
    segmenter.predict()
    assert segmenter.predictor.events == ["propagate"]


def test_replaying_masks_restores_their_bookkeeping():
    segmenter = make_recording_segmenter()
    mask = np.ones((32, 32), dtype=bool)
    segmenter.add_mask_prompts(frame_ids=5, masks=[mask], object_id=2, refine=False)
    snapshot = tuple(operation.copied() for operation in segmenter._prompt_history)
    signature = next(iter(segmenter._pushed_masks[(2, 5)]))
    segmenter.predictor.mask_calls.clear()

    segmenter._replay_prompts(snapshot, {2})

    assert set(segmenter._pushed_masks) == {(2, 5)}
    assert np.array_equal(segmenter._pushed_masks[(2, 5)][signature], mask)
    assert segmenter.predictor.active_objects == {2}
    assert len(segmenter.predictor.mask_calls) == 1
    assert segmenter.predictor.mask_calls[0]["frame_idx"] == 5
    assert segmenter.predictor.mask_calls[0]["obj_id"] == 2
    assert np.array_equal(segmenter.predictor.mask_calls[0]["mask"], mask)


def test_segment_slice_clears_the_pushed_prompt_bookkeeping():
    """'segment_slice' discards the SAM2 state, so the dedup bookkeeping must not outlive it."""
    segmenter = make_recording_segmenter()
    segmenter._image_style_trafo = None
    segmenter.add_point_prompts(frame_ids=3, points=np.array([[10, 12]]), point_labels=np.array([1]))
    assert segmenter._pushed_points

    segmenter.segment_slice(frame_idx=3, points=np.array([[12, 10]]), labels=np.array([1]))
    assert segmenter._pushed_points == {}

    # The prompt is pushed again instead of being deduped against a state that no longer exists.
    segmenter.add_point_prompts(frame_ids=3, points=np.array([[10, 12]]), point_labels=np.array([1]))
    assert segmenter.predictor.calls[-1]["points"] == [[12, 10]]


@pytest.mark.slow
def test_video_predictor_correction_flags_and_propagation():
    # Guards the fork fix shared with the tracking predictor: the interactive-correction flags are
    # enabled and the per-object memory-clear helper (which the fork calls but does not define) is
    # restored, so 'clear_non_cond_mem_around_input' runs during propagation instead of raising.
    from micro_sam._test_util import DEFAULT_TEST_MODEL
    from micro_sam.v2.util import get_sam2_model, precompute_image_embeddings

    predictor = get_sam2_model(model_type=DEFAULT_TEST_MODEL, input_type="videos", device="cpu")
    assert predictor.add_all_frames_to_correct_as_cond is True
    assert predictor.clear_non_cond_mem_around_input is True
    assert callable(getattr(predictor, "_clear_obj_non_cond_mem_around_input", None))

    # A blurred disk with noise: the 'cells' models do not segment a perfectly flat disk on a zero background.
    yy, xx = np.mgrid[0:128, 0:128]
    disk = gaussian_filter((((yy - 64) ** 2 + (xx - 64) ** 2) < 22 ** 2).astype("float32"), sigma=2)
    rng = np.random.default_rng(0)
    volume = np.stack([disk * 200 + 20 + rng.normal(0, 10, disk.shape) for _ in range(3)]).astype("float32")

    embeddings = precompute_image_embeddings(predictor, volume, ndim=3, verbose=False)
    segmenter = PromptableSegmentation3D(predictor, volume, embeddings, device="cpu")
    segmenter.add_point_prompts(frame_ids=1, points=np.array([[64, 64]]), point_labels=np.array([1]))
    seg = segmenter.predict()

    # Forward+reverse propagation with the flags on still segments the object across frames.
    assert seg.shape == volume.shape
    assert seg[1].sum() > 0  # the prompted frame
    assert int((seg.reshape(seg.shape[0], -1).sum(axis=1) > 0).sum()) >= 2  # propagated to neighbors


class TrackingPropagationPredictor:
    """A stand-in predictor whose propagation yields a scripted sequence of per-frame masks.

    'occupancy' gives one entry per frame: True for a frame whose object mask is non-empty. The
    predictor records how many frames were actually pulled, which is what early stopping is meant to
    reduce - the frames it never yields are the network evaluations that were skipped. As in SAM2, both
    directions start at 'start_frame', the lowest prompted slice, and a reverse pass from slice 0 is empty.
    """

    def __init__(self, occupancy, start_frame=0):
        self.occupancy = occupancy
        self.start_frame = start_frame
        self.frames_yielded = 0
        self.verbose = None

    def propagate_in_video(self, inference_state, reverse=False, release_stale_mask_memory=False, verbose=True):
        self.verbose = verbose
        if reverse:
            frames = range(self.start_frame, -1, -1) if self.start_frame > 0 else ()
        else:
            frames = range(self.start_frame, len(self.occupancy))
        for frame_idx in frames:
            self.frames_yielded += 1
            logits = torch.full((1, 1, 4, 4), 1.0 if self.occupancy[frame_idx] else -1.0)
            yield frame_idx, [1], logits


def _propagate_with_patience(occupancy, patience, prompted_frames=(), reverse=False):
    segmenter = PromptableSegmentation3D.__new__(PromptableSegmentation3D)
    segmenter.predictor = TrackingPropagationPredictor(occupancy, start_frame=min(prompted_frames, default=0))
    segmenter.inference_state = {}
    segmenter._clear_pushed_prompts()
    segmenter._pushed_points = {(1, frame): set() for frame in prompted_frames}
    segments = segmenter._propagate_in_direction(reverse=reverse, early_stop_patience=patience)
    return segments, segmenter.predictor.frames_yielded


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, True),
        ({"verbose": False}, False),
        ({"update_progress": lambda n: None}, False),
        ({"update_progress": lambda n: None, "verbose": True}, True),
    ],
)
def test_propagation_shows_a_terminal_bar_only_without_a_progress_callback(kwargs, expected):
    # A caller with a progress callback shows its own progress bar, for example the napari annotator.
    segmenter = make_recording_segmenter()
    segmenter.predictor = TrackingPropagationPredictor([True] * 8)
    segmenter.propagate_prompts(**kwargs)
    assert segmenter.predictor.verbose is expected


@pytest.mark.parametrize(
    "occupancy, patience, prompted_frames, reverse, expected",
    [
        # The object ends on slice 3. Without a patience, the predictor runs on each slice.
        ("1111000000", None, (), False, range(10)),
        ("1111000000", 2, (), False, range(6)),
        # SAM2 can lose a mask on one slice and find it again. Two empty slices in a row stop the pass.
        ("11011001", 2, (), False, range(7)),
        # SAM2 loses the object between the prompted slices 5 and 12. The second prompt recovers it.
        ("00000111000011110000", 2, (5, 12), False, range(5, 18)),
        # The empty prompted slice 3 does not count, so the stop comes after the empty slices 2 and 1.
        ("1000100111", 2, (3, 8), True, (3, 2, 1)),
    ],
)
def test_early_stopping(occupancy, patience, prompted_frames, reverse, expected):
    occupancy = [value == "1" for value in occupancy]
    segments, n_frames = _propagate_with_patience(occupancy, patience, prompted_frames, reverse)

    # Early stopping reduces the number of slices that the predictor runs on.
    assert n_frames == len(expected)
    assert list(segments) == list(expected)
    assert [segments[frame][1].any() for frame in segments] == [occupancy[frame] for frame in expected]


class LogitPropagationPredictor:
    """A stand-in predictor whose propagation yields fixed per-frame logits for two objects."""

    def __init__(self, logits):
        self.logits = logits  # (Z, n_objects, 1, H, W)

    def propagate_in_video(self, inference_state, reverse=False, release_stale_mask_memory=False, verbose=True):
        frames = range(len(self.logits))
        for frame_idx in (reversed(frames) if reverse else frames):
            yield frame_idx, [1, 2], torch.as_tensor(self.logits[frame_idx])


def _logit_segmenter(logits, shape):
    segmenter = PromptableSegmentation3D.__new__(PromptableSegmentation3D)
    segmenter.predictor = LogitPropagationPredictor(logits)
    segmenter.inference_state = {}
    segmenter.volume = np.zeros(shape, dtype="uint8")
    segmenter._clear_pushed_prompts()
    segmenter._anchor_per_object = lambda: {1: 0, 2: 0}
    return segmenter


def _random_logits(n_frames=5, size=8):
    return np.random.default_rng(0).normal(size=(n_frames, 2, 1, size, size)).astype("float32")


def test_propagate_prompts_returns_the_logits():
    logits = _random_logits()
    segments = _logit_segmenter(logits, (5, 8, 8)).propagate_prompts(return_logits=True)

    assert sorted(segments) == list(range(5))
    for frame, per_object in segments.items():
        assert sorted(per_object) == [1, 2]
        for i, object_id in enumerate([1, 2]):
            assert per_object[object_id].dtype == np.float32
            np.testing.assert_array_equal(per_object[object_id], logits[frame, i])


@pytest.mark.parametrize("threshold", [-0.5, 0.0, 0.7])
def test_predict_threshold_matches_thresholded_logits(threshold):
    # The volume is not square, so the predictor's square output is cropped to (6, 8).
    logits = _random_logits()
    shape = (5, 6, 8)
    seg = _logit_segmenter(logits, shape).predict(mask_threshold=threshold)

    segments = _logit_segmenter(logits, shape).propagate_prompts(return_logits=True)
    expected = np.zeros(shape, dtype="uint64")
    for frame, per_object in segments.items():
        for object_id, object_logits in per_object.items():
            expected[frame][object_logits[0, :6, :8] > threshold] = object_id

    np.testing.assert_array_equal(seg, expected)
    assert seg.any()


def test_early_stopping_uses_the_mask_threshold():
    # Logits of 1.0 on every frame: empty above a threshold of 1.0, so a patience of 2 stops on frame 1.
    segmenter = PromptableSegmentation3D.__new__(PromptableSegmentation3D)
    segmenter.predictor = TrackingPropagationPredictor([True] * 6)
    segmenter.inference_state = {}
    segmenter._clear_pushed_prompts()

    kept = segmenter._propagate_in_direction(reverse=False, early_stop_patience=2, mask_threshold=0.5)
    stopped = segmenter._propagate_in_direction(
        reverse=False, early_stop_patience=2, mask_threshold=1.0, return_logits=True
    )

    assert sorted(kept) == list(range(6))
    assert sorted(stopped) == [0, 1]


def test_add_prompt_set_pushes_a_box_and_its_points_in_one_call():
    segmenter = make_recording_segmenter()
    segmenter.add_prompt_set(
        frame_id=3, points=np.array([[10, 12], [20, 22]]), point_labels=np.array([1, 0]),
        box=np.array([4, 5, 12, 13]), object_id=2,
    )
    segmenter.add_prompt_set(frame_id=1, box=np.array([0, 0, 8, 8]), object_id=2)
    segmenter.add_prompt_set(frame_id=1, object_id=2)  # This prompt set is empty.

    # Each prompt set is one call, because each call runs the mask decoder. SAM2 gets the points in (x, y) order.
    common = {"obj_id": 2, "clear_old_points": True}
    assert segmenter.predictor.calls == [
        {"frame_idx": 3, "points": [[12, 10], [22, 20]], "labels": [1, 0], "box": [[5, 4, 13, 12]], **common},
        {"frame_idx": 1, "points": None, "labels": None, "box": [[0, 0, 8, 8]], **common},
    ]
    # The anchor and the replay read this bookkeeping.
    assert segmenter._anchor_per_object() == {2: 1}
    assert set(segmenter._pushed_boxes) == {(2, 3), (2, 1)}
    assert segmenter._pushed_points == {(2, 3): {(10, 12, 1), (20, 22, 0)}}


def test_add_prompt_set_replacement_updates_active_bookkeeping():
    segmenter = make_recording_segmenter()
    first_point = np.array([[4, 6]])
    segmenter.add_prompt_set(
        frame_id=3, points=first_point, point_labels=np.array([1]),
        box=np.array([1, 2, 10, 11]), object_id=2,
    )
    segmenter.add_prompt_set(
        frame_id=3, points=np.array([[14, 16]]), point_labels=np.array([1]),
        box=np.array([8, 9, 20, 21]), object_id=2, clear_old_points=True,
    )

    key = (2, 3)
    assert segmenter._pushed_points[key] == {(14, 16, 1)}
    assert segmenter._pushed_boxes[key] == {(8, 9, 20, 21)}

    # The first point was cleared in SAM2, so it must not be deduped when it is explicitly re-added.
    segmenter.add_point_prompts(frame_ids=3, points=first_point, point_labels=np.array([1]), object_id=2)
    assert len(segmenter.predictor.calls) == 3
    assert segmenter.predictor.calls[-1]["points"] == [[6.0, 4.0]]
    assert segmenter._pushed_points[key] == {(4, 6, 1), (14, 16, 1)}
    assert len(segmenter._prompt_history) == 3


def test_add_prompt_set_rejects_box_append_without_mutation():
    segmenter = make_recording_segmenter()

    with pytest.raises(ValueError, match="clear_old_points=True"):
        segmenter.add_prompt_set(
            frame_id=3, points=np.array([[4, 6]]), point_labels=np.array([1]),
            box=np.array([1, 2, 10, 11]), object_id=2, clear_old_points=False,
        )

    assert segmenter.predictor.calls == []
    assert segmenter._pushed_points == {}
    assert segmenter._pushed_boxes == {}
    assert segmenter._prompt_history == []


def test_multi_anchor_replay_uses_each_logical_call_once(monkeypatch):
    segmenter = make_recording_segmenter()
    segmenter.add_prompt_set(
        frame_id=1, points=np.array([[4, 6], [8, 10], [12, 14]]), point_labels=np.array([1, 0, 0]),
        box=np.array([1, 2, 20, 21]), object_id=1,
    )
    segmenter.add_prompt_set(
        frame_id=5, points=np.array([[12, 14], [16, 18]]), point_labels=np.array([1, 0]),
        box=np.array([3, 4, 22, 23]), object_id=2,
    )
    initial_calls = list(segmenter.predictor.calls)
    monkeypatch.setattr(segmenter, "_propagate_both_directions", lambda *args, **kwargs: {})

    segmenter.propagate_prompts()

    # Two initial calls, one replayed call for each object, and two calls that restore the combined state.
    assert segmenter.predictor.calls == initial_calls * 3
    assert len(segmenter._prompt_history) == 2
    assert segmenter.predictor.active_objects == {1, 2}


def test_mixed_replay_preserves_mask_exclusivity_and_final_active_state():
    segmenter = make_recording_segmenter()
    key = (2, 3)
    segmenter.add_prompt_set(
        frame_id=3, points=np.array([[4, 6]]), point_labels=np.array([1]),
        box=np.array([1, 2, 10, 11]), object_id=2,
    )
    mask = np.ones((32, 32), dtype=bool)
    segmenter.add_mask_prompts(frame_ids=3, masks=[mask], object_id=2, refine=False)
    assert key not in segmenter._pushed_points and key not in segmenter._pushed_boxes
    assert key in segmenter._pushed_masks

    segmenter.add_point_prompts(frame_ids=3, points=np.array([[14, 16]]), point_labels=np.array([0]), object_id=2)
    assert key not in segmenter._pushed_masks
    assert segmenter._pushed_points[key] == {(14, 16, 0)}

    snapshot = tuple(operation.copied() for operation in segmenter._prompt_history)
    segmenter.predictor.calls.clear()
    segmenter.predictor.mask_calls.clear()
    segmenter._replay_prompts(snapshot, {2})

    assert len(segmenter.predictor.calls) == 2
    assert len(segmenter.predictor.mask_calls) == 1
    assert key not in segmenter._pushed_masks
    assert segmenter._pushed_points[key] == {(14, 16, 0)}
    assert len(segmenter._prompt_history) == 3


def _replicated_segmenter(n_devices):
    """A propagation pool whose per-device states are just their worker index."""
    pool = ReplicatedPromptableSegmentation3D.__new__(ReplicatedPromptableSegmentation3D)
    pool._predictor_devices = [(None, torch.device("cpu"))] * n_devices
    pool._segmenters = {}
    pool._get_segmenter = lambda worker_id: pool._segmenters.setdefault(worker_id, f"state-{worker_id}")
    return pool


def test_replicated_propagation_gives_every_worker_its_own_state():
    # A pass conditions its own objects, so two passes must never share one video-predictor state.
    pool = _replicated_segmenter(3)
    barrier = threading.Barrier(3, timeout=30)
    seen = []

    def run(segmenter, job):
        barrier.wait()  # Only returns if all three workers really run at the same time.
        seen.append(segmenter)
        return job

    assert pool.map_passes([0, 1, 2], run) == [0, 1, 2]
    assert sorted(seen) == ["state-0", "state-1", "state-2"]


def test_replicated_propagation_keeps_the_job_order_and_builds_only_the_used_states():
    pool = _replicated_segmenter(2)
    jobs = list(range(6))
    assert pool.map_passes(jobs, lambda segmenter, job: job * 2) == [job * 2 for job in jobs]

    # One pass needs one state, so the other devices get no model replica.
    pool = _replicated_segmenter(4)
    assert pool.map_passes(["only"], lambda segmenter, job: (segmenter, job)) == [("state-0", "only")]
    assert list(pool._segmenters) == [0]
