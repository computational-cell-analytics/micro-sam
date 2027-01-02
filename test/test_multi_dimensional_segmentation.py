import unittest
from unittest import mock

import pytest
import numpy as np
import imageio.v3 as imageio
from skimage.data import binary_blobs

from bioimage_cpp.segmentation import label

pytestmark = pytest.mark.v1  # SAM1 test module, runs in the 'v1' CI suite.

try:
    from trackastra.model import Trackastra
except ImportError:
    Trackastra = None


class TestMultiDimensionalSegmentation(unittest.TestCase):

    def test_min_z_extent_without_overlaps(self):
        from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d

        seg = np.zeros((2, 8, 8), dtype="uint32")
        seg[0, :3, :3], seg[1, 4:, 4:] = 1, 2
        updates = []
        result = merge_instance_segmentation_3d(
            seg, min_z_extent=2, verbose=False, pbar_init=lambda *_: None, pbar_update=updates.append,
        )
        self.assertFalse(result.any())
        self.assertEqual(updates, [1])
        self.assertEqual(seg.max(), 2)
        np.testing.assert_array_equal(merge_instance_segmentation_3d(seg, min_z_extent=1, verbose=False), seg)

    def test_merge_instance_segmentation_3d(self):
        from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d

        n_slices = 5
        data = np.stack(n_slices * binary_blobs(512))
        seg = label(data)

        stacked_seg = []
        offset = 0
        for _ in range(n_slices):
            stack_seg = seg.copy()
            stack_seg[stack_seg != 0] += offset
            offset = stack_seg.max()
            stacked_seg.append(stack_seg)
        stacked_seg = np.stack(stacked_seg)

        merged_seg = merge_instance_segmentation_3d(stacked_seg)

        # Make sure that we don't have any new objects in z + 1.
        # Every object should be merged, since we have full overlap due to stacking.
        ids0 = np.unique(merged_seg[0])
        for z in range(1, n_slices):
            self.assertTrue(np.array_equal(ids0, np.unique(merged_seg[z])))

    def test_merge_instance_segmentation_3d_with_closing(self):
        from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d

        n_slices = 5
        data = np.stack(n_slices * binary_blobs(512))
        seg = label(data)

        stacked_seg = []
        offset = 0
        for z in range(n_slices):
            # Leave the middle slice blank, so that we can check that it
            # gets merged via closing.
            if z == 2:
                stack_seg = np.zeros_like(seg)
            else:
                stack_seg = seg.copy()
                stack_seg[stack_seg != 0] += offset
                offset = stack_seg.max()
            stacked_seg.append(stack_seg)
        stacked_seg = np.stack(stacked_seg)

        merged_seg = merge_instance_segmentation_3d(stacked_seg, gap_closing=1)

        # Make sure that we don't have any new objects in z + 1.
        # Every object should be merged, since we have full overlap due to stacking.
        ids0 = np.unique(merged_seg[0])
        for z in range(1, n_slices):
            self.assertTrue(np.array_equal(ids0, np.unique(merged_seg[z])))

    def test_merge_instance_segmentation_3d_with_closing_keeps_touching_objects(self):
        from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d

        # Two objects touch each other. The closing must fill their gaps without merging them.
        n_slices = 8
        expected = np.zeros((n_slices, 32, 32), dtype="uint32")
        expected[:, 4:20, 2:14] = 1
        expected[:, 4:20, 14:26] = 2

        for name, missing in (
            ("one object", {2: [4]}),
            ("one object in two slices", {2: [3, 4]}),
            ("both objects in the same slice", {1: [4], 2: [4]}),
            ("both objects in different slices", {1: [3], 2: [4]}),
        ):
            for gap_closing in (1, 2):
                with self.subTest(missing=name, gap_closing=gap_closing):
                    seg = np.zeros_like(expected)
                    seg_id = 1
                    for z in range(n_slices):
                        for object_id in (1, 2):
                            if z not in missing.get(object_id, []):
                                seg[z][expected[z] == object_id] = seg_id
                                seg_id += 1

                    merged_seg = merge_instance_segmentation_3d(seg, gap_closing=gap_closing, verbose=False)

                    ids = [np.unique(merged_seg[expected == object_id]).tolist() for object_id in (0, 1, 2)]
                    self.assertEqual(ids[0], [0])
                    self.assertEqual([len(object_ids) for object_ids in ids], [1, 1, 1])
                    self.assertEqual(len(np.unique(merged_seg)), 3)

    def test_merge_instance_segmentation_3d_with_closing_and_empty_outer_slice(self):
        from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d

        # An empty slice among the first or last 'gap_closing' slices must not lead to reused ids.
        for name, slices_b in (("first", range(2, 6)), ("last", range(7, 8))):
            with self.subTest(empty_slice=name):
                seg = np.zeros((8, 64, 64), dtype="uint32")
                seg[0, 5:15, 5:15] = 1
                for seg_id, z in enumerate(slices_b, 2):
                    seg[z, 40:50, 40:50] = seg_id

                merged_seg = merge_instance_segmentation_3d(seg, gap_closing=2, verbose=False)

                ids_a, ids_b = np.unique(merged_seg[seg == 1]), np.unique(merged_seg[seg > 1])
                self.assertEqual(len(ids_a), 1)
                self.assertEqual(len(ids_b), 1)
                self.assertNotIn(0, (ids_a[0], ids_b[0]))
                self.assertNotEqual(ids_a[0], ids_b[0])

    def test_merge_instance_segmentation_3d_without_background(self):
        from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d

        # No slice has label 0. The object with the smallest id of a slice must be merged like the other object.
        n_slices = 4
        seg = np.zeros((n_slices, 32, 32), dtype="uint32")
        for z in range(n_slices):
            seg[z, :, :16] = 2 * z + 1
            seg[z, :, 16:] = 2 * z + 2

        merged_seg = merge_instance_segmentation_3d(seg, verbose=False)

        self.assertEqual(len(np.unique(merged_seg[:, :, :16])), 1)
        self.assertEqual(len(np.unique(merged_seg[:, :, 16:])), 1)
        self.assertEqual(len(np.unique(merged_seg)), 2)

    @unittest.skipIf(Trackastra is None, "Requires trackastra")
    def test_track_across_frames(self):
        from micro_sam.v1.multi_dimensional_segmentation import track_across_frames, get_napari_track_data

        n_slices = 5
        data = binary_blobs(512).astype("uint8")
        seg = label(data)

        stacked_data, stacked_seg = [], []
        offset = 0
        for _ in range(n_slices):
            stack_seg = seg.copy()
            stack_seg[stack_seg != 0] += offset
            offset = stack_seg.max()
            stacked_data.append(data)
            stacked_seg.append(stack_seg)

        stacked_data = np.stack(stacked_data)
        stacked_seg = np.stack(stacked_seg)

        tracks, lineages = track_across_frames(stacked_data, stacked_seg)

        self.assertEqual(tracks.shape, stacked_seg.shape)
        track_ids = set(np.unique(tracks)) - {0}
        lineage_roots = set([next(iter(lin.keys())) for lin in lineages])
        self.assertEqual(track_ids, lineage_roots)

        get_napari_track_data(tracks, lineages)

    def test_extract_tracks_and_lineages_orientation(self):
        # A division where the mother (track 1) appears in frames 0 and 1 and divides into
        # daughters (tracks 2 and 3) in frame 2. The lineage must be oriented by time, i.e. the
        # temporally earliest track is the parent, regardless of the (undirected) parent graph order.
        from micro_sam.v1.multi_dimensional_segmentation import _extract_tracks_and_lineages

        # track_data columns: track_id, timepoint, y, x.
        track_data = np.array([[1, 0, 2, 2], [1, 1, 2, 2], [2, 2, 1, 4], [3, 2, 4, 4]], dtype="float64")

        seg = np.zeros((3, 8, 8), dtype="uint16")
        seg[0, 2, 2] = 1
        seg[1, 2, 2] = 1
        seg[2, 1, 4] = 2
        seg[2, 4, 4] = 3

        # The napari parent graph maps children to their parent.
        parent_graph = {2: 1, 3: 1}

        _, lineages = _extract_tracks_and_lineages(seg, [1, 1, 2, 3], track_data, parent_graph)

        division = [lineage for lineage in lineages if any(children for children in lineage.values())]
        self.assertEqual(len(division), 1)
        self.assertEqual(sorted(division[0][1]), [2, 3])

    def _track_with_links(self, seg, links, **kwargs):
        """Track the segmentation with the given links between object ids instead of the trackastra model."""
        import networkx as nx
        from skimage.measure import regionprops
        from micro_sam.v1.multi_dimensional_segmentation import track_across_frames

        graph = nx.DiGraph()
        for t, frame in enumerate(seg):
            for prop in regionprops(frame):
                graph.add_node(int(prop.label), label=int(prop.label), time=t, coords=prop.centroid)
        graph.add_edges_from(links)

        with mock.patch("micro_sam.v1.multi_dimensional_segmentation.Trackastra") as model:
            model.from_pretrained.return_value.track.return_value = (graph, None)
            return track_across_frames(np.zeros(seg.shape), seg, verbose=False, **kwargs)

    @unittest.skipIf(Trackastra is None, "Requires trackastra")
    def test_track_concave_objects(self):
        # The centroid of the ring (ids 1 and 3) is in the object that it encloses (ids 2 and 4).
        # The centroid of the L-shaped object (ids 5 and 6) is in the background.
        ring = np.zeros((32, 32), dtype="bool")
        ring[2:15, 2:15] = True
        ring[4:13, 4:13] = False
        corner = np.zeros((32, 32), dtype="bool")
        corner[18:30, 18:20] = True
        corner[28:30, 18:30] = True

        seg = np.zeros((2, 32, 32), dtype="uint32")
        for frame, (ring_id, inner_id, corner_id) in zip(seg, [(1, 2, 5), (3, 4, 6)]):
            frame[ring] = ring_id
            frame[7:10, 7:10] = inner_id
            frame[corner] = corner_id

        tracks, lineages = self._track_with_links(seg, [(1, 3), (2, 4), (5, 6)])

        track_ids = []
        for mask in (ring, seg[0] == 2, corner):
            ids = np.unique(tracks[:, mask])
            self.assertEqual(len(ids), 1)
            track_ids.append(int(ids[0]))
        self.assertEqual(sorted(track_ids), [1, 2, 3])
        self.assertTrue((tracks[seg == 0] == 0).all())
        self.assertEqual(len(lineages), 3)

    def _check_stored_tracks(self, seg, links, expected_rows, expected_lineages):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            tracks, lineages = self._track_with_links(seg, links, min_time_extent=3, output_folder=folder)
            with open(os.path.join(folder, "man_track.txt")) as f:
                rows = [[int(value) for value in line.split()] for line in f]
            stored = np.stack([imageio.imread(os.path.join(folder, f"man_track{t:04d}.tif")) for t in range(len(seg))])

        self.assertEqual(rows, expected_rows)
        self.assertEqual(lineages, expected_lineages)
        np.testing.assert_array_equal(stored, tracks)

    @unittest.skipIf(Trackastra is None, "Requires trackastra")
    def test_empty_tracking_result_is_stored(self):
        with self.assertWarnsRegex(UserWarning, "Tracking result is empty"):
            self._check_stored_tracks(np.zeros((3, 8, 8), dtype="uint32"), [], [], [])

    @unittest.skipIf(Trackastra is None, "Requires trackastra")
    def test_min_time_extent_applies_to_stored_tracks(self):
        # The first object is only present in the first two frames, so the remaining track has the id 2.
        links = [(1, 3), (2, 4), (4, 5)]
        for spatial_shape in [(16, 16), (4, 16, 16)]:
            with self.subTest(spatial_shape=spatial_shape):
                seg = np.zeros((3, *spatial_shape), dtype="uint32")
                for t, seg_id in enumerate([1, 3]):
                    seg[t, ..., 2:6, 2:6] = seg_id
                for t, seg_id in enumerate([2, 4, 5]):
                    seg[t, ..., 10:14, 10:14] = seg_id
                self._check_stored_tracks(seg, links, [[2, 0, 2, 0]], [{2: []}])

    @unittest.skipIf(Trackastra is None, "Requires trackastra")
    def test_min_time_extent_keeps_stored_division(self):
        # The mother divides after three frames and one of the daughters is only present in a single frame.
        seg = np.zeros((6, 24, 24), dtype="uint32")
        for t in range(3):
            seg[t, 10:14, 10:14] = t + 1
        for t in range(3, 6):
            seg[t, 4:8, 10:14] = t + 1
        seg[3, 16:20, 10:14] = 7

        links = [(1, 2), (2, 3), (3, 4), (3, 7), (4, 5), (5, 6)]
        self._check_stored_tracks(seg, links, [[1, 0, 2, 0], [2, 3, 5, 1]], [{1: [2], 2: []}])

    def test_track_data_with_erased_tracks(self):
        import os
        import tempfile

        from napari.layers import Tracks
        from micro_sam.v1.multi_dimensional_segmentation import export_tracking_result_to_ctc, get_napari_track_data

        # Track 1 divides into 2 and 3. The user erased daughter 3 and mother 4 of the division into 5 and 6.
        seg = np.zeros((3, 8, 8), dtype="uint16")
        seg[0, 2, 2] = 1
        seg[1, 2, 2] = 1
        seg[2, 1, 4] = 2
        seg[2, 6, 6] = 5
        lineages = [{1: [2, 3], 2: [], 3: []}, {4: [5, 6], 5: [], 6: []}]

        track_data, parent_graph = get_napari_track_data(seg, lineages)
        self.assertEqual(parent_graph, {2: [1]})
        Tracks(track_data, graph=parent_graph)

        with tempfile.TemporaryDirectory() as tmp_dir:
            export_tracking_result_to_ctc(seg, lineages, tmp_dir)
            with open(os.path.join(tmp_dir, "TRA", "man_track.txt")) as f:
                rows = [line.split() for line in f.read().splitlines()]
        self.assertEqual(rows, [["1", "0", "1", "0"], ["2", "2", "2", "1"], ["5", "2", "2", "0"]])


def test_shorter_ctc_export_removes_only_stale_frames(tmp_path):
    from micro_sam.v1.multi_dimensional_segmentation import export_tracking_result_to_ctc

    seg = np.ones((3, 8, 8), dtype="uint32")
    export_tracking_result_to_ctc(seg, [{1: []}], tmp_path)
    prefixes = [tmp_path / "TRA" / "man_track", tmp_path / "SEG" / "man_seg"]
    for prefix in prefixes:
        prefix.with_name(prefix.name + "_notes.tif").touch()
    export_tracking_result_to_ctc(seg[:2], [{1: []}], tmp_path)
    for prefix in prefixes:
        assert sorted(p.name for p in prefix.parent.glob("*.tif")) == [
            f"{prefix.name}0000.tif", f"{prefix.name}0001.tif", f"{prefix.name}_notes.tif",
        ]


if __name__ == "__main__":
    unittest.main()
