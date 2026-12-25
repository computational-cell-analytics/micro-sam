import os
import platform
import tempfile

import pytest
import numpy as np
import imageio.v3 as imageio
from skimage.data import binary_blobs

from micro_sam._test_util import DEFAULT_TEST_MODEL
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator.annotator_tracking import AnnotatorTracking, batch_tracking_annotator


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_batch_tracking_navigation(make_napari_viewer_proxy, wait_for_job):
    """Go forward and back in a tracking batch.

    Each item is a video. Each step saves the tracks of the current video.
    Then it loads the other video with its saved tracks and lineages.
    """
    videos = [np.stack(3 * [binary_blobs(256)]).astype("float32") for _ in range(2)]

    with tempfile.TemporaryDirectory() as tmpdir:
        output_folder = os.path.join(tmpdir, "tracking_results")
        viewer = make_napari_viewer_proxy()
        viewer = batch_tracking_annotator(
            videos, output_folder, model_type=DEFAULT_TEST_MODEL, viewer=viewer, return_viewer=True,
        )

        state = AnnotatorState()
        assert isinstance(state.annotator, AnnotatorTracking)
        assert "committed_objects" in viewer.layers
        assert "batch_next" in state.widgets
        assert "batch_previous" in state.widgets

        # Commit a fake tracking result with a division for the first video. Then go to the next video.
        tracks = np.zeros((3, 256, 256), dtype="uint32")
        tracks[0, :64, :64] = 1
        tracks[1:, :64, :32] = 2
        tracks[1:, :64, 32:64] = 3
        lineages = [{1: [2, 3], 2: [], 3: []}]
        viewer.layers["committed_objects"].data = tracks
        state.committed_lineages = lineages
        state.widgets["batch_next"]()
        wait_for_job()

        assert os.path.exists(os.path.join(output_folder, "tracks_00000.tif"))
        np.testing.assert_array_equal(imageio.imread(os.path.join(output_folder, "tracks_00000.tif")), tracks)

        # The second video starts without committed objects, lineages or tracks layer.
        assert viewer.layers["committed_objects"].data.sum() == 0
        assert state.committed_lineages == []
        assert "tracks" not in viewer.layers
        np.testing.assert_array_equal(viewer.layers["image"].data, videos[1])

        # Go back from the empty second video. The tool does not save it. It restores the first video.
        state.widgets["batch_previous"]()
        wait_for_job()
        assert not os.path.exists(os.path.join(output_folder, "tracks_00001.tif"))
        np.testing.assert_array_equal(viewer.layers["image"].data, videos[0])
        np.testing.assert_array_equal(viewer.layers["committed_objects"].data, tracks)
        assert state.committed_lineages == lineages
        assert "tracks" in viewer.layers

        viewer.close()
