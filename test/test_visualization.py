import platform

import pytest
import numpy as np

from micro_sam.visualization import compute_feature_pca
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.sam_annotator._widgets import EmbeddingWidget

IMAGE_SHAPE = (48, 64)


def _two_region_embeddings(n_slices=None):
    # The left half of the content differs from the right half. The bottom quarter is the square padding.
    features = np.zeros((1, 8, 16, 16), dtype="float32")
    features[:, :4, :12, :8] = 1.0
    features[:, 4:, :12, 8:] = 1.0
    if n_slices is not None:
        features = np.concatenate(n_slices * [features])
    return {"features": features, "high_res_feats": [], "input_size": 1024, "original_size": IMAGE_SHAPE}


@pytest.mark.parametrize("n_slices", [None, 3])
def test_compute_feature_pca(n_slices):
    image_shape = IMAGE_SHAPE if n_slices is None else (n_slices,) + IMAGE_SHAPE
    pca = compute_feature_pca(_two_region_embeddings(n_slices), image_shape, verbose=False)

    # The grid keeps the image aspect ratio, the values are in [0, 1] and the two halves differ.
    assert pca.shape[-1] == 3 and pca.ndim == len(image_shape) + 1
    assert np.isclose(pca.shape[-3] / pca.shape[-2], IMAGE_SHAPE[0] / IMAGE_SHAPE[1], atol=0.05)
    assert pca.min() >= 0 and pca.max() <= 1
    plane = pca if n_slices is None else pca[0]
    width = plane.shape[1]
    left, right = plane[:, :width // 4].mean(axis=(0, 1)), plane[:, -width // 4:].mean(axis=(0, 1))
    assert np.abs(left - right).max() > 0.5


def test_compute_feature_pca_raw_projections():
    # Without 'as_rgb' the projections are the centered PCA components, not scaled to [0, 1].
    pca = compute_feature_pca(_two_region_embeddings(), IMAGE_SHAPE, n_components=2, as_rgb=False, verbose=False)
    assert pca.shape[-1] == 2
    assert pca.min() < 0 and np.isclose(pca[..., 0].mean(), 0, atol=1e-4)


@pytest.mark.gui
@pytest.mark.skipif(platform.system() in ("Windows",), reason="Gui test is not working on windows.")
def test_embedding_widget_shows_feature_pca(make_napari_viewer_proxy):
    viewer = make_napari_viewer_proxy()
    viewer.add_image(np.zeros(IMAGE_SHAPE, dtype="uint8"), name="image")
    viewer.add_labels(np.zeros(IMAGE_SHAPE, dtype="uint32"), name="annotations")
    widget = EmbeddingWidget()

    state = AnnotatorState()
    state.image_embeddings = _two_region_embeddings()
    state.image_shape = IMAGE_SHAPE
    state.image_name = "image"
    widget.feature_pca_button.click()

    # The RGB layer covers the image extent, sits directly above the image and keeps the active layer.
    layer = viewer.layers["features"]
    assert layer.rgb and layer.data.ndim == 3
    low, high = layer.extent.world[0] - layer.scale / 2, layer.extent.world[1] + layer.scale / 2
    assert np.allclose(low, -0.5) and np.allclose(high, np.array(IMAGE_SHAPE) - 0.5)
    assert viewer.layers.selection.active.name == "annotations"
    assert [layer.name for layer in viewer.layers] == ["image", "features", "annotations"]

    # A second click replaces the layer.
    widget.feature_pca_button.click()
    assert [layer.name for layer in viewer.layers] == ["image", "features", "annotations"]
    state.reset_state()
    viewer.close()
