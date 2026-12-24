from types import SimpleNamespace

import numpy as np

from micro_sam.models.vfm import precompute_vfm_embeddings


def test_vfm_cache_checks_checkpoint(tmp_path):
    image = np.zeros((16, 16), dtype="uint8")
    cache = tmp_path / "embeddings.zarr"
    encoder = SimpleNamespace(model_type="vit_b_dinov3", patch_size=16, embed_dim=1)
    encoder.checkpoint_path = str(tmp_path / "weights-a")
    encoder.encode = lambda image: (np.ones((1, 1, 1), dtype="float32"), image.shape)
    first = precompute_vfm_embeddings(encoder, image, save_path=cache, verbose=False)
    assert first["features"].item() == 1

    encoder.checkpoint_path = str(tmp_path / "weights-b")
    encoder.encode = lambda image: (np.full((1, 1, 1), 2, dtype="float32"), image.shape)
    second = precompute_vfm_embeddings(encoder, image, save_path=cache, verbose=False)
    assert second["features"].item() == 2
