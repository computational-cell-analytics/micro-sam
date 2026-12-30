import os

import imageio.v3 as imageio
from skimage.data import cells3d

from micro_sam.util import get_cache_directory
from micro_sam.sam_annotator.pixel_classifier import pixel_classifier
from micro_sam.sample_data import fetch_livecell_example_data, fetch_wholeslide_example_data, fetch_3d_example_data


DATA_CACHE = os.path.join(get_cache_directory(), "sample_data")
EMBEDDING_CACHE = os.path.join(get_cache_directory(), "embeddings")
os.makedirs(EMBEDDING_CACHE, exist_ok=True)


def livecell_pixel_classifier():
    example_data = fetch_livecell_example_data(DATA_CACHE)
    image = imageio.imread(example_data)

    embedding_path = os.path.join(EMBEDDING_CACHE, "embeddings-livecell-hvit_t_cells.zarr")
    model_type = "hvit_t_cells"

    pixel_classifier(image, embedding_path=embedding_path, model_type=model_type)


def wholeslide_pixel_classifier():
    example_data = fetch_wholeslide_example_data(DATA_CACHE)
    image = imageio.imread(example_data)

    embedding_path = os.path.join(EMBEDDING_CACHE, "whole-slide-embeddings-hvit_t_cells.zarr")
    model_type = "hvit_t_cells"

    pixel_classifier(
        image, embedding_path=embedding_path, model_type=model_type,
        tile_shape=(1024, 1024), halo=(256, 256),
    )


def lucchi_pixel_classifier():
    raw = imageio.imread(fetch_3d_example_data(DATA_CACHE))

    embedding_path = os.path.join(EMBEDDING_CACHE, "embeddings-lucchi-hvit_s_em_mito.zarr")
    model_type = "hvit_s_em_mito"

    pixel_classifier(raw, embedding_path=embedding_path, model_type=model_type)


def tiled_3d_pixel_classifier():

    data = cells3d()[30:34, 1]
    embedding_path = os.path.join(EMBEDDING_CACHE, "embeddings-cells3d-tiled-hvit_t_cells.zarr")
    model_type = "hvit_t_cells"

    pixel_classifier(data, embedding_path=embedding_path, model_type=model_type, tile_shape=(128, 128), halo=(32, 32))


def dino_pixel_classifier():
    example_data = fetch_livecell_example_data(DATA_CACHE)
    image = imageio.imread(example_data)

    # The DINOv2 weights download automatically. For DINOv3 ('vit_*_dinov3'), accept the license on HuggingFace.
    # Then log in with 'huggingface-cli login' or set the 'HF_TOKEN' variable.
    pixel_classifier(image, model_type="vit_b_dinov2")


def sam3_pixel_classifier():
    example_data = fetch_livecell_example_data(DATA_CACHE)
    image = imageio.imread(example_data)

    # Accept the license of SAM3 on HuggingFace (facebook/sam3) before you run this function.
    # Then log in with 'huggingface-cli login' or set the 'HF_TOKEN' variable.
    embedding_path = os.path.join(EMBEDDING_CACHE, "embeddings-livecell-vit_sam3.zarr")
    pixel_classifier(image, embedding_path=embedding_path, model_type="vit_sam3")


def sam3_lucchi_pixel_classifier():
    raw = imageio.imread(fetch_3d_example_data(DATA_CACHE))

    # SAM3 is slow on the CPU, so we use only one slice of the volume.
    embedding_path = os.path.join(EMBEDDING_CACHE, "embeddings-lucchi-slice-vit_sam3.zarr")
    pixel_classifier(raw[raw.shape[0] // 2], embedding_path=embedding_path, model_type="vit_sam3")


def main():
    livecell_pixel_classifier()
    # wholeslide_pixel_classifier()
    # lucchi_pixel_classifier()
    # tiled_3d_pixel_classifier()
    # dino_pixel_classifier()


if __name__ == "__main__":
    main()
