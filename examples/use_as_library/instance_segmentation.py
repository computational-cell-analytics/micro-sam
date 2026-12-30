import os

import imageio.v3 as imageio

import napari

from micro_sam import util
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter
from micro_sam.sample_data import (
    fetch_hela_2d_example_data, fetch_nucleus_3d_example_data, fetch_wholeslide_example_data
)


DATA_CACHE = os.path.join(util.get_cache_directory(), "sample_data")

# The 'segmentation_mode' selects the engine for the automatic segmentation:
# - 'ais' (automatic instance segmentation) segments the decoder predictions with a watershed.
# - 'apg' (automatic prompt generation) prompts the model with points from the decoder predictions. It is slower.
# - 'amg' (automatic mask generation) prompts the model with a grid of points. It needs no decoder.


def cell_segmentation(model_type):
    """Segment HeLa cells with the automatic segmentation of micro-sam2."""
    image = imageio.imread(fetch_hela_2d_example_data(DATA_CACHE))

    # Step 1: Get the 'predictor' and 'segmenter' to run the automatic segmentation.
    predictor, segmenter = get_predictor_and_segmenter(
        model_type=model_type,  # The micro-sam2 model.
        checkpoint=None,  # Pass the path to your own finetuned model here.
        device=None,  # The device for the model. None selects the best available device.
        segmentation_mode="ais",  # The segmentation engine: 'ais', 'apg' or 'amg'.
    )

    # Step 2: Get the instance segmentation for the image.
    instances = automatic_instance_segmentation(
        predictor=predictor,  # The predictor of the micro-sam2 model.
        segmenter=segmenter,  # The segmenter, which computes the instance segmentation.
        input_path=image,  # The path to the image, or the image as an array.
        ndim=2,  # The number of spatial dimensions.
    )

    # Show the results.
    v = napari.Viewer()
    v.add_image(image)
    v.add_labels(instances)
    napari.run()


def cell_segmentation_with_tiling(model_type):
    """Segment the cells in a large image with tiling."""
    image = imageio.imread(fetch_wholeslide_example_data(DATA_CACHE))

    # Step 1: Get the 'predictor' and 'segmenter' to run the automatic segmentation with tiling.
    predictor, segmenter = get_predictor_and_segmenter(model_type=model_type, segmentation_mode="ais", is_tiled=True)

    # Step 2: Get the instance segmentation for the image.
    instances = automatic_instance_segmentation(
        predictor=predictor,
        segmenter=segmenter,
        input_path=image,
        ndim=2,
        tile_shape=(1024, 1024),  # The shape of the tiles.
        halo=(256, 256),  # The overlap between the tiles.
    )

    # Show the results.
    v = napari.Viewer()
    v.add_image(image)
    v.add_labels(instances)
    napari.run()


def segmentation_in_3d(model_type):
    """Segment nuclei in 3d."""
    image = imageio.imread(fetch_nucleus_3d_example_data(DATA_CACHE))

    # Step 1: Get the 'predictor' and 'segmenter' to run the automatic segmentation. APG needs 'ndim=3' for volumes.
    predictor, segmenter = get_predictor_and_segmenter(model_type=model_type, segmentation_mode="ais", ndim=3)

    # Step 2: Get the instance segmentation for the volume.
    instances = automatic_instance_segmentation(predictor=predictor, segmenter=segmenter, input_path=image, ndim=3)

    # Show the results.
    v = napari.Viewer()
    v.add_image(image)
    v.add_labels(instances)
    napari.run()


def main():
    # The micro-sam2 model for light microscopy.
    model_type = "hvit_t_cells"

    # cell_segmentation(model_type)
    # cell_segmentation_with_tiling(model_type)
    segmentation_in_3d(model_type)


if __name__ == "__main__":
    main()
