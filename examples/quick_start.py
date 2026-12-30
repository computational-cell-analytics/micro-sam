"""Run a quick start to automatic instance segmentation with the micro-sam2 models.

You can install `micro_sam` in a conda environment with `conda install -c conda-forge micro_sam`.
"""

from skimage.data import cells3d

import napari

from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter


def quick_start():
    """Segment an example image and show the result in napari."""
    # Load an example image from the 'scikit-image' library.
    image = cells3d()[30, 0]

    # Load the micro-sam2 model for light microscopy and its decoder for automatic segmentation.
    predictor, segmenter = get_predictor_and_segmenter(model_type="hvit_t_cells")

    # Run the automatic instance segmentation (AIS) on the image.
    instances = automatic_instance_segmentation(predictor=predictor, segmenter=segmenter, input_path=image)

    # Show the image and the instance segmentation.
    v = napari.Viewer()
    v.add_image(image, name="Image")
    v.add_labels(instances, name="Prediction")
    napari.run()


def main():
    quick_start()


if __name__ == "__main__":
    main()
