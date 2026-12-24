"""Check that a remote ome-zarr file loads and runs through the automatic segmentation.

The check uses a low resolution of the data, so the segmentation is not expected to be good.
It needs the optional packages fsspec and aiohttp (http) or s3fs (s3).
"""

import argparse
import time

import numpy as np

from micro_sam.util import load_image_data
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

URL = "https://cba.buckets.embl.de/i2k-2020/platy-raw.ome.zarr"
KEY = "s9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", default=URL, help="The URL of the remote ome-zarr file.")
    parser.add_argument("-k", "--key", default=KEY, help="The key of the scale level to segment.")
    parser.add_argument(
        "-o", "--output", default="remote_segmentation.ome.zarr", help="The local path to store the segmentation."
    )
    parser.add_argument("--view", action="store_true", help="Show the image and the segmentation in napari.")
    args = parser.parse_args()

    start = time.time()
    image = load_image_data(args.input, key=args.key)
    print(f"Loaded '{args.key}' from '{args.input}' in {time.time() - start:.1f} s:", image.shape, image.dtype)

    predictor, segmenter = get_predictor_and_segmenter()
    start = time.time()
    segmentation = automatic_instance_segmentation(
        predictor, segmenter, input_path=args.input, key=args.key, output_path=args.output,
        ndim=image.ndim, overwrite=True,
    )
    print(f"Segmented the data in {time.time() - start:.1f} s:", len(np.unique(segmentation)) - 1, "objects")

    stored = load_image_data(args.output)
    assert stored.shape == image.shape, f"{stored.shape} != {image.shape}"
    np.testing.assert_array_equal(stored, segmentation)
    print(f"The segmentation is stored in '{args.output}'.")

    if args.view:
        import napari

        viewer = napari.Viewer()
        viewer.add_image(image)
        viewer.add_labels(segmentation)
        napari.run()


if __name__ == "__main__":
    main()
