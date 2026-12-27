"""Run the model code of the demo on the example volumes, without the user interface."""

import os
import time
import argparse
import tempfile

import numpy as np
import imageio.v3 as imageio

from scipy.ndimage import distance_transform_edt

from segmentation import (
    EXAMPLES, load_example, load_model, render_slice, segment_automatic, segment_object, segment_slice, to_display
)


def timed(name, function, *args):
    start = time.time()
    result = function(*args)
    print(f"{name}: {time.time() - start:.1f} s")
    return result


def get_click(segmentation):
    """Simulate a click in the center of the largest object that the automatic segmentation found."""
    ids, sizes = np.unique(segmentation[segmentation > 0], return_counts=True)
    reference = segmentation == ids[np.argmax(sizes)]
    z = int(np.argmax(reference.sum(axis=(1, 2))))
    distances = distance_transform_edt(np.pad(reference[z], 1))[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(distances), distances.shape)
    return reference, (z, int(y), int(x), 1)


def compute_iou(mask, reference):
    return (mask & reference).sum() / max(1, (mask | reference).sum())


def run_example(name, model_type, output_folder):
    volume, default_model = load_example(name)
    model_type = model_type or default_model
    print(f"{name}: shape {volume.shape}, model {model_type}")

    timed("Load model", load_model, model_type)
    segmentation = timed("Automatic segmentation", segment_automatic, volume, model_type)
    print(f"Found {len(np.unique(segmentation)) - 1} objects")

    reference, click = get_click(segmentation)
    z = click[0]
    with tempfile.TemporaryDirectory() as folder:
        args = (volume, model_type, os.path.join(folder, "embeddings.zarr"))
        slice_mask = timed("First click, with the embeddings", segment_slice, *args, z, [click])
        timed("Next click", segment_slice, *args, z, [click])
        object_mask = timed("Propagation", segment_object, *args, [click])

    print(f"IoU of the slice with AIS: {compute_iou(slice_mask, reference[z]):.2f}")
    print(f"IoU of the volume with AIS: {compute_iou(object_mask, reference):.2f}")
    object_slices, reference_slices = (np.flatnonzero(m.any(axis=(1, 2))) for m in (object_mask, reference))
    print(f"Slices of the object: {object_slices.min()} to {object_slices.max()}")
    print(f"Slices of the object in AIS: {reference_slices.min()} to {reference_slices.max()}")

    display = to_display(volume)
    panels = [
        render_slice(display, z), render_slice(display, z, segmentation),
        render_slice(display, z, object_mask=object_mask, prompts=[click]),
    ]
    os.makedirs(output_folder, exist_ok=True)
    fname = name.split(" ")[0].lower()
    imageio.imwrite(os.path.join(output_folder, f"{fname}.png"), np.concatenate(panels, axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output_folder", required=True, help="The folder for the result images.")
    parser.add_argument("-m", "--model_type", help="The model for all examples. By default the model of the example.")
    parser.add_argument("-e", "--example", choices=list(EXAMPLES), help="The example. By default all of them.")
    args = parser.parse_args()
    for name in ([args.example] if args.example else EXAMPLES):
        run_example(name, args.model_type, args.output_folder)


if __name__ == "__main__":
    main()
