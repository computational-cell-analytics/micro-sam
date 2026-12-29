"""Run the model code of the demo on the examples, without the user interface."""

import os
import time
import argparse
import tempfile

import numpy as np
import imageio.v3 as imageio

from scipy.ndimage import distance_transform_edt

from segmentation import (
    EXAMPLES, TIMESERIES, classify_objects, classify_pixels, compute_embeddings, get_object_features,
    get_pixel_features, load_example, load_example_segmentation, load_model, render_object_classes,
    render_pixel_classes, render_slice, segment_automatic, segment_objects, segment_slice, to_display,
    track_automatic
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


def get_box(mask):
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())


def run_segmentation(volume, model_type, display, folder):
    """Compare the prompts for one object with AIS. Returns the images and the slice to show."""
    args = (volume, model_type, os.path.join(folder, "embeddings.zarr"))
    segmentation = timed("Automatic segmentation", segment_automatic, *args)
    print(f"Found {len(np.unique(segmentation)) - 1} objects")
    reference, click = get_click(segmentation)
    z = click[0]
    timed("Embeddings", compute_embeddings, *args)
    boxes = {z: get_box(reference[z])}

    images = [render_slice(display, z, segmentation)]
    for name, prompts in {"click": ([click], {}), "box": ([], boxes), "click and box": ([click], boxes)}.items():
        slice_mask = timed(f"Slice with a {name}", segment_slice, *args, z, *prompts)
        # The mask of an image is already complete.
        is_image = len(volume) == 1
        if is_image:
            object_mask = slice_mask[None]
        else:
            object_mask = timed(f"Volume with a {name}", segment_objects, *args, [prompts]) > 0
        slice_iou, volume_iou = compute_iou(slice_mask, reference[z]), compute_iou(object_mask, reference)
        print(f"IoU with AIS: slice {slice_iou:.2f}, volume {volume_iou:.2f}")
        empty = np.zeros_like(segmentation)
        images.append(render_slice(display, z, empty, object_mask, prompts[0], prompts[1].values()))
    return images, segmentation, z


def run_classification(volume, model_type, display, folder, segmentation, z):
    """Classify pixels as object or background, and objects by their size. Returns the images."""
    args = (volume, model_type, os.path.join(folder, "embeddings.zarr"))
    foreground, annotations = segmentation > 0, np.zeros(volume.shape, dtype="uint8")
    annotations[z, ::16] = np.where(foreground[z, ::16], 1, 2)
    feature_path = os.path.join(folder, "features.npy")
    grid_shape = timed("Pixel features", get_pixel_features, *args, feature_path)
    pixels = timed("Pixel classification", classify_pixels, feature_path, grid_shape, annotations)
    print(f"IoU of the pixel classification with the example segmentation: {compute_iou(pixels == 1, foreground):.2f}")

    ids, sizes = np.unique(segmentation[foreground], return_counts=True)
    order = ids[np.argsort(sizes)]
    object_classes = {int(order[0]): 1, int(order[-1]): 2}
    object_ids, features = timed("Object features", get_object_features, *args, segmentation)
    objects = timed("Object classification", classify_objects, segmentation, object_ids, features, object_classes)
    return [
        render_pixel_classes(display, z, pixels, annotations),
        render_object_classes(display, z, segmentation, objects, object_classes),
    ]


def run_tracking(timeseries, model_type, display, folder):
    """Compare the interactive tracking of one cell with the automatic tracking. Returns the images."""
    tracks, lineages = timed("Automatic tracking", track_automatic, timeseries, model_type)
    print(f"Found {len(np.unique(tracks)) - 1} tracks, {sum(any(x.values()) for x in lineages)} with divisions")
    reference, _ = get_click(np.where(np.isin(tracks, tracks[0]), tracks, 0))
    boxes, last = {0: get_box(reference[0])}, len(timeseries) - 1
    embedding_path = os.path.join(folder, "embeddings.zarr")
    track = timed("Track with a box", segment_objects, timeseries, model_type, embedding_path, [([], boxes)], True)
    print(f"IoU with the automatic track: {compute_iou(track, reference):.2f}")
    images = [render_slice(display, t, tracks) for t in (0, last)]
    empty = np.zeros_like(tracks)
    return images + [render_slice(display, t, empty, track, (), [boxes[t]] if t in boxes else []) for t in (0, last)]


def run_example(name, model_type, output_folder):
    data, default_model = load_example(name)
    model_type = model_type or default_model
    print(f"{name}: shape {data.shape}, model {model_type}")

    timed("Load model", load_model, model_type)
    display = to_display(data)
    with tempfile.TemporaryDirectory() as folder:
        if name in TIMESERIES:
            images = run_tracking(data, model_type, display, folder)
        else:
            segmentation = load_example_segmentation(name)
            print(f"The segmentation of the example has {len(np.unique(segmentation)) - 1} objects")
            assert segmentation.shape == data.shape
            images, _, z = run_segmentation(data, model_type, display, folder)
            images += run_classification(data, model_type, display, folder, segmentation, z)

    os.makedirs(output_folder, exist_ok=True)
    fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    imageio.imwrite(os.path.join(output_folder, f"{fname}.png"), np.concatenate(images, axis=1))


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
