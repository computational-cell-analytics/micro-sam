"""Make the moving previews for the landing page from results of the web app.

Each preview is one image with all frames side by side. The page shows one frame after the other.
"""

import os
import argparse
import tempfile

import numpy as np
import imageio.v3 as imageio

from PIL import Image, ImageDraw
from scipy.ndimage import center_of_mass

import segmentation as seg

FRAME_SHAPE = (225, 400)

# The tracks merge some cells before this frame. A cell divides two frames after it.
FIRST_TRACKING_FRAME = 9


def to_frame(image, crop):
    """Crop the image and resize it to the shape of a preview frame."""
    return Image.fromarray(image[crop]).resize(FRAME_SHAPE[::-1], Image.Resampling.LANCZOS)


def write_preview(frames, output_folder, name):
    strip = np.concatenate([np.asarray(frame) for frame in frames], axis=1)
    path = os.path.join(output_folder, f"{name}.webp")
    imageio.imwrite(path, strip, quality=65, method=6)
    print(f"{name}: {len(frames)} frames, {os.path.getsize(path) / 1000:.0f} KB")


def make_segmentation_preview(output_folder):
    """Move through the slices of the segmented nuclei."""
    volume, _ = seg.load_example("Nuclei (Fluorescence)")
    with tempfile.TemporaryDirectory() as folder:
        segmentation = seg.segment_automatic(volume, "hvit_t_cells", os.path.join(folder, "embeddings.zarr"))
    display, crop = seg.to_display(volume), np.s_[0:288, :]
    write_preview(
        [to_frame(seg.render_slice(display, z, segmentation), crop) for z in range(len(volume))],
        output_folder, "segmentation"
    )


def make_tracking_preview(output_folder):
    """Show the tracks over time, with a short line for the last positions of each cell."""
    timeseries, model_type = seg.load_example("HeLa Cells (DIC)")
    tracks, _ = seg.track_automatic(timeseries, model_type)
    display, crop = seg.to_display(timeseries), np.s_[224:512, :]
    positions, frames = {}, []
    for t, labels in enumerate(tracks):
        image = Image.fromarray(seg.render_slice(display, t, tracks))
        draw = ImageDraw.Draw(image)
        for track_id in np.unique(labels[labels > 0]):
            y, x = center_of_mass(labels == track_id)
            positions.setdefault(track_id, []).append((x, y))
            if len(positions[track_id]) > 1:
                draw.line(positions[track_id][-5:], fill=(255, 255, 255), width=3, joint="curve")
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 255, 255))
        frames.append(to_frame(np.asarray(image), crop))
    write_preview(frames[FIRST_TRACKING_FRAME:], output_folder, "tracking")


def make_classification_preview(output_folder):
    """Mark some cells one after the other, then show the predicted classes of all cells."""
    image, model_type = seg.load_example("Cells (Phase Contrast)")
    segmentation = seg.load_example_segmentation("Cells (Phase Contrast)")
    display, crop = seg.to_display(image), np.s_[60:456, :]

    # Mark small and large cells that are fully visible in the preview.
    ids, sizes = np.unique(segmentation[0][crop], return_counts=True)
    full_sizes = np.bincount(segmentation.ravel())
    ids = [int(i) for i, size in zip(ids, sizes) if i > 0 and size == full_sizes[i]]
    ids = sorted(ids, key=lambda i: full_sizes[i])
    marked = [(ids[-1], 1), (ids[5], 2), (ids[-3], 1), (ids[10], 2), (ids[-5], 1), (ids[15], 2)]

    states = [({}, None)] * 2 + [(dict(marked[:n]), None) for n in range(1, len(marked) + 1)]
    with tempfile.TemporaryDirectory() as folder:
        args = (image, model_type, os.path.join(folder, "embeddings.zarr"))
        seg.compute_embeddings(*args)
        object_ids, features = seg.get_object_features(*args, segmentation)
    prediction = seg.classify_objects(segmentation, object_ids, features, dict(marked))
    states += [(dict(marked), prediction)] * 6
    write_preview(
        [to_frame(seg.render_object_classes(display, 0, segmentation, p, c), crop) for c, p in states],
        output_folder, "classification"
    )


def main():
    previews = {
        "segmentation": make_segmentation_preview, "tracking": make_tracking_preview,
        "classification": make_classification_preview
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output_folder", required=True, help="The folder for the previews.")
    parser.add_argument("-n", "--name", choices=list(previews), help="The preview. By default all of them.")
    args = parser.parse_args()
    os.makedirs(args.output_folder, exist_ok=True)
    for name in ([args.name] if args.name else previews):
        previews[name](args.output_folder)


if __name__ == "__main__":
    main()
