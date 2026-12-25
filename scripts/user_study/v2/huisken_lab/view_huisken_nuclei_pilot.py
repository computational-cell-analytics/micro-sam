"""View the pilot for the Hiera-U nuclei segmentation of the 2.5 min time-lapse in napari.

The pilot ran on the time points 50, 250, 275 and 475, see 'segment_huisken_timelapse_2p5min.py' for the data. It
compares the first run with the library defaults for normalization and tiling
('nuclei_hiera_u_hvit_t_library_defaults') with these variants, in '<OUTPUT_DIR>/nuclei_pilot/<variant>/TL<t>.tif':
- 'norm': the input is normalized with the 2nd / 99.9th percentile of the whole volume, instead of the 2nd / 98th
  percentile of every tile and z-slice. Default tiling.
- 'crop': only the central 768 px in y and x (CROP_START) as a single tile, default normalization.
- 'norm_crop': both. These are the settings of 'nuclei_hiera_u_hvit_t' in 'segment_huisken_timelapse_2p5min.py' now.
- 'norm_crop_tophat': both, on the top-hat of every z-slice (size 61).

The layers are (T, Z, Y, X), with one step of the first slider per time point; the time point is shown in the top left
corner. The layers:
- 'nuclei (Ch2)': the raw data.
- 'model input (library defaults)': the raw data as the first run sees it, every 512 px tile and z-slice normalized
  on its own. It is computed with the 2nd / 98th percentile of the tile with its halo, as in the inference.
- 'library defaults': the first run, and one label layer per variant.
- 'foreground <variant>' and 'boundary <variant>': the decoder predictions of the variants with a single tile, shifted
  to their position in the full frame.

Usage:
    python view_huisken_nuclei_pilot.py  # all four time points
    python view_huisken_nuclei_pilot.py -t 275 475 --z-scale 6  # two time points, z stretched for the 3d view
    python view_huisken_nuclei_pilot.py --no-predictions --no-model-input  # only the raw data and the segmentations
"""

import os
import argparse

import tifffile
import numpy as np

from segment_huisken_timelapse_2p5min import OUTPUT_DIR, NUCLEUS_CHANNEL, load_channel, output_path


PILOT_DIR = os.path.join(OUTPUT_DIR, "nuclei_pilot")
PILOT_TIMEPOINTS = (50, 250, 275, 475)
DEFAULTS_RUN = "nuclei_hiera_u_hvit_t_library_defaults"
VARIANTS = ("norm", "crop", "norm_crop", "norm_crop_tophat")
# The variants with a single tile, which have the decoder predictions (foreground, boundary) of the crop.
CROP_VARIANTS = ("crop", "norm_crop", "norm_crop_tophat")
CROP_START = (128, 128)
# The default in-plane tiling, of the first run.
TILE, HALO = 512, 128
# The layers that are visible at the start.
VISIBLE = ("library defaults", "norm_crop")


def variant_path(variant, t):
    return os.path.join(PILOT_DIR, variant, f"TL{t}.tif")


def prediction_path(variant, t):
    return os.path.join(PILOT_DIR, variant, f"TL{t}_fg_boundary_crop.tif")


def load_labels(paths):
    labels = np.stack([tifffile.imread(path) for path in paths])
    # Halves the memory, the pilot has < 200 objects per time point.
    return labels.astype("uint16") if labels.max() < 2 ** 16 else labels


def model_input(raw):
    """The volume (Z, Y, X) as the first run sees it: every tile and z-slice with its own 2 / 98 percentiles."""
    out = np.zeros(raw.shape, dtype="float32")
    for y in range(0, raw.shape[1], TILE):
        for x in range(0, raw.shape[2], TILE):
            outer = raw[:, max(y - HALO, 0):y + TILE + HALO, max(x - HALO, 0):x + TILE + HALO]
            lower, upper = np.percentile(outer, (2, 98), axis=(1, 2), keepdims=True)
            inner = raw[:, y:y + TILE, x:x + TILE].astype("float32")
            out[:, y:y + TILE, x:x + TILE] = np.clip((inner - lower) / (upper - lower + 1e-7), 0, 1)
    return out


def view(timepoints, z_scale, with_predictions, with_model_input):
    import napari

    scale = (1, z_scale, 1, 1)
    raw = np.stack([load_channel(t, NUCLEUS_CHANNEL) for t in timepoints])
    viewer = napari.Viewer(title="Nuclei pilot: " + ", ".join(f"TL{t}" for t in timepoints))
    # The contrast limits of the whole stack, so that the nuclei are not saturated in the display.
    viewer.add_image(raw, name="nuclei (Ch2)", scale=scale, contrast_limits=np.percentile(raw, (2, 99.9)).tolist())
    if with_model_input:
        viewer.add_image(np.stack([model_input(volume) for volume in raw]), name="model input (library defaults)",
                         scale=scale, contrast_limits=(0, 1), visible=False)

    if with_predictions:
        translate = (0, 0, *CROP_START)
        for variant in CROP_VARIANTS:
            paths = [prediction_path(variant, t) for t in timepoints]
            if not all(os.path.exists(path) for path in paths):
                print(f"Skipping the predictions of '{variant}': not available for all time points.")
                continue
            # Each file is (2, Z, Y, X): foreground and boundary.
            predictions = np.stack([tifffile.imread(path) for path in paths])
            for channel, (name, colormap) in enumerate((("foreground", "cyan"), ("boundary", "magenta"))):
                viewer.add_image(predictions[:, channel], name=f"{name} {variant}", scale=scale, translate=translate,
                                 colormap=colormap, blending="additive", contrast_limits=(0, 255), visible=False)

    segmentations = {"library defaults": [output_path(DEFAULTS_RUN, t) for t in timepoints]}
    segmentations.update({variant: [variant_path(variant, t) for t in timepoints] for variant in VARIANTS})
    for name, paths in segmentations.items():
        if not all(os.path.exists(path) for path in paths):
            print(f"Skipping '{name}': not available for all time points.")
            continue
        viewer.add_labels(load_labels(paths), name=name, scale=scale, visible=name in VISIBLE)

    viewer.dims.axis_labels = ("t", "z", "y", "x")

    def show_timepoint(event=None):
        viewer.text_overlay.text = f"TL{timepoints[viewer.dims.current_step[0]]}"

    viewer.text_overlay.visible = True
    viewer.dims.events.current_step.connect(show_timepoint)
    show_timepoint()
    napari.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-t", "--timepoints", nargs="+", type=int, default=list(PILOT_TIMEPOINTS),
                        choices=PILOT_TIMEPOINTS, help="The time points (TL numbers) to show.")
    parser.add_argument("--z-scale", type=float, default=1.0,
                        help="The z spacing relative to the pixel size in xy, for the 3d view. The tifs have no "
                        "voxel size; the extent of the embryo suggests about 6.")
    parser.add_argument("--no-predictions", action="store_true", help="Do not load the decoder predictions.")
    parser.add_argument("--no-model-input", action="store_true",
                        help="Do not compute the input of the first run (takes about 10 s per time point).")
    args = parser.parse_args()
    view(sorted(args.timepoints), args.z_scale, not args.no_predictions, not args.no_model_input)


if __name__ == "__main__":
    main()
