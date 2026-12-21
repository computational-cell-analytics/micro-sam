"""View the pilot for the cell segmentation of the 2.5 min time-lapse in napari.

The pilot ran on the time points 50, 250, 275 and 475, see 'pilot_huisken_cells_2p5min.py' for the variants. The
layers are (T, Z, Y, X), with one step of the first slider per time point; the time point is shown in the top left
corner. The layers:
- 'membrane (Ch1)' and 'nuclei (Ch2)': the raw data.
- 'nuclei segmentation': the post-processed Hiera-U nuclei, the seeds and prompts of the variants.
- one labels layer per variant; 'base_membrane' and 'base_both' are the baselines. Only the variants in VISIBLE are
  shown at the start, the others are loaded but hidden.
- 'foreground <input>' and 'boundary <input>': the decoder predictions of a model input, with '--predictions'.

Usage:
    python view_huisken_cells_pilot.py  # all four time points, the default selection of variants
    python view_huisken_cells_pilot.py -t 275 475 --z-scale 6  # two time points, z stretched for the 3d view
    python view_huisken_cells_pilot.py --variants base_both hybrid_both_crop prompt_pos  # these variants only
    python view_huisken_cells_pilot.py --all  # every variant of the pilot
    python view_huisken_cells_pilot.py --predictions mem_crop  # with the decoder predictions of this input
"""

import os
import argparse

import tifffile
import numpy as np

from segment_huisken_timelapse_2p5min import MEMBRANE_CHANNEL, NUCLEUS_CHANNEL, load_channel, final_path
from pilot_huisken_cells_2p5min import (
    BASELINES, CROP, EXCLUDED, INPUTS, NUCLEI_RUN, PILOT_DIR, TIMEPOINTS, from_input_z, prediction_path, variant_path,
)

# The variants that are loaded without '--variants' or '--all', and the ones that are visible at the start.
SELECTION = (
    "base_membrane", "base_both", "both_crop_z2", "hybrid_both_crop_z2_clean", "hybrid_mem_crop_z2_clean",
    "ws_mix_mem_crop_emb_merge", "ws_mix_mem_crop_emb_merge_cut", "ws_mix_mem_crop_surf_merge",
    "ws_mix_mem_crop_z2_surf_merge", "prompt_pos", "prompt_neg", "combined_both_crop_z2", "combined_mem_crop_z2",
)
VISIBLE = ("ws_mix_mem_crop_emb_merge_cut",)


def all_variants():
    names = [name for name in sorted(os.listdir(PILOT_DIR)) if os.path.isdir(os.path.join(PILOT_DIR, name))]
    names = [name for name in names if name not in EXCLUDED + ("cache", "code", "logs", "predictions", "figures")]
    return list(BASELINES) + names


def load_labels(paths):
    labels = np.stack([tifffile.imread(path) for path in paths])
    # Halves the memory, if the ids allow it.
    return labels.astype("uint16") if labels.max() < 2 ** 16 else labels


def view(timepoints, variants, z_scale, prediction_inputs):
    import napari

    scale = (1, z_scale, 1, 1)
    viewer = napari.Viewer(title="Cell pilot: " + ", ".join(f"TL{t}" for t in timepoints))
    channels = ((MEMBRANE_CHANNEL, "membrane (Ch1)", "gray"), (NUCLEUS_CHANNEL, "nuclei (Ch2)", "green"))
    for channel, name, colormap in channels:
        raw = np.stack([load_channel(t, channel) for t in timepoints])
        viewer.add_image(raw, name=name, scale=scale, colormap=colormap, blending="additive",
                         contrast_limits=np.percentile(raw[:, ::2, ::4, ::4], (2, 99.8)).tolist(),
                         visible=channel == MEMBRANE_CHANNEL)

    for name in prediction_inputs:
        paths = [prediction_path(name, t) for t in timepoints]
        if not all(os.path.exists(path) for path in paths):
            print(f"Skipping the predictions of '{name}': not available for all time points.")
            continue
        # Each file is (5, Z, Y, X) of the crop: foreground, three distances, boundary.
        translate = (0, 0, CROP[1].start, CROP[2].start)
        for channel, (kind, colormap) in ((0, ("foreground", "cyan")), (4, ("boundary", "magenta"))):
            prediction = np.stack([from_input_z(np.load(path, mmap_mode="r")[channel], name) for path in paths])
            viewer.add_image(prediction.astype("float32"), name=f"{kind} {name}", scale=scale, translate=translate,
                             colormap=colormap, blending="additive", contrast_limits=(0, 1), visible=False)

    nuclei_paths = [final_path(NUCLEI_RUN, t) for t in timepoints]
    viewer.add_labels(load_labels(nuclei_paths), name="nuclei segmentation", scale=scale, visible=False)
    for name in variants:
        paths = [variant_path(name, t) for t in timepoints]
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
    parser.add_argument("-t", "--timepoints", nargs="+", type=int, default=list(TIMEPOINTS), choices=TIMEPOINTS,
                        help="The time points (TL numbers) to show.")
    parser.add_argument("--variants", nargs="+", default=None, help="The variants to load, default: SELECTION.")
    parser.add_argument("--all", action="store_true", help="Load every variant of the pilot.")
    parser.add_argument("--z-scale", type=float, default=1.0,
                        help="The z spacing relative to the pixel size in xy, for the 3d view. The tifs have no "
                        "voxel size; the extent of the embryo suggests about 6.")
    parser.add_argument("--predictions", nargs="+", default=[], choices=[n for n in INPUTS if n != "mem_tiled"],
                        help="The model inputs whose decoder predictions (foreground, boundary) are loaded.")
    args = parser.parse_args()
    variants = all_variants() if args.all else (args.variants or list(SELECTION))
    view(sorted(args.timepoints), variants, args.z_scale, args.predictions)


if __name__ == "__main__":
    main()
