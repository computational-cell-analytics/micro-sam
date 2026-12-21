"""View an MCF7 spheroid with its nucleus and cell segmentation in napari, see 'segment_mcf7_spheroids.py'.

Usage:
    python view_mcf7_spheroids.py 21
"""

import os
import argparse

import tifffile

from segment_mcf7_spheroids import CELLS_RUN, CHANNELS, NUCLEI_RUN, STACKS, VOXEL_SIZE, load_stack, output_path

COLORMAPS = ("gray", "green", "magenta")


def add_layers(viewer, stack):
    raw = load_stack(stack)
    for channel, (name, colormap) in enumerate(zip(CHANNELS, COLORMAPS)):
        viewer.add_image(
            raw[:, channel], name=name, scale=VOXEL_SIZE, colormap=colormap, blending="additive",
            contrast_limits=(140, 2500), visible=channel == 0,
        )
    for run in (NUCLEI_RUN, CELLS_RUN):
        path = output_path(stack, run=run)
        if os.path.exists(path):
            viewer.add_labels(tifffile.imread(path), name=run, scale=VOXEL_SIZE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stack", type=int, choices=STACKS)
    args = parser.parse_args()

    import napari
    viewer = napari.Viewer(title=f"MCF7 spheroid s{args.stack}")
    add_layers(viewer, args.stack)
    napari.run()


if __name__ == "__main__":
    main()
