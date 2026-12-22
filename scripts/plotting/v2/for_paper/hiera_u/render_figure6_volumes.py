"""Render the regions of the automatic qualitative plot of Figure 6 as solid blocks in the studio, like the volumes
of Figure 3 ('render_figure3_volumes.py': the xy slice with the most reference objects as the front face, a depth of
FAT times the larger side of the face, the same camera and studio).

The regions are read as for their planes ('plots_for_figure6.region_volume', downsampled). The render goes to
'<QUALITATIVE>/renders/<dataset>_volume_studio.png'. Run it headless on a GPU node:

    python render_figure6_volumes.py [<dataset> ...]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
datasets = sys.argv[1:]
# 'render_figure3_volumes' reads its volumes from the arguments, so it gets none.
sys.argv = sys.argv[:1]
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import plots_for_figure6 as fig6  # noqa: E402
from render_figure3_volumes import studio_block  # noqa: E402


def main():
    for dataset in datasets or [dataset for dataset, *_ in fig6.AUTOMATIC_QUALITATIVE.values()]:
        raw, labels, _ = fig6.region_volume(dataset)
        image = studio_block(raw.astype("float32"), labels.astype(np.int64))
        image.save(os.path.join(fig6.QUALITATIVE, "renders", f"{dataset}_volume_studio.png"))
        print("rendered", dataset, flush=True)


if __name__ == "__main__":
    main()
