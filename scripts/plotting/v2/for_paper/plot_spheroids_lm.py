"""The quantitative plot of the MCF7 spheroids of the Beghin lab, imaged in LM (confocal), as a figure of its own.

One column per spheroid, in the style of panels g and h of Extended Data Figure 6 (the EM spheroid):
- top: the histogram of the nucleus-to-cytoplasm (N/C) ratio of the cells, with its median and quartiles.
- bottom: the nucleus volume over the cell volume, one point per cell, with the Pearson correlation.

The cells and nuclei are segmented with micro-sam2. The measurements are the table of 'compute_mcf7_nc_ratio.py' in
'scripts/user_study/v2/beghin_lab', copied to 'hiera_u/user_study'. The cells that it leaves out (fragments, cells
without a nucleus and cells at the border of the volume) are left out here too. A cell can have several nuclei; its
nucleus volume is then the sum over them. The plot is saved as 'spheroids_lm' in 'figures/spheroids_lm'.

Usage:

    python plot_spheroids_lm.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt

import plots_for_figure2 as fig2
import plot_extended_data6 as ed6

OUTPUT_DIR = os.path.join(ed6.ROOT, "figures", "spheroids_lm")
SPHEROIDS_CSV = os.path.join(ed6.RESULTS, "spheroids-lm", "nc_ratio.csv")
HISTOGRAM_BIN = 0.1
HEIGHT = 3.3


def plot_spheroids(axes):
    """Plot the spheroids into two rows of axes, with one column per spheroid. The axes of a row share their limits."""
    cells = ed6.load_spheroid(SPHEROIDS_CSV)
    stacks = sorted(cells["stack"].unique())
    bins = np.arange(np.ceil(cells["nc_ratio"].max() / HISTOGRAM_BIN) + 1) * HISTOGRAM_BIN
    limits = []
    for k, stack in enumerate(stacks):
        members = cells[cells["stack"] == stack]
        ed6.plot_histogram(axes[0, k], members, bins)
        limits.append(axes[0, k].get_ylim()[1])
        ed6.plot_volumes(axes[1, k], members, thousands=True)
        axes[0, k].set_title(f"Spheroid {k + 1}")
        for ax in axes[:, k]:
            # The rows have different x axes, so only the y axes are labelled once per row.
            if k > 0:
                ax.set_ylabel("")
    # The spheroids share their axes, so the limits are the largest of them.
    axes[0, 0].set_ylim(0, max(limits))
    axes[1, 0].set_xlim(0, 1.05 * cells["cell_volume_um3"].max() / 1000)
    axes[1, 0].set_ylim(0, 1.05 * cells["nucleus_volume_um3"].max() / 1000)
    print({f"Spheroid {k + 1}": stack for k, stack in enumerate(stacks)})


def main():
    ed6.set_plot_style()
    fig, axes = plt.subplots(
        2, 3, figsize=(fig2.FIGURE_WIDTH, HEIGHT), sharex="row", sharey="row", layout="constrained"
    )
    plot_spheroids(axes)
    ed6.save(fig, OUTPUT_DIR, "spheroids_lm")


if __name__ == "__main__":
    main()
