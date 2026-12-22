# Plotting Scripts for the micro-sam2 Paper

This directory has the python scripts that make the figures for the `micro-sam2` paper.

## Scripts

- `plot_style.py`: The shared plot style and the fixed color of each method. All figures import their colors from here.
- `plots_for_figure1.py`: Plots for Figure 1.
- `plots_for_figure2.py`: All plots for Figure 2, automatic and interactive, quantitative and qualitative. It reads the final result tables in `hiera_u/` (`hiera_u/collect_figure2_results.py`) and the micro-sam2 predictions of `hiera_u/predict_figure2_samples.py`.
- `plots_for_figure3.py`: Plots for Figure 3.
- `plots_for_figure4.py`: Plots for Figure 4, object and pixel classification with the features of each model over the number of labels, and the mean rank of the feature models.
- `plots_for_figure5.py`: Plots for Figure 5.
- `plots_for_figure6.py`: Plots for Figure 6.
- `plot_extended_data2.py`: Plots for Extended Data Figure 2, the runtimes of micro-sam2, micro-sam and CellposeSAM. It reads the tables that `finetuning/v2/evaluation/runtime_benchmarking_script.py collect` writes.
- `plot_extended_data3.py`: Plots for Extended Data Figure 3, the cells and nuclei of the Platynereis time-lapse at four time points.
