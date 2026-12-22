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
- `plot_extended_data5.py`: Plots for Extended Data Figure 5, the Ki-67 index in histopathology (HistAI) and the composition of the heart tissue (Gruen lab). It reads the tables in `hiera_u/user_study/`, in `histopathology/` and `heart-tissue/`.
- `plot_extended_data6.py`: Plots for Extended Data Figure 6, the Platynereis time-lapse and the EM spheroid with their quantitative results. It reads the tables in `hiera_u/user_study/`, a copy of `results-user-study.zip` without the tables per time point and the plots.
- `plot_spheroids_lm.py`: The N/C ratio and the volumes of the cells of the three MCF7 spheroids (LM), as a plot of its own.
- `platynereis_timelapse.py`: The renders and the drawing of panel b of Extended Data Figure 6, the cells and nuclei of the Platynereis time-lapse at four time points.
