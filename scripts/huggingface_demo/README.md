---
title: micro-sam
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
license: mit
short_description: Segment, track and classify microscopy data
models:
- computational-cell-analytics/micro-sam
datasets:
- computational-cell-analytics/micro-samples
tags:
- microscopy
- bioimage-analysis
- instance-segmentation
- interactive-segmentation
- tracking
- sam2
---

# Segment Anything for Microscopy 2

Demo of the `micro-sam2` models from [Segment Anything for Microscopy](https://github.com/computational-cell-analytics/micro-sam).

- **Segmentation** of volumes: interactive with clicks, boxes and scribbles, or automatic (AIS).
- **Tracking** of timeseries: interactive with the same prompts, or automatic (AIS and Trackastra).
- **Classification** of the pixels or the objects in an image or a volume, from a few annotations. For the objects, upload the instance segmentation of your data.

The demo uses up to 64 x 768 x 768 voxels with one channel. It crops larger data to the center.
For larger data, segmentation of 2D images and finetuning, use the [napari plugin or the python library](https://computational-cell-analytics.github.io/micro-sam/).

The sources of the example images and volumes, and of their labels, are listed in [micro-samples](https://huggingface.co/datasets/computational-cell-analytics/micro-samples).
The segmentation of the example nuclei is a result of the `micro-sam2` model `hvit_t_cells`.
The example timeseries is DIC-C2DH-HeLa from the [Cell Tracking Challenge](http://celltrackingchallenge.net).

If you use the models, please cite [our preprint](https://doi.org/10.64898/2026.11.12.766082).
