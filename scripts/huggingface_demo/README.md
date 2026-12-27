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
short_description: Interactive and automatic 3D microscopy segmentation
models:
- computational-cell-analytics/micro-sam
datasets:
- computational-cell-analytics/micro-samples
tags:
- microscopy
- bioimage-analysis
- instance-segmentation
- interactive-segmentation
- sam2
---

# Segment Anything for Microscopy 2: segmentation in 3D

Demo of the `micro-sam2` models from [Segment Anything for Microscopy](https://github.com/computational-cell-analytics/micro-sam).
It segments all objects in a volume automatically (AIS), or single objects from your clicks.

The demo uses up to 64 x 768 x 768 voxels with one channel. A larger volume is cropped to its center.
For larger data, 2D images, tracking and finetuning, use the [napari plugin or the python library](https://computational-cell-analytics.github.io/micro-sam/).

The sources of the example volumes are listed in [micro-samples](https://huggingface.co/datasets/computational-cell-analytics/micro-samples).

If you use the models, please cite [our preprint](https://doi.org/10.64898/2026.11.12.766082).
