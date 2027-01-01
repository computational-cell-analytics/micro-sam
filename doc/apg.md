# APG

`micro_sam` supports three methods for automatic instance segmentation:
- Automatic Mask Generation (AMG) covers the image with a grid of points. These points are used as prompts and the resulting masks are merged via non-maximum suppression (NMS) to obtain the instance segmentation. The original SAM publication introduced this method. It works with every model, also with the SAM2 models without a decoder. In 3d, it segments each slice and then merges the results.
- Automatic Instance Segmentation (AIS) uses an additional segmentation decoder, which we introduced in [the μSAM publication](https://www.nature.com/articles/s41592-024-02580-4). This decoder predicts the foreground probability, the distances to the object centers and boundaries, and the object boundaries. The post-processing derives the instances from these predictions.
- Automatic Prompt Generation (APG) is an instance segmentation approach that we introduced in [our μSAM++ paper](https://openreview.net/forum?id=xFO3DFZN45). It derives point prompts from the predictions of the segmentation decoder (see AIS) and segments each object with the interactive part of the model. In 3d, it propagates the prompts through the volume.

AIS and APG need a model with a decoder, for example the μSAM2 models (see [finetuned models](#finetuned-models)) or a model that you trained for automatic segmentation (see [training your own model](#training-your-own-model)).
A model that was trained for interactive segmentation only has no decoder, so AIS and APG are not available with it.

In our experiments, APG yields the best overall instance segmentation results, and AIS is the fastest. APG on volumes and timeseries is very slow without a GPU.

The annotation tools use AIS. Select the segmentation method with `micro_sam inference segmentation --engine` (see the [CLI](#using-the-command-line-interface-cli)) or with `segmentation_mode` in `micro_sam.v2.automatic_segmentation.get_predictor_and_segmenter`. The default is AIS. For details on these methods, see the [automatic segmentation notebook](https://github.com/computational-cell-analytics/micro-sam/blob/main/notebooks/automatic_segmentation.ipynb) and [examples/automatic_segmentation.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/automatic_segmentation.py).
