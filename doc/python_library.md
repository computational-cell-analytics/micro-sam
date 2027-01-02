# Using the Python Library

Import the parts of the python library that you need, for example:

```python
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
```

## Subpackages and modules

The functionality for SAM2 and the μSAM2 models is in the `micro_sam.v2` subpackage:
- `micro_sam.v2.util` loads the models (`get_sam2_model`, `get_sam2_image_predictor`) and computes the image embeddings (`precompute_image_embeddings`).
- `micro_sam.v2.prompt_based_segmentation` segments objects from point, box and mask prompts in 2d and 3d. It also tracks objects in a 2d timeseries, with the time as the first axis.
- `micro_sam.v2.prompt_based_tracking` tracks an object from prompts in a 3d timeseries.
- `micro_sam.v2.automatic_segmentation` runs automatic instance segmentation (`get_predictor_and_segmenter`, `automatic_instance_segmentation`) and automatic tracking of a 2d timeseries (`automatic_tracking`). See [the automatic segmentation methods](#apg).
- `micro_sam.v2.semantic_segmentation` applies a model trained for semantic segmentation.
- `micro_sam.v2.training` trains models on your own data, see below.
- `micro_sam.v2.evaluation` evaluates the interactive segmentation.

`micro_sam.object_classification` and `micro_sam.pixel_classification` implement the object and pixel classifiers, and `micro_sam.sam_annotator` implements the [annotation tools](#annotation-tools), which can also be started from python.

## Automatic segmentation in python

This example segments an image automatically with the μSAM2 model for cells:
```python
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

predictor, segmenter = get_predictor_and_segmenter(model_type="hvit_t_cells", segmentation_mode="ais")
segmentation = automatic_instance_segmentation(predictor, segmenter, input_path="image.tif")
```

Pass `mask_path` (a filepath or an array) to segment only inside of a foreground mask with the shape of the image. The segmentation is zero outside of the mask, and the model does not run for tiles without mask foreground.

For a container file, for example hdf5, pass the `key` of the image in the file. The input can also be an OME-Zarr file, either a local path or a URL that starts with `s3://`, `http://` or `https://`. Pass `selection` to use only a part of the image. A remote input needs an `output_path`. For example, this code segments the nuclei in one slice of a public electron microscopy volume, at a lower resolution:
```python
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

predictor, segmenter = get_predictor_and_segmenter(model_type="hvit_s_em_nuclei", segmentation_mode="ais")
segmentation = automatic_instance_segmentation(
    predictor, segmenter, input_path="https://cba.buckets.embl.de/i2k-2020/platy-raw.ome.zarr",
    output_path="platy_nuclei.ome.zarr",
    selection={"s": 3, "z": 1420, "y": slice(1458, 1970), "x": slice(1348, 1860)},
)
```
The keys of `selection` are the axis names, and `s` is the scale level. `automatic_tracking` has the same argument. See [the CLI section](#using-the-command-line-interface-cli) for the rules for selections and remote files.

## Arguments for large inputs

`automatic_instance_segmentation` has these optional arguments for large inputs:
- `decoder_prediction_path`: a Zarr path to save the predictions of the segmentation decoder. A later call for the same input reads them and is faster.
- `output`: a container for the segmentation, for example a zarr array, for a result that does not fit into memory (only AIS).

## SAM1 models, notebooks and examples

The functionality of the previous version for SAM1 models is in the `micro_sam.v1` subpackage, for example `micro_sam.v1.instance_segmentation` and `micro_sam.v1.training`.
For a multi-GPU training example with a SAM1 model, see the [LIVECell multi-GPU finetuning script](https://github.com/computational-cell-analytics/micro-sam/blob/main/finetuning/v1/specialists/training/light_microscopy/livecell_multi_gpu_finetuning.py).

The [jupyter notebooks](https://github.com/computational-cell-analytics/micro-sam/tree/main/notebooks) and the [example scripts](https://github.com/computational-cell-analytics/micro-sam/tree/main/examples) show how to use the library. The [API reference](#api-reference) contains the full library documentation.

## Training your own Model

You can finetune the μSAM2 models, or the SAM2 models, on your own data.
We use this functionality to train the [finetuned microscopy models](#finetuned-models).
A model that you finetune on your own data usually gives the best results. A small amount of annotated training data is often enough for a clear improvement.
We recommend these steps: annotate a few images with one of the provided models and our interactive annotation tools. If the model does not work well enough for your use-case, finetune it on the annotated data.

### Training data

You need images and the corresponding label images, for example annotations created with the `micro_sam` annotation tools. The data can be:
- image files, such as tif or png, given as single files, lists of files, or a folder and a pattern like `*.tif`.
- container files, such as hdf5, zarr, n5 or OME-Zarr, given as the file path and the key of the data in the file. The key is optional for an OME-Zarr file with one image and for a zarr or n5 file with one array, see `micro_sam.util.load_image_data`.

The data can be 2d or 3d. The labels are instance segmentations, where each object has its own id, or class labels for semantic segmentation.

### Training modes

There are four training modes:
- `interactive`: train for interactive segmentation (`micro_sam.v2.training.train_sam2`).
- `automatic`: train the decoder for automatic segmentation (AIS, APG) together with the image encoder (`micro_sam.v2.training.train_automatic`).
- `joint`: train for both interactive and automatic segmentation (`micro_sam.v2.training.train_joint_sam2`).
- `semantic`: train for semantic segmentation into a given number of classes (`micro_sam.v2.training.train_semantic`).

When you start from a μSAM2 model, for example `hvit_t_cells`, the training starts from its image encoder and its decoder. For semantic segmentation, only the output layer for the classes is new.
A model trained in the `interactive` mode has no decoder, so it cannot be used for AIS and APG. You can still use it with AMG.

### Start the training

`micro_sam.v2.training.default_sam2_loader` creates the data loaders for all modes. For example, to train for interactive and automatic segmentation on tif images:
```python
from micro_sam.v2.training import default_sam2_loader, train_joint_sam2

loader_kwargs = dict(patch_shape=(512, 512), mode="joint", batch_size=1)
train_loader = default_sam2_loader("train/images", "*.tif", "train/labels", "*.tif", **loader_kwargs)
val_loader = default_sam2_loader("val/images", "*.tif", "val/labels", "*.tif", is_train=False, **loader_kwargs)
train_joint_sam2("my_model", "hvit_t_cells", train_loader=train_loader, val_loader=val_loader)
```

For a container file, pass the file path and the key, for example `default_sam2_loader("data.h5", "raw", "data.h5", "labels", ...)`.
For 3d training, pass a 3d `patch_shape`, for example `(8, 512, 512)`.

The same is available in the command line with `micro_sam train`. For example:
```bash
# Train for interactive and automatic segmentation, with 10% of the files split off for validation.
micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint

# Train for automatic segmentation on 3d data in hdf5 files.
micro_sam train -i train.h5 --image_key raw -l train.h5 --label_key labels \
    --val_images val.h5 --val_labels val.h5 --mode automatic --patch_shape 8,512,512

# Train for semantic segmentation into three classes, with the background as one of them.
micro_sam train -i images/ --image_key '*.png' -l labels/ --label_key '*.png' --mode semantic --num_classes 3
```
Run `micro_sam train --help` for all options.

### Use the trained model

The training saves the model as `checkpoints/<NAME>/best.pt`. You can use it in the annotation tools with the `checkpoint_path` argument in python, in `get_predictor_and_segmenter` with the `checkpoint` argument, or with `-c` in the command line. The model size is read from the checkpoint.

A model trained in the `semantic` mode is used with its own command, or in python with `micro_sam.v2.semantic_segmentation`:
```bash
micro_sam inference semantic-segmentation -i image.tif -o classes.tif -c checkpoints/sam2_semantic/best.pt
```
It needs the checkpoint of your finetuned model. The number of classes is read from it. For the best results, use the patch shape of the training: the tile shape plus the overlap on both sides, e.g. `--tile_shape 256,256 --overlap 128,128` for `--patch_shape 512,512`.

### Export the trained model

To share your model, export it to the [BioImage.IO](https://bioimage.io) model format with `micro_sam.v2.bioimageio.export_sam2_model`, see [the export example](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/bioimageio/export_model_for_bioimageio.py). The exported model does interactive segmentation and, if it has a decoder, automatic segmentation.

To run the model for automatic segmentation (AIS) with ONNX Runtime, export it to ONNX with `micro_sam.v2.bioimageio.onnx_export.export_ais_to_onnx`. The ONNX model holds the image encoder and the segmentation decoder. Export it with `ndim=2` for images or with `ndim=3` for volumes. The watershed is not part of it. It runs on the prediction of the ONNX model, see [the ONNX example](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/bioimageio/export_ais_to_onnx.py). The export needs the package `onnx`.

### Hardware and multi-GPU training

See [the finetuning notebook](https://github.com/computational-cell-analytics/micro-sam/blob/main/notebooks/finetuning.ipynb) and [the finetuning examples](https://github.com/computational-cell-analytics/micro-sam/tree/main/examples/finetuning) for more details.
The training needs a GPU for reasonable training times. The number of objects per image (`max_num_objects`), the batch size, the patch shape and the model size have a strong impact on the GPU memory that is needed. If the training runs out of memory, reduce them. You can find more information on model training in the [FAQ section](#fine-tuning-questions).

`micro_sam.v2.training` also has functions for training on multiple GPUs: `train_sam2_multi_gpu`, `train_automatic_multi_gpu` and `train_joint_sam2_multi_gpu`. They train on the generalist training data (`input_path`), not on your own data loaders. Start them with `torchrun`, for example `torchrun --nproc_per_node=4 my_training_script.py`. See [the joint training script](https://github.com/computational-cell-analytics/micro-sam/blob/main/finetuning/v2/generalist/train_joint.py) for an example.
