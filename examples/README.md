# Examples

These example scripts show how to use the `micro_sam` annotation tools with the micro-sam2 models:
- `annotator_2d.py`: Run the interactive annotation tool for 2d images.
- `annotator_3d.py`: Run the interactive annotation tool for a 3d volume.
- `annotator_tracking.py`: Run the interactive tracking annotation tool.
- `batch_annotator.py`: Run the batch annotator, to annotate several images one after the other.
- `pixel_classifier.py`: Run the pixel classification tool.
- `object_classifier.py`: Run the object classification tool, for single images and for a batch of images.

These scripts show the automatic segmentation and tracking:
- `quick_start.py`: Run the automatic segmentation on an example 2d image.
- `automatic_segmentation.py`: Run the automatic segmentation (AIS, APG or AMG), with a description of the options.
- `automatic_tracking.py`: Run automatic tracking on a 2d timeseries.

The [notebooks](../notebooks/) folder has Jupyter Notebooks for automatic segmentation and finetuning.

The folder `finetuning` contains example scripts that show how to finetune a micro-sam2 model on your own data.
They also show how to use the finetuned model in the annotation tools.

The folder `use_as_library` contains an example script that shows how to use `micro_sam` as a python library.
It segments 2d images, large images with tiling and 3d volumes.

The folder `bioimageio` contains example scripts for exporting models to the bioimage.io format.
`export_model_for_bioimageio.py` exports micro-sam2 models, for interactive and automatic segmentation, and SAM1 models.
The export for the BioEngine (`export_model_for_bioengine.py`) supports the SAM1 models of micro-sam v1 only.

Some scripts also show the matching call of the `micro_sam` command line interface.
Run `micro_sam --help` to see all commands.
