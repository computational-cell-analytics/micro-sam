# Segment Anything for Microscopy 2

Segment Anything for Microscopy 2 implements automatic and interactive analysis for microscopy data. It is built on [Segment Anything 2 (SAM2)](https://ai.meta.com/sam2/) by Meta AI and specializes it for microscopy imaging data.
Its core components are:
- The `micro_sam` tools for interactive image analysis, built as [napari](https://napari.org/stable/) plugin.
- The μSAM2 models, which are trained on publicly available microscopy data.
- The `micro_sam` library to apply μSAM2 to 2d and 3d data, to track objects over time, and to finetune it on your data.

With these components, you can segment, classify and track objects in microscopy data, interactively or automatically. This example shows interactive cell segmentation from bounding boxes:

<img src="gifs/interactive_2d_slow.gif" alt="box-prompts" width="600">

The current version of `micro_sam` (μSAM2) is based on SAM2. The previous version is based on the original Segment Anything Model (SAM1). Its functionality is still available in the `micro_sam.v1` subpackage and in the `micro_sam v1` command line tools.

If you have a problem or a question, [open an issue](https://github.com/computational-cell-analytics/micro-sam/issues/new/choose) or contact us via [image.sc](https://forum.image.sc/) using the tag `micro-sam`.
You can find the latest updates on `micro_sam` in our [news feed](https://forum.image.sc/t/microsam-news-feed).


## Quickstart

You can install `micro_sam` in a new environment via [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html):
```bash
micromamba create -n sam2 -c conda-forge "micro_sam>=2"
micromamba activate sam2
```
The command is the same for systems with an NVIDIA GPU. See [the installation section](#installation) for the other installation options.

After the installation, start napari in your environment:

```bash
napari
```
Then select an annotation tool from `Plugins -> Segment Anything for Microscopy 2`. See [the annotation tool section](#annotation-tools) for details.

You can also start the annotation tools and the automatic segmentation from the command line:
```bash
# Interactive segmentation of a 2d or 3d image.
micro_sam annotator segmentation -i image.tif
# Automatic segmentation of an image.
micro_sam inference segmentation -i image.tif -o segmentation.tif
```
See [the command line section](#using-the-command-line-interface-cli) for details.

Import the `micro_sam` python library with:

```python
import micro_sam
```

See [the python library section](#using-the-python-library) for details.

The [quick start notebook](https://github.com/computational-cell-analytics/micro-sam/blob/main/notebooks/quick_start.ipynb) shows the first steps in python.

We provide finetuned models for microscopy. See [finetuned models](#finetuned-models) for the available models.
You can also train models on your own data. See [training your own model](#training-your-own-model) for details.

## Citation

See [the citation section of our README](https://github.com/computational-cell-analytics/micro-sam#citation) for the current citation guidelines.
