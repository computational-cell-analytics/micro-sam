# FAQ

This section answers frequent questions and gives solutions for common problems.
If you do not find an answer here, [open an issue](https://github.com/computational-cell-analytics/micro-sam/issues/new/choose) or ask your question on [image.sc](https://forum.image.sc/) with the tag `micro-sam`.

## Installation questions


### 0. I am not familiar with `conda` / `mamba` / `micromamba` and would like to get started with a python package manager.
If you do not have a package manager, we recommend `micromamba`. Install it first, and then create a new environment with the required dependencies. The section `Automatic install` of [these instructions](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) describes the installation. On Linux, macOS, or Git Bash on Windows, run this installation script in your shell:

```bash
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)
```

In Windows PowerShell, install `micromamba` with this command:

```bash
Invoke-Expression ((Invoke-WebRequest -Uri https://micro.mamba.pm/install.ps1 -UseBasicParsing).Content)
```

Then follow the [installation](#installation) instructions for `micro_sam` to create a new environment with the required dependencies. The command `micromamba env list` lists the available environments.

If a step fails, first read the [official documentation](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html). It describes solutions for common problems.


### 1. How to install `micro_sam`?
You can [install](#installation) `micro_sam` in three ways: [from pip](#from-pip), [from conda](#from-conda), and [from source](#from-source).
We recommend pip or conda for most users.
Our [tutorial video](https://youtu.be/gcv0fa84mCc) shows the installation of `micro_sam` and how to start the tool. It shows an older version, but the overall workflow is still the same.


### 2. I cannot install `micro_sam` using the installer, I am getting some errors.
The old installers contain an outdated version of `micro_sam`. New installers are [coming soon](#from-installer-coming-soon). Until then, install `micro_sam` from pip or conda instead, see [the installation guide](#installation).


### 3. What is the minimum system requirement for `micro_sam`?
`micro_sam` works best with a GPU or on a Mac with an M-series chip, and with more than 8GB RAM.
On a CPU, interactive 2d segmentation and the classifiers work, but they are slower. 3d segmentation and automatic tracking also work on a CPU, but they are slow.
A GPU makes the annotation tools much faster, and especially the model finetuning.


### 4. What is the recommended PyTorch version?
We recommend the latest PyTorch version that supports your system. The installation from pip or conda selects it for you. If you have an older NVIDIA GPU or driver, you need a PyTorch version for CUDA 12, see [this entry for older drivers](#12-i-have-an-nvidia-gpu-but-micro_sam-runs-on-the-cpu) and [this entry for older GPUs](#19-i-get-runtimeerror-get-was-unable-to-find-an-engine-to-execute-this-computation-or-cuda-error-no-kernel-image-is-available-for-execution-on-the-device-on-a-v100-gpu-or-any-older-gpu).


### 5. I am missing a few packages (eg. `ModuleNotFoundError: No module named 'elf.io'`). What should I do?
The installation from pip, conda or source installs all required packages. Create a new environment and install `micro_sam` again, see [the installation guide](#installation).
If only `napari` is missing, you have the headless installation. Install the annotation tools with `pip install "micro_sam[all]"`.
If `anyup` or `mobile_sam` is missing, see [optional packages](#optional-packages).


### 6. Can I install `micro_sam` using pip?
Yes. Use `pip install "micro_sam[all]"` to include the annotation tools. Check out [the installation guide](#from-pip) for details.


### 7. I get the following error: `ImportError: cannot import name 'UNETR' from 'torch_em.model'`.
You probably have an older version of `torch-em`. Other libraries can cause similar errors. There are two possible reasons: a) an installed package is outdated, or b) the code calls a module that does not exist. If the error comes from `micro_sam`, then `a)` is the most likely reason. Install the latest version with the [installation instructions](https://github.com/constantinpape/torch-em?tab=readme-ov-file#installation).


### 8. My system does not have an internet connection. Where should I put the model checkpoints for the μSAM2 models?
The simplest way is to download the models on a computer with an internet connection with `micro_sam info --download <MODEL>`, for example `micro_sam info --download hvit_t_cells`, and to copy the model cache directory to the computer without an internet connection.
You can find the model cache directory by running `python -c "from micro_sam import util; print(util.get_model_cache_directory())"`.

You can also download the checkpoints by hand from [Hugging Face](https://huggingface.co/computational-cell-analytics/micro-sam) and move them to the model cache directory. The files must be named like the keys of `FINETUNED_URLS` in `micro_sam/v2/util.py`. A μSAM2 model has two files, for example `hvit_t_cells` and `hvit_t_cells_decoder`.
```bash
# Find the model cache directory.
python -c "from micro_sam import util; print(util.get_model_cache_directory())"
# Create it, if it does not exist, and move the checkpoints there with the expected names.
mkdir -p <MODEL_CACHE_DIRECTORY>
mv <DOWNLOADED_MODEL> <MODEL_CACHE_DIRECTORY>/hvit_t_cells
mv <DOWNLOADED_DECODER> <MODEL_CACHE_DIRECTORY>/hvit_t_cells_decoder
```


### 9. napari crashes with a segmentation fault (`Fatal Python error: Segmentation fault`) when I open one of the `micro_sam` annotators (Linux).
This is caused by a corrupted or stale system font cache, not by `micro_sam` itself. It can happen on any Linux distribution, but not on macOS or Windows. The traceback often ends in `libfontconfig` or in `superqt/collapsible/_collapsible.py`. Clear the font cache and rebuild it:
```bash
rm -rf ~/.cache/fontconfig && fc-cache -f
```
Then check that the default font is a real font such as `NotoSans-Regular.ttf`, and not a `.woff` file:
```bash
fc-match "Sans Serif"
```

### 10. napari fails to render with `RuntimeError: Cannot FRAMEBUFFER object ... because it does not exist` or `OpenGL.error.Error: Attempt to retrieve context when no valid context` (Linux / Wayland).
This is an OpenGL problem on Wayland, not a `micro_sam` or napari bug: `PyOpenGL` and the napari window use different OpenGL backends. The error only appears after you open an image.

To fix it, tell `PyOpenGL` to use the same backend as napari (GLX). For a single run:
```bash
PYOPENGL_PLATFORM=glx napari
```
Or set it for the whole shell session and then launch napari:
```bash
export PYOPENGL_PLATFORM=glx
napari
```
To make it permanent for a conda / micromamba environment, add it to an activation script so it is set automatically on every `activate`:
```bash
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
echo 'export PYOPENGL_PLATFORM=glx' > "$CONDA_PREFIX/etc/conda/activate.d/pyopengl_platform.sh"
```


### 11. The installation hangs at "Solving environment".
The package manager must select compatible versions for several hundred packages to install `micro_sam`. How long this takes depends on the tool:
- `micromamba` and `mamba` version 2 (part of [Miniforge](https://conda-forge.org/download/) 25.3.1 or newer) need about 1 GB of memory and less than a minute.
- `conda` needs about 5 GB of memory and several minutes. On a computer with 8 GB of memory this can take much longer, so that it seems to hang.
- The old "classic" solver of `conda` (the default before conda 23.10, or if `conda config --show solver` shows `classic`) does not finish at all.

So please use `micromamba`, and follow the [installation instructions](#from-conda). Note that `mamba` version 1 (from Miniforge before 25.3.1) is as slow as `conda`.


### 12. I have an NVIDIA GPU, but `micro_sam` runs on the CPU.
Check the output of `micro_sam info`. If it shows a warning that PyTorch cannot use the GPU, the installed PyTorch version only supports the CPU, or it does not support your NVIDIA driver. This happens if your driver does not support CUDA 13. The command `nvidia-smi` shows the CUDA version that your driver supports.

Update the driver, and then create the environment again. If you cannot update the driver, create the environment with this command. It selects a PyTorch version for CUDA 12 that supports your driver, on Linux and on Windows:
```bash
micromamba create -n sam2 -c conda-forge "micro_sam>=2" "pytorch=*=cuda*"
```

If you installed via pip on Windows, install PyTorch for your GPU from [pytorch.org](https://pytorch.org/get-started/locally/), see the [pip installation instructions](#from-pip).


### 13. The installation succeeded, but I have an old version of `micro_sam`.
Check your version with `micro_sam --version`. `micromamba` installs an older version without an error if the current version cannot be installed together with the other packages. This happens for example if you install `micro_sam` in an existing environment with Python 3.10 (`micro_sam` 2 needs Python 3.12 or newer).
Create a new environment with the commands from the [installation instructions](#from-conda). They contain `"micro_sam>=2"`, which gives you an error instead of an old version.


## Usage questions


### 1. I have some microscopy images. Can I use the annotator tool for segmenting them?
Yes. You can use the annotation tools to:
- segment objects in 2d images, automatically, interactively or both.
- segment entire objects in 3d volumes, automatically, interactively or both.
- track objects over time in timeseries data.
- segment objects in a series of 2d or 3d images.
- classify objects and pixels.

If the provided models do not work well enough, you can also finetune the Segment Anything / `micro_sam` models on your own microscopy data. You must annotate a few objects before you start the supervised finetuning. A few annotated objects can be enough to improve the interactive segmentation.


### 2. Which model should I use for my data?
We provide the original SAM2 models (`hvit_t`, `hvit_s` and `hvit_l`) and the μSAM2 models: `hvit_t_cells`, `hvit_s_cells` and `hvit_l_cells` for cells and nuclei in light microscopy and neurites in electron microscopy (2d and 3d), `hvit_s_em_mito` for mitochondria and `hvit_s_em_nuclei` for nuclei in electron microscopy.
First try the μSAM2 model that best fits your segmentation task. If your segmentation problem does not match these descriptions, or if these models do not work well, you can try one of the original SAM2 models for interactive segmentation, or finetune a model on your data.
The letter after `hvit` denotes the size of the image encoder: `t` (tiny), `s` (small) and `l` (large). The smaller models are faster, the larger models are more accurate, especially for automatic segmentation.
You can find more information on model choice [here](#choosing-a-model).


### 3. I have high-resolution microscopy images, `micro_sam` does not seem to work.
The model resizes every input to 1024 x 1024 pixels. In a much larger image, this makes the objects very small and the results worse. `micro_sam` uses tiling to prevent this: it cuts the input image into tiles of a fixed size (with a fixed overlap) and runs the model on the individual tiles.
Tiling is turned on by default for images that are larger than 768 pixels, with a tile shape of 512 x 512 and an overlap of 128 pixels. You can change the tile shape and the overlap:
- In the annotation tools, set `Tiling` to `yes` and adjust `Tile X`, `Tile Y`, `Overlap X` and `Overlap Y` in the `Embedding Settings`.
- In a python script, pass them as tuples, e.g. `tile_shape=(1024, 1024), halo=(256, 256)`. The overlap is called `halo` in python. See also the [wholeslide annotator example](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/annotator_2d.py).
- In the command line, pass them with `--tile_shape` and `--overlap`, e.g. `--tile_shape 1024,1024 --overlap 256,256` for `micro_sam annotator segmentation` and `micro_sam inference segmentation`. You can also separate the values by spaces: `--tile_shape 1024 1024`. Pass `--tile_shape none` to turn tiling off.
> NOTE: Use an overlap that is larger than half of the maximal radius of the objects you want to segment.

An object that crosses a tile border is not cut: `micro_sam` continues it in the next tile. In python, set `extend_over_tiles=False` to turn this off.


### 4. The computation of image embeddings takes very long in napari.
The image encoder computes the image embeddings first, and `micro_sam` can store them on disk. On a CPU, this step takes long for 3d data or timeseries. The progress bar at the bottom right of napari shows the progress. If you have access to a GPU without a graphical interface, for example on a computer cluster or in the cloud, precompute the embeddings there. Then copy them to your computer.
- Use the command `micro_sam precompute-embeddings` for this. It is part of the installation. Set the location of the embeddings with the `-e` / `--embedding_path` argument.
- In the napari tools, enter a path in `Embeddings Save Path` in the `Embedding Settings` to save the embeddings. Then the tool does not have to compute them again. To load saved embeddings, enter their path in the same field.


### 5. Can I use `micro_sam` on a CPU?
Yes. Interactive segmentation of a 2d image is fast on a CPU after the embeddings are computed. The default model `hvit_l_cells` is slower than the smaller models, so use a smaller model, for example `hvit_s_cells`, if the embeddings take too long. Computing the embeddings, automatic segmentation, and segmenting or tracking objects in volumes and timeseries take longer without a GPU. Automatic prompt generation (APG) for volumes and timeseries is slow without a GPU.


### 6. I generated some segmentations from another tool, can I use it as a starting point in `micro_sam`?
Yes. You can save and load the `committed_objects` layer, to correct a segmentation from another tool (e.g. Cellpose) or to save intermediate results. To save the layer, select `File` -> `Save Selected Layers...` in the napari menu bar (see the tutorial videos for details). To load it again, pass it with the `segmentation_result` parameter: as a file path in the CLI, or as an array in a python script (2d and 3d segmentation).
In an open annotation tool, first compute the embeddings and delete the empty `committed_objects` layer. Then load the segmentation as a labels layer, convert it to `uint32`, and rename it to `committed_objects`.


### 7. I am using `micro_sam` for segmenting objects. I would like to report the steps for reproducibility. How can this be done?
The current version cannot save the annotation steps. The previous version could save the annotation steps and the segmentation results to a Zarr file. See [this issue](https://github.com/computational-cell-analytics/micro-sam/issues/408) for the status.
For automatic segmentation, write the result to an OME-Zarr file with `micro_sam inference segmentation`. The label image then stores the version, the model and all parameters, see [provenance metadata](#provenance-metadata).


### 8. I want to segment objects with complex structures. Both the default Segment Anything models and the `micro_sam` generalist models do not work for my data. What should I do?
`micro_sam` supports positive and negative point prompts, box prompts, polygons and scribbles. You can combine these prompts to improve the segmentation quality. If this is not enough, you can finetune a model on your data (see the next section on [finetuning](#fine-tuning-questions)). We recommend these steps: a) find the provided model that works best on your data, b) use this model as the starting point to train your own specialist model.


### 9. I am using the annotation tool and napari outputs the following error: `While emmitting signal ... an error ocurred in callback ... This is not a bug in psygnal. See ... above for details.`
This message shows an internal error in `micro_sam`. The usual cause is inconsistent annotations. Clear the annotations to fix it.
We want to remove these errors. Please [open an issue](https://github.com/computational-cell-analytics/micro-sam/issues/new/choose) and describe the steps that caused the error.


### 10. The objects are not segmented in my 3d data using the interactive annotation tool.
Check these points:
- Make sure that you use the latest version of `micro_sam`. For an installation from source, pull the latest commit from main. For an installation from conda, run `micromamba update micro_sam`. For an installation from pip, run `pip install --upgrade micro_sam`.
- Make sure that the tool reads your data as a 3d volume. You can check and change this in the embedding menu. The axes of a 3d image must have the python order, ZYX.
- Try a different model, and add prompts in more slices of the object before you segment it with `Apply to Volume`.


### 11. I have very small or fine-grained structures in my high-resolution microscopic images. Can I use `micro_sam` to annotate them?
The models do not work well for very small or fine-grained objects (e.g. filaments). For these objects, tiling can improve the results (see question 3 above for details).


### 12. napari seems to be very slow for large images.
It is slow to edit (draw or erase) very large 2d images or 3d volumes, because napari stores the layers in memory. This is a limitation of napari.


### 13. While computing the embeddings (and / or automatic segmentation), a window stating: `"napari" is not responding` pops up.
This can happen during long computations. Wait until the computation finishes.


### 14. I have 3d RGB microscopy volumes. How does `micro_sam` handle these images?
The expected shape of a 3d volume with channels is `(Z, Y, X, C)`, with the channels in the last axis. If the channels are in another axis, set `Image Dimensions` to `3d` in the `Embedding Settings`, or pass `ndim=3` in python. A volume with 2 or 4 channels is mapped to 3 channels: 2 channels are padded with an empty channel, and of 4 channels the first 3 are used. A volume with a single channel is replicated to 3 channels, because the model expects 3-channel inputs.


### 15. I want to use a model stored in a different directory than the `micro_sam` cache. How can I do this?
The `micro_sam` command line tools (`micro_sam annotator`, `micro_sam inference` and `micro_sam precompute-embeddings`) accept the argument `-c` / `--checkpoint` to pass a model checkpoint. If you start a `micro_sam` annotator from the `napari` plugin menu, you can provide the path to the model checkpoint under the `Embedding Settings` drop-down in the `Custom Weights Path` option. In python, pass it as `checkpoint_path` for the annotation tools and as `checkpoint` for `get_predictor_and_segmenter`.

The model size is read from the checkpoint, so you do not have to match it with the model type.

For automatic segmentation, the model also needs its decoder. Give a checkpoint that holds the decoder, such as the `best.pt` of joint or automatic training, or a model file with its decoder file next to it: for example `hvit_t_cells.pt` with `hvit_t_cells_decoder.pt`. The decoder file is found by its name. In python and in the command line of the annotators, you can also give the decoder file with `decoder_path` (`--decoder_path`).


### 16. Some parameters in the annotation tools are unclear to me.
All widgets have tooltips. Move the mouse over the name of an option to see a short description of it.


### 17. I want to use an older version of the pretrained models.
The SAM1 models of the previous version are available in the `micro_sam.v1` subpackage, the `micro_sam v1` command line tools and the object and pixel classification tools. You can find all of them [here](#models-of-the-previous-version).
The segmentation and tracking annotators do not support these models any more. To use them there, install an older version of `micro_sam` in a new environment, with `pip install "micro_sam<2"` or `micromamba create -n sam -c conda-forge "micro_sam<2"`.


### 18. I would like to evaluate the instance segmentation quantitatively. Can you suggest how to do that?
`micro_sam v1 evaluate` computes the mean segmentation accuracy (introduced in the Pascal VOC challenge) of predicted instance segmentations with the corresponding ground-truth annotations. It works for segmentations from any method, also from the μSAM2 models. The command is part of the `v1` tools because we did not port it to version 2, but it only compares label images and does not load a model. See [the μSAM publication](https://www.nature.com/articles/s41592-024-02580-4) (`Methods` -> `Inference and evaluation`) and `micro_sam v1 evaluate --help` for more details.


### 19. I get `RuntimeError: GET was unable to find an engine to execute this computation` or `CUDA error: no kernel image is available for execution on the device` on a V100 GPU (*"or any older GPU"*).
PyTorch versions built for CUDA 13 (and the PyTorch packages for CUDA 13 on PyPI) do not support older GPUs such as the V100 any more.
There are three solutions:
- micromamba: create the environment with `micromamba create -n sam2 -c conda-forge "micro_sam>=2" "pytorch=*=cuda*" "cuda-version=12"`.
- pip: install PyTorch from the `cu126` index before installing `micro_sam`: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.
- Run on CPU (slower, but works).

### 20. The automatic instance segmentation does a very poor job for my microscopy images.
There are several possible reasons. Choose the best settings for your image:
- First, choose the most suitable model for your image type and segmentation task:
    - `hvit_l_cells`, the most accurate model, for any cell or nucleus segmentation task in light microscopy or related tasks such as segmentation of organoids or similar structures.
    - `hvit_s_em_mito` for segmenting mitochondria and `hvit_s_em_nuclei` for segmenting nuclei in electron microscopy.
- Try the other automatic segmentation methods: APG is often more accurate than AIS, see [the automatic segmentation methods](#apg).
- Pass multi-channel images in a format and channel order that `micro_sam` supports:
    - If your image has 2 or 3 channels you can use it as is. The channels must be given in the last axis.
        - If one fluorescent marker stains the cytosol or the membrane and another marker stains the nucleus, pass the cytosol / membrane marker as the first channel and the nucleus marker as the second channel.
    - If your image has more than 3 channels, reduce them to 3. Select the most relevant channels (see the previous item), or combine channels, for example with an average.
- Large images are tiled by default (see question 3 above). If the objects are very large or very small compared to the tiles, change the tile shape and the overlap.
- If your image contains very small objects that you want to segment then decrease the minimum object size by passing a low value (e.g. 10) for `min_size` to the CLI / python function you are using.

If none of these steps help, the available `micro_sam` models probably do not fit your data. You can still use `micro_sam` for your segmentation problem, but you must fine-tune your own model (see the next section).


### 21. How can I open CZI, LIF, ND2 or other microscopy formats in the annotation tools?
The annotation tools work with the image layers in napari. To open your format, use a napari plugin that can read it:
- Install [ndevio](https://pypi.org/project/ndevio) and the [bioio](https://github.com/bioio-devs/bioio) reader for your format, for example `bioio-czi`, `bioio-lif` or `bioio-nd2`.
- Open the image in napari.
- Select the image layer in the `micro_sam` widget.

These formats often contain axes of size 1. The annotation tools remove these axes.
The command line tools do not read these formats. To use them, convert the images to tif or OME-Zarr first.


## Fine-tuning questions

### 1. I have a microscopy dataset I would like to fine-tune Segment Anything 2 for. Is it possible using `micro_sam`?
Yes, you can finetune the μSAM2 and SAM2 models on your own dataset:
- Use `micro_sam train` in the command line, or the `micro_sam.v2.training` library, see [training your own model](#training-your-own-model).
- See the [tutorial notebook](https://github.com/computational-cell-analytics/micro-sam/blob/main/notebooks/finetuning.ipynb) and the [examples](https://github.com/computational-cell-analytics/micro-sam/tree/main/examples/finetuning) for finetuning scripts.


### 2. I would like to fine-tune Segment Anything 2 on free cloud services (e.g. Kaggle Notebooks), is it possible?
Yes, you can fine-tune Segment Anything on your custom datasets on [Kaggle Notebooks](https://www.kaggle.com/code/), which offers a free GPU. See our [tutorial notebook](https://github.com/computational-cell-analytics/micro-sam/blob/main/notebooks/finetuning.ipynb) for this. It also explains the installation on Kaggle.


### 3. What kind of annotations do I need to finetune Segment Anything 2?
You need instance segmentation labels, i.e. each object of interest in your microscopy images has an individual id to uniquely identify it. You can obtain them with `micro_sam`'s annotation tools. For training the decoder for automatic segmentation (the `automatic` and `joint` training modes), the segmentations must be dense (i.e. all objects per image are annotated). For training interactive segmentation only (the `interactive` mode), sparse segmentations (i.e. few objects per image are annotated) are fine. We also support finetuning for semantic segmentation (the `semantic` mode). For this you need class labels instead, i.e. each pixel has the id of its class, with 0 for the background.


### 4. I have finetuned Segment Anything 2 on my microscopy data. How can I use it for annotating new images?
You can load your finetuned model by entering the path to its checkpoint in the `Custom Weights Path` field in the `Embedding Settings` drop-down menu.
If you are using the python library you can specify this path with the `checkpoint_path` parameter of the annotation tools or the `checkpoint` parameter of `get_predictor_and_segmenter`, and in the command line with `-c` / `--checkpoint`.
A model that you trained in the `interactive` mode has no decoder, so you can use it for interactive segmentation, but not for automatic segmentation.


### 5. What is the background of the AIS (Automatic Instance Segmentation) feature in `micro_sam`?
`micro_sam` adds a segmentation decoder to the image encoder, for faster and accurate automatic instance segmentation. The decoder predicts the foreground, the directed distances to the object center and boundary, and the object boundaries. The post-processing derives the instances from these predictions, see [the automatic segmentation methods](#apg).


### 6. What is the background of the new APG (Automatic Prompt Generation) feature in `micro_sam`?
APG (automatic prompt generation) is an automatic instance segmentation method. It derives point prompts from the predictions of the segmentation decoder, and segments each object with these prompts with the interactive part of the model. You can use it with `micro_sam inference segmentation --engine apg` and with `segmentation_mode="apg"` in python. The annotation tools do not offer it. See [the automatic segmentation methods](#apg) for details.


### 7. I want to finetune only the Segment Anything 2 model without the additional instance decoder.
The decoder for automatic segmentation is optional. Train with the `interactive` mode to finetune only for interactive segmentation, with the `automatic` mode to finetune only the decoder and the image encoder, or with the `joint` mode for both. The training with the decoder takes longer, but you can then use AIS and APG. See [training your own model](#training-your-own-model) for details.


### 8. I have an NVIDIA RTX 4090 GPU with 24GB VRAM. Can I finetune Segment Anything 2?
Yes, finetuning is possible on most consumer-grade GPUs. The number of objects per image (`max_num_objects`, `--max_num_objects` in the command line) has the biggest impact on the GPU memory consumption and the quality of the finetuned model. The batch size, the patch shape and the model size also matter. If the training runs out of memory, reduce them, for example the number of objects per image.


### 9. I want to create a dataloader for my data, to finetune Segment Anything 2.
`micro_sam.v2.training.default_sam2_loader` creates the data loaders for image files (e.g. tif or png) and for container files (e.g. hdf5, zarr, n5, OME-Zarr), for all training modes, see [training your own model](#training-your-own-model).
It is based on `torch-em`. See the [tutorial notebook](https://github.com/constantinpape/torch-em/blob/main/notebooks/tutorial_create_dataloaders.ipynb) on how to create dataloaders using `torch-em` and the [documentation](https://github.com/constantinpape/torch-em/blob/main/doc/datasets_and_dataloaders.md) for details on creating your own datasets and dataloaders.
> NOTE: If your images are large and contain only a few annotated objects, use a [`sampler`](https://github.com/constantinpape/torch-em/blob/main/torch_em/data/sampler.py) to choose the patches with a valid segmentation. You can pass it to `default_sam2_loader` with the `sampler` argument.


### 10. How can I evaluate a model I have finetuned?
The options depend on your task and on the segmentation annotations that you have for your data.

- If you do not have annotations, validate the model visually with the [annotation tools](#annotation-tools).
- If you have segmentation annotations, use the `micro_sam` python library to evaluate the segmentation quality of different models. We provide functionality to evaluate the models for interactive and for automatic segmentation:
    - You can use `run_interactive_segmentation_2d` or `run_interactive_segmentation_3d` (both in `micro_sam.v2.evaluation.inference`) and `micro_sam.v2.evaluation.evaluation.run_evaluation_for_iterative_prompting` to evaluate models for interactive segmentation.
    - You can segment your images with `micro_sam inference segmentation` and evaluate the results with `micro_sam v1 evaluate` to evaluate models for automatic segmentation.

This [example notebook](https://github.com/computational-cell-analytics/micro-sam/blob/main/notebooks/inference_and_evaluation.ipynb) shows how to use the evaluation functionality.
