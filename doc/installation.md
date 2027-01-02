# Installation

There are three ways to install `micro_sam`:
- [From pip](#from-pip): install all functionality with pip.
- [From conda](#from-conda): install all functionality in a separate environment.
- [From source](#from-source): set up a development environment. Use this to get the latest version, or to change our software and contribute to it.

You can find more information on the installation and solutions for common problems in [the FAQ section](#installation-questions).


## From installer (coming soon)

We plan to release new installers for Windows, macOS and Linux. They are not available yet. You can follow the progress in [this pull request](https://github.com/computational-cell-analytics/micro-sam/pull/1522).


## From pip

`pip` is the default python package manager. You can install `micro_sam` via pip with the command:
```bash
pip install "micro_sam[all]"
```
This includes the napari annotation tools.

For a headless installation, for example on a server or a cluster, install `micro_sam` without napari and Qt:
```bash
pip install micro_sam
```
The headless installation contains the command line interface and the python library for promptable and automatic segmentation, tracking, classification, training and model export. It does not contain the annotation tools.

You can install `micro_sam` with any tool that manages python environments. You need Python 3.12, 3.13 or 3.14. These are the commands for some common tools:
- [venv](https://docs.python.org/3/library/venv.html) is part of Python. It uses the Python version on your computer:
```bash
python -m venv .venv
source .venv/bin/activate
pip install "micro_sam[all]"
```
- [uv](https://docs.astral.sh/uv/) is a faster alternative to pip. It also installs Python for you:
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install "micro_sam[all]"
```
- [Pixi](https://pixi.prefix.dev/latest/) manages the packages of a project. It installs `micro_sam` from conda-forge and not from PyPI:
```bash
pixi init sam2
cd sam2
pixi add "micro_sam>=2"
```

On Windows, activate the environment of `venv` or `uv` with `.venv\Scripts\activate`.
Then start napari with the command `napari`. With Pixi, use `pixi run napari`.

Check these points for your system before you install via pip:
- Windows with an NVIDIA GPU: the PyTorch packages on PyPI only support the CPU on Windows. Install PyTorch for your GPU from [pytorch.org](https://pytorch.org/get-started/locally/) first, e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130`, and then install `micro_sam`. This command needs an NVIDIA driver that supports CUDA 13.
- Older NVIDIA GPUs (e.g. V100): the default PyTorch packages on PyPI do not support them any more. Install PyTorch with `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` first, and then install `micro_sam`.
- Mac with an Intel CPU: PyPI has no recent PyTorch packages for these computers. Install `micro_sam` [from conda](#from-conda) instead.

See [optional packages](#optional-packages) for the packages that some functions need.

## From conda

We recommend the package manager [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) to install `micro_sam` from the `conda-forge` channel. If you have not used a package manager before, [this FAQ entry](#0-i-am-not-familiar-with-conda-mamba-micromamba-and-would-like-to-get-started-with-a-python-package-manager) explains how to install it.
You can also use `mamba` or `conda`. Write `mamba` or `conda` instead of `micromamba` in the commands below. `conda` needs much more time and memory, see [this FAQ entry](#11-the-installation-hangs-at-solving-environment).

**IMPORTANT**: Do not install `micro_sam` in the base conda environment. Create a new environment for it, as described below. Do not use the `defaults` channel of Anaconda or Miniconda, only `conda-forge`.

Create a new environment with `micro_sam` (here called `sam2`). The command is the same for all systems, with or without an NVIDIA GPU:
```bash
micromamba create -n sam2 -c conda-forge "micro_sam>=2"
```
and then activate it via
```bash
micromamba activate sam2
```

Check that `micro_sam` uses your GPU with `micro_sam info`. If it does not, see [the FAQ](#12-i-have-an-nvidia-gpu-but-micro_sam-runs-on-the-cpu).

`"micro_sam>=2"` makes sure that you get version 2 or newer. Without it, you can get an old version without a warning.

See [optional packages](#optional-packages) for the packages that some functions need.

## Optional packages

Some functions need packages that are not available on PyPI or conda-forge. Install them from GitHub in your environment. This needs `git`. An installation from source already contains them.

- The `Sharp` upsampling option of the classification tools and of `Show Features` needs [AnyUp](https://github.com/wimmerth/anyup):
```bash
pip install git+https://github.com/wimmerth/anyup
```
- The SAM1 `vit_t` (MobileSAM) models of the previous version (`micro_sam.v1`) need [MobileSAM](https://github.com/ChaoningZhang/MobileSAM):
```bash
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
```

## From source

To install `micro_sam` from source, first set up an environment with the requirements:
- [environment.yaml](https://github.com/computational-cell-analytics/micro-sam/blob/main/environment.yaml): the environment for Windows, Linux and macOS.

Follow these steps to create the environment and to install `micro_sam` into it:

1. Clone the repository:

```bash
git clone https://github.com/computational-cell-analytics/micro-sam
```

2. Enter it:

```bash
cd micro-sam
```

3. Create the environment:

```bash
micromamba env create -f environment.yaml
```

If you already have an environment with the name `sam2`, choose another name: e.g. `micromamba env create -n sam2-dev -f environment.yaml`. Then use this name in step 4.

4. Activate the environment:

```bash
micromamba activate sam2
```

5. Install `micro_sam`:

```bash
pip install --no-deps -e .
```

The environment already contains all dependencies. `--no-deps` stops pip from installing the PyPI `sam2` on top of conda-forge's `sam-2`.
