# Installation

There are four ways to install `micro_sam`:
- [From installer](#from-installer) to use the annotation tools without setting up python. This is the easiest option.
- [From pip](#from-pip) to use all functionality and install via pip.
- [From conda](#from-conda) to use all functionality and install in an encapsulated environment.
- [From source](#from-source) for setting up a development environment to use the latest version and to change and contribute to our software.

You can find more information on the installation and how to troubleshoot it in [the FAQ section](#installation-questions).


## From installer

The installer sets up everything that you need for the annotation tools, including python. Download the file for your system from [the latest release](https://github.com/computational-cell-analytics/micro-sam/releases/latest):
- Windows: `uSAM2-Windows.exe`. Double-click the file and click on `Install`. If Windows shows the message "Windows protected your PC", click on `More info` and then on `Run anyway`.
- Mac: `uSAM2-macOS.dmg`. Open the file and double-click `Install μSAM2`. If macOS blocks it, open `System Settings`, go to `Privacy & Security` and click on `Open Anyway`.
- Ubuntu and Debian: `uSAM2-Ubuntu.deb`. Double-click the file and click on `Install`, which needs an administrator password. Then open `Install μSAM2` in your applications.
- Other Linux systems, or without an administrator password (x86_64 or aarch64): `uSAM2-Linux.sh`. Open a terminal in the download folder and run `bash uSAM2-Linux.sh`. To install it on another disk, add the option `--prefix <folder>`, and use the same option to update or remove it.

Then start the annotation tool with the `μSAM2` icon on your desktop. The first start can take a minute.

The installer finds out if your computer has an NVIDIA GPU with a driver for CUDA 12 or newer and installs the matching version. It downloads about 1 GB for computers without an NVIDIA GPU and about 5 GB for computers with one. Only the Ubuntu package needs administrator rights. The installer does not change other python installations.

To update `micro_sam`, download the new installer and run it again. To remove it:
- Windows: open `Settings`, go to `Apps` and uninstall `μSAM2`.
- Ubuntu and Debian: right-click `Install μSAM2` in your applications and click on `Uninstall μSAM2`. Then remove the package `usam2-installer`.
- Mac and other Linux systems: run the installer with the option `--uninstall`, e.g. `bash uSAM2-Linux.sh --uninstall`. On a Mac, open the `.dmg` file, type `bash ` in a terminal, drag `Install μSAM2` into it, and add ` --uninstall`.

The models that you have downloaded stay on your computer.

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

Note: when using pip you have to manage your python environments yourself. For example, you could create a conda environment and install `micro_sam` via pip in there, or use `venv` for this.
[uv](https://docs.astral.sh/uv/) is a faster alternative to pip that also creates the environment for you:
```bash
uv venv --python 3.12
uv pip install "micro_sam[all]"
```

Check these points for your system before you install via pip:
- Windows with an NVIDIA GPU: the PyTorch packages on PyPI only support the CPU on Windows. Install PyTorch for your GPU from [pytorch.org](https://pytorch.org/get-started/locally/) first, e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`, and then install `micro_sam`.
- Older NVIDIA GPUs (e.g. V100): the default PyTorch packages on PyPI do not support them any more. Install PyTorch from the `cu126` index as described above.
- Mac with an Intel CPU: PyPI has no recent PyTorch packages for these computers. Install `micro_sam` [from conda](#from-conda) instead.

The `Sharp` upsampling option of the classification tools and of `Show Features` needs [AnyUp](https://github.com/wimmerth/anyup). It is not available on PyPI or conda-forge, so it has to be installed from GitHub:
```bash
pip install git+https://github.com/wimmerth/anyup
```
To use the SAM1 `vit_t` (MobileSAM) model of the previous version (`micro_sam.v1`), you have to additionally install [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) in the environment where `micro_sam` was installed via pip. It is not available on PyPI, so it has to be installed from GitHub:
```bash
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
```

## From conda

`conda` is a python package manager. We recommend to install it via [Miniforge](https://conda-forge.org/download/), which also provides `mamba`, a faster drop-in replacement for `conda`. You can also look into our [installation FAQs](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#faq) to set it up on your system.
We recommend to use `mamba` from a recent Miniforge (version 25.3.1 or newer) or `micromamba` to install `micro_sam`. `conda` needs a lot more time and memory to install `micro_sam` (see [the installation FAQ](#installation-questions)). If you use `conda`, replace `mamba` by `conda` in the commands below.

**IMPORTANT**: Do not install `micro_sam` in the base conda environment. Create a new environment for it, as described below. Do not use the `defaults` channel of Anaconda or Miniconda, only `conda-forge`.

Create a new environment with `micro_sam` (here called `micro-sam`) with the command for your system:
- Computers without an NVIDIA GPU (including Macs):
```bash
mamba create -n micro-sam -c conda-forge "micro_sam>=2" python=3.12
```
- Linux with an NVIDIA GPU:
```bash
mamba create -n micro-sam -c conda-forge "micro_sam>=2" python=3.12 "pytorch=*=cuda*" "cuda-version=12"
```
- Windows with an NVIDIA GPU:
```bash
mamba create -n micro-sam -c conda-forge "micro_sam>=2" python=3.12 "pytorch=*=cuda*"
```
and then activate it via
```bash
mamba activate micro-sam
```

The NVIDIA GPU commands make sure that a GPU version of PyTorch is installed. Without `"pytorch=*=cuda*"`, conda / mamba can install a PyTorch version that only supports the CPU, even on a computer with a GPU. `"cuda-version=12"` selects a PyTorch version that supports all NVIDIA drivers for CUDA 12 or newer and older GPUs such as the V100.
You can check that `micro_sam` uses the GPU with `micro_sam info`.

`"micro_sam>=2"` makes sure that you get the current version: if the current version cannot be installed together with other packages, e.g. in an existing environment, you get an error instead of an old version.

The `Sharp` upsampling option of the classification tools and of `Show Features` needs [AnyUp](https://github.com/wimmerth/anyup). Install it with pip in the conda environment, since it is not available on PyPI or conda-forge:
```bash
pip install git+https://github.com/wimmerth/anyup
```

## From source

To install `micro_sam` from source, we recommend to first set up an environment with the necessary requirements:
- [environment.yaml](https://github.com/computational-cell-analytics/micro-sam/blob/main/environment.yaml): to set up an environment on Windows, Linux or Mac OS.

To create one of these environments and install `micro_sam` into it follow these steps

1. Clone the repository:

```bash
git clone https://github.com/computational-cell-analytics/micro-sam
```

2. Enter it:

```bash
cd micro-sam
```

3. Create the respective environment:

```bash
conda env create -f environment.yaml
```

4. Activate the environment:

```bash
conda activate sam2
```

5. Install `micro_sam`:

```bash
pip install --no-deps -e .
```

The environment already contains all dependencies. `--no-deps` stops pip from installing the PyPI `sam2` on top of conda-forge's `sam-2`.
