## Install commands {#install-commands}

*Choose your operating system and your method*

**You can use `micro_sam` on any system, with or without a GPU.** All tools also work on a CPU, but they are slower. A GPU or a Mac with an M-series chip helps most for 3d segmentation and automatic tracking.

## What the commands do {#install-what}

The commands install μSAM2 into a virtual environment. An environment is a separate folder of python packages, so it does not change the other software on your machine. Activate the environment each time before you start `napari`. The μSAM2 annotation tools are a plugin in [napari](https://napari.org), so you open them from there.

## Check the installation {#install-check}

*Three quick tests*

- `micro_sam --version` shows a version that starts with 2.
- `micro_sam info` shows your GPU, if you have one.
- `napari` opens, and its `Plugins` menu contains `Segment Anything for Microscopy 2`.

## If the installation fails {#install-trouble}

*Four common causes*

- **The installation hangs at "Solving environment"**: Use micromamba and not conda. micromamba needs about 1 GB of memory for this step, and conda needs about 5 GB. See [the FAQ](#11-the-installation-hangs-at-solving-environment).
- **micro_sam does not find the GPU**: Update the NVIDIA driver and create the environment again. With pip on Windows, install PyTorch first. If you cannot update the driver, use the command in [the FAQ](#12-i-have-an-nvidia-gpu-but-micro_sam-runs-on-the-cpu).
- **napari crashes at the start on Linux**: Build the font cache again: `rm -rf ~/.cache/fontconfig && fc-cache -f`. See [the FAQ](#9-napari-crashes-with-a-segmentation-fault-fatal-python-error-segmentation-fault-when-i-open-one-of-the-micro_sam-annotators-linux).
- **The computer does not have enough memory**: We recommend more than 8 GB of RAM.
