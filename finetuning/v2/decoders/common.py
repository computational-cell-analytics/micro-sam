"""Shared settings of the decoder training scripts."""

import json
import os
import subprocess

import torch

DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data"
SAVE_ROOT = os.environ.get(
    "DECODER_SAVE_ROOT", "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/decoder_training"
)

# The settings of the automatic segmentation branch in the joint training (finetuning/v2/generalist/train_joint.py),
# except for the learning rate: the decoder is trained from scratch, with the rate of the decoder experiments.
LEARNING_RATE = 1e-4
BOUNDARY_DICE_WEIGHT = 0.5
# ReduceLROnPlateau on the validation loss, per epoch. The patience can be set per run.
SCHEDULER_FACTOR = 0.9
SCHEDULER_PATIENCE = 10
# The epochs of the joint training, per model family and backbone. The organelle models: the hvit_s values of
# finetuning/v2/generalist/em_organelles/run_training.py.
N_EPOCHS = {
    "cells": {"hvit_t": 75, "hvit_s": 73, "hvit_b": 82, "hvit_l": 79},
    "em_mito": {"hvit_s": 140},
    "em_nuclei": {"hvit_s": 160},
}
# The training data of a model family: the 'dataset_choice' of the joint training.
DATASET_CHOICES = {"cells": "all", "em_mito": "em_mito", "em_nuclei": "em_nucleus"}
# The packages that are installed from their working trees (editable installs). A job gets a copy of them.
FROZEN_PACKAGES = ("micro_sam", "torch_em", "elf")
FROZEN_VERSIONS = "frozen_versions.json"
# The batch size for 2D and the number of slices for 3D of the joint training, per GPU.
JOINT_BATCH_SETTINGS = {"hvit_t": (14, 14), "hvit_s": (12, 14), "hvit_b": (10, 10), "hvit_l": (8, 8)}


def set_start_method():
    """Use fork for the loader workers. Python 3.14 changed the default, which the datasets do not support."""
    torch.multiprocessing.set_start_method("fork", force=True)


def run_name(model_type, decoder):
    return f"{decoder}_{model_type}"


def model_family(model_type):
    """The family of a model, e.g. 'cells' for 'hvit_t_cells' or 'hvit_t' and 'em_mito' for 'hvit_s_em_mito'."""
    return model_type[7:] or "cells"


def dataset_choice(model_type):
    """The training data of a model: the data its encoder was trained on in the joint training."""
    return DATASET_CHOICES[model_family(model_type)]


def data_check_dir(choice):
    """The folder with the results of check_data.py for a 'dataset_choice'."""
    return os.path.join(SAVE_ROOT, "data_check" if choice == "all" else f"data_check_{choice}")


def n_epochs(model_type):
    """The number of epochs of the joint training of a model."""
    return N_EPOCHS[model_family(model_type)][model_type[:6]]


def build_loaders(batch_size_2d, z_slice, batch_size_3d=1, dataset_choice="all", n_workers=8, label_trafo_threads=6):
    """The loaders of the joint training (micro_sam.v2.training.train_joint_sam2).

    The targets have the channels instance ids, foreground, three directed distances (geodesic) and boundaries.
    The decoder training uses all but the first one, like the automatic segmentation branch of the joint training.
    Each validation dataset is limited to 50 samples.

    Returns:
        The training loader and the validation loader.
    """
    from micro_sam.v2.datasets.generalist_loader import _build_joint_datasets, _prepare_data_loader

    train_ds, val_ds = _build_joint_datasets(
        DATA_ROOT, [z_slice], dataset_choice, "geodesic", with_boundaries=True,
        label_trafo_threads=label_trafo_threads,
    )
    batch_size_per_group = {2: batch_size_2d} if batch_size_2d != batch_size_3d else None
    train_loader = _prepare_data_loader(
        train_ds, batch_size=batch_size_3d, shuffle=True, batch_size_per_group=batch_size_per_group,
        num_workers=n_workers,
    )
    val_loader = _prepare_data_loader(
        val_ds, batch_size=batch_size_3d, shuffle=False, batch_size_per_group=batch_size_per_group,
        num_workers=n_workers, deterministic=True,
    )
    return _without_persistent_workers(train_loader), val_loader


def _without_persistent_workers(loader):
    """Rebuild a loader so that its workers are restarted in every epoch.

    The host memory of the workers grows while they draw samples (the datasets take about 14 GB in the main
    process, which the forked workers copy step by step, plus per-dataset state). With persistent workers this
    accumulates over the epochs: the first training job ran out of memory (160 GB) in its fourth epoch.
    """
    import torch

    if loader.num_workers == 0 or not loader.persistent_workers:
        return loader
    shuffle = getattr(loader, "shuffle", None)
    if loader.batch_sampler is not None and loader.batch_size is None:  # Built with a batch sampler.
        new_loader = torch.utils.data.DataLoader(
            loader.dataset, batch_sampler=loader.batch_sampler, num_workers=loader.num_workers,
            pin_memory=loader.pin_memory, collate_fn=loader.collate_fn, worker_init_fn=loader.worker_init_fn,
            persistent_workers=False,
        )
    else:
        new_loader = torch.utils.data.DataLoader(
            loader.dataset, batch_size=loader.batch_size, sampler=loader.sampler, drop_last=loader.drop_last,
            num_workers=loader.num_workers, pin_memory=loader.pin_memory, collate_fn=loader.collate_fn,
            worker_init_fn=loader.worker_init_fn, persistent_workers=False,
        )
    if shuffle is not None:
        new_loader.shuffle = shuffle
    return new_loader


def log_host_memory(interval=900):
    """Print the host memory of this process and its children (the loader workers) every 'interval' seconds."""
    import threading
    import time

    import psutil

    def _log():
        process = psutil.Process()
        while True:
            time.sleep(interval)
            try:
                children = process.children(recursive=True)
                # PSS counts shared pages only once over all processes, unlike RSS.
                pss = sum(p.memory_full_info().pss for p in [process] + children) / 2 ** 30
                rss = process.memory_info().rss / 2 ** 30
                print(f"[memory] {time.strftime('%Y-%m-%d %H:%M:%S')} total pss {pss:.1f} GiB, "
                      f"main rss {rss:.1f} GiB, {len(children)} children", flush=True)
            except Exception as e:  # E.g. a worker that ended in between.
                print(f"[memory] failed: {e}", flush=True)

    threading.Thread(target=_log, daemon=True).start()


def describe_loader(loader):
    """Count the datasets, samples, batches and slices per group (2D or 3D with z slices) of a loader."""
    from micro_sam.v2.datasets.sampler import _build_group_map

    dataset = loader.dataset
    groups = {}
    for ds in dataset.datasets:
        group = groups.setdefault(str(ds.group_key), {"datasets": 0, "samples": 0})
        group["datasets"] += 1
        group["samples"] += len(ds)
    assert len(_build_group_map(dataset)) == sum(group["samples"] for group in groups.values())
    return {"groups": groups, "batches": len(loader), "samples": len(dataset)}


def _git_commit(folder):
    try:
        return subprocess.run(
            ["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def _git_state(folder):
    """The commit of a working tree and whether it has changes that are not committed."""
    try:
        status = subprocess.run(
            ["git", "-C", folder, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", folder, "branch", "--show-current"], capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None
    return {"commit": _git_commit(folder), "branch": branch, "modified": bool(status)}


def freeze_packages(code):
    """Copy the packages in FROZEN_PACKAGES to the code folder of a job and record their versions.

    The job has to run with the code folder in 'PYTHONPATH' to import the copies. Otherwise it imports whatever
    is checked out in the working trees at the time each process starts.
    """
    import importlib
    import shutil

    versions = {}
    for package in FROZEN_PACKAGES:
        source = os.path.dirname(os.path.abspath(importlib.import_module(package).__file__))
        shutil.copytree(source, os.path.join(code, package), ignore=shutil.ignore_patterns("__pycache__"))
        versions[package] = {"source": source, **(_git_state(source) or {})}
    write_json(os.path.join(code, FROZEN_VERSIONS), versions)
    return versions


def code_versions():
    """The versions of the code that runs: the frozen copies of a job, otherwise the working trees."""
    import micro_sam
    import torch_em

    versions = {"torch": torch.__version__}
    for package in (micro_sam, torch_em):
        folder = os.path.dirname(os.path.abspath(package.__file__))
        frozen = os.path.join(os.path.dirname(folder), FROZEN_VERSIONS)
        if os.path.exists(frozen):
            with open(frozen) as f:
                versions[package.__name__] = {"imported_from": folder, **json.load(f)[package.__name__]}
        else:
            versions[package.__name__] = {"imported_from": folder, **(_git_state(folder) or {})}
    return versions


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
