"""Automatic instance segmentation (AIS) evaluation of a decoder trained on a frozen uSAM2 encoder.

The decoder is scored on the test data of the automatic segmentation panels of Figures 2 and 3 of the micro-sam2 paper
(Extended Data Figure 1 uses the same datasets), with the evaluation pipeline of
'finetuning/v2/evaluation/evaluate_automatic_segmentation.py': the same test samples and crops, padding, upscaling,
tiling of large images, postprocessing and metrics. In-domain datasets outside the panels are scored as well
(SUPPLEMENT_DATASETS).

The decoder model ('FrozenEncoderHieraU') takes three channels in [0, 1], resizes them to 1024 pixels inside the
model, and returns the five channels foreground, three directed distances and boundaries. The decoder was trained on
stacks of 14 slices, so volumes are processed in blocks of 10 + 2 * 2 slices (Z_TILE, Z_HALO).

Postprocessing: without '--params' the library defaults of hvit_t_cells (see DEFAULT_MODEL_TYPE), which were tuned
for an earlier decoder. With '--params' the parameters that 'tune_decoder.py' found for the checkpoint: the best
ones over the tuning datasets of a setting (2d, 3d, dense), with the 'min_size' of the dataset where it has tuning
data.

Inference scale: a session can hold an inference scale per dataset ('tune_decoder.py scale', see
`common.INFERENCE_SCALES` of the evaluation). With '--params', a dataset with a stored scale is segmented at this scale
and the result holds it ('inference_scale'). A dataset without a stored scale runs at scale 1.

APG ('--mode apg', sparse volumes only): the decoder proposes the prompts from its own prediction, the one of the AIS
evaluation, and the SAM2 model of the registry model whose image encoder the decoder was trained on segments them
(`VolumePromptGenerator`). The parameters are the library defaults of that registry model: the APG search of the
decoders is for 2d only. '--params' then only gives the session with the inference scales of APG.

Usage:

    # Score the first two samples of every dataset with the current best checkpoint.
    python evaluate_decoder.py --checkpoint <root>/checkpoints/hiera_u_hvit_t_cells/best.pt --n_samples 2 \\
        --skip_failed -e <root>/evaluation/smoke
    # The datasets of one setting with tuned parameters.
    python evaluate_decoder.py --checkpoint <staged checkpoint> --params <tuning>/3d/best_parameters.json \\
        --datasets <datasets>

'submit_checkpoint_evaluation.py' submits the parameter search and the full evaluation as Slurm jobs.

The decoder of the checkpoint is copied to '<experiment>/checkpoints/' first, since the training overwrites 'best.pt'.
The checksum of the training checkpoint names the result files ('<dataset>_micro_sam2_hvit_t_ais_default_ckpt-
<checksum>.csv').
"""

import argparse
import ast
import functools
import importlib
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np

# Without expandable segments, the blocks of 14 slices do not fit into 10 GB of GPU memory (fragmentation).
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import common  # noqa: E402
from common import DATA_ROOT, SAVE_ROOT  # noqa: E402, F401

HERE = os.path.dirname(os.path.abspath(__file__))

# The model type that names the result files and selects the default postprocessing parameters. 'hvit_t' uses the
# defaults of the cells models, i.e. those of 'hvit_t_cells' (micro_sam._model_settings.DEFAULT_POSTPROCESSING).
# These AIS defaults were tuned for an earlier decoder; '--params' replaces them with tuned parameters.
DEFAULT_MODEL_TYPE = "hvit_t"

# The z tile and halo of volumes: blocks of 10 + 2 * 2 = 14 slices, the number of slices of the training. The y and x
# tiles are the ones of the evaluation (384 + 2 * 64 = 512 pixels, the size of the training patches).
Z_TILE, Z_HALO = 10, 2
VOLUME_TILING = {"tile_shape_3d": (Z_TILE, 384, 384), "halo_3d": (Z_HALO, 64, 64)}

# The size that APG pads y and x of the volumes of a dataset to. APG magnifies the small crops of bbbc050 too much.
APG_PAD_YX = {"bbbc050": 512}

# The datasets outside the figure panels that are scored as well: (dataset, panel). They are in-domain. xpress is
# not in the neurite panel because its test data is a single slab of 20 slices.
SUPPLEMENT_DATASETS = (
    ("platynereis_cells", "EM cells"), ("densecell", "EM cells"), ("synapsenet_compartments", "EM cells"),
    ("embedseg_platy_ish", "other"), ("xpress", "X-ray neurites"),
)


def _find_dir(*candidates):
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise RuntimeError(f"None of these folders exists: {candidates}.")


def _repo_root():
    import micro_sam
    return os.path.dirname(os.path.dirname(os.path.abspath(micro_sam.__file__)))


def evaluation_dir():
    """The evaluation code: the frozen copy of a Slurm job, or the one of the repository."""
    return _find_dir(os.path.join(HERE, "evaluation"), os.path.join(_repo_root(), "finetuning", "v2", "evaluation"))


@functools.lru_cache(maxsize=None)
def _import_from_evaluation(name):
    """Import a module of the evaluation folder and its 'common' module.

    The evaluation folder has a module 'common', like this folder. It is imported here under its own name and removed
    from 'sys.modules' afterwards, so that it does not shadow the 'common' module of this folder. A module is
    imported once: a second import would find it cached without its 'common'.
    """
    folder = evaluation_dir()
    saved = sys.modules.pop("common", None)
    sys.path.insert(0, folder)
    try:
        module = importlib.import_module(name)
        evaluation_common = sys.modules["common"]
    finally:
        sys.path.remove(folder)
        sys.modules.pop("common", None)
        if saved is not None:
            sys.modules["common"] = saved
    return module, evaluation_common


def import_evaluation():
    """The modules 'evaluate_automatic_segmentation' and its 'common'."""
    return _import_from_evaluation("evaluate_automatic_segmentation")


def import_search():
    """The modules 'parameter_search' and its 'common'."""
    return _import_from_evaluation("parameter_search")


def panel_datasets():
    """The datasets of the automatic segmentation panels of Figures 2 and 3.

    They are read from 'PANEL_DATASETS' of the plotting scripts, which set the in-domain and out-of-domain datasets of
    the figures. Extended Data Figure 1 uses the same datasets.

    Returns:
        A list of (dataset, figure, panel, domain).
    """
    folder = _find_dir(
        os.path.join(HERE, "for_paper"), os.path.join(_repo_root(), "scripts", "plotting", "v2", "for_paper")
    )
    datasets = []
    for figure in ("figure2", "figure3"):
        with open(os.path.join(folder, f"plots_for_{figure}.py")) as f:
            tree = ast.parse(f.read())
        panels = next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PANEL_DATASETS"
        )
        for panel, domains in panels.items():
            for domain, names in domains.items():
                datasets.extend((name, figure, panel, domain) for name in names)
    return datasets


def evaluation_datasets():
    """The panel datasets and the datasets of the supplement, as a list of (dataset, figure, panel, domain)."""
    return panel_datasets() + [(name, "supplement", panel, "ID") for name, panel in SUPPLEMENT_DATASETS]


def load_tuned_parameters(paths, checksum, allow_check=False):
    """Read the results of the tuning sessions ('best_parameters.json' of tune_decoder.py), keyed by setting.

    They must belong to the checkpoint with the given checksum. The result of a check on small grids is refused
    unless 'allow_check' is set.
    """
    tuned = {}
    for path in paths:
        with open(path) as f:
            entry = json.load(f)
        if entry["checksum"] != checksum:
            raise RuntimeError(f"{path} was tuned for the checkpoint {entry['checksum']}, not for {checksum}.")
        if (entry.get("check") or entry.get("n_samples")) and not allow_check:
            raise RuntimeError(f"{path} is the result of a check (small grid or few samples).")
        if entry["data"] in tuned:
            raise RuntimeError(f"Got two parameter files for '{entry['data']}'.")
        entry["session_folder"] = os.path.dirname(os.path.abspath(path))
        tuned[entry["data"]] = entry
    return tuned


def inference_scale_path(session_folder, mode, dataset):
    """The file with the inference scale of a dataset and mode in a tuning session ('tune_decoder.py scale')."""
    return os.path.join(session_folder, "inference_scale", mode, f"{dataset}.json")


def dataset_inference_scale(tuned, dataset, mode="ais"):
    """The inference scale that the session of a dataset stored for it, or None if it has none."""
    search, evaluation_common = import_search()
    setting = search.data_type(dataset)
    if setting not in tuned:
        return None
    path = inference_scale_path(tuned[setting]["session_folder"], mode, dataset)
    return evaluation_common.read_inference_scale(path) if os.path.exists(path) else None


def dataset_parameters(tuned, dataset):
    """The tuned parameters of a dataset: the best ones of its setting, with its own 'min_size' if it was tuned on."""
    setting = import_search()[0].data_type(dataset)
    if setting not in tuned:
        raise RuntimeError(f"No tuned parameters for '{dataset}': the '{setting}' session is missing.")
    params = dict(tuned[setting]["params"])
    if dataset in tuned[setting].get("min_size_per_dataset", {}):
        params["min_size"] = int(tuned[setting]["min_size_per_dataset"][dataset])
    return params


# The entries of a training checkpoint that the evaluation keeps.
def load_training_checkpoint(checkpoint_path):
    """Load the entries of a decoder training checkpoint that the evaluation needs."""
    from micro_sam.v2.models.segmentation_decoder import DECODER_CHECKPOINT_KEYS
    from micro_sam.v2.training import load_training_checkpoint as load_checkpoint

    checkpoint = load_checkpoint(checkpoint_path)
    keys = ("epoch", "best_metric", *DECODER_CHECKPOINT_KEYS)
    return {key: checkpoint[key] for key in keys if key in checkpoint}


def stage_checkpoint(checkpoint_path, experiment_folder):
    """Copy the decoder of a training checkpoint into the experiment folder and return the copy, its id and content.

    The training overwrites 'best.pt' and 'latest.pt', so the evaluation reads a fixed copy. The copy keeps only
    the entries that `load_training_checkpoint` returns. Its id is the checksum of the training checkpoint it was
    made from, so a checkpoint is staged once.
    """
    import torch

    _, evaluation_common = import_evaluation()
    folder = os.path.join(experiment_folder, "checkpoints")
    os.makedirs(folder, exist_ok=True)
    checkpoint_path = os.path.abspath(checkpoint_path)
    if os.path.exists(checkpoint_path + ".json"):  # A staged copy: it keeps the id of its training checkpoint.
        with open(checkpoint_path + ".json") as f:
            checksum = json.load(f)["checksum"]
        staged = os.path.join(folder, os.path.basename(checkpoint_path))
        if staged != checkpoint_path:
            shutil.copyfile(checkpoint_path + ".json", staged + ".json")
            shutil.copyfile(checkpoint_path, staged + ".tmp")
            os.replace(staged + ".tmp", staged)
        return staged, checksum, torch.load(staged, map_location="cpu", weights_only=True)

    # Read one copy, so that the checksum and the weights belong to the same file even if the training replaces it.
    tmp_path = os.path.join(folder, f".staging_{os.getpid()}.pt")
    shutil.copyfile(checkpoint_path, tmp_path)
    try:
        checksum = evaluation_common.checkpoint_checksum(tmp_path)
        checkpoint = load_training_checkpoint(tmp_path)
    finally:
        os.remove(tmp_path)
    run = os.path.basename(os.path.dirname(checkpoint_path))
    staged = os.path.join(folder, f"{run}_epoch{checkpoint['epoch'] + 1}_{checksum[:8]}.pt")
    if not os.path.exists(staged):
        torch.save(checkpoint, staged + ".tmp")
        os.replace(staged + ".tmp", staged)
    with open(staged + ".json", "w") as f:
        json.dump({
            "source": checkpoint_path, "checksum": checksum, "epochs_finished": checkpoint["epoch"] + 1,
            "best_metric": float(checkpoint.get("best_metric", float("nan"))),
            "encoder_model_type": checkpoint["encoder_model_type"], "decoder_config": checkpoint["decoder_config"],
            "staged": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)
    return staged, checksum, checkpoint


def load_decoder_model(checkpoint_path, device):
    """Load the SAM2 model and the trained decoder of a staged checkpoint for the evaluation.

    The prediction runs through the library, see `common.load_ais_model` and `common.predict_ais` in
    'finetuning/v2/evaluation'.

    Args:
        checkpoint_path: The staged copy of a checkpoint of the decoder training, see `stage_checkpoint`.
        device: The device for the models.

    Returns:
        The segmenter with the SAM2 model of the checkpoint ('encoder_model_type') and the decoder.
    """
    _, evaluation_common = import_evaluation()
    return evaluation_common.load_ais_model(checkpoint_path, device)


class VolumePromptGenerator:
    """APG for volumes with a Hiera-U decoder, with the interface of `AutomaticPromptGenerator` that the evaluation
    uses ('clear_state', 'initialize', 'generate').

    The library generator decodes the volume and computes the embeddings for the prompts in one pass. This class
    gives the decoder the Z blocks of the AIS evaluation (Z_TILE, Z_HALO). The planes are not tiled, other than in
    the AIS evaluation (VOLUME_TILING): the library generator does not tile.
    """

    def __init__(self, generator):
        self.generator = generator
        # `run` sets it per dataset, see APG_PAD_YX.
        self.pad_yx = None
        self._crop = None

    def clear_state(self):
        self.generator.clear_state()

    def initialize(self, volume, ndim=3, **kwargs):
        if ndim != 3:
            raise ValueError("The APG evaluation of the decoders is for volumes only.")
        self._crop = None
        if self.pad_yx and min(volume.shape[1:3]) < self.pad_yx:
            volume, self._crop, kwargs = self._pad(volume, self.pad_yx, kwargs)
        self.generator.initialize(volume, ndim=3, z_block=Z_TILE, z_halo=Z_HALO, **kwargs)

    def _pad(self, volume, size, kwargs):
        """Pad y and x of a volume to 'size' with the value that the normalization maps to zero.

        Args:
            volume: The volume, shape (Z, Y, X) or (Z, Y, X, C).
            size: The size in pixels that y and x are padded to.
            kwargs: The arguments of `initialize`.

        Returns:
            The padded volume.
            The slices of the volume in the padded volume.
            The arguments with the normalization bounds of the volume without the padding.
        """
        from micro_sam.v2.batched_inference import _volume_normalization_bounds
        from micro_sam.v2.util import model_norm_percentiles

        if kwargs.get("norm_bounds") is None:
            percentiles = model_norm_percentiles(self.generator._video_predictor)
            kwargs = {**kwargs, "norm_bounds": _volume_normalization_bounds(volume, percentiles=percentiles)}
        low = np.asarray(kwargs["norm_bounds"][0], dtype="float64")
        before = [max(0, size - s) // 2 for s in volume.shape[1:3]]
        shape = (volume.shape[0], *(max(size, s) for s in volume.shape[1:3]), *volume.shape[3:])
        padded = np.empty(shape, dtype=volume.dtype)
        padded[...] = low.reshape(-1) if volume.ndim == 4 and low.size == volume.shape[3] else low.ravel()[0]
        crop = (slice(None), *(slice(b, b + s) for b, s in zip(before, volume.shape[1:3])))
        padded[crop] = volume
        return padded, crop, kwargs

    def generate(self, **params):
        segmentation = self.generator.generate(**params)
        return segmentation if self._crop is None else segmentation[self._crop]


def load_apg_model(checkpoint, checkpoint_path, device):
    """Build the APG generator for volumes of a decoder checkpoint, see `VolumePromptGenerator`.

    Args:
        checkpoint: The loaded checkpoint of the decoder training.
        checkpoint_path: The staged copy of the checkpoint, see `stage_checkpoint`.
        device: The device for the models.

    Returns:
        The generator, and the checksum of the SAM2 weights that segment the prompts.
    """
    search, evaluation_common = import_search()
    # The defaults of the prompt generation are looked up by the model type: the ones of the registry model.
    encoder = checkpoint["encoder_model_type"]
    interactive = search.registry_weights(encoder)["interactive_checkpoint"]
    generator = evaluation_common.build_apg_segmenter(
        encoder, 3, device, decoder_path=checkpoint_path, interactive_checkpoint_path=interactive,
    )
    return VolumePromptGenerator(generator), evaluation_common.checkpoint_checksum(interactive)


def default_experiment_folder(checkpoint_path):
    return os.path.join(SAVE_ROOT, "evaluation", os.path.basename(os.path.dirname(os.path.abspath(checkpoint_path))))


def _is_out_of_memory(error):
    import torch
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def _result_tag(z_tile, z_halo):
    """The tag of the result files for a z-context other than the default one."""
    return None if (z_tile, z_halo) == (Z_TILE, Z_HALO) else f"z{z_tile}h{z_halo}"


def run(args):
    import torch

    evaluation, evaluation_common = import_evaluation()
    experiment_folder = args.experiment_folder or default_experiment_folder(args.checkpoint)
    staged, checksum, checkpoint = stage_checkpoint(args.checkpoint, experiment_folder)
    print(f"Checkpoint {staged} (epoch {checkpoint['epoch'] + 1}, checksum {checksum}).")

    datasets = args.datasets or [name for name, *_ in evaluation_datasets()]
    tuned = None
    if args.params:
        tuned = load_tuned_parameters(args.params, checksum, allow_check=args.n_samples is not None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name() if device == "cuda" else "CPU")
    checkpoint_id = checksum
    if args.mode == "apg":
        model, interactive_checksum = load_apg_model(checkpoint, staged, device)
        # The identity of an APG result covers the SAM2 weights and the decoder, like for the registry models.
        checkpoint_id = evaluation_common.combine_checkpoint_checksums(interactive_checksum, checksum)
    else:
        model = load_decoder_model(staged, device)
    del checkpoint

    shard = None if args.n_shards is None else (args.shard_index, args.n_shards)
    failed_path = os.path.join(experiment_folder, "failed.json")
    failed = {}
    if os.path.exists(failed_path):
        with open(failed_path) as f:
            failed = json.load(f)

    for dataset in datasets:
        ndim = 3 if dataset in evaluation_common.DATASETS_3D else 2
        predict_kwargs = (
            {"tile_shape_3d": (args.z_tile, 384, 384), "halo_3d": (args.z_halo, 64, 64)} if ndim == 3 else None
        )
        key = f"{dataset}_n{args.n_samples}" if args.n_samples else dataset
        start = time.time()
        try:
            evaluation_common.check_data_download(dataset, DATA_ROOT, download=False)
            if args.mode == "apg" and (ndim != 3 or dataset in evaluation_common.DATASETS_DENSE):
                raise ValueError(f"The APG evaluation of the decoders is for sparse volumes only, not '{dataset}'.")
            # Without tuned parameters the postprocessing uses the defaults of DEFAULT_MODEL_TYPE. APG uses the
            # library defaults of the registry model of the encoder.
            is_tuned = tuned is not None and args.mode == "ais"
            if args.mode == "apg":
                model.pad_yx = APG_PAD_YX.get(dataset)
            params = dataset_parameters(tuned, dataset) if is_tuned else None
            inference_scale = None if tuned is None else dataset_inference_scale(tuned, dataset, args.mode)
            if params is not None or inference_scale is not None:
                print(f"{dataset}: {params}, inference scale {inference_scale}")
            evaluation.run_evaluation(
                model, args.mode, dataset, DATA_ROOT, experiment_folder, DEFAULT_MODEL_TYPE, params, device,
                args.n_samples, checkpoint_id=checkpoint_id, tuned=is_tuned,
                result_tag=_result_tag(args.z_tile, args.z_halo), shard=shard,
                min_shape=evaluation.TRAINING_SCALE_MIN_SHAPE_2D.get(dataset), predict_kwargs=predict_kwargs,
                inference_scale=inference_scale,
            )
            failed.pop(key, None)
        except Exception as e:
            if not args.skip_failed:
                raise
            reason = "out of memory" if _is_out_of_memory(e) else f"{type(e).__name__}: {e}"
            print(f"FAILED {dataset}: {reason}")
            traceback.print_exc()
            failed[key] = {"reason": reason, "checksum": checksum, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            if device == "cuda":
                torch.cuda.empty_cache()
        print(f"{dataset}: {time.time() - start:.1f} s", flush=True)
        if failed or os.path.exists(failed_path):
            with open(failed_path, "w") as f:
                json.dump(failed, f, indent=2)


def freeze_code(folder):
    """Copy this folder, the evaluation code and the plotting scripts with the panel datasets for a Slurm job.

    The packages in `common.FROZEN_PACKAGES` are copied as well. A job has to run with the returned folder in
    'PYTHONPATH' to import them from the copy and not from their working trees.
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    code = os.path.join(folder, "jobs", f"code_{stamp}")
    shutil.copytree(HERE, code, ignore=shutil.ignore_patterns("__pycache__"))
    common.freeze_packages(code)
    shutil.copytree(
        evaluation_dir(), os.path.join(code, "evaluation"),
        ignore=shutil.ignore_patterns("__pycache__", "gpu_jobs", "optimization"),
    )
    for_paper = os.path.join(_repo_root(), "scripts", "plotting", "v2", "for_paper")
    os.makedirs(os.path.join(code, "for_paper"))
    for figure in ("figure2", "figure3"):
        shutil.copy(os.path.join(for_paper, f"plots_for_{figure}.py"), os.path.join(code, "for_paper"))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="The checkpoint of the decoder training.")
    parser.add_argument("-e", "--experiment_folder", default=None,
                        help="The output folder. Default: <DECODER_SAVE_ROOT>/evaluation/<training run>.")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="The datasets to evaluate. Default: the panel datasets of Figures 2 and 3 and the "
                        "supplement datasets.")
    parser.add_argument("--params", nargs="+", default=None,
                        help="The 'best_parameters.json' of the tuning sessions (tune_decoder.py). The datasets are "
                        "then segmented with the tuned parameters of their setting. Default: the library defaults.")
    parser.add_argument("--mode", default="ais", choices=("ais", "apg"),
                        help="The segmentation mode. APG is for sparse volumes and uses the library defaults; "
                        "'--params' then only gives the session with its inference scales.")
    parser.add_argument("--z_tile", type=int, default=Z_TILE, help="The z tile of volumes.")
    parser.add_argument("--z_halo", type=int, default=Z_HALO, help="The z halo of volumes.")
    parser.add_argument("--n_samples", type=int, default=None, help="Score only the first N samples, for a check.")
    parser.add_argument("--n_shards", type=int, default=None, help="Split the samples of a dataset into shards.")
    parser.add_argument("--shard_index", type=int, default=None, help="The shard that this call scores.")
    parser.add_argument("--skip_failed", action="store_true",
                        help="Continue with the next dataset after an error, e.g. out of GPU memory (see failed.json).")
    args = parser.parse_args()
    if (args.n_shards is None) != (args.shard_index is None):
        parser.error("Pass both --n_shards and --shard_index, or neither.")
    if args.mode == "apg" and (args.z_tile, args.z_halo) != (Z_TILE, Z_HALO):
        parser.error("--mode apg uses the default z tile and halo.")
    run(args)


if __name__ == "__main__":
    main()
