"""Evaluate the Gruen lab joint Hiera-U finetuning on the round 2 crops.

The models:
- 'registry': the registry 'hvit_t_cells' with its UNETR decoder, the model that users get.
- 'pretrained': the registry 'hvit_t_cells' with the pretrained Hiera-U decoder, the start of the finetuning.
- 'finetuned_best' and 'finetuned_latest': the checkpoints of the joint finetuning (train_gruen_lab.py).

Every model runs the same setup on every crop, the training crops and the validation crop:
- Automatic segmentation with AIS sparse (flow) and AIS dense (multicut), in 2d (slice by slice) and in 3d.
  The decoder runs directly on the raw data, tiled like the training patches: 384 + 2 * 64 pixels in y and x,
  4 + 2 * 2 slices in z. The predictions are stored in '<output_root>/predictions', to tune the
  postprocessing parameters on them. The postprocessing uses the default parameters of 'hvit_t_cells', or the parameters
  of '--params'.
- Interactive segmentation with iterative prompting, starting from a box or a point, in 2d and in 3d.
The scores are the mean segmentation accuracy (mSA) and the segmentation accuracy at IoU 0.5 (SA50), averaged over
the slices in 2d.
"""

import os
import json
import argparse

import h5py
import tifffile
import numpy as np
import pandas as pd
import imageio.v3 as imageio

import torch

from elf.evaluation import mean_segmentation_accuracy

from micro_sam.v2.normalization import normalize_raw
from micro_sam.v2.util import get_sam2_model, _download_finetuned_sam2_model
from micro_sam.v2.instance_segmentation import get_ais_segmenter, get_decoder
from micro_sam.v2.postprocessing import flow_instance_segmentation, multicut_segmentation
from micro_sam.v2.training.decoder_training import load_decoder_checkpoint
from micro_sam.v2.evaluation.inference import (
    get_prediction_dir_2d, get_prediction_paths_3d, run_interactive_segmentation_2d, run_interactive_segmentation_3d,
)

from train_gruen_lab import (
    EXPERIMENT_ROOT, CHANNEL_SETS, prepare_data, split_crops, get_decoder_checkpoint, get_run_name,
)

MODEL_NAMES = ("registry", "pretrained", "finetuned_best", "finetuned_latest")


def configure(model_type="hvit_t_cells", channels="all"):
    """Set the model family that is evaluated: the registry model, its Hiera-U decoder and the finetuned run.

    The module functions read MODEL_TYPE, BACKBONE and MODELS, so this is called once before the evaluation.
    """
    global MODEL_TYPE, BACKBONE, MODELS
    MODEL_TYPE, BACKBONE = model_type, model_type[:6]
    checkpoint_dir = os.path.join(EXPERIMENT_ROOT, "checkpoints", get_run_name(model_type, channels))
    MODELS = {
        "registry": None,
        "pretrained": get_decoder_checkpoint(model_type),
        "finetuned_best": os.path.join(checkpoint_dir, "best.pt"),
        "finetuned_latest": os.path.join(checkpoint_dir, "latest.pt"),
    }


def default_dirs(model_type, channels):
    """The default data and output folders in EXPERIMENT_ROOT. The first run (hvit_t_cells) keeps 'evaluation'."""
    suffix = "" if channels == "all" else f"_{channels}"
    output = "evaluation" if (model_type, channels) == ("hvit_t_cells", "all") else f"evaluation_{model_type}{suffix}"
    return os.path.join(EXPERIMENT_ROOT, f"data_round_2{suffix}"), os.path.join(EXPERIMENT_ROOT, output)


configure()
# The automatic methods and their AIS postprocessing mode.
AUTOMATIC_METHODS = {"ais_sparse": "sparse", "ais_dense": "dense"}
# The inference modes of the decoder: (tiled, (tile_shape, halo) per ndim).
# 'tiled': tiles of 512 pixels and blocks of 8 slices, as the training patches, each tile normalized on its own.
# 'full': whole 1024 x 1024 slices, normalized once per slice (2d) or block (3d), in blocks of 8 slices in 3d.
INFERENCE = {
    "tiled": (True, {2: ((384, 384), (64, 64)), 3: ((4, 384, 384), (2, 64, 64))}),
    "full": (False, {2: (None, None), 3: ((4, 1024, 1024), (2, 0, 0))}),
}
# Longer z-context in 3d: blocks of z_tile + 2 * z_halo slices, and the whole stack at once ('zall').
for _z_tile, _z_halo in ((6, 3), (8, 4), (12, 2)):
    INFERENCE[f"tiled_z{_z_tile}h{_z_halo}"] = (True, {3: ((_z_tile, 384, 384), (_z_halo, 64, 64))})
INFERENCE["tiled_zall"] = (True, {3: ((16, 384, 384), (0, 64, 64))})
# Smaller tiles: the model resizes every tile to 1024 pixels, so a smaller tile enlarges the cells more.
# 't256': 192 + 2 * 32 = 256 pixels, 't384': 256 + 2 * 64 = 384 pixels. In 3d the whole stack is one block.
INFERENCE["tiled_t256"] = (True, {2: ((192, 192), (32, 32)), 3: ((16, 192, 192), (0, 32, 32))})
INFERENCE["tiled_t384"] = (True, {2: ((256, 256), (64, 64)), 3: ((16, 256, 256), (0, 64, 64))})
# Test-time augmentation (2d): the decoder predicts the image and its flips in y, x and both, the predictions are
# flipped back and averaged. A flip reverses the directed distance of its axis; the sign of each distance channel of a
# flipped prediction is checked against the prediction of the original image (see predict_flipped).
TTA = {"tiled_tta": "tiled", "tiled_t384_tta": "tiled_t384"}
for _name, _base in TTA.items():
    INFERENCE[_name] = (INFERENCE[_base][0], {2: INFERENCE[_base][1][2]})
# Upscaled inference: the image is upscaled in y and x by this factor, so that the small cells cover more pixels,
# and the predictions are scaled back to the original size.
SCALE = {"tiled_up2": 2, "tiled_zall_up2": 2, "tiled_up1.5": 1.5}
for _name, _scale in SCALE.items():
    INFERENCE[_name] = INFERENCE[_name.rsplit("_up", 1)[0]]
PROMPTS = ("box", "point")
N_ITERATIONS = 8


def load_crops(data_dir, channels="all"):
    """Load the raw (Z, Y, X, C) uint16 crops and their labels, with the split of every crop."""
    train_paths, val_paths = split_crops(prepare_data(data_dir, channels))
    crops = []
    for path in sorted(train_paths + val_paths):
        with h5py.File(path, "r") as f:
            raw = np.moveaxis(f["raw"][:], 0, -1)  # (C, Z, Y, X) -> (Z, Y, X, C)
            labels = f["labels"][:]
        name = os.path.splitext(os.path.basename(path))[0]
        crops.append((name, "val" if path in val_paths else "train", raw, labels))
    return crops


def export_hiera_u_decoder(checkpoint, path):
    """Save the Hiera-U decoder of a checkpoint with its config and encoder, which `get_decoder` rebuilds it from."""
    state = {key: value for key, value in checkpoint["decoder_state"].items() if key.startswith("decoder.")}
    assert len(state) == len(checkpoint["decoder_state"]), sorted(set(checkpoint["decoder_state"]) - set(state))
    torch.save({
        "decoder_state": state, "decoder_config": checkpoint["decoder_config"],
        "encoder_model_type": checkpoint["encoder_model_type"],
    }, path)


def is_exported(path):
    """Whether the decoder file exists and names its encoder. The exports of older runs do not."""
    return os.path.exists(path) and "encoder_model_type" in torch.load(path, map_location="cpu", weights_only=False)


def get_weights(model_name, weight_dir):
    """Return the interactive (SAM2) weight file, the decoder weight file and the checkpoint epoch of a model.

    The joint checkpoints bundle both halves with the trainer state, so they are split into two files. The
    epoch names the export, so a newer 'best' or 'latest' checkpoint is exported again.
    """
    registry_path, _, registry_decoder_path = _download_finetuned_sam2_model(MODEL_TYPE)
    if model_name == "registry":
        return registry_path, registry_decoder_path, None

    # The checkpoints hold the torch_em datasets, which this loader does not rebuild.
    checkpoint = load_decoder_checkpoint(MODELS[model_name])
    assert checkpoint["encoder_model_type"] == MODEL_TYPE, checkpoint["encoder_model_type"]
    epoch = checkpoint["epoch"] + 1
    os.makedirs(weight_dir, exist_ok=True)
    decoder_path = os.path.join(weight_dir, f"{model_name}_epoch{epoch}_decoder.pt")
    if model_name == "pretrained":
        interactive_path = registry_path
    else:
        interactive_path = os.path.join(weight_dir, f"{model_name}_epoch{epoch}.pt")
        if not os.path.exists(interactive_path):
            torch.save({"model": checkpoint["model_state"], "model_type": BACKBONE}, interactive_path)
    if not is_exported(decoder_path):
        export_hiera_u_decoder(checkpoint, decoder_path)
    return interactive_path, decoder_path, epoch


def load_segmenter(interactive_path, decoder_path, device):
    """Load the SAM2 model and its Hiera-U decoder as the segmenter that runs both.

    The decoder decodes the features of the image encoder of the model. It is named after the registry model, so
    every model uses the default postprocessing parameters of MODEL_TYPE.
    """
    model = get_sam2_model(model_type=BACKBONE, input_type="images", device=device, checkpoint_path=interactive_path)
    decoder = get_decoder(MODEL_TYPE, checkpoint=decoder_path, device=device)
    return get_ais_segmenter(decoder, model=model, device=device)


def score(segmentation, labels):
    """Return mSA and SA50 of one image or volume."""
    msa, accuracies = mean_segmentation_accuracy(segmentation, labels, return_accuracies=True)
    return msa, accuracies[0]


def score_slices(segmentations, labels):
    """Return mSA and SA50 averaged over the slices that hold objects."""
    scores = [score(seg, gt) for seg, gt in zip(segmentations, labels) if gt.max() > 0]
    return tuple(float(np.mean(values)) for values in zip(*scores))


def predict_flipped(segmenter, raw, base):
    """2d prediction averaged over the flips of the image in y and x, returned as (5, Z, Y, X).

    The distance channels (1-3) of a flipped prediction that anti-correlate with the prediction of the original image
    are negated before averaging: a flip reverses the direction of its axis.
    """
    reference = predict(segmenter, raw, 2, base)
    predictions = [reference]
    for axes in ((1,), (2,), (1, 2)):  # The y and x axes of the (Z, Y, X, C) crop.
        flipped = np.flip(predict(segmenter, np.ascontiguousarray(np.flip(raw, axis=axes)), 2, base),
                          axis=tuple(a + 1 for a in axes)).copy()  # (5, Z, Y, X): y and x are axes 2 and 3.
        for channel in (1, 2, 3):
            mask = reference[0] > 0.5
            if mask.any() and np.corrcoef(flipped[channel][mask], reference[channel][mask])[0, 1] < 0:
                flipped[channel] *= -1
                print(f"TTA flip {axes}: channel {channel} negated")
        predictions.append(flipped)
    return np.mean(predictions, axis=0)


def predict(segmenter, raw, ndim, inference="tiled", normalization=None):
    """Predict the five decoder channels of a crop, slice by slice in 2d, returned as (5, Z, Y, X).

    'normalization' is a function that normalizes each slice of each tile, with shape (Y, X, C), to the range from
    0 to 1. By default the input is normalized between the percentiles of the model, over the image in 2d and over
    the volume in 3d.
    """
    if inference in TTA:
        assert ndim == 2, "Test-time augmentation is implemented for 2d."
        return predict_flipped(segmenter, raw, TTA[inference])
    scale = SCALE.get(inference)
    if scale is not None:
        from skimage.transform import resize

        shape = raw.shape
        upscaled = resize(
            raw.astype("float32"), (shape[0], round(shape[1] * scale), round(shape[2] * scale), shape[3]),
            order=1, preserve_range=True, anti_aliasing=False,
        )
        prediction = predict(segmenter, upscaled, ndim, inference.rsplit("_up", 1)[0], normalization)
        return resize(prediction, (prediction.shape[0],) + shape[:3], order=1, preserve_range=True).astype("float32")
    is_tiled, tiling = INFERENCE[inference]
    tile_shape, halo = tiling[ndim]
    # The segmenter takes the tiling in y and x and, for a volume, the block and the halo in z.
    kwargs = {"normalization": normalization}
    if ndim == 3:
        kwargs.update(z_block=tile_shape[0], z_halo=halo[0])
        tile_shape, halo = tile_shape[1:], halo[1:]
    if is_tiled:
        kwargs.update(tile_shape=tuple(tile_shape), halo=tuple(halo))
    # A volume with fewer slices than the block in z is padded to the block by reflection, as the decoder got it
    # in the search for the postprocessing parameters. The prediction of the padding is cut off.
    n_slices = raw.shape[0]
    if ndim == 3 and n_slices < kwargs["z_block"]:
        raw = np.pad(raw, ((0, kwargs["z_block"] - n_slices), (0, 0), (0, 0), (0, 0)), mode="reflect")
    predictions = []
    for data in (raw if ndim == 2 else [raw]):
        segmenter.initialize(data, ndim=ndim, **kwargs)
        predictions.append(np.asarray(segmenter.get_state()["prediction"], dtype="float32"))
        segmenter.clear_state()
    return np.stack(predictions, axis=1) if ndim == 2 else predictions[0][:, :n_slices]


def segment(prediction, ndim, mode, params=None):
    """Segment a (5, Z, Y, X) prediction, slice by slice in 2d."""
    kwargs = {"model_type": MODEL_TYPE, "verbose": False, **(params or {})}
    function = multicut_segmentation if mode == "dense" else flow_instance_segmentation
    if ndim == 3:
        return function(prediction, **kwargs).astype("uint32")
    return np.stack([function(prediction[:, z], **kwargs) for z in range(prediction.shape[1])]).astype("uint32")


def get_predictions(
    model_name, crops, interactive_path, decoder_path, device, output_root, inference="tiled", ndims=(2, 3),
):
    """Predict all crops in 2d and 3d, or load the stored predictions. Returns {(crop, ndim): prediction}."""
    subfolder = "predictions" if inference == "tiled" else f"predictions_{inference}"
    folder = os.path.join(output_root, subfolder, model_name)
    os.makedirs(folder, exist_ok=True)
    segmenter, predictions = None, {}
    for ndim in ndims:
        for name, _, raw, _ in crops:
            path = os.path.join(folder, f"{name}_{ndim}d.h5")
            if not os.path.exists(path):
                if segmenter is None:
                    segmenter = load_segmenter(interactive_path, decoder_path, device)
                prediction = predict(segmenter, raw, ndim, inference)
                tmp_path = f"{path}.{os.getpid()}.tmp"
                with h5py.File(tmp_path, "w") as f:
                    f.create_dataset("prediction", data=prediction.astype("float16"), compression="gzip")
                os.replace(tmp_path, path)
            with h5py.File(path, "r") as f:
                predictions[(name, ndim)] = f["prediction"][:].astype("float32")
    del segmenter
    torch.cuda.empty_cache()
    return predictions


def run_automatic(crops, predictions, output_dir, params=None):
    """Segment every crop with every automatic method in 2d and 3d and return one result row per run.

    'params' maps '<method>_<ndim>d' to postprocessing parameters; the others use the defaults.
    """
    rows = []
    for method, mode in AUTOMATIC_METHODS.items():
        for ndim in (2, 3):
            method_params = (params or {}).get(f"{method}_{ndim}d")
            for name, split, _, labels in crops:
                segmentation = segment(predictions[(name, ndim)], ndim, mode, method_params)
                msa, sa50 = score_slices(segmentation, labels) if ndim == 2 else score(segmentation, labels)
                tifffile.imwrite(
                    os.path.join(output_dir, f"{name}_{method}_{ndim}d.tif"), segmentation, compression="zlib",
                )
                n_objects = len(np.unique(segmentation)) - 1
                print(f"{name} ({split}) {method} {ndim}d: mSA {msa:.3f}, SA50 {sa50:.3f}, {n_objects} objects")
                rows.append({
                    "crop": name, "split": split, "ndim": ndim, "method": method, "iteration": None,
                    "msa": msa, "sa50": sa50, "n_objects": n_objects, "tuned": method_params is not None,
                })
    return rows


def to_uint8(raw, axis):
    """Normalize every channel by its 2nd and 98th percentile over 'axis' to uint8, as the SAM2 inputs expect."""
    return normalize_raw(raw, axis=axis, output_dtype="uint8")


def run_interactive_2d(crops, interactive_path, device, output_dir):
    """Prompt every slice of every crop iteratively and return one result row per crop, prompt and iteration."""
    rows = []
    for name, split, raw, labels in crops:
        input_dir = os.path.join(output_dir, "inputs", name)
        os.makedirs(input_dir, exist_ok=True)
        image_paths, gt_paths = [], []
        for z, (frame, gt) in enumerate(zip(raw, labels)):
            if gt.max() == 0:
                continue
            image_paths.append(os.path.join(input_dir, f"z{z:02d}_image.tif"))
            gt_paths.append(os.path.join(input_dir, f"z{z:02d}_labels.tif"))
            imageio.imwrite(image_paths[-1], to_uint8(frame, axis=(0, 1)))
            imageio.imwrite(gt_paths[-1], gt.astype("uint32"))

        for prompt in PROMPTS:
            prediction_root = os.path.join(output_dir, "interactive_2d", name)
            run_interactive_segmentation_2d(
                image_paths=image_paths, gt_paths=gt_paths, image_key=None, gt_key=None,
                prediction_dir=prediction_root, model_type=BACKBONE, checkpoint_path=interactive_path,
                start_with_box_prompt=prompt == "box", device=device, n_iterations=N_ITERATIONS, use_masks=True,
                ensure_8bit=False,
            )
            prediction_dir = get_prediction_dir_2d(prediction_root, prompt == "box", use_masks=True)
            for iteration in range(N_ITERATIONS):
                predictions = [
                    imageio.imread(os.path.join(prediction_dir, f"iteration{iteration:02d}", os.path.basename(path)))
                    for path in image_paths
                ]
                msa, sa50 = score_slices(predictions, [imageio.imread(path) for path in gt_paths])
                rows.append({
                    "crop": name, "split": split, "ndim": 2, "method": f"interactive_{prompt}",
                    "iteration": iteration, "msa": msa, "sa50": sa50, "n_objects": None,
                })
            print(f"{name} ({split}) interactive {prompt} 2d: mSA {rows[-N_ITERATIONS]['msa']:.3f} -> {msa:.3f}")
    return rows


def run_interactive_3d(crops, interactive_path, device, output_dir):
    """Prompt every crop volume iteratively and return one result row per crop, prompt and iteration."""
    rows = []
    for name, split, raw, labels in crops:
        for prompt in PROMPTS:
            prediction_root = os.path.join(output_dir, "interactive_3d", name)
            run_interactive_segmentation_3d(
                raw=to_uint8(raw, axis=(0, 1, 2)), labels=labels, model_type=BACKBONE,
                checkpoint_path=interactive_path, start_with_box_prompt=prompt == "box",
                prediction_dir=prediction_root, prediction_fname=name, device=device, n_iterations=N_ITERATIONS,
            )
            prediction_paths = get_prediction_paths_3d(prediction_root, name, prompt == "box", N_ITERATIONS)[1]
            for iteration, path in enumerate(prediction_paths):
                msa, sa50 = score(imageio.imread(path), labels)
                rows.append({
                    "crop": name, "split": split, "ndim": 3, "method": f"interactive_{prompt}",
                    "iteration": iteration, "msa": msa, "sa50": sa50, "n_objects": None,
                })
            print(f"{name} ({split}) interactive {prompt} 3d: mSA {rows[-N_ITERATIONS]['msa']:.3f} -> {msa:.3f}")
    return rows


def evaluate_model(
    model_name, crops, device, output_root, params=None, interactive=True, inference="tiled", automatic=True,
):
    """Evaluate one model and write its results to '<output_root>/<model_name>_results.csv'."""
    output_dir = os.path.join(output_root, model_name if inference == "tiled" else f"{model_name}_{inference}")
    os.makedirs(output_dir, exist_ok=True)
    interactive_path, decoder_path, epoch = get_weights(model_name, os.path.join(output_root, "weights"))
    print(f"Evaluating '{model_name}' (epoch {epoch}): {interactive_path}, {decoder_path}")

    rows = []
    if automatic:
        predictions = get_predictions(model_name, crops, interactive_path, decoder_path, device, output_root, inference)
        rows += run_automatic(crops, predictions, output_dir, params)
    if interactive:
        rows += run_interactive_2d(crops, interactive_path, device, output_dir)
        rows += run_interactive_3d(crops, interactive_path, device, output_dir)

    results = pd.DataFrame(rows)
    results.insert(0, "model", model_name)
    results.insert(1, "checkpoint_epoch", epoch)
    results.insert(2, "inference", inference)
    tag = ("" if inference == "tiled" else f"_{inference}") + ("" if automatic else "_interactive")
    results.to_csv(os.path.join(output_root, f"{model_name}{tag}_results.csv"), index=False)
    return results


def summarize(results):
    """Print mSA per model for the automatic methods and the first and last interactive iteration."""
    automatic = results[results["iteration"].isna()]
    interactive = results[results["iteration"].isin([0, N_ITERATIONS - 1])].copy()
    interactive["method"] = interactive["method"] + "_it" + interactive["iteration"].astype(int).astype(str)
    table = pd.concat([automatic, interactive]).pivot_table(
        index=["ndim", "method"], columns=["split", "crop", "model"], values="msa",
    )
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print(table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_type", default="hvit_t_cells", choices=["hvit_t_cells", "hvit_s_cells"])
    parser.add_argument("--channels", default="all", choices=CHANNEL_SETS,
                        help="The channel set of the finetuned run and of the crops.")
    parser.add_argument("--data_dir", default=None, help="Folder of the h5 crops. Default: see default_dirs.")
    parser.add_argument("--output_root", default=None, help="Results folder. Default: see default_dirs.")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--params", default=None,
                        help="JSON of the postprocessing parameters per model and method.")
    parser.add_argument("--no_interactive", action="store_true", help="Run only the automatic segmentation.")
    parser.add_argument("--no_automatic", action="store_true", help="Run only the interactive segmentation.")
    parser.add_argument("--predict_only", action="store_true",
                        help="Only store the decoder predictions, e.g. on a GPU before tuning on CPUs.")
    parser.add_argument("--inference", default="tiled", choices=list(INFERENCE), help="The decoder inference mode.")
    args = parser.parse_args()
    configure(args.model_type, args.channels)
    data_dir, output_root = default_dirs(args.model_type, args.channels)
    args.data_dir = args.data_dir or data_dir
    args.output_root = args.output_root or output_root

    device = "cuda" if torch.cuda.is_available() else "cpu"
    crops = load_crops(args.data_dir, args.channels)
    if args.predict_only:
        for model in args.models:
            interactive_path, decoder_path, _ = get_weights(model, os.path.join(args.output_root, "weights"))
            ndims = sorted(INFERENCE[args.inference][1])
            get_predictions(
                model, crops, interactive_path, decoder_path, device, args.output_root, args.inference, ndims,
            )
        return

    params = {}
    if args.params is not None:
        with open(args.params) as f:
            params = json.load(f)
    results = pd.concat([
        evaluate_model(
            model, crops, device, args.output_root, params.get(model), not args.no_interactive, args.inference,
            not args.no_automatic,
        )
        for model in args.models
    ])
    tag = "" if len(args.models) == len(MODEL_NAMES) else "_" + "_".join(args.models)
    tag += "" if args.inference == "tiled" else f"_{args.inference}"
    tag += "_interactive" if args.no_automatic else ""
    results.to_csv(os.path.join(args.output_root, f"results{tag}.csv"), index=False)
    summarize(results).to_csv(os.path.join(args.output_root, f"summary_msa{tag}.csv"))


if __name__ == "__main__":
    main()
