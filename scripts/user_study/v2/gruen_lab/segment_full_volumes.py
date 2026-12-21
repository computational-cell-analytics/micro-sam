"""Segment the full round 2 volumes of the Gruen lab in 3d with the finetuned hvit_s_cells model (run A, all channels).

The volumes are the unnormalized uint16 RGB stacks in 'DATA_ROOT/raw_full'. The decoder predicts each volume with
whole-z tiling ('tiled_zall': the whole stack in z, 384 + 2 * 64 pixel tiles in y and x). Every tile is normalized
per channel and slice between the lower and upper percentiles chosen by check_percentiles.py (2 / 98 in the
evaluation). The prediction is stored once and segmented with AIS sparse in 3d with each parameter set of SETTINGS,
tuned on the training crops (tune_postprocessing.py):
- 'msa': the best mean segmentation accuracy (validation mSA 0.31, 5 of 19 small cells).
- 'small': the most small cells (validation mSA 0.27, 10 of 19 small cells).
The outputs go to 'EXPERIMENT_ROOT/full_volumes': '<volume>_prediction.h5' and '<volume>_<setting>.tif' (uint32
instance labels, (Z, Y, X) like the raw volume).
"""

import os
import json
import argparse
from glob import glob

import h5py
import tifffile
import numpy as np
import torch

import evaluate_gruen_lab as ev
from train_gruen_lab import DATA_ROOT, EXPERIMENT_ROOT, CHANNEL_NAMES
from micro_sam.v2.util import get_sam2_model
from micro_sam.v2.normalization import normalize_raw
from micro_sam.v2.instance_segmentation import get_unisam2_segmentation_generator

MODEL_TYPE, CHANNELS, MODEL, INFERENCE = "hvit_s_cells", "all", "finetuned_latest", "tiled_zall"
EVAL_DIR = os.path.join(EXPERIMENT_ROOT, "evaluation_hvit_s_cells")
SETTINGS = {
    "msa": "tuned_parameters_tiled_zall_msa_finetuned_latest_ais_sparse_3d.json",
    "small": "tuned_parameters_tiled_zall_small_finetuned_latest_ais_sparse_3d.json",
}


def make_normalization(pairs):
    """Normalize every channel of a channels-first block per slice with its own (lower, upper) percentiles."""
    def normalization(block):
        return np.stack([
            normalize_raw(channel, axis=(-2, -1), lower_percentile=lower, upper_percentile=upper)
            for channel, (lower, upper) in zip(block, pairs)
        ])
    return normalization


def predict(decoder, raw, device, pairs):
    """Predict a (Z, Y, X, C) volume in 3d with whole-z tiling and the given per-channel percentiles."""
    _, tiling = ev.INFERENCE[INFERENCE]
    tile_shape, halo = tiling[3]
    segmenter = get_unisam2_segmentation_generator(decoder, is_tiled=True, device=device)
    segmenter.initialize(raw, ndim=3, tile_shape=tile_shape, halo=halo, normalization=make_normalization(pairs))
    prediction = np.asarray(segmenter.get_state()["prediction"], dtype="float32")
    segmenter.clear_state()
    return prediction


def load_params(setting):
    with open(os.path.join(EVAL_DIR, SETTINGS[setting])) as f:
        return json.load(f)[MODEL]["ais_sparse_3d"]


def load_percentiles(path):
    """The per-channel (lower, upper) percentiles chosen by check_percentiles.py, in the order of CHANNEL_NAMES."""
    with open(path) as f:
        per_channel = json.load(f)["per_channel"]
    return [list(per_channel[name]) for name in CHANNEL_NAMES]


def predict_volume(raw_path, prediction_path, device, pairs, region=None):
    """Predict a (Z, Y, X, 3) volume with whole-z tiling, or load the stored prediction, as (5, Z, Y, X)."""
    if os.path.exists(prediction_path):
        with h5py.File(prediction_path, "r") as f:
            return f["prediction"][:].astype("float32")
    raw = tifffile.imread(raw_path)
    assert raw.ndim == 4 and raw.shape[-1] == 3 and raw.dtype == np.uint16, (raw.shape, raw.dtype)
    if region is not None:
        raw = raw[region]
    interactive_path, decoder_path, epoch = ev.get_weights(MODEL, os.path.join(EVAL_DIR, "weights"))
    print(f"{os.path.basename(raw_path)}: {raw.shape}, {MODEL} (epoch {epoch}), percentiles {pairs}")
    model = get_sam2_model(model_type=ev.BACKBONE, input_type="images", device=device, checkpoint_path=interactive_path)
    decoder = ev.load_decoder(interactive_path, decoder_path, model, device)
    prediction = predict(decoder, raw, device, pairs)
    del decoder, model
    torch.cuda.empty_cache()
    tmp_path = f"{prediction_path}.{os.getpid()}.tmp"
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("prediction", data=prediction.astype("float16"), compression="gzip", chunks=True)
        f.attrs.update({"source": raw_path, "model": MODEL, "inference": INFERENCE, "region": str(region),
                        "percentiles": json.dumps(pairs)})
    os.replace(tmp_path, prediction_path)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volumes", nargs="+", default=None,
                        help="Sample ids (e.g. 14606) to segment. Default: all RGB volumes of raw_full.")
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--output_dir", default=os.path.join(EXPERIMENT_ROOT, "full_volumes"))
    parser.add_argument("--percentiles", default=os.path.join(EXPERIMENT_ROOT, "percentile_check", "best.json"),
                        help="The best.json of check_percentiles.py. Use 'default' for 2 / 98 in every channel.")
    parser.add_argument("--test_region", action="store_true",
                        help="Only a small region (4 slices, 512 x 512 pixels) of each volume, to test the pipeline.")
    args = parser.parse_args()

    ev.configure(MODEL_TYPE, CHANNELS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob(os.path.join(DATA_ROOT, "raw_full", "RGB_*.tif")))
    if args.volumes:
        paths = [p for p in paths if any(f"_{v}_" in os.path.basename(p) for v in args.volumes)]
    assert paths, args.volumes
    region = np.s_[:4, :512, :512] if args.test_region else None
    pairs = [[2.0, 98.0]] * len(CHANNEL_NAMES) if args.percentiles == "default" else load_percentiles(args.percentiles)
    os.makedirs(args.output_dir, exist_ok=True)

    for raw_path in paths:
        name = os.path.splitext(os.path.basename(raw_path))[0] + ("_test_region" if args.test_region else "")
        prediction = predict_volume(raw_path, os.path.join(args.output_dir, f"{name}_prediction.h5"), device, pairs,
                                    region)
        for setting in args.settings:
            out_path = os.path.join(args.output_dir, f"{name}_{setting}.tif")
            if os.path.exists(out_path):
                print(f"{out_path} exists")
                continue
            segmentation = ev.segment(prediction, 3, "sparse", load_params(setting))
            tmp_path = f"{out_path}.{os.getpid()}.tmp.tif"
            tifffile.imwrite(tmp_path, segmentation, compression="zlib")
            os.replace(tmp_path, out_path)
            print(f"{out_path}: {segmentation.shape}, {len(np.unique(segmentation)) - 1} objects")


if __name__ == "__main__":
    main()
