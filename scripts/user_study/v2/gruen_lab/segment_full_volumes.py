"""Segment the full round 2 volumes of the Gruen lab in 3d with the finetuned hvit_s_cells model (run A, all channels).

The volumes are the unnormalized uint16 RGB stacks in 'DATA_ROOT/raw_full'. The decoder predicts each volume with
whole-z tiling ('tiled_zall': the whole stack in z, 384 + 2 * 64 pixel tiles in y and x). Every tile is normalized
per channel and slice between the lower and upper percentiles of PERCENTILES (2 / 98 in the evaluation). The
prediction is stored once and segmented with AIS sparse in 3d with each parameter set of SETTINGS,
tuned on the training crops:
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
from micro_sam.v2.normalization import normalize_raw

MODEL_TYPE, CHANNELS, MODEL, INFERENCE = "hvit_s_cells", "all", "finetuned_latest", "tiled_zall"
EVAL_DIR = os.path.join(EXPERIMENT_ROOT, "evaluation_hvit_s_cells")
# The postprocessing parameters of AIS sparse in 3d. They are the result of a coordinate search on the predictions
# of the training crops, from the defaults of 'hvit_t_cells': one parameter at a time is swept over its grid and its
# best value kept, until no parameter changes. The objective is the mean mSA ('msa') or the mean of the mSA and the
# small cell score ('small'), the mean IoU of every small cell with its best matching object.
# The boundary prediction was not used in the search for 'msa', so it is switched off for it: the model has a default
# weight for it.
SETTINGS = {
    "msa": {
        "foreground_threshold": 0.5, "density_threshold": 150, "min_size": 10000, "sigma": 0.25, "n_iter": 200,
        "dt": 1.0, "foreground_weight": 0.75, "boundary_mask_threshold": None, "boundary_weight": None,
    },
    "small": {
        "foreground_threshold": 0.5, "density_threshold": 40, "min_size": 2000, "sigma": 0.5, "n_iter": 50,
        "dt": 1.0, "foreground_weight": 0.5, "boundary_mask_threshold": None, "boundary_weight": 0.5,
    },
}
# The lower and upper input percentile of each channel. They are the result of a search over the lower (0, 1, 2, 5)
# and upper (95, 98, 99, 99.5, 100) percentiles, first with one pair for all channels and then per channel, by the
# mean mSA over the training crops: 0.411, against 0.409 with 2 / 98 in every channel.
PERCENTILES = {"membrane": (5.0, 98.0), "nuclei": (2.0, 98.0), "sarcomeric_actinin": (2.0, 98.0)}


def make_normalization(pairs):
    """Get the normalization of the input: every channel between its own (lower, upper) percentiles.

    The segmenter calls the function for each slice of each tile, so every one of them is normalized on its own.

    Args:
        pairs: The (lower, upper) percentiles of each channel.

    Returns:
        The function that normalizes a (Y, X, C) slice of a tile to the range from 0 to 1.
    """
    def normalization(tile):
        return np.stack([
            normalize_raw(tile[..., channel], lower_percentile=lower, upper_percentile=upper)
            for channel, (lower, upper) in enumerate(pairs)
        ], axis=-1)
    return normalization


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
    segmenter = ev.load_segmenter(interactive_path, decoder_path, device)
    prediction = ev.predict(segmenter, raw, 3, INFERENCE, make_normalization(pairs))
    del segmenter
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
    pairs = [list(PERCENTILES[name]) for name in CHANNEL_NAMES]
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
            segmentation = ev.segment(prediction, 3, "sparse", SETTINGS[setting])
            tmp_path = f"{out_path}.{os.getpid()}.tmp.tif"
            tifffile.imwrite(tmp_path, segmentation, compression="zlib")
            os.replace(tmp_path, out_path)
            print(f"{out_path}: {segmentation.shape}, {len(np.unique(segmentation)) - 1} objects")


if __name__ == "__main__":
    main()
