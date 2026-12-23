"""Predict the Hiera-U decoder outputs for the exported MICrONS blocks, without post-processing.

The prediction follows the final test evaluation of the manuscript ('finetuning/v2/decoders/evaluate_decoder.py'):
the frozen code copy of the tests, the input normalized between the 1st and 99.5th percentile (EVAL_NORM_PERCENTILES
of the tests of the cells decoders), z blocks of 10 slices with a halo of 2 and y / x tiles of 384 with a halo of 64,
at the native 8x8x40 nm (the tuning stored no inference scale for the neurites). Run it with the frozen code copy
first on PYTHONPATH, see FROZEN_CODE.

Each block is written to '<output_root>/<block>.h5' with the prediction (5, z, y, x) in 'prediction'.

Usage:
    PYTHONPATH=<FROZEN_CODE> python predict_decoder.py
    PYTHONPATH=<FROZEN_CODE> python predict_decoder.py --blocks microns_column_l23_validation
"""

import os
import sys
import time
import argparse

import h5py
import numpy as np


HIERA_U = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/final_evaluation/manuscript/automatic/hiera_u"
CHECKPOINT = os.path.join(
    HIERA_U, "test/hiera_u_hvit_l_cells_epoch76_03d1a9ce/p1_99.5/checkpoints/hiera_u_hvit_l_cells_epoch76_03d1a9ce.pt"
)
# The code copy of the final tests of this checkpoint.
FROZEN_CODE = os.path.join(
    HIERA_U, "tuning/hiera_u_hvit_l_cells_epoch76_03d1a9ce/p1_99.5/jobs/code_20261216_seedfix_search"
)
NORM_PERCENTILES = (1.0, 99.5)
TILE_SHAPE, HALO = (10, 384, 384), (2, 64, 64)  # VOLUME_TILING of evaluate_decoder.py

DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data/connectomics_user_study"
OUTPUT_ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/connectomics_user_study/hiera_u_hvit_l_cells"
BLOCKS = ("microns_column_l23_validation", "microns_column_l56_validation")


def set_norm_percentiles(lower, upper):
    """Set the percentiles of the input normalization, as EVAL_NORM_PERCENTILES does in the evaluation."""
    import micro_sam.v2.normalization as normalization
    for function in (normalization.compute_percentile_bounds, normalization.normalize_raw):
        names = function.__code__.co_varnames[:function.__code__.co_argcount]
        defaults = list(function.__defaults__)
        first = len(names) - len(defaults)
        defaults[names.index("lower_percentile") - first] = lower
        defaults[names.index("upper_percentile") - first] = upper
        function.__defaults__ = tuple(defaults)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", nargs="+", default=BLOCKS, help="The blocks to predict.")
    parser.add_argument("--data_root", default=DATA_ROOT, help="The folder with the exported blocks.")
    parser.add_argument("--output_root", default=OUTPUT_ROOT, help="The folder for the predictions.")
    parser.add_argument("--checkpoint", default=CHECKPOINT, help="The decoder checkpoint.")
    args = parser.parse_args()

    import micro_sam
    if not os.path.abspath(micro_sam.__file__).startswith(FROZEN_CODE):
        print(f"Warning: micro_sam is imported from {micro_sam.__file__}, not from the frozen code copy.")
    # The model is loaded like in the tests, see 'evaluate_decoder.py' of the frozen code copy.
    sys.path.insert(0, FROZEN_CODE)
    import torch
    import evaluate_decoder
    _, common = evaluate_decoder.import_evaluation()

    set_norm_percentiles(*NORM_PERCENTILES)
    device = torch.device("cuda")
    checkpoint = evaluate_decoder.load_training_checkpoint(args.checkpoint)
    model = evaluate_decoder.load_decoder_model(checkpoint, device)

    os.makedirs(args.output_root, exist_ok=True)
    for name in args.blocks:
        output_path = os.path.join(args.output_root, f"{name}.h5")
        if os.path.exists(output_path):
            print(f"{name}: {output_path} exists, skipped")
            continue
        with h5py.File(os.path.join(args.data_root, f"{name}.h5"), "r") as f:
            raw = f["raw"][:]
        start = time.time()
        # The frozen code copy has the old name of 'predict_ais'.
        prediction = common.predict_unisam2(model, raw, ndim=3, device=device, tile_shape_3d=TILE_SHAPE, halo_3d=HALO)
        print(f"{name}: predicted {prediction.shape} in {(time.time() - start) / 60:.1f} min", flush=True)

        # Written to a temporary file first, so that an interrupted run leaves no file that looks complete.
        tmp_path = output_path + ".tmp"
        with h5py.File(tmp_path, "w") as f:
            f.create_dataset(
                "prediction", data=prediction.astype("float32"), compression="gzip", chunks=(1, 32, 256, 256)
            )
            f.attrs["checkpoint"] = args.checkpoint
            f.attrs["code"] = FROZEN_CODE
            f.attrs["norm_percentiles"] = NORM_PERCENTILES
            f.attrs["tile_shape"], f.attrs["halo"] = TILE_SHAPE, HALO
            f.attrs["raw"] = os.path.join(args.data_root, f"{name}.h5")
        os.replace(tmp_path, output_path)
        print(f"{name}: saved {output_path}, value ranges per channel:",
              [(float(np.min(c)), float(np.max(c))) for c in prediction], flush=True)


if __name__ == "__main__":
    main()
