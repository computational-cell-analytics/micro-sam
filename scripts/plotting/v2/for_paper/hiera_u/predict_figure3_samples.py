"""Predict the volumes of the automatic qualitative plot of Figure 3 with the Hiera-U decoder of the final tests.

The volumes are the ones of 'run_posthoc_scripts.py predict_samples' in VOLUMES ('{image,labels}_<sample>.tif'), which
the baselines of the plot were run on. The script segments them with the segmentation function of the test evaluation
('evaluate_decoder.py' of the frozen code of the final tests, AIS): the light microscopy volumes with the parameters
and the inference scales of the grid search with the border seed fix ('3d_seedfix'), the EM neurites with the multicut
parameters of 'reselect_dense_neurites.py' ('dense_neurites'; 'dense_neurites_tem' for the serial-section TEM volumes
in TEM). A volume of a dataset that the evaluation shrinks in y and x (XY_DOWNSCALE) is shrunk alike, and its
segmentation is resized back. The volumes in FINAL_CROPS are test crops of the final evaluation and are left out
here: 'predict_figure3_candidates.py' predicts them (copy '{image,labels,segneuron}_<sample>.tif' from its output to
VOLUMES and 'microsam2_hiera_u_<sample>.tif' to the output of this script). The predictions go to
'<output>/<dataset>/microsam2_hiera_u_<sample>.tif'. Run it on a
GPU node:

    python predict_figure3_samples.py [output folder]
"""

import ast
import inspect
import os
import sys

import numpy as np
import tifffile
from scipy import ndimage
from skimage.transform import resize

HERE = os.path.dirname(os.path.abspath(__file__))
HIERA_U = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/final_evaluation/manuscript/automatic/hiera_u"
RUN = "hiera_u_hvit_l_cells_epoch76_03d1a9ce"
SESSION = f"{HIERA_U}/tuning/{RUN}/p1_99.5"
CODE = f"{SESSION}/jobs/code_20261216_seedfix_search"
CHECKPOINT = f"{HIERA_U}/test/{RUN}/p1_99.5/checkpoints/{RUN}.pt"
EXPERIMENTS = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments"
VOLUMES = f"{EXPERIMENTS}/qualitative_3d/out"
OUTPUT = f"{EXPERIMENTS}/qualitative_3d/out_hiera_u"
NAME = "microsam2_hiera_u"
# The serial-section TEM neurite volumes, which have their own multicut parameters (collect_figure3_results.TEM).
TEM = ["cremi", "fafb", "isbi2012", "synapseweb", "microns_basil"]
# The factor by which the evaluation shrinks the volumes of a dataset in y and x (preprocess_data_for_evaluation.py).
XY_DOWNSCALE = {"bbbc032": 3, "synapseweb": 2}
# The (dataset, sample) volumes that are test crops of the final evaluation, see the module docstring.
FINAL_CROPS = {("hemibrain", 0)}


def chosen_samples():
    """Return the samples of AUTOMATIC_QUALITATIVE of 'plots_for_figure3.py', per dataset."""
    tree = ast.parse(open(os.path.join(HERE, "..", "plots_for_figure3.py")).read())
    chosen = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "AUTOMATIC_QUALITATIVE"
    )
    samples = {}
    for dataset, sample, *_ in chosen:
        if (dataset, sample) not in FINAL_CROPS:
            samples.setdefault(dataset, []).append(sample)
    return samples


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else OUTPUT
    samples = chosen_samples()

    # The test evaluation ran with these settings (tasks_seedfix_search_tests.tsv).
    os.environ["EVAL_NORM_PERCENTILES"] = "1,99.5"
    os.environ["DECODER_SAVE_ROOT"] = HIERA_U
    os.chdir(CODE)
    sys.path.insert(0, CODE)
    import evaluate_decoder

    evaluation, _ = evaluate_decoder.import_evaluation()
    parameters = inspect.signature(evaluation.evaluate_samples)

    def evaluate_samples(*args, **kwargs):
        """Segment the stored volumes of a dataset with the segmentation function of the evaluation."""
        bound = parameters.bind(*args, **kwargs)
        segment_fn, dataset = bound.arguments["segment_fn"], bound.arguments["dataset_name"]
        folder = os.path.join(output, dataset)
        os.makedirs(folder, exist_ok=True)
        for sample in samples[dataset]:
            raw = tifffile.imread(os.path.join(VOLUMES, dataset, f"image_{sample}.tif"))
            factor = XY_DOWNSCALE.get(dataset, 1)
            # The raw data is shrunk with linear interpolation, as the copy of the evaluation.
            shrunk = raw if factor == 1 else ndimage.zoom(raw, (1, 1 / factor, 1 / factor), order=1)
            segmentation = np.asarray(segment_fn(shrunk))
            if factor != 1:
                segmentation = resize(
                    segmentation, raw.shape, order=0, preserve_range=True, anti_aliasing=False,
                ).astype(segmentation.dtype)
            tifffile.imwrite(os.path.join(folder, f"{NAME}_{sample}.tif"), segmentation.astype("uint32"))
            print(f"{dataset} {sample}: {raw.shape} (segmented at {shrunk.shape}), "
                  f"{len(np.unique(segmentation)) - 1} objects", flush=True)

    evaluation.evaluate_samples = evaluate_samples
    tem = [dataset for dataset in samples if dataset in TEM]
    others = [dataset for dataset in samples if dataset not in TEM]
    runs = [(others, [f"{SESSION}/3d_seedfix/best_parameters.json", f"{SESSION}/dense_neurites/best_parameters.json"]),
            (tem, [f"{SESSION}/dense_neurites_tem/best_parameters.json"])]
    for datasets, parameter_files in runs:
        if not datasets:
            continue
        # The checkpoint is staged in a folder of its own, so that the test results stay as they are.
        sys.argv = [
            "evaluate_decoder.py", "--checkpoint", CHECKPOINT, "--params", *parameter_files, "--datasets", *datasets,
            "-e", os.path.join(output, "_evaluation"),
        ]
        evaluate_decoder.main()


if __name__ == "__main__":
    main()
