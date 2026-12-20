"""Predict chosen test crops of an EM neurite dataset with micro-sam2 (Hiera-U) or SegNeuron as in the final tests,
to choose the volumes of the automatic qualitative plot of Figure 3.

The script runs the test evaluation of the method on the chosen crops only (the frozen code and the settings of the
final tasks; micro-sam2: hvit_l cells decoder, AIS, the multicut parameters of 'reselect_dense_neurites.py') and saves
the image, the labels and the prediction as the evaluation scores them (after its post-processing) to
'<output>/<dataset>/{image,labels,<method>}_<sample>.tif'. The sample rows go to '<output>/_evaluation_<method>', so
the test results stay as they are; remove that folder to predict a crop again. Run it on a GPU node:

    python predict_figure3_candidates.py <microsam2_hiera_u|segneuron> <dataset> <sample,sample,...> [output folder]
"""

import inspect
import os
import runpy
import shutil
import sys

import numpy as np
import tifffile

HIERA_U = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/final_evaluation/manuscript/automatic/hiera_u"
RUN = "hiera_u_hvit_l_cells_epoch76_03d1a9ce"
SESSION = f"{HIERA_U}/tuning/{RUN}/p1_99.5"
CHECKPOINT = f"{HIERA_U}/test/{RUN}/p1_99.5/checkpoints/{RUN}.pt"
# The frozen code of the final tests of the decoder and of the final reruns of the baselines ('finalbl' tasks).
DECODER_CODE = f"{SESSION}/jobs/code_20261216_seedfix_search"
BASELINE_CODE = f"{HIERA_U}/tuning/hiera_u_hvit_t_cells_epoch57_d922e2b3/p1_99.5/jobs/code_20261209_022524"
OUTPUT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments/qualitative_3d/candidates"
# The serial-section TEM neurite volumes, which have their own multicut parameters (collect_figure3_results.TEM).
TEM = ["cremi", "fafb", "isbi2012", "synapseweb", "microns_basil"]


def patch(evaluation, common, name, folder, samples):
    """Make 'evaluate_samples' of 'evaluation' score only the chosen samples, and save what it scores."""
    original_evaluate, original_score = evaluation.evaluate_samples, common.run_dataset_evaluation
    parameters = inspect.signature(original_evaluate)
    state = {}

    def evaluate_samples(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        segment_fn = bound.arguments["segment_fn"]

        def segment(raw):
            path = os.path.join(folder, f"image_{state['sample']}.tif")
            if not os.path.exists(path):
                tifffile.imwrite(path, np.asarray(raw))
            return segment_fn(raw)

        bound.arguments.update(segment_fn=segment, shard=None, limit=None)
        for sample in samples:
            state["sample"] = sample
            bound.arguments["sample_index"] = sample
            original_evaluate(*bound.args, **bound.kwargs)

    def run_dataset_evaluation(gts, segs, *args, **kwargs):
        sample = state["sample"]
        tifffile.imwrite(os.path.join(folder, f"labels_{sample}.tif"), np.asarray(gts[0]).astype("uint32"))
        tifffile.imwrite(os.path.join(folder, f"{name}_{sample}.tif"), np.asarray(segs[0]).astype("uint32"))
        row = original_score(gts, segs, *args, **kwargs)
        print(f"{name} {os.path.basename(folder)} {sample}: {row.iloc[0].to_dict()}", flush=True)
        return row

    evaluation.evaluate_samples, common.run_dataset_evaluation = evaluate_samples, run_dataset_evaluation


def main():
    method, dataset, samples = sys.argv[1], sys.argv[2], [int(sample) for sample in sys.argv[3].split(",")]
    output = sys.argv[4] if len(sys.argv) > 4 else OUTPUT
    folder = os.path.join(output, dataset)
    os.makedirs(folder, exist_ok=True)
    experiment = os.path.join(output, f"_evaluation_{method}")
    os.environ["DECODER_SAVE_ROOT"] = HIERA_U

    if method == "microsam2_hiera_u":
        os.environ["EVAL_NORM_PERCENTILES"] = "1,99.5"
        os.chdir(DECODER_CODE)
        sys.path.insert(0, DECODER_CODE)
        import evaluate_decoder

        patch(*evaluate_decoder.import_evaluation(), method, folder, samples)
        parameters = "dense_neurites_tem" if dataset in TEM else "dense_neurites"
        sys.argv = [
            "evaluate_decoder.py", "--checkpoint", CHECKPOINT, "--params",
            f"{SESSION}/{parameters}/best_parameters.json", "--datasets", dataset, "-e", experiment,
        ]
        evaluate_decoder.main()
    elif method == "segneuron":
        os.environ.pop("EVAL_NORM_PERCENTILES", None)
        evaluation = os.path.join(BASELINE_CODE, "evaluation")
        os.chdir(evaluation)
        sys.path[:0] = [evaluation, BASELINE_CODE]
        import common

        patch(common, common, method, folder, samples)
        sys.argv = ["evaluate_automatic_baselines.py", "-d", dataset, "-e", experiment, "--method", "segneuron"]
        runpy.run_path(os.path.join(evaluation, "evaluate_automatic_baselines.py"), run_name="__main__")
    else:
        raise ValueError(f"Unknown method '{method}'.")
    shutil.rmtree(os.path.join(experiment, "checkpoints"), ignore_errors=True)


if __name__ == "__main__":
    main()
