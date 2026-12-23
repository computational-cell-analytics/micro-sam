"""Predict the images of the automatic qualitative plot of Figure 2 with the Hiera-U decoder of the final tests.

The script runs the test evaluation of the decoder ('evaluate_decoder.py' of the frozen code of the final tests, AIS
with the parameters of the grid search with the border seed fix) on the chosen samples only, and saves the image,
the labels and the prediction, after the post-processing of the evaluation, to
'<output>/<dataset>/{image,labels,microsam2_hiera_u}_<sample>.tif'. Run it on a GPU node:

    python predict_figure2_samples.py [output folder]
"""

import ast
import inspect
import os
import sys

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
HIERA_U = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/final_evaluation/manuscript/automatic/hiera_u"
RUN = "hiera_u_hvit_l_cells_epoch76_03d1a9ce"
SESSION = f"{HIERA_U}/tuning/{RUN}/p1_99.5"
CODE = f"{SESSION}/jobs/code_20261216_seedfix_search"
CHECKPOINT = f"{HIERA_U}/test/{RUN}/p1_99.5/checkpoints/{RUN}.pt"
PARAMETERS = f"{SESSION}/2d_seedfix/best_parameters.json"
OUTPUT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments/qualitative_2d/out_hiera_u"
NAME = "microsam2_hiera_u"


def chosen_samples():
    """Return the samples of AUTOMATIC_QUALITATIVE of 'plots_for_figure2.py', per dataset."""
    tree = ast.parse(open(os.path.join(HERE, "..", "plots_for_figure2.py")).read())
    chosen = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "AUTOMATIC_QUALITATIVE"
    )
    samples = {}
    for dataset, sample, *_ in chosen:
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

    evaluation, common = evaluate_decoder.import_evaluation()
    original_evaluate, original_score = evaluation.evaluate_samples, common.run_dataset_evaluation
    parameters = inspect.signature(original_evaluate)
    state = {}

    def evaluate_samples(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        segment_fn, dataset = bound.arguments["segment_fn"], bound.arguments["dataset_name"]
        folder = os.path.join(output, dataset)
        os.makedirs(folder, exist_ok=True)

        def segment(raw):
            tifffile.imwrite(os.path.join(folder, f"image_{state['sample']}.tif"), np.asarray(raw))
            return segment_fn(raw)

        bound.arguments.update(segment_fn=segment, shard=None, limit=None)
        for sample in samples[dataset]:
            state.update(sample=sample, folder=folder)
            bound.arguments["sample_index"] = sample
            original_evaluate(*bound.args, **bound.kwargs)

    def run_dataset_evaluation(gts, segs, *args, **kwargs):
        sample, folder = state["sample"], state["folder"]
        tifffile.imwrite(os.path.join(folder, f"labels_{sample}.tif"), np.asarray(gts[0]).astype("uint32"))
        tifffile.imwrite(os.path.join(folder, f"{NAME}_{sample}.tif"), np.asarray(segs[0]).astype("uint32"))
        row = original_score(gts, segs, *args, **kwargs)
        print(f"{os.path.basename(folder)} {sample}: mSA {float(row['mSA'].iloc[0]):.3f}", flush=True)
        return row

    evaluation.evaluate_samples, common.run_dataset_evaluation = evaluate_samples, run_dataset_evaluation
    # The sample rows go to a folder of their own, so that the test results stay as they are.
    sys.argv = [
        "evaluate_decoder.py", "--checkpoint", CHECKPOINT, "--params", PARAMETERS, "--datasets", *samples,
        "-e", os.path.join(output, "_evaluation"),
    ]
    evaluate_decoder.main()


if __name__ == "__main__":
    main()
