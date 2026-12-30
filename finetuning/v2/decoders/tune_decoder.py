"""Search the AIS post-processing parameters for a decoder trained on a frozen uSAM2 encoder.

The search is the one of 'finetuning/v2/evaluation/parameter_search.py' (`search`): the broad grid on the tuning data
of every in-domain dataset, rounds past the grid edges, the boundary stage and, for the sparse settings, the
'min_size' stage that gives the best 'min_size' per dataset. It runs once per setting: '2d' (flow), '3d' (flow) and
'dense' (multicut), see TUNING_DATA.md. 'parameter_search.py run' loads registry models; this script predicts with
the decoder of a training checkpoint instead, in blocks of 14 slices for volumes like its evaluation
(evaluate_decoder.py), and scores from the cached predictions on CPUs.

    # The steps of one session ('submit_checkpoint_evaluation.py' submits them as Slurm jobs).
    python tune_decoder.py predict --checkpoint <root>/checkpoints/hiera_u_hvit_t_cells/best.pt --data 3d
    python tune_decoder.py search --checkpoint <staged checkpoint> --data 3d
    # Further (small) jobs that take tasks of a running search, so that it needs no full node.
    python tune_decoder.py worker -e <session folder> --threads 16

    # After the search: the inference scale of the datasets of a setting, see below.
    python tune_decoder.py scale --checkpoint <staged checkpoint> --data 3d --datasets <datasets>

Inference scale ('scale', sparse volumes): per dataset, the scale in `common.INFERENCE_SCALES` of the evaluation with
the best mean score on its tuning crops, with the tuned parameters of the session
(`parameter_search.tune_inference_scale`). It is for the test datasets of the checkpoint, in and out of domain: the
out-of-domain datasets have tuning crops for it in tuning_crops.json, and no parameter is searched on them. The scale
is written to '<session folder>/inference_scale/<mode>/<dataset>.json', which 'evaluate_decoder.py --params' reads.
With '--mode apg' the scale is chosen for APG with the library defaults, see evaluate_decoder.py.

A session writes '<session folder>/best_parameters.json' with the best parameters over the datasets and the
'min_size' per dataset, which 'evaluate_decoder.py --params' reads. Finished sweeps are kept, so a search that is
started again continues. The sessions of a checkpoint are in '<DECODER_SAVE_ROOT>/tuning/<staged checkpoint>/<data>'.
"""

import argparse
import json
import os
import sys
import threading
import time
import warnings

import evaluate_decoder

TUNING_ROOT = os.path.join(evaluate_decoder.SAVE_ROOT, "tuning")
# The name of the model in the search. Its first six characters name the folders of the sweeps, like the result files
# of the evaluation.
MODEL = evaluate_decoder.DEFAULT_MODEL_TYPE
SETTINGS = ("2d", "3d", "dense")
# Written next to the cached predictions of a dataset once all of them are there.
COMPLETE = "complete.json"
# The datasets with the longest sweeps, longest first (measured hours per task with 16 tasks per sweep: livecell 16,
# pnas_arabidopsis 11, dynamicnuclearnet 9, orgline 8, plantseg_root 7, gonuclear 5, tissuenet 4,
# embedseg_organoid 3, pannuke 2). Their tasks come first in the queue of a search, so that the longest tasks do
# not start when the others are done.
LONG_SWEEPS = (
    "livecell", "pnas_arabidopsis", "dynamicnuclearnet", "orgline", "plantseg_root", "gonuclear", "tissuenet",
    "embedseg_organoid", "pannuke",
)
# The variable with the percentiles of the input normalization ('lower,upper'), see normalization_grid_search.py.
# Unset means the percentiles of the training. A session belongs to one value of it.
NORM_ENV = "EVAL_NORM_PERCENTILES"
# With this variable set, the search runs on small grids, to check the pipeline.
CHECK_ENV = "TUNE_DECODER_CHECK"
CHECK_GRIDS = {
    "sparse": {
        "foreground_threshold": [0.5], "density_threshold": [10.0, 30.0], "min_size": [25, 50], "sigma": [0.5],
        "n_iter": [50], "dt": [1.0], "foreground_weight": [0.5, 0.9],
    },
    "dense": {
        "beta": [0.4, 0.5], "density_threshold": [3.0], "min_size": [100], "sigma": [0.5], "n_iter": [25, 50],
        "dt": [0.5],
    },
    "apg": {
        "foreground_threshold": [0.5], "candidate_threshold": [1.0, 2.0], "n_iter": [50], "dt": [0.5],
        "sigma": [1.0], "min_candidate_size": [4], "score_threshold": [0.5, 0.7], "max_overlap": [0.3],
        "min_size": [25], "refinement": [None],
    },
}


def import_search():
    """The modules 'parameter_search' and its 'common', with the small grids of a check if CHECK_ENV is set."""
    search, search_common = evaluate_decoder.import_search()
    if os.environ.get(CHECK_ENV):
        search.BROAD_GRIDS_2D["sparse"] = CHECK_GRIDS["sparse"]
        search.BROAD_GRIDS_3D["sparse_3d"] = CHECK_GRIDS["sparse"]
        search.BROAD_GRIDS_3D["dense"] = CHECK_GRIDS["dense"]
        search.BROAD_GRIDS_2D["apg"] = CHECK_GRIDS["apg"]
        search.BOUNDARY_TOP.update({"sparse": 2, "dense": 1})
    return search, search_common


def resolve_checkpoint(checkpoint_path):
    """The staged copy of a training checkpoint (or of its staged copy) and the checksum of the training checkpoint."""
    checkpoint_path = os.path.abspath(checkpoint_path)
    if not os.path.exists(checkpoint_path + ".json"):
        staged, checksum, _ = evaluate_decoder.stage_checkpoint(checkpoint_path, TUNING_ROOT)
        return staged, checksum
    with open(checkpoint_path + ".json") as f:
        return checkpoint_path, json.load(f)["checksum"]


def checkpoint_family(staged):
    """The model family of the encoder of a staged checkpoint, e.g. 'em_mito' for 'hvit_s_em_mito'.

    The family selects the tuning data (`parameter_search.FAMILY_IN_DOMAIN`).
    """
    search, _ = import_search()
    with open(staged + ".json") as f:
        return search.model_family(json.load(f)["encoder_model_type"])


def session_folder(staged, data):
    return os.path.join(TUNING_ROOT, os.path.basename(staged)[:-len(".pt")], data)


def make_context(search, search_common, args, checksum, family="cells"):
    """The context of `parameter_search.search` for one session, on the tuning data of the model family."""
    datasets = search.search_datasets(args.datasets, [args.data], family)
    if not datasets[args.data]:
        raise SystemExit(f"No tuning dataset for '{args.data}'.")
    return {
        "experiment_folder": os.path.abspath(args.experiment_folder), "data_root": search_common.DATA_ROOT,
        "datasets": datasets, "n_samples": args.n_samples, "edge_rounds": getattr(args, "edge_rounds", 2),
        "crop_3d": search.PIPELINE_CROP_3D, "n_threads": getattr(args, "threads", 2),
        # The identity is given, so the search does not look for the weights of a registry model.
        "identities": {MODEL: checksum}, "lock": threading.Lock(), "weights": {},
        "boundary_top": getattr(args, "boundary_top", None),
    }


def cache_dir(experiment_folder, checksum, dataset):
    return os.path.join(experiment_folder, "predictions", MODEL, checksum, dataset)


def tuning_crops_id(search_common, dataset):
    """The pinned tuning crops of a dataset (None without pinned crops), which its stored predictions belong to."""
    if dataset not in search_common.TUNING_CROPS:
        return None
    shape, samples = search_common.TUNING_CROPS[dataset]
    return {
        "crop_shape": list(shape),
        "starts": {name: [list(start) for start, _ in crops] for name, crops in samples.items()},
    }


def check_predictions(search_common, marker, dataset):
    """Stop if the stored predictions of a dataset belong to other tuning crops than the current ones.

    The predictions are stored by the index of their sample, so those of other crops would be scored against the
    wrong labels.
    """
    with open(marker) as f:
        stored = json.load(f)
    if stored.get("crops") != tuning_crops_id(search_common, dataset):
        raise SystemExit(
            f"The stored predictions of '{dataset}' belong to other tuning crops ({os.path.dirname(marker)}). "
            "Use a new session folder (-e), or remove these predictions and the sweeps of the dataset in the session."
        )
    if stored.get("norm_percentiles") != os.environ.get(NORM_ENV):
        raise SystemExit(
            f"The stored predictions of '{dataset}' were made with {NORM_ENV}={stored.get('norm_percentiles')}, "
            f"but this run has {NORM_ENV}={os.environ.get(NORM_ENV)} ({os.path.dirname(marker)}). Use one session "
            "folder (-e) per normalization."
        )


def predict_command(args):
    """Predict the tuning samples of every dataset of a setting and store the predictions for the sweeps."""
    import torch

    search, search_common = import_search()
    evaluation, _ = evaluate_decoder.import_evaluation()
    staged, checksum = resolve_checkpoint(args.checkpoint)
    args.experiment_folder = args.experiment_folder or session_folder(staged, args.data)
    context = make_context(search, search_common, args, checksum, checkpoint_family(staged))

    # A sweep skips a sample that fails with a warning. Here that would leave a hole in the stored predictions,
    # e.g. after running out of GPU memory, so it is an error.
    warnings.filterwarnings("error", message="Skipping validation sample")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name() if device == "cuda" else "CPU")
    print(f"Checkpoint {staged} ({checksum}), {NORM_ENV}={os.environ.get(NORM_ENV)}.")
    model = None
    for dataset in context["datasets"][args.data]:
        marker = os.path.join(cache_dir(context["experiment_folder"], checksum, dataset), COMPLETE)
        if os.path.exists(marker):
            check_predictions(search_common, marker, dataset)
            print(f"{dataset}: predictions are complete.")
            continue
        if model is None:
            model = evaluate_decoder.load_decoder_model(staged, device)
        search_common.check_data_download(dataset, search_common.DATA_ROOT, download=False, split="val")
        options = search.sample_options(context, args.data, dataset)
        t0 = time.time()
        search.tune_parameters(
            model, "ais", dataset, search_common.DATA_ROOT, MODEL,
            os.path.join(context["experiment_folder"], "tuning", args.data, "cache", "ais"), device,
            crop_shape=options["crop"], checkpoint_id=checksum, grid_preset="broad", subsample=options["subsample"],
            prediction_cache=os.path.join(context["experiment_folder"], "predictions"), cache_only=True,
            # The tiling of volumes and the padding of small images of the test evaluation (evaluate_decoder.py).
            predict_kwargs=evaluate_decoder.VOLUME_TILING,
            min_shape=evaluation.TRAINING_SCALE_MIN_SHAPE_2D.get(dataset),
        )
        n_predictions = len([name for name in os.listdir(os.path.dirname(marker)) if name.endswith(".npy")])
        if n_predictions == 0:
            raise RuntimeError(f"No prediction was written for '{dataset}'.")
        with open(marker, "w") as f:
            json.dump({
                "n_predictions": n_predictions, "subsample": options["subsample"], "checksum": checksum,
                "crops": tuning_crops_id(search_common, dataset), "norm_percentiles": os.environ.get(NORM_ENV),
            }, f)
        print(f"{dataset}: {n_predictions} predictions ({time.time() - t0:.0f} s)", flush=True)


def apg_generator(staged, ndim=2, device="cuda"):
    """The APG generator of a staged checkpoint: its Hiera-U decoder proposes the prompts, and the SAM2 model of
    the registry model whose image encoder the decoder was trained on segments them (2026-12-16).

    The generator is built by `common.build_apg_segmenter` of the evaluation. For volumes it is the one of the
    evaluation (`evaluate_decoder.VolumePromptGenerator`), which decodes in the Z blocks of the AIS evaluation.
    """
    import torch

    search, search_common = import_search()
    checkpoint = torch.load(staged, map_location="cpu", weights_only=True)
    if ndim == 3:
        return evaluate_decoder.load_apg_model(checkpoint, staged, device)[0]
    encoder = checkpoint["encoder_model_type"]
    interactive = search.registry_weights(encoder)["interactive_checkpoint"]
    return search_common.build_apg_segmenter(
        encoder, 2, device, decoder_path=staged, interactive_checkpoint_path=interactive,
    )


def sweep_command(args):
    """One task of the queue: sweep a grid or a list of combos on one dataset, from the cached predictions (AIS), or
    with the APG generator on the GPU (APG), which has no cache: each combo segments with SAM2."""
    search, search_common = import_search()
    staged, checksum = resolve_checkpoint(args.checkpoint)
    if args.mode == "apg":
        ndim = 2 if search.data_type(args.dataset) == "2d" else 3
        search.tune_parameters(
            apg_generator(staged, ndim), "apg", args.dataset, search_common.DATA_ROOT, MODEL,
            os.path.join(args.tuning_root, "apg"), "cuda", n_threads=args.n_threads,
            crop_shape=tuple(args.crop_3d) if args.crop_3d else None, checkpoint_id=checksum,
            shard_index=args.shard_index, num_shards=args.num_shards, grid_preset="broad", subsample=args.subsample,
            params_file=args.params_file,
        )
        return
    marker = os.path.join(cache_dir(args.experiment_folder, checksum, args.dataset), COMPLETE)
    # A sweep skips the samples it cannot load a prediction for, so an incomplete cache would go unnoticed.
    if not os.path.exists(marker):
        raise SystemExit(f"The predictions of '{args.dataset}' are not complete ({marker}). Run 'predict' first.")
    check_predictions(search_common, marker, args.dataset)
    if args.cache_only:
        return
    search.tune_parameters(
        None, "ais", args.dataset, search_common.DATA_ROOT, MODEL, os.path.join(args.tuning_root, "ais"), "cpu",
        n_threads=args.n_threads, crop_shape=tuple(args.crop_3d) if args.crop_3d else None, checkpoint_id=checksum,
        shard_index=args.shard_index, num_shards=args.num_shards, grid_preset="broad", subsample=args.subsample,
        prediction_cache=os.path.join(args.experiment_folder, "predictions"), params_file=args.params_file,
    )


def sweep_order(sweep):
    """The rank of a sweep in the queue: the sweeps of the datasets in LONG_SWEEPS first, in their order."""
    dataset = sweep["dataset"]
    return LONG_SWEEPS.index(dataset) if dataset in LONG_SWEEPS else len(LONG_SWEEPS)


def make_runner(search, context, staged, threads, slots, max_shards):
    """The queue of `parameter_search.SlurmRunner`, with worker slots in this process instead of Slurm job arrays.

    The tasks call the 'sweep' command of this script, which scores from the cached predictions.
    """

    class QueueRunner(search.SlurmRunner):
        def __init__(self):
            super().__init__(context, "", 0, threads, slots, max_shards)
            self.workers = []

        def command(self, sweep, shard_index=0, num_shards=1, cache_only=False):
            command = [
                sys.executable, os.path.abspath(__file__), "sweep", "-d", sweep["dataset"],
                "-e", context["experiment_folder"], "--checkpoint", staged, "--tuning_root", sweep["root"],
                "--mode", sweep["mode"],
            ]
            if sweep["params_file"]:
                command += ["--params_file", sweep["params_file"]]
            if sweep["crop"]:
                command += ["--crop_3d", *map(str, sweep["crop"])]
            if sweep["subsample"]:
                command += ["--subsample", str(sweep["subsample"])]
            if cache_only:
                command += ["--cache_only"]
            if num_shards > 1:
                command += ["--num_shards", str(num_shards), "--shard_index", str(shard_index)]
            return command

        def add_sweeps(self, sweeps):
            # The workers take the tasks in the order of the queue. The order of the other sweeps is kept.
            return super().add_sweeps(sorted(sweeps, key=sweep_order))

        def submit_workers(self):
            # A slot ends when it finds no open task, and a later stage adds tasks. Each slot is a thread of its
            # own that is started again here: slots that share one worker thread are not, as long as one of them
            # is left, and then the next stage runs on that single slot.
            self.workers = [worker for worker in self.workers if worker.is_alive()]
            for _ in range(max(1, slots) - len(self.workers)):
                worker = threading.Thread(
                    target=search.worker_loop, args=(str(self.queue_dir), max(1, threads // max(1, slots))),
                    daemon=True,
                )
                worker.start()
                self.workers.append(worker)

    return QueueRunner()


def search_command(args):
    if args.check:
        os.environ[CHECK_ENV] = "1"  # Also for the tasks, which are processes of their own.
    search, search_common = import_search()
    staged, checksum = resolve_checkpoint(args.checkpoint)
    args.experiment_folder = args.experiment_folder or session_folder(staged, args.data)
    context = make_context(search, search_common, args, checksum, checkpoint_family(staged))
    print(f"Checkpoint {staged} ({checksum}), {args.data}: {context['datasets'][args.data]}", flush=True)

    claims = os.path.join(context["experiment_folder"], "queue", "claims")
    if args.retry_failed and os.path.isdir(claims):
        # Only the claims of tasks (named by their index) are retried. A claim that is renamed here keeps a 'failed'
        # marker, so it must not be renamed again at the next start: the name would grow until it is too long.
        for name in os.listdir(claims):
            if name.isdigit() and os.path.exists(os.path.join(claims, name, "failed")):
                os.rename(os.path.join(claims, name), os.path.join(claims, f"{name}.failed.{time.time():.0f}"))

    runner = make_runner(search, context, staged, args.threads, args.slots, args.max_shards)
    if args.mode == "apg" and args.data == "dense":
        raise SystemExit("There is no APG search for the dense setting.")
    summary = search.search(context, runner, MODEL, args.mode, args.data)
    path = os.path.join(context["experiment_folder"], "best_parameters.json")
    with open(path + ".tmp", "w") as f:
        json.dump({
            "checkpoint": staged, "checksum": checksum, "data": args.data, "params": summary["params"],
            "min_size_per_dataset": summary.get("min_size_per_dataset", {}),
            "datasets": context["datasets"][args.data], "check": bool(os.environ.get(CHECK_ENV)),
            "norm_percentiles": os.environ.get(NORM_ENV), "n_samples": args.n_samples, "mode": args.mode,
            "summary": summary,
        }, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"Written to {path}")


def scale_command(args):
    """Choose the inference scale of the given datasets on their tuning crops, with the parameters of the session."""
    import torch

    search, search_common = import_search()
    evaluation, _ = evaluate_decoder.import_evaluation()
    staged, checksum = resolve_checkpoint(args.checkpoint)
    session = args.experiment_folder or session_folder(staged, args.data)
    tuned = evaluate_decoder.load_tuned_parameters([os.path.join(session, "best_parameters.json")], checksum)
    wrong = [name for name in args.datasets if search.data_type(name) != args.data]
    if wrong:
        raise SystemExit(f"These datasets are not of the setting '{args.data}': {wrong}.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name() if device == "cuda" else "CPU")
    print(f"Checkpoint {staged} ({checksum}), {NORM_ENV}={os.environ.get(NORM_ENV)}, mode {args.mode}.")
    checkpoint = torch.load(staged, map_location="cpu", weights_only=True)
    if args.mode == "apg":
        model, _ = evaluate_decoder.load_apg_model(checkpoint, staged, device)
    else:
        model = evaluate_decoder.load_decoder_model(staged, device)
    for dataset in args.datasets:
        search_common.check_data_download(dataset, search_common.DATA_ROOT, download=False, split="val")
        # AIS: the tuned parameters of the dataset. APG: the library defaults.
        params = evaluate_decoder.dataset_parameters(tuned, dataset) if args.mode == "ais" else {}

        def segment(raw, scale):
            return evaluation.segment(
                model, args.mode, raw, 3, dataset, MODEL, params, device,
                spacing=search_common.DATASET_SPACING.get(dataset), predict_kwargs=evaluate_decoder.VOLUME_TILING,
                inference_scale=scale,
            )

        search.tune_inference_scale(
            segment, dataset, search_common.DATA_ROOT,
            evaluate_decoder.inference_scale_path(session, args.mode, dataset),
        )


def worker_command(args):
    """Take tasks from the queue of a session that a 'search' job drives, so that a search is spread over several
    small jobs. The worker waits between the stages and ends when the result is written, when its time limit is
    close, or when no task was started or closed for 'max_idle' seconds: the search job is gone, or the open tasks
    wait for tasks that failed.
    """
    search, _ = import_search()
    queue = os.path.join(args.experiment_folder, "queue")
    result = os.path.join(args.experiment_folder, "best_parameters.json")

    def queue_state():
        """The number of tasks of the queue and of those that are done or failed."""
        tasks_path = os.path.join(queue, "tasks.json")
        n_tasks = 0
        if os.path.exists(tasks_path):
            with open(tasks_path) as f:
                n_tasks = len(json.load(f))
        claims = os.path.join(queue, "claims")
        n_closed = sum(
            any(os.path.exists(os.path.join(claims, str(index), state)) for state in ("done", "failed"))
            for index in range(n_tasks)
        )
        return n_tasks, n_closed

    state, last_change = None, time.time()
    while not os.path.exists(result) and search.seconds_left() > search.MIN_SECONDS_LEFT:
        n_tasks, n_closed = queue_state()
        if n_closed < n_tasks:
            # Returns when no task is open or can run (failed tasks count as closed), or the time limit is close.
            search.run_worker(queue, args.threads, args.slots)
        new_state = queue_state()
        if new_state != state:
            state, last_change = new_state, time.time()
        elif time.time() - last_change > args.max_idle:
            print(f"No task was started or closed for {args.max_idle} s, the worker ends.", flush=True)
            break
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_session(sub):
        sub.add_argument("--checkpoint", required=True, help="The training checkpoint or its staged copy.")
        sub.add_argument("--data", required=True, choices=SETTINGS, help="The setting of the session.")
        sub.add_argument("-e", "--experiment_folder", default=None,
                         help="The folder of the session. Default: <DECODER_SAVE_ROOT>/tuning/<checkpoint>/<data>.")
        sub.add_argument("--datasets", nargs="+", default=None,
                         help="Datasets of the setting to tune on. Default: its in-domain datasets.")
        sub.add_argument("--n_samples", type=int, default=None, help="At most this many samples per dataset.")

    sub = commands.add_parser("predict", help="Store the predictions of the tuning data of one setting (GPU).")
    add_session(sub)

    sub = commands.add_parser("search", help="Run the search of one setting from the stored predictions (CPU).")
    add_session(sub)
    sub.add_argument("--edge_rounds", type=int, default=2, help="Rounds that sweep past the grid edges.")
    sub.add_argument("--boundary_top", type=int, default=None,
                     help="The best combos that the boundary stage starts from. 0 skips the stage.")
    sub.add_argument("--threads", type=int, default=os.cpu_count(), help="The CPU threads for all tasks together.")
    sub.add_argument("--slots", type=int, default=None, help="The tasks that run at once. Default: threads / 2.")
    sub.add_argument("--max_shards", type=int, default=16, help="Split the sweep of a dataset into this many tasks.")
    sub.add_argument("--retry_failed", action="store_true", help="Run the failed tasks of an earlier run again.")
    sub.add_argument("--check", action="store_true", help="Small grids, to check the pipeline.")
    sub.add_argument("--mode", default="ais", choices=("ais", "apg"),
                     help="The segmentation mode to tune. APG runs its sweeps on the GPU (2d and 3d, 2026-12-21).")

    sub = commands.add_parser("sweep", help="One task of a search.")
    sub.add_argument("-d", "--dataset", required=True)
    sub.add_argument("--mode", default="ais", choices=("ais", "apg"))
    sub.add_argument("-e", "--experiment_folder", required=True)
    sub.add_argument("--checkpoint", required=True)
    sub.add_argument("--tuning_root", required=True)
    sub.add_argument("--params_file", default=None)
    sub.add_argument("--crop_3d", type=int, nargs=3, default=None)
    sub.add_argument("--subsample", type=int, default=None)
    sub.add_argument("--cache_only", action="store_true")
    sub.add_argument("--num_shards", type=int, default=1)
    sub.add_argument("--shard_index", type=int, default=0)
    sub.add_argument("--n_threads", type=int, default=2)

    sub = commands.add_parser("scale", help="Choose the inference scale of datasets on their tuning crops (GPU).")
    sub.add_argument("--checkpoint", required=True, help="The training checkpoint or its staged copy.")
    sub.add_argument("--data", default="3d", choices=("3d",), help="The setting of the session: sparse volumes.")
    sub.add_argument("-e", "--experiment_folder", default=None,
                     help="The folder of the session. Default: <DECODER_SAVE_ROOT>/tuning/<checkpoint>/<data>.")
    sub.add_argument("--datasets", nargs="+", required=True, help="The datasets to choose the scale for.")
    sub.add_argument("--mode", default="ais", choices=("ais", "apg"), help="The segmentation mode of the scale.")

    sub = commands.add_parser("worker", help="Take tasks of a running search, as a further (small) job.")
    sub.add_argument("-e", "--experiment_folder", required=True, help="The folder of the session.")
    sub.add_argument("--threads", type=int, default=os.cpu_count(), help="The CPU threads for all tasks together.")
    sub.add_argument("--slots", type=int, default=None, help="The tasks that run at once. Default: threads / 2.")
    sub.add_argument("--max_idle", type=int, default=1800,
                     help="End after this many seconds in which no task was started or closed.")

    args = parser.parse_args()
    if args.command in ("search", "worker") and args.slots is None:
        args.slots = max(1, args.threads // 2)
    {
        "predict": predict_command, "search": search_command, "sweep": sweep_command, "worker": worker_command,
        "scale": scale_command,
    }[args.command](args)


if __name__ == "__main__":
    main()
