"""Grid search over the multicut post-processing of the Hiera-U prediction for one MICrONS block.

The grid covers the parameters of the over-segmentation ('boundary_weight', 'density_threshold', 'sigma'), the
multicut bias 'beta' and a size filter. Each over-segmentation is computed once with the library
('micro_sam.v2.postprocessing.multicut_segmentation') with the first 'beta', and the region graph of it is solved for
the other values like the library does (`_multicut`). The first over-segmentation of a run is also solved for the first
'beta', to check that this gives the segmentation of the library. The size
filter removes the objects below 'min_size' voxels and fills their voxels by a watershed of the remaining objects on
the boundary map. The CREMI score leaves out the voxels with the ground-truth label 0.

The scores are appended to '<prediction_root>/grid_search/<block>_bw<boundary_weight>.csv', and a rerun skips the
scored combinations. The boundary weights can run in parallel processes.

Usage:
    python grid_search.py --block microns_column_l23_validation --boundary_weights 0.25
    python grid_search.py --block microns_column_l56_validation --boundary_weights 0.0 --seeding 2 0.5 \\
        --min_sizes 0 1000 3000
"""

import os
import csv
import time
import argparse
import itertools

import h5py
import numpy as np

from predict_decoder import DATA_ROOT, OUTPUT_ROOT
from segment_and_score import MODEL_TYPE, score

BOUNDARY_WEIGHTS = (0.0, 0.25, 0.5)
SEEDING = ((2.0, 0.5), (4.0, 0.5), (2.0, 1.0), (4.0, 1.0))  # (density_threshold, sigma)
# The first beta is the one of the library call that gives the over-segmentation. Lower values merge more and take
# longer: 0.1 took 13 min per multicut on a block of 256 x 1024 x 1024 voxels.
BETAS = (0.5, 0.4, 0.3, 0.2)
MIN_SIZES = (0, 100, 1000)
N_ITER, DT = 50, 1.0
FIELDS = (
    "boundary_weight", "density_threshold", "sigma", "beta", "min_size", "cremi", "vi_split", "vi_merge",
    "adapted_rand", "ignored_fraction", "n_objects_segmentation", "n_objects_labels",
)


def solve_multicut(oversegmentation, boundary_map, beta_values, num_workers):
    """Solve the multicut of an over-segmentation for each beta, as `micro_sam.v2.postprocessing._multicut` does."""
    from bioimage_py.graph import distributed_edge_features
    from bioimage_py.segmentation import compute_edge_costs, multicut_decomposition

    # The ids of each plane follow the ids of the plane before, see `_multicut`.
    plane_max = oversegmentation.reshape(len(oversegmentation), -1).max(axis=1).astype("int64")
    counts = np.diff(np.concatenate([[0], plane_max]))
    n_nodes = int(plane_max[-1]) + 1
    graph, features = distributed_edge_features(
        oversegmentation, boundary_map, feature_type="edge_map", block_shape=None, n_nodes=n_nodes,
        num_workers=1, progress=None,
    )
    node_slices = np.concatenate([[0], np.repeat(np.arange(len(counts)), counts)])
    uv_ids = graph.uv_ids()
    z_edges = node_slices[uv_ids[:, 0]] != node_slices[uv_ids[:, 1]]
    for beta in beta_values:
        costs = compute_edge_costs(
            features[:, 0], edge_sizes=features[:, 1], weighting_scheme="xyz", z_edge_mask=z_edges, beta=beta,
        )
        node_labels = np.asarray(multicut_decomposition(graph, costs, n_threads=num_workers))
        object_ids = np.unique(node_labels[1:], return_inverse=True)[1] + 1
        labeling = np.concatenate([[0], object_ids]).astype("uint32")
        yield beta, labeling[oversegmentation]


def size_filter(segmentation, boundary_map, min_size):
    """Remove the objects below 'min_size' voxels and fill their voxels from the neighboring objects."""
    from bioimage_cpp.segmentation import watershed

    if min_size == 0:
        return segmentation
    sizes = np.bincount(segmentation.ravel())
    small = sizes < min_size
    small[0] = True
    markers = np.where(small[segmentation], 0, segmentation).astype("uint32")
    return watershed(boundary_map, markers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", default="microns_column_l23_validation", help="The block to tune on.")
    parser.add_argument("--data_root", default=DATA_ROOT, help="The folder with the exported blocks.")
    parser.add_argument("--prediction_root", default=OUTPUT_ROOT, help="The folder with the predictions.")
    parser.add_argument(
        "--boundary_weights", type=float, nargs="+", default=BOUNDARY_WEIGHTS, help="The boundary weights to run."
    )
    parser.add_argument(
        "--seeding", type=float, nargs="+", default=[v for pair in SEEDING for v in pair],
        help="The pairs of density threshold and sigma to run, as a flat list.",
    )
    parser.add_argument(
        "--betas", type=float, nargs="+", default=BETAS, help="The betas to run; the first one is the library call."
    )
    parser.add_argument("--min_sizes", type=int, nargs="+", default=MIN_SIZES, help="The size filters to score.")
    parser.add_argument("--num_workers", type=int, default=16, help="The number of threads.")
    args = parser.parse_args()
    seeding = list(zip(args.seeding[::2], args.seeding[1::2]))
    betas_all, min_sizes = tuple(args.betas), tuple(args.min_sizes)

    from micro_sam.v2.postprocessing import multicut_boundary_map, multicut_segmentation

    output_root = os.path.join(args.prediction_root, "grid_search")
    os.makedirs(output_root, exist_ok=True)

    with h5py.File(os.path.join(args.prediction_root, f"{args.block}.h5"), "r") as f:
        prediction = f["prediction"][:]
    with h5py.File(os.path.join(args.data_root, f"{args.block}.h5"), "r") as f:
        labels = f["labels/neurons"][:]
    foreground, boundary = prediction[0], prediction[4]
    foreground_range = (foreground.min(), foreground.max())

    checked = False
    for boundary_weight, (density_threshold, sigma) in itertools.product(args.boundary_weights, seeding):
        table_path = os.path.join(output_root, f"{args.block}_bw{boundary_weight}.csv")
        done = set()
        if os.path.exists(table_path):
            with open(table_path) as f:
                done = {tuple(float(row[k]) for k in FIELDS[:5]) for row in csv.DictReader(f)}
        else:
            with open(table_path, "w") as f:
                csv.writer(f).writerow(FIELDS)
        combinations = [
            (boundary_weight, density_threshold, sigma, beta, min_size)
            for beta, min_size in itertools.product(betas_all, min_sizes)
        ]
        if all(combination in done for combination in combinations):
            continue
        start = time.time()
        params = {
            "beta": betas_all[0], "density_threshold": density_threshold, "sigma": sigma, "n_iter": N_ITER, "dt": DT,
            "boundary_weight": boundary_weight, "min_size": 0,
        }
        oversegmentation = np.zeros(foreground.shape, dtype="uint32")
        reference = multicut_segmentation(
            prediction, model_type=MODEL_TYPE, oversegmentation=oversegmentation, num_workers=args.num_workers,
            verbose=False, **params,
        )
        boundary_map = multicut_boundary_map(
            foreground, boundary if boundary_weight else None, boundary_weight, foreground_range
        ).astype("float32")
        print(f"bw {boundary_weight}, density {density_threshold}, sigma {sigma}: "
              f"{int(oversegmentation.max())} regions in {(time.time() - start) / 60:.1f} min", flush=True)

        betas = betas_all if not checked else betas_all[1:]
        results = solve_multicut(oversegmentation, boundary_map, betas, args.num_workers)
        if checked:
            results = itertools.chain([(betas_all[0], reference)], results)
        for beta, segmentation in results:
            if beta == betas_all[0] and not checked:
                # The segmentation of the library and of this function must agree up to the ids.
                check = score(segmentation, reference.astype("uint64"))
                assert check["vi_split"] < 1e-6 and check["vi_merge"] < 1e-6, f"Mismatch with the library: {check}"
                print(f"  check against the library passed: {check}", flush=True)
                checked = True
            for min_size in min_sizes:
                combination = (boundary_weight, density_threshold, sigma, beta, min_size)
                if combination in done:
                    continue
                result = score(size_filter(segmentation, boundary_map, min_size), labels)
                row = dict(zip(FIELDS[:5], combination), **result)
                with open(table_path, "a") as f:
                    csv.writer(f).writerow([row[k] for k in FIELDS])
                print(f"  beta {beta}, min_size {min_size}: CREMI {result['cremi']:.4f} "
                      f"(split {result['vi_split']:.3f}, merge {result['vi_merge']:.3f}, "
                      f"{result['n_objects_segmentation']} objects), {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
