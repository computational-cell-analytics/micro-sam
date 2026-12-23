"""Score the saved segmentations with the expected run length (ERL) on skeletons of the ground truth.

'skeletonize' computes the skeletons of the ground-truth neurons of a block with kimimaro and saves them. Each connected
component of a neuron in the block is one skeleton, because no method can follow a neuron outside of the block. The
background (label 0) has no skeleton, so it is not scored. Skeletons below MIN_LENGTH_NM are left out. The skeleton of a
cell body has no meaning, so the objects with an in-plane radius above SOMA_RADIUS_NM (cell bodies and vessels, with the
neurites attached to them) add no run length. The same holds for the objects with more than MAX_LENGTH_NM of skeleton in
the block, which look like the astrocytes of MICrONS: one of them would make up to 92 % of the best possible ERL. Their
nodes still count for the merges of the other neurites.

'score' looks up the segment of each skeleton node and computes the ERL with 'expected_run_length' of funlib.evaluate
(https://github.com/funkelab/funlib.evaluate, MIT license). There, a segment that touches the nodes of two skeletons is
a merge, and all edges in it count as wrong. A neuron can have several skeletons in a block, one per component. A
segment that joins only skeletons of the same neuron is correct, so it is not a merge here; without this, the ground
truth itself would not reach the best possible ERL. The ERL is computed for three rules:
- 'strict': the rule of funlib.
- 'tolerant': a segment that covers less than TOLERANCE_NM of a skeleton does not merge it. This part of the skeleton
  counts as a split instead, so a node that lies just across the border does not discard the full segment.
- 'splits_only': merges are never counted.
The scores are given in nm and as a fraction of the ERL of a perfect segmentation of the block ('max_erl').

Usage:
    python evaluate_erl.py skeletonize liconn_y697_x396_test
    python evaluate_erl.py score liconn_y697_x396_test
    python evaluate_erl.py summarize
"""

import os
import sys
import json
import time
import argparse
import importlib.util
from glob import glob

import h5py
import numpy as np
import pandas as pd

from evaluate_test import TEST
from predict_decoder import BLOCKS as VALIDATION, DATA_ROOT, OUTPUT_ROOT
from prepare_test_data import OUTPUT_ROOT as TEST_DATA_ROOT

# kimimaro and the copy of 'funlib/evaluate/run_length.py' are not in the environment.
SOFTWARE = os.path.join(os.path.dirname(OUTPUT_ROOT), "software")
VALIDATION_SETTINGS = {
    "defaults": "library_defaults_dense", "tuned": "tuned_dense_beta0.4_boundary_weight0.0_min_size3000",
}
MIN_LENGTH_NM = 500
TOLERANCE_NM = 500
SOMA_RADIUS_NM = 1500
MAX_LENGTH_NM = 300000
TEASAR_PARAMS = {
    "scale": 1.5, "const": 300, "pdrf_scale": 100000, "pdrf_exponent": 4, "soma_detection_threshold": 750,
    "soma_acceptance_threshold": 3500, "soma_invalidation_scale": 2, "soma_invalidation_const": 300,
}


def load_run_length():
    spec = importlib.util.spec_from_file_location("run_length", os.path.join(SOFTWARE, "funlib_run_length.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_data_path(block):
    return os.path.join(DATA_ROOT if block in VALIDATION else TEST_DATA_ROOT, f"{block}.h5")


def find_somata(components, voxel_size):
    """Find the components with an in-plane radius above SOMA_RADIUS_NM, with the holes in their sections filled."""
    import edt
    from scipy.ndimage import binary_closing, binary_fill_holes, find_objects

    # An object with this radius in one section and with at least 0.5 um depth has at least this volume.
    min_voxels = 0.5 * np.pi * SOMA_RADIUS_NM ** 2 * 500 / np.prod(voxel_size)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    boxes = find_objects(components)
    somata = {}
    for component in np.flatnonzero(sizes > min_voxels):
        mask = components[boxes[component - 1]][::8] == component
        radius = 0
        for section in mask:
            section = np.pad(section[::2, ::2], 8)
            section = binary_fill_holes(binary_closing(section, iterations=5))
            distances = edt.edt(section, anisotropy=tuple(2 * float(v) for v in voxel_size[1:]))
            radius = max(radius, float(distances.max()))
        if radius > SOMA_RADIUS_NM:
            somata[int(component)] = radius
    return somata


def skeletonize(labels, voxel_size, num_workers):
    """Skeletonize the connected components of the labels.

    Returns:
        The node positions in voxels (z, y, x), the edges as pairs of nodes, the skeleton id of each node and the
        skeleton ids of the cell bodies.
    """
    sys.path.append(SOFTWARE + "/site")  # appended, so that the packages of the environment take precedence
    import cc3d
    import kimimaro

    # Neighbors with different ids stay apart. The ids of the components replace the uint64 ids of the neurons.
    components = cc3d.connected_components(labels, connectivity=26, out_dtype=np.uint32)
    skeletons = kimimaro.skeletonize(
        components, teasar_params=TEASAR_PARAMS, anisotropy=tuple(float(v) for v in voxel_size), dust_threshold=100,
        fix_branching=True, fix_borders=True, progress=False, parallel=num_workers,
    )
    nodes, edges, ids, offset = [], [], [], 0
    for skeleton_id, skeleton in sorted(skeletons.items()):
        if len(skeleton.edges) == 0 or skeleton.cable_length() < MIN_LENGTH_NM:
            continue
        positions = np.round(skeleton.vertices / np.asarray(voxel_size)).astype("int64")
        positions = np.clip(positions, 0, np.array(labels.shape) - 1)
        assert np.mean(components[tuple(positions.T)] == skeleton_id) > 0.99, "The nodes are not inside of the object."
        nodes.append(positions)
        edges.append(skeleton.edges.astype("int64") + offset)
        ids.append(np.full(len(positions), skeleton_id, dtype="int64"))
        offset += len(positions)
    somata = find_somata(components, voxel_size)
    print("Cell bodies and vessels (component: radius in nm):", {k: round(v) for k, v in somata.items()}, flush=True)
    return np.concatenate(nodes), np.concatenate(edges), np.concatenate(ids), np.array(list(somata), dtype="int64")


def separate_small_overlaps(segments, ids, edges, lengths, tolerance):
    """Give the part of a segment on a skeleton its own id if it covers less than 'tolerance' of the skeleton."""
    pairs, inverse = np.unique(np.stack([segments, ids], axis=1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    inside = inverse[edges[:, 0]] == inverse[edges[:, 1]]
    covered = np.bincount(inverse[edges[inside, 0]], weights=lengths[inside], minlength=len(pairs))
    small = (covered < tolerance) & (pairs[:, 0] != 0)
    new_ids = np.where(small, int(segments.max()) + 1 + np.arange(len(pairs)), pairs[:, 0])
    return new_ids[inverse]


def separate_same_neuron(segments, ids, neurons):
    """Give a segment that touches only one neuron its own id on each skeleton, so that it does not merge them."""
    _, index = np.unique(segments, return_inverse=True)
    index = index.ravel()
    pairs = np.unique(np.stack([index, neurons], axis=1), axis=0)
    one_neuron = (np.bincount(pairs[:, 0]) == 1)[index] & (segments != 0)
    _, parts = np.unique(np.stack([index, ids], axis=1), axis=0, return_inverse=True)
    return np.where(one_neuron, int(segments.max()) + 1 + parts.ravel(), segments)


def load_neurons(path, nodes, ids):
    """The index of the ground-truth neuron of each node: the most frequent label of the nodes of its skeleton."""
    labels = np.zeros(len(nodes), dtype="uint64")
    with h5py.File(path, "r") as f:
        data, depth = f["labels/neurons"], 32
        for z in range(0, data.shape[0], depth):
            inside = (nodes[:, 0] >= z) & (nodes[:, 0] < z + depth)
            if inside.any():
                positions = nodes[inside] - (z, 0, 0)
                labels[inside] = data[z:z + depth][tuple(positions.T)]
    _, neurons = np.unique(labels, return_inverse=True)
    _, skeletons = np.unique(ids, return_inverse=True)
    skeletons = skeletons.ravel()
    pairs, counts = np.unique(np.stack([skeletons, neurons.ravel()], axis=1), axis=0, return_counts=True)
    pairs = pairs[np.argsort(counts, kind="stable")]
    neuron_of_skeleton = np.zeros(skeletons.max() + 1, dtype="int64")
    neuron_of_skeleton[pairs[:, 0]] = pairs[:, 1]  # The last one is kept, which has the highest count.
    return neuron_of_skeleton[skeletons]


def compute_erl(nodes, edges, ids, segments, voxel_size, somata=(), neurons=None):
    """The ERL and the share of the skeleton length per edge type for the three merge rules.

    With 'neurons', the neuron of each node, a segment that joins skeletons of the same neuron is not a merge.
    """
    import networkx as nx
    run_length = load_run_length()

    all_edges = edges
    all_lengths = np.linalg.norm((nodes[edges[:, 0]] - nodes[edges[:, 1]]) * np.asarray(voxel_size), axis=1)
    skeleton_sizes = np.bincount(ids[edges[:, 0]], weights=all_lengths)
    excluded = np.union1d(np.asarray(somata, dtype="int64"), np.flatnonzero(skeleton_sizes > MAX_LENGTH_NM))
    scored = ~np.isin(ids[edges[:, 0]], excluded)
    edges, lengths = all_edges[scored], all_lengths[scored]
    graph = nx.Graph()
    graph.add_nodes_from((i, {"skeleton": int(s)}) for i, s in enumerate(ids))
    graph.add_edges_from((int(u), int(v), {"length": float(le)}) for (u, v), le in zip(edges, lengths))
    per_skeleton = np.bincount(ids[edges[:, 0]], weights=lengths)
    skeleton_lengths = {int(s): float(per_skeleton[s]) for s in np.unique(ids[edges[:, 0]])}

    result = {
        "max_erl": float(np.sum(per_skeleton ** 2) / per_skeleton.sum()), "path_length_mm": per_skeleton.sum() / 1e6,
        "n_skeletons": len(skeleton_lengths),
    }
    for rule, tolerance in (("strict", 0), ("tolerant", TOLERANCE_NM), ("splits_only", np.inf)):
        segs = separate_small_overlaps(segments, ids, all_edges, all_lengths, tolerance)
        if neurons is not None:
            segs = separate_same_neuron(segs, ids, neurons)
        erl, stats = run_length.expected_run_length(
            graph, "skeleton", "length", dict(enumerate(segs.tolist())), skeleton_lengths=skeleton_lengths,
            return_merge_split_stats=True,
        )
        seg_u, seg_v = segs[edges[:, 0]], segs[edges[:, 1]]
        omitted = (seg_u == 0) | (seg_v == 0)
        split = ~omitted & (seg_u != seg_v)
        merged = ~omitted & ~split & np.isin(seg_u, [s for s in stats["merge_stats"] if s != 0])
        result[f"erl_{rule}"], result[f"nerl_{rule}"] = float(erl), float(erl) / result["max_erl"]
        for name, mask in (("omitted", omitted), ("split", split), ("merged", merged)):
            result[f"{name}_{rule}"] = float(lengths[mask].sum() / lengths.sum())
        result[f"n_merging_segments_{rule}"] = len([s for s in stats["merge_stats"] if s != 0])
    return result


def get_segmentations(block):
    if block in VALIDATION:
        paths = {k: os.path.join(OUTPUT_ROOT, v, f"{block}.h5") for k, v in VALIDATION_SETTINGS.items()}
    else:
        paths = {
            p[:-3].split("_test_")[1]: p for p in sorted(glob(os.path.join(OUTPUT_ROOT, "test", f"{block}_*.h5")))
        }
    assert paths, block
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("skeletonize", "score", "summarize"))
    parser.add_argument("block", nargs="?")
    parser.add_argument("--num_workers", type=int, default=4, help="The number of processes of the skeletonization.")
    args = parser.parse_args()
    root = os.path.join(OUTPUT_ROOT, "erl")
    os.makedirs(root, exist_ok=True)

    if args.step == "summarize":
        rows = []
        for block in list(VALIDATION) + list(TEST["microns"]) + list(TEST["liconn"]):
            path = os.path.join(root, f"{block}.json")
            if not os.path.exists(path):
                print(f"Missing: {block}")
                continue
            group = f"{block.split('_')[0]} {'validation' if block in VALIDATION else 'test'}"
            rows += [{"group": group, "block": block, "setting": k, **v} for k, v in json.load(open(path)).items()]
        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(root, "results.csv"), index=False)
        columns = ["erl_strict", "erl_tolerant", "erl_splits_only", "max_erl", "nerl_strict", "nerl_tolerant",
                   "nerl_splits_only", "split_tolerant", "merged_tolerant", "merged_strict"]
        print(table[["block", "setting", "n_skeletons", "path_length_mm"] + columns].round(3).to_string(index=False))
        print(table.groupby(["group", "setting"])[columns].mean().round(3).to_string())
        return

    skeleton_path = os.path.join(root, f"{args.block}_skeletons.h5")
    start = time.time()
    if args.step == "skeletonize":
        with h5py.File(get_data_path(args.block), "r") as f:
            labels, voxel_size = f["labels/neurons"][:], np.array(f.attrs["voxel_size_nm_zyx"])
        nodes, edges, ids, somata = skeletonize(labels, voxel_size, args.num_workers)
        with h5py.File(skeleton_path, "w") as f:
            for name, data in (("nodes_zyx", nodes), ("edges", edges), ("skeleton_ids", ids), ("somata", somata)):
                f.create_dataset(name, data=data)
            f.attrs["voxel_size_nm_zyx"] = voxel_size
        print(f"{args.block}: {len(np.unique(ids))} skeletons, {len(nodes)} nodes, "
              f"{(time.time() - start) / 60:.1f} min", flush=True)
        return

    with h5py.File(skeleton_path, "r") as f:
        nodes, edges, ids = f["nodes_zyx"][:], f["edges"][:], f["skeleton_ids"][:]
        somata, voxel_size = f["somata"][:], f.attrs["voxel_size_nm_zyx"]
    neurons = load_neurons(get_data_path(args.block), nodes, ids)
    results = {}
    for setting, path in get_segmentations(args.block).items():
        with h5py.File(path, "r") as f:
            segments = f["segmentation"][:][tuple(nodes.T)].astype("int64")
        results[setting] = compute_erl(nodes, edges, ids, segments, voxel_size, somata, neurons)
        r = results[setting]
        print(f"{args.block}, {setting}: strict {r['erl_strict']:.0f}, tolerant {r['erl_tolerant']:.0f}, splits only "
              f"{r['erl_splits_only']:.0f}, max {r['max_erl']:.0f} nm", flush=True)
    with open(os.path.join(root, f"{args.block}.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
