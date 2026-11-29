"""Precompute the detected label errors of the connectomics ground truth for view_gt_errors.py.

    python precompute_gt_errors.py all
    python precompute_gt_errors.py emneuron_j0126                     # all volumes of the dataset
    python precompute_gt_errors.py emneuron_j0126 --volume 10
    python precompute_gt_errors.py zebrafinch_j0126 --roi 0 128 0 2048 0 2048

Runs the detection of detect_fragments.py or detect_synapseweb_errors.py and writes one zarr store per block to the
output folder. 'all' covers the default block of hemibrain and zebrafinch_j0126, the humanneurons crop, all volumes
of the two EMNeuron datasets and the three SynapseWeb regions. Blocks that exist are skipped unless --force is given.
The default block of zebrafinch_j0126 and the SynapseWeb apical region need about 30 GB of memory.

Content of a store:

    raw, labels      A copy of the block, so that the viewer does not depend on the source files.
    flags            The rule of every voxel (uint8), 0 for the voxels that are not flagged.
    components       Fragment datasets: the ids of the flagged components (6-connected components of the labels).
    features/*       Fragment datasets: one entry per flagged component with its id (index), the original id of its
                     label (label_id), the rule (rule_code), the size (voxels), the share of the surface without a
                     membrane and the share that touches the main neighbor.
    pieces/<rule>    One row (z, y, x, voxels) per 26-connected piece of the mask of the rule, largest first.
    block_edges      SynapseWeb: the table of the flagged block edges, see find_block_edges.
    attributes       dataset, volume, roi, first_section (SynapseWeb), resolution, flag_names, title.
"""
import argparse
import os
import shutil
import time
from glob import glob

import numpy as np
import zarr

import detect_fragments as frag
import detect_synapseweb_errors as sw
from view_gt_errors import DATASETS, FLAG_ROOT, find_pieces, fragment_layers, store_path


def write_store(path, arrays, chunks, attrs, features=None, pieces=None, block_edges=None):
    """Write a block to a zarr store. The store is written to a temporary folder first and then renamed.

    Args:
        path: The path of the store.
        arrays: The dict with the volumes (raw, labels, flags, optionally components).
        chunks: The chunk shape of the volumes.
        attrs: The attributes of the store.
        features: The dict with the columns of the table of the flagged components (optional).
        pieces: The dict with the flagged pieces of each rule, see find_pieces.
        block_edges: The table of the flagged block edges (optional).
    """
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    f = zarr.open_group(tmp, mode="w")
    for name, data in arrays.items():
        f.create_array(name, data=data, chunks=tuple(min(c, s) for c, s in zip(chunks, data.shape)))
    if features is not None:
        g = f.create_group("features")
        for name, data in features.items():
            g.create_array(name, data=np.asarray(data), chunks=(max(len(data), 1),))
    g = f.create_group("pieces")
    for code, rows in (pieces or {}).items():
        g.create_array(str(code), data=rows, chunks=rows.shape)
    if block_edges is not None and len(block_edges) > 0:
        f.create_array("block_edges", data=block_edges, chunks=block_edges.shape)
    f.attrs.update(attrs)
    if os.path.exists(path):
        shutil.rmtree(path)
    os.rename(tmp, path)


def precompute_fragments(dataset, volume=0, roi=None, data_root=frag.DATA_ROOT, flag_root=FLAG_ROOT, force=False):
    """Run the fragment detection on a block and write the store.

    Args:
        dataset: The name of the dataset, see detect_fragments.DATASETS.
        volume: The index of the volume, for the EMNeuron datasets.
        roi: The block (z0, z1, y0, y1, x0, x1). By default the block in DEFAULT_ROIS, else the full volume.
        data_root: The folder with the datasets.
        flag_root: The output folder.
        force: Whether to overwrite an existing store.
    """
    path = store_path(dataset, volume, roi, flag_root)
    if os.path.exists(path) and not force:
        print("Exists:", path)
        return
    roi = frag.DEFAULT_ROIS.get(dataset) if roi is None else tuple(roi)
    is_emneuron = dataset.startswith("emneuron_")
    title = dataset + (f", volume {volume}" if is_emneuron else "") + (f", block {roi}" if roi else "")
    resolution = frag.DATASETS[dataset][1]
    raw, labels = frag.read_block(dataset, frag.get_roi(dataset, roi), data_root, volume)
    flags, cc, table = frag.detect(labels, raw, resolution)
    frag.print_summary(title, flags, table)
    components, features = fragment_layers(cc, table, labels)
    del cc
    attrs = dict(dataset=dataset, volume=volume if is_emneuron else None, roi=roi, resolution=resolution,
                 flag_names={str(k): v for k, v in frag.FLAG_NAMES.items()}, title=title)
    write_store(path, dict(raw=raw, labels=labels, flags=flags, components=components), (4, 512, 512), attrs,
                features, find_pieces(flags, list(frag.FLAG_NAMES)))
    print("Wrote", path)


def precompute_synapseweb(region, data_root=sw.DATA_ROOT, flag_root=FLAG_ROOT, force=False):
    """Run the detection on a SynapseWeb region and write the store.

    Args:
        region: The name of the region, see detect_synapseweb_errors.REGIONS.
        data_root: The folder with the datasets.
        flag_root: The output folder.
        force: Whether to overwrite an existing store.
    """
    dataset = f"synapseweb_{region}"
    path = store_path(dataset, flag_root=flag_root)
    if os.path.exists(path) and not force:
        print("Exists:", path)
        return
    raw, labels, z0 = sw.load_volume(region, data_root)
    title = f"{dataset}, annotated sections {z0}-{z0 + len(labels)}"
    flags, block_edges = sw.detect(labels, raw, name=title)
    attrs = dict(dataset=dataset, first_section=z0, resolution=sw.RESOLUTION,
                 flag_names={str(k): v for k, v in sw.FLAG_NAMES.items()}, title=title)
    write_store(path, dict(raw=raw, labels=labels, flags=flags), (1, 1024, 1024), attrs,
                pieces=find_pieces(flags, list(sw.FLAG_NAMES)), block_edges=block_edges)
    print("Wrote", path)


def emneuron_volumes(dataset, data_root=frag.DATA_ROOT):
    """The indices of the volumes of an EMNeuron dataset."""
    folder = os.path.join(data_root, frag.DATASETS[dataset][0])
    return sorted(int(os.path.basename(p).split("_")[0]) for p in glob(os.path.join(folder, "*_MaskIns.tif")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=DATASETS + ["all"])
    parser.add_argument("--roi", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
                        help="The block to process, for the fragment datasets.")
    parser.add_argument("--volume", type=int, help="The index of the volume, for the EMNeuron datasets. By default "
                        "all volumes are processed.")
    parser.add_argument("--data_root", default=frag.DATA_ROOT)
    parser.add_argument("--flag_root", default=FLAG_ROOT, help="The output folder.")
    parser.add_argument("--force", action="store_true", help="Overwrite the blocks that exist.")
    args = parser.parse_args()
    if args.dataset == "all" and (args.roi is not None or args.volume is not None):
        parser.error("--roi and --volume need a single dataset.")

    os.makedirs(args.flag_root, exist_ok=True)
    for dataset in (DATASETS if args.dataset == "all" else [args.dataset]):
        t0 = time.time()
        if dataset.startswith("synapseweb_"):
            if args.roi is not None:
                parser.error("--roi is not supported for the SynapseWeb regions.")
            precompute_synapseweb(dataset[len("synapseweb_"):], args.data_root, args.flag_root, args.force)
        elif dataset.startswith("emneuron_"):
            volumes = emneuron_volumes(dataset, args.data_root) if args.volume is None else [args.volume]
            for volume in volumes:
                precompute_fragments(dataset, volume, args.roi, args.data_root, args.flag_root, args.force)
        else:
            precompute_fragments(dataset, 0, args.roi, args.data_root, args.flag_root, args.force)
        print(f"{dataset}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
