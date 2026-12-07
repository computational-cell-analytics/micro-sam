"""Place the 3d tuning crops of the AIS post-processing search that are chosen from the tiles of the tuning volumes.

The tuning regions of the datasets in GENERATED are tiled, and up to MAX_TILES tiles per dataset are written to
`evaluation/tuning_crops.json`, from where `common.load_data(..., split="val")` reads them. The crops of the other
3d datasets are placed by `parameter_search.py prepare` or by hand, see the notes in that file.

    python tune_set.py candidates          # the tiles and their label statistics
    python tune_set.py write [--dry-run]   # choose the tiles and write them to tuning_crops.json

After a change of the crops, measure the sliver sizes again (`parameter_search.py prepare --sliver_sizes`).
Outputs go to OUT_ROOT (env TUNE_SET_ROOT).
"""
import os
import time
import argparse

import numpy as np
import pandas as pd

import evaluate_decoder

OUT_ROOT = os.environ.get("TUNE_SET_ROOT", os.path.join(evaluate_decoder.SAVE_ROOT, "param_analysis", "tune_set"))
MAX_TILES = 10
# The datasets whose tuning tiles are placed like the test crops (eval_crops.json): centered in the tuning region,
# without the tiles that hold far fewer objects than the median tile. One center crop per volume does not represent
# their test crops: the center crops of plantseg_root sit in the dense core of the root (36 and 46 cells, while 72 of
# the 98 test crops hold at most 20), and one crop per collection of nucverse3d makes the glia slab a third of the
# tuning data (2 of its 54 test crops).
TEST_LIKE = ("plantseg_root", "nucverse3d", "gonuclear", "celegans_atlas", "embedseg_platy_nuclei")
# The datasets that take the edge-aligned tiles with the most objects (`select_tiles`), i.e. all tiles of their slab.
MOST_OBJECTS = ("nis3d", "densecell")
GENERATED = TEST_LIKE + MOST_OBJECTS
MIN_OBJECT_SIZE = 10  # Voxels; smaller label fragments are not counted as objects in the statistics.


def tile_key(dataset, volume, start):
    return f"{dataset}|{volume}|" + "_".join(map(str, start))


def _start(value):
    return tuple(int(v) for v in value.split("_"))


def _label_statistics(labels, valid_roi):
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    keep = sizes >= MIN_OBJECT_SIZE
    # The objects that touch a lateral face of the tile are cut by it (or by the end of the volume).
    faces = np.concatenate([
        labels[:, 0].ravel(), labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()
    ])
    cut = np.isin(ids[keep], np.unique(faces))
    return {
        "shape": "x".join(map(str, labels.shape)), "n_objects": int(keep.sum()),
        "n_fragments": int((~keep).sum()), "median_size": float(np.median(sizes[keep])) if keep.any() else 0.0,
        "foreground_fraction": float((labels > 0).mean()),
        "annotated_fraction": 1.0 if valid_roi is None else float(valid_roi.mean()),
        "cut_fraction": float(cut.mean()) if keep.any() else 0.0,
    }


def candidates_command(args):
    search, search_common = evaluate_decoder.import_search()
    datasets = args.datasets or GENERATED
    rows = []
    for dataset in datasets:
        t0 = time.time()
        for volume, paths, z_range, region in search.tile_regions(dataset, search_common.DATA_ROOT, 3):
            starts = search.tile_starts(region, search.TUNING_CROP_3D, edge_aligned=True)
            test_like = set()
            if dataset in TEST_LIKE:
                test_like = set(search.tile_starts(region, search.TUNING_CROP_3D, centered=True))
                starts += sorted(test_like - set(starts))
            for start in starts:
                _, labels, valid_roi = search_common.load_evaluation_sample_3d(
                    *paths, crop_shape=search.TUNING_CROP_3D, z_range=z_range, split="val", crop_start=start,
                )
                rows.append({
                    "key": tile_key(dataset, volume, start), "dataset": dataset, "volume": volume,
                    "start": "_".join(map(str, start)),
                    "region": "x".join(str(sl.stop - sl.start) for sl in region),
                    "test_like": start in test_like, **_label_statistics(labels, valid_roi),
                })
        n = sum(row["dataset"] == dataset for row in rows)
        print(f"{dataset}: {n} candidates ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    table = pd.DataFrame(rows)
    path = os.path.join(OUT_ROOT, "candidates.csv")
    if args.datasets and os.path.exists(path):  # Replace only the datasets of this run.
        old = pd.read_csv(path)
        table = pd.concat([old[~old["dataset"].isin(datasets)], table], ignore_index=True)
    table.to_csv(path, index=False)
    print(f"Written to {path}")


def select_tiles(rows, max_tiles=MAX_TILES):
    """Up to 'max_tiles' tiles, taken round-robin over the volumes, each volume's tiles by decreasing object count."""
    queues = [
        list(group.sort_values(["n_objects", "start"], ascending=[False, True])["start"])
        for _, group in rows.groupby("volume", sort=True)
    ]
    volumes = sorted(rows["volume"].unique())
    chosen = []
    while len(chosen) < max_tiles and any(queues):
        for volume, queue in zip(volumes, queues):
            if queue and len(chosen) < max_tiles:
                chosen.append((volume, queue.pop(0)))
    return chosen


def select_test_like(rows, max_tiles=MAX_TILES):
    """Up to 'max_tiles' of the tiles that are placed like the test crops, see `parameter_search.spread_tiles`."""
    search, _ = evaluate_decoder.import_search()
    rows = rows[rows["test_like"].fillna(False).astype(bool)]
    return search.spread_tiles(list(zip(rows["n_objects"], rows["volume"], rows["start"])), max_tiles)


def write_command(args):
    search, search_common = evaluate_decoder.import_search()
    candidates = pd.read_csv(os.path.join(OUT_ROOT, "candidates.csv"))
    placed = {}
    for dataset in args.datasets or GENERATED:
        rows = candidates[(candidates["dataset"] == dataset) & (candidates["n_objects"] > 0)]
        if dataset in TEST_LIKE:
            chosen = select_test_like(rows, args.max_tiles)
            how = "tiles placed like the test crops, spread evenly over the object counts of each volume"
        else:
            chosen, how = select_tiles(rows, args.max_tiles), "round-robin over volumes, most objects first"
        # Every tuning volume needs an entry, also the ones without a chosen tile.
        volumes = [volume for volume, *_ in search.tile_regions(dataset, search_common.DATA_ROOT, 3)]
        starts = {volume: [] for volume in volumes}
        for volume, start in sorted((volume, _start(start)) for volume, start in chosen):
            starts[volume].append(list(start))
        objects = rows.set_index("key").loc[[tile_key(dataset, v, _start(s)) for v, s in chosen], "n_objects"]
        holding = f", holding {int(objects.min())}-{int(objects.max())} objects" if chosen else ""
        note = f"{len(chosen)} tiles of {len(volumes)} volumes{holding}; tune_set.py: {how}."
        placed[dataset] = {"crop_shape": list(search.TUNING_CROP_3D), "note": note, "starts": starts}
        print(f"{dataset}: {note}")
    if args.dry_run:
        return
    search.write_tuning_crops(placed)
    print(f"Written to {search.TUNING_CROPS_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("candidates", help="Tile the tuning regions and compute label statistics.")
    sub.add_argument("--datasets", nargs="+", default=None, choices=GENERATED)

    sub = commands.add_parser("write", help="Place the tuning crops in tuning_crops.json.")
    sub.add_argument("--datasets", nargs="+", default=None, choices=GENERATED)
    sub.add_argument("--max_tiles", type=int, default=MAX_TILES)
    sub.add_argument("--dry-run", action="store_true", dest="dry_run")

    args = parser.parse_args()
    {"candidates": candidates_command, "write": write_command}[args.command](args)


if __name__ == "__main__":
    main()
