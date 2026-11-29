"""Detect the label errors of the SynapseWeb hippocampus volumes (exploration prototype).

    python detect_synapseweb_errors.py spine --output /path/to/spine_flags.npz
    python detect_synapseweb_errors.py apical --view

See view_gt_errors.py for the viewer.

Each volume is annotated densely in a core (a rectangle or a disk) and holds three kinds of errors:

    1 stray paint    Small painted areas outside the core: dots, crosses and short strokes, mostly in one section.
                     They are the islands of the labelled mask (26-connected, after closing the membrane gaps in
                     plane) that are not connected to the core and are below 5000 voxels or at most 2 sections thick.
    2 island         The larger islands: objects that were annotated outside the core. Reported, not an error per se.
    3 pinhole        A 2d component of label 0 of at most 50 pixels that touches a single label.
    4 block edge     A straight, axis-aligned boundary between two labels of at least 24 pixels without a membrane
                     underneath: the same object carries two ids on the two sides of a line. The membrane score
                     compares the raw data along the edge with the membrane level (median over all label-label
                     boundaries of the section, 1) and the cytoplasm level (mean inside the labels, 0); edges below
                     0.25 are flagged. The edges are not on the chunk grid of the source volume (512 x 512 x 16).

The ids are 8 bit (at most 255) and are reused for different objects, so the labels need connected components
before they are used as instances. The script prints the number of ids with several large components.
"""
import argparse
import os

import numpy as np
import cc3d
import h5py
from scipy import ndimage as ndi
from skimage.morphology import disk

DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data"
REGIONS = ("spine", "oblique", "apical")
FLAG_NAMES = {1: "stray paint", 2: "island", 3: "pinhole", 4: "block edge"}
RESOLUTION = (50, 2, 2)  # the approximate voxel size in nm (z, y, x)


def load_volume(region, data_root=DATA_ROOT):
    """Load the annotated sections of a region as uint8 arrays: (raw, labels, index of the first section)."""
    path = os.path.join(data_root, "synapseweb_hippocampus", f"synapseweb_hippocampus_{region}.h5")
    with h5py.File(path, "r") as f:
        n_z = f["labels"].shape[0]
        sections = [z for z in range(n_z) if (f["labels"][z, ::16, ::16] != 0).mean() > 0.02]
        z0, z1 = sections[0], sections[-1] + 1
        labels = np.zeros((z1 - z0,) + f["labels"].shape[1:], dtype="uint8")
        raw = np.zeros(labels.shape, dtype="uint8")
        for z in range(z0, z1):
            section = f["labels"][z]
            assert section.max() < 256
            labels[z - z0], raw[z - z0] = section, f["raw"][z]
    return raw, labels, z0


def find_islands(labels, closing_radius=6, max_size=5000, max_sections=2):
    """Split the labelled mask into the core and the islands.

    Args:
        labels: The label volume.
        closing_radius: The radius of the in-plane closing that bridges the membrane gaps between the labels.
        max_size: Islands below this number of voxels are stray paint.
        max_sections: Islands that span at most this number of sections are stray paint.

    Returns:
        The mask of the core, the mask of the stray paint and the mask of the larger islands.
    """
    fg = labels != 0
    closed = np.stack([ndi.binary_closing(m, structure=disk(closing_radius)) | m for m in fg])
    comp = cc3d.connected_components(closed, connectivity=26, out_dtype=np.uint32)
    del closed
    comp[~fg] = 0
    stats = cc3d.statistics(comp)
    size = stats["voxel_counts"].astype("int64")
    size[0] = 0
    main = int(np.argmax(size))
    n_sections = np.array([0 if b is None else b[0].stop - b[0].start for b in stats["bounding_boxes"]])
    stray = (size > 0) & ((size < max_size) | (n_sections <= max_sections))
    stray[main] = False
    large = (size > 0) & ~stray
    large[main] = False
    print(f"  islands: {stray.sum()} stray paint ({size[stray].sum() / fg.sum():.3%} of the labelled voxels), "
          f"{large.sum()} larger islands ({size[large].sum() / fg.sum():.3%}); the core holds "
          f"{size[main] / fg.sum():.3%}")
    return comp == main, stray[comp], large[comp]


def find_pinholes(labels, max_size=50):
    """The 2d components of label 0 of at most 'max_size' pixels that touch a single label."""
    mask = np.zeros(labels.shape, dtype=bool)
    n_holes = 0
    for z, section in enumerate(labels):
        zero, n = ndi.label(section == 0)
        size = np.bincount(zero.ravel(), minlength=n + 1)
        lo, hi = np.full(n + 1, 255, dtype="int64"), np.zeros(n + 1, dtype="int64")
        for a, b in ((zero[:, :-1], section[:, 1:]), (zero[:, 1:], section[:, :-1]),
                     (zero[:-1], section[1:]), (zero[1:], section[:-1])):
            m = (a != 0) & (b != 0)
            np.minimum.at(lo, a[m], b[m])
            np.maximum.at(hi, a[m], b[m])
        hole = (size <= max_size) & (lo == hi)
        hole[0] = False
        mask[z] = hole[zero]
        n_holes += int(hole.sum())
    print(f"  pinholes: {n_holes} with {mask.sum()} pixels")
    return mask


def _runs(edge, min_length):
    """The runs of True along the last axis of a 2d boolean array that are at least min_length long."""
    d = np.diff(np.pad(edge, ((0, 0), (1, 1))).astype("int8"), axis=1)
    row, start = np.nonzero(d == 1)
    stop = np.nonzero(d == -1)[1]
    keep = (stop - start) >= min_length
    return row[keep], start[keep], stop[keep]


def find_block_edges(labels, raw, min_length=24, max_score=0.25):
    """The straight axis-aligned label-label boundaries without a membrane.

    Args:
        labels: The label volume.
        raw: The raw data.
        min_length: The minimal length of a straight boundary in pixels.
        max_score: Boundaries with a membrane score below this value are flagged (1 = membrane, 0 = cytoplasm).

    Returns:
        The mask of the flagged boundaries and their table with the columns
        (section, axis of the boundary normal, position, start, stop, score, label a, label b).
    """
    mask = np.zeros(labels.shape, dtype=bool)
    rows = []
    for z, (section, image) in enumerate(zip(labels, raw)):
        fg = section != 0
        if not fg.any():
            continue
        dark = ndi.minimum_filter(ndi.gaussian_filter(image.astype("float32"), 2), size=9)
        cyto = float(image[fg].mean())
        # axis 1: boundaries between columns, which run along y. axis 0: boundaries between rows, along x.
        edges, values = {}, {}
        for axis in (0, 1):
            a = section[:-1] if axis == 0 else section[:, :-1]
            b = section[1:] if axis == 0 else section[:, 1:]
            da = dark[:-1] if axis == 0 else dark[:, :-1]
            db = dark[1:] if axis == 0 else dark[:, 1:]
            edges[axis] = (a != b) & (a != 0) & (b != 0)
            values[axis] = np.minimum(da, db)
        if not (edges[0].any() or edges[1].any()):
            continue
        memb = float(np.median(np.concatenate([values[0][edges[0]], values[1][edges[1]]])))
        for axis in (0, 1):
            edge = edges[axis] if axis == 0 else edges[axis].T
            value = values[axis] if axis == 0 else values[axis].T
            for pos, start, stop in zip(*_runs(edge, min_length)):
                score = (cyto - value[pos, start:stop].mean()) / (cyto - memb)
                if score >= max_score:
                    continue
                mid = (start + stop) // 2
                if axis == 0:
                    mask[z, pos:pos + 2, start:stop] = True
                    pair = (section[pos, mid], section[pos + 1, mid])
                else:
                    mask[z, start:stop, pos:pos + 2] = True
                    pair = (section[mid, pos], section[mid, pos + 1])
                rows.append((z, axis, pos + 1, start, stop, score, *pair))
    table = np.array(rows).reshape(-1, 8)
    pairs = {tuple(sorted(p)) for p in table[:, 6:8].astype(int).tolist()}
    print(f"  block edges: {len(table)} in {len(np.unique(table[:, 0]))} sections, between {len(pairs)} label pairs")
    return mask, table


def count_reused_ids(labels, core, min_size=5000):
    """Print the number of ids with more than one 3d component of at least min_size voxels inside the core."""
    comp = cc3d.connected_components(np.where(core, labels, 0).astype("uint8"), connectivity=26, out_dtype=np.uint32)
    size = cc3d.statistics(comp)["voxel_counts"].astype("int64")
    parent = np.zeros(len(size), dtype="int64")
    parent[comp.ravel()] = labels.ravel()
    large = size >= min_size
    large[0] = False
    n_comp = np.bincount(parent[large], minlength=256)[1:]
    print(f"  id reuse: {(n_comp > 1).sum()} of {np.count_nonzero(n_comp)} ids have more than one component of at "
          f"least {min_size} voxels in the core")


def detect(labels, raw, name="volume"):
    """Run the detection on a volume.

    Args:
        labels: The label volume.
        raw: The raw data.
        name: The name of the volume for the printed summary.

    Returns:
        The flag volume (uint8, see FLAG_NAMES) and the table of the block edges.
    """
    print(f"{name}, {len(np.unique(labels)) - 1} ids")
    core, stray, large = find_islands(labels)
    flags = np.zeros(labels.shape, dtype="uint8")
    flags[large], flags[stray] = 2, 1
    del stray, large
    flags[find_pinholes(labels)] = 3
    edge_mask, edge_table = find_block_edges(labels, raw)
    flags[edge_mask] = 4
    del edge_mask
    count_reused_ids(labels, core)
    return flags, edge_table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("region", choices=REGIONS)
    parser.add_argument("--data_root", default=DATA_ROOT)
    parser.add_argument("--output", help="Save the flag volume and the table of the block edges to this npz file.")
    parser.add_argument("--view", action="store_true", help="Show the volume and the flags in napari.")
    args = parser.parse_args()

    raw, labels, z0 = load_volume(args.region, args.data_root)
    flags, edge_table = detect(labels, raw, name=f"{args.region}: annotated sections {z0}-{z0 + len(labels)}")

    if args.output:
        np.savez_compressed(args.output, flags=flags, block_edges=edge_table, first_section=z0)
    if args.view:
        from view_gt_errors import view_flags
        view_flags(raw, labels, flags, FLAG_NAMES, RESOLUTION, title=f"synapseweb_{args.region}")


if __name__ == "__main__":
    main()
