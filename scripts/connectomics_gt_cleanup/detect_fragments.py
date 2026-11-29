"""Detect fragments in the neuron ground truth of the FFN-based connectomics datasets (exploration prototype).

Datasets: hemibrain, humanneurons (the cached H01 crop) and zebrafinch_j0126, read from the torch_em caches, and
the Hemi-brain-fib and J0126-sbem volumes of EMNeuron (emneuron_hemibrain, emneuron_j0126; pick one with --volume).

    python detect_fragments.py zebrafinch_j0126 --roi 512 640 0 2048 0 2048 --output /path/to/zebrafinch_flags.npz
    python detect_fragments.py zebrafinch_j0126 --roi 512 544 272 784 288 800 --view
    python detect_fragments.py emneuron_j0126 --volume 10 --view

Without --roi the block in DEFAULT_ROIS is used. See view_gt_errors.py for the viewer.

The detection works on the 6-connected components of the ids inside the block. Per component it measures the size,
whether it touches the block border, the share of its surface that touches another label without a membrane in the
raw data ('unsupported') and the share that touches a single other label ('enclosed'). The rules:

    1 crumb          fewer than 1000 voxels, and the id has a component of at least 1000 voxels in the block: a
                     piece split off a segment. The three FFN segmentations have a hard minimal segment size of
                     1000 voxels, so smaller pieces are crumbs or pieces clipped by the block border.
    7 small id       fewer than 1000 voxels, and so are all other components of the id in the block.
    2 unsupported    more than 25 % of the surface touches another label without a membrane, below 1e5 voxels.
                     These are the ragged or blocky fragments that lie on top of another neurite.
    3 enclosed       more than 90 % of the surface touches one other label, and the component is inside the block.
    4 orphan         inside the block (does not touch its border) and below 0.05 um^3, not caught by 1-3 or 7. Many of
                     these are cleanly outlined neurite pieces that end inside the block, so this rule is optional.
    5 unsupported, large   as 2 but with at least 1e5 voxels: a false split between large pieces. To review, not
                     to remove.
    6 hole           a component of label 0 that touches a single label and not the block border.

The membrane test compares the darker side of each label-label face (on in-plane smoothed raw data) with the
midpoint between the membrane level (median over the faces of the large components) and the cytoplasm level (mean
intensity of the large components). Faces towards label 0 are not tested: in zebrafinch and H01 the segments do not
reach the membranes, so these faces are bright for correct segments as well.
"""
import argparse
import os

import numpy as np
import cc3d
import fastremap
from scipy import ndimage as ndi

BIG = 100000  # voxels; components above this size define the membrane and cytoplasm intensity levels


def _faces(shape):
    for axis in range(3):
        sa, sb = [slice(None)] * 3, [slice(None)] * 3
        sa[axis], sb[axis] = slice(None, -1), slice(1, None)
        yield axis, tuple(sa), tuple(sb)


def component_table(labels, raw, resolution):
    """Compute the per-component measurements.

    Args:
        labels: The label volume (z, y, x), 0 is unlabelled.
        raw: The raw data, same shape.
        resolution: The voxel size in nm (z, y, x).

    Returns:
        The component volume (uint32) and a dict of per-component arrays (index 0 is the background).
    """
    lab, _ = fastremap.renumber(labels, preserve_zero=True)
    lab = lab.astype("uint32")
    cc = cc3d.connected_components(lab, connectivity=6, out_dtype=np.uint32)
    n, n_ids = int(cc.max()) + 1, int(lab.max()) + 1
    st = cc3d.statistics(cc)
    size = st["voxel_counts"].astype("int64")
    bb = np.array([[s.start for s in b] + [s.stop for s in b] if b is not None else [0] * 6
                   for b in st["bounding_boxes"]], dtype="int64")
    border = ((bb[:, :3] == 0) | (bb[:, 3:] == np.array(lab.shape)[None])).any(axis=1)
    parent = np.zeros(n, dtype="uint32")
    parent[cc.ravel()] = lab.ravel()
    del lab
    id_max = np.zeros(n_ids, dtype="int64")  # the size of the largest component of each id
    np.maximum.at(id_max, parent, size)
    raw_s = ndi.gaussian_filter(raw.astype("float32"), sigma=(0, 1, 1))
    raw_mean = np.bincount(cc.ravel(), weights=raw.ravel(), minlength=n) / np.maximum(size, 1)
    big = size >= BIG
    big[0] = False
    area = {0: resolution[1] * resolution[2], 1: resolution[0] * resolution[2], 2: resolution[0] * resolution[1]}

    # First pass: the intensity levels. Membrane = the darker side of all faces of the big components.
    hist = np.zeros(256)
    for axis, sa, sb in _faces(cc.shape):
        a, b = cc[sa], cc[sb]
        m = (a != b) & (big[a] | big[b])
        v = np.minimum(raw_s[sa][m], raw_s[sb][m])
        hist += np.bincount(np.clip(v, 0, 255).astype("uint8"), minlength=256)
    memb = float(np.searchsorted(np.cumsum(hist), hist.sum() / 2))
    cyto = float(np.average(raw_mean[big], weights=size[big]))
    thresh = 0.5 * (memb + cyto)

    # Second pass: surface, contact with label 0, unsupported contact, and the contact per neighbor id.
    surface, zero_c, unsup, unsup_zero = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    keys, weights, uweights = [], [], []
    for axis, sa, sb in _faces(cc.shape):
        a, b = cc[sa], cc[sb]
        m = a != b
        bright = np.minimum(raw_s[sa][m], raw_s[sb][m]) > thresh
        a, b = a[m], b[m]
        for u, v in ((a, b), (b, a)):
            surface += np.bincount(u, minlength=n) * area[axis]
            zero_c += np.bincount(u[v == 0], minlength=n) * area[axis]
            unsup_zero += np.bincount(u[(v == 0) & bright], minlength=n) * area[axis]
            d = (u != 0) & (v != 0)
            unsup += np.bincount(u[d & bright], minlength=n) * area[axis]
            k, inv, c = np.unique(u[d].astype("uint64") * np.uint64(n_ids) + parent[v[d]].astype("uint64"),
                                  return_inverse=True, return_counts=True)
            keys.append(k), weights.append(c * area[axis])
            uweights.append(np.bincount(inv, weights=bright[d], minlength=len(k)) * area[axis])
    k, inv = np.unique(np.concatenate(keys), return_inverse=True)
    w = np.bincount(inv, weights=np.concatenate(weights))
    uw = np.bincount(inv, weights=np.concatenate(uweights))
    src, nb = (k // np.uint64(n_ids)).astype("int64"), (k % np.uint64(n_ids)).astype("int64")
    order = np.lexsort((w, src))
    last = np.r_[src[order][1:] != src[order][:-1], True]
    top_nb, top_c = np.zeros(n, dtype="int64"), np.zeros(n)
    top_nb[src[order][last]], top_c[src[order][last]] = nb[order][last], w[order][last]
    surface = np.maximum(surface, 1e-9)
    table = dict(
        size=size, bb=bb, border=border, parent=parent, id_max=id_max[parent], raw_mean=raw_mean, surface=surface,
        zero_share=zero_c / surface, unsupported=unsup / surface,
        unsupported_all=(unsup + unsup_zero) / surface, top_nb=top_nb, top_share=top_c / surface,
        memb=memb, cyto=cyto, pair_src=src, pair_nb=nb, pair_area=w, pair_unsupported=uw,
        volume_um3=size * float(np.prod(resolution)) / 1e9,
    )
    return cc, table


def holes(cc, parent):
    """The label-0 components that touch exactly one label and not the volume border: (mask volume ids, fill id)."""
    zero = cc3d.connected_components(cc == 0, connectivity=6, out_dtype=np.uint32)
    nz = int(zero.max()) + 1
    st = cc3d.statistics(zero)
    bb = np.array([[s.start for s in b] + [s.stop for s in b] if b is not None else [0] * 6
                   for b in st["bounding_boxes"]], dtype="int64")
    border = ((bb[:, :3] == 0) | (bb[:, 3:] == np.array(cc.shape)[None])).any(axis=1)
    lo, hi = np.full(nz, np.iinfo("int64").max), np.zeros(nz, dtype="int64")
    for axis, sa, sb in _faces(cc.shape):
        for s1, s2 in ((sa, sb), (sb, sa)):
            z, lb = zero[s1], cc[s2]
            m = (z != 0) & (lb != 0)
            p = parent[lb[m]].astype("int64")
            np.minimum.at(lo, z[m], p)
            np.maximum.at(hi, z[m], p)
    is_hole = (lo == hi) & ~border
    is_hole[0] = False
    return zero, is_hole, hi, st["voxel_counts"].astype("int64")


def rules(t, speck_size=1000, unsupported=0.25, enclosed=0.9, orphan_um3=0.05):
    """Boolean flags per component for each rule."""
    valid = (np.arange(len(t["size"])) > 0) & (t["parent"] != 0)
    return {
        "speck": valid & (t["size"] < speck_size),
        "small_id": valid & (t["id_max"] < speck_size),
        "unsupported": valid & (t["unsupported"] > unsupported),
        "enclosed": valid & (t["top_share"] > enclosed) & ~t["border"],
        "orphan": valid & ~t["border"] & (t["volume_um3"] < orphan_um3),
    }, valid


FLAG_NAMES = {1: "crumb", 2: "unsupported", 3: "enclosed", 4: "orphan", 5: "unsupported, large", 6: "hole",
              7: "small id"}
DATA_ROOT = "/mnt/vast-nhr/projects/cidas/cca/data"
# path below the data root and voxel size in nm (z, y, x). The voxel sizes of the EMNeuron volumes are assumed.
DATASETS = {
    "hemibrain": ("hemibrain/neurons_e6712bb65fa6.h5", (8, 8, 8)),
    "humanneurons": ("humanneurons/938f0e11d653.h5", (33, 8, 8)),
    "zebrafinch_j0126": ("zebrafinch/j0126_mip0_5a3523fabf23.zarr", (20, 10, 10)),
    "emneuron_hemibrain": ("emneuron/labeled/Hemi-brain-fib", (8, 8, 8)),
    "emneuron_j0126": ("emneuron/labeled/J0126-sbem", (20, 9, 9)),
}
# The blocks (z0, z1, y0, y1, x0, x1) that are used without --roi. Datasets without an entry are read completely.
DEFAULT_ROIS = {"hemibrain": (0, 256, 0, 1024, 0, 1024), "zebrafinch_j0126": (512, 640, 0, 2048, 0, 2048)}


def read_block(dataset, roi, data_root=DATA_ROOT, volume=0):
    """Read the raw data and the labels of a block.

    Args:
        dataset: The name of the dataset, see DATASETS.
        roi: The block as a tuple of slices (z, y, x).
        data_root: The folder with the datasets.
        volume: The index of the volume, for the EMNeuron datasets.

    Returns:
        The raw data and the labels.
    """
    path = os.path.join(data_root, DATASETS[dataset][0])
    if os.path.isdir(path) and not path.endswith(".zarr"):
        import tifffile
        raw = tifffile.imread(os.path.join(path, f"{volume}.tif"))
        return raw[roi], tifffile.imread(os.path.join(path, f"{volume}_MaskIns.tif"))[roi]
    if path.endswith(".zarr"):
        import zarr
        f = zarr.open_group(path, mode="r")
        return np.asarray(f["raw"][roi]), np.asarray(f["labels"][roi])
    import h5py
    with h5py.File(path, "r") as f:
        return f["raw"][roi], f["labels"][roi]


def component_codes(table, flags):
    """The rule of every component (see FLAG_NAMES), 0 for the components that are not flagged."""
    size = table["size"]
    code = np.zeros(len(size), dtype="uint8")
    code[flags["orphan"]] = 4
    code[flags["enclosed"]] = 3
    code[flags["unsupported"] & (size >= BIG)] = 5
    code[flags["unsupported"] & (size < BIG)] = 2
    code[flags["speck"]] = 1
    code[flags["small_id"]] = 7
    return code


def flag_volume(cc, zero, table, flags):
    """The rule of every voxel (see FLAG_NAMES), 0 for the voxels that are not flagged."""
    out = component_codes(table, flags)[cc]
    out[table["hole"][zero]] = 6
    return out


def detect(labels, raw, resolution, **rule_kwargs):
    """Run the detection on a block.

    Args:
        labels: The label volume (z, y, x), 0 is unlabelled.
        raw: The raw data, same shape.
        resolution: The voxel size in nm (z, y, x).
        rule_kwargs: The thresholds of 'rules'.

    Returns:
        The flag volume (uint8, see FLAG_NAMES), the component volume and the table of the measurements. The
        entry 'code' of the table holds the rule of each component.
    """
    cc, table = component_table(labels, raw, resolution)
    zero, is_hole, fill, hole_size = holes(cc, table["parent"])
    table.update(hole=is_hole, hole_fill=fill, hole_size=hole_size)
    flags, valid = rules(table, **rule_kwargs)
    table["code"] = component_codes(table, flags)
    return flag_volume(cc, zero, table, flags), cc, table


def get_roi(dataset, roi=None):
    """The block of a dataset as a tuple of slices: the given one, else the default one, else everything."""
    roi = DEFAULT_ROIS.get(dataset) if roi is None else roi
    if roi is None:
        return np.s_[:, :, :]
    z0, z1, y0, y1, x0, x1 = roi
    return np.s_[z0:z1, y0:y1, x0:x1]


def print_summary(name, flag, table):
    """Print the number of components and the share of the labelled voxels per rule."""
    valid = (np.arange(len(table["size"])) > 0) & (table["parent"] != 0)
    total = table["size"][valid].sum()
    print(f"{name}: {valid.sum()} components, membrane level {table['memb']:.0f}, "
          f"cytoplasm level {table['cyto']:.0f}")
    counts = np.bincount(flag.ravel(), minlength=len(FLAG_NAMES) + 1)
    for value, name in FLAG_NAMES.items():
        n = table["hole"].sum() if value == 6 else (table["code"][valid] == value).sum()
        print(f"  {value} {name:20s} {n:7d} components, {counts[value] / total:8.3%} of the labelled voxels")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=list(DATASETS))
    parser.add_argument("--roi", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
                        help="The block to process. By default the block in DEFAULT_ROIS, else the full volume.")
    parser.add_argument("--volume", type=int, default=0, help="The index of the volume, for the EMNeuron datasets.")
    parser.add_argument("--data_root", default=DATA_ROOT)
    parser.add_argument("--output", help="Save the flag volume, the components and the table to this npz file.")
    parser.add_argument("--view", action="store_true", help="Show the block and the flags in napari.")
    args = parser.parse_args()

    raw, labels = read_block(args.dataset, get_roi(args.dataset, args.roi), args.data_root, args.volume)
    resolution = DATASETS[args.dataset][1]
    flag, cc, table = detect(labels, raw, resolution)
    print_summary(args.dataset, flag, table)
    if args.output:
        roi = np.array(DEFAULT_ROIS.get(args.dataset, []) if args.roi is None else args.roi)
        np.savez_compressed(args.output, flags=flag, components=cc, roi=roi, **table)
    if args.view:
        from view_gt_errors import view_fragments
        view_fragments(raw, labels, flag, cc, table, resolution, title=args.dataset)


if __name__ == "__main__":
    main()
