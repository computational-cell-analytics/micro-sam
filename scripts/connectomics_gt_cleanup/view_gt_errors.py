"""View the connectomics ground truth and the detected label errors in napari (exploration prototype).

    python view_gt_errors.py zebrafinch_j0126
    python view_gt_errors.py hemibrain
    python view_gt_errors.py humanneurons
    python view_gt_errors.py emneuron_hemibrain --volume 2
    python view_gt_errors.py emneuron_j0126 --volume 10
    python view_gt_errors.py synapseweb_apical
    python view_gt_errors.py --list

The viewer does not run the detection. It shows the blocks that were precomputed with precompute_gt_errors.py and
reads them slice by slice, so it needs little memory. --in_memory loads the block completely for faster scrolling.
The fragment datasets (hemibrain, humanneurons, zebrafinch_j0126, emneuron_hemibrain, emneuron_j0126) use the rules
of detect_fragments.py, the SynapseWeb regions the rules of detect_synapseweb_errors.py. Without --roi the fragment
datasets show the block in detect_fragments.DEFAULT_ROIS, else the full volume.

Layers:

    raw, labels          The data and the ground truth with its original ids.
    flagged components   Fragment datasets only, hidden at start. Each flagged component with its own id. The status
                         bar shows the original id, the rule, the size, the share of the surface without a membrane
                         and the share that touches the main neighbor for the component below the cursor.
    one layer per rule   The mask of the voxels flagged by this rule in a fixed color, see the names of the layers.
                         Rules that flag nothing in the block get no layer.

Keys: select the layer of a rule, then 'n' jumps to its next flagged piece and 'Shift-n' to the previous one, from
the largest piece to the smallest. A piece is a 26-connected component of the mask, so pieces that touch are visited
together.
"""
import argparse
import os
from glob import glob

import numpy as np
import cc3d

import detect_fragments as frag
import detect_synapseweb_errors as sw

# The folder with the precomputed blocks, see precompute_gt_errors.py.
FLAG_ROOT = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/connectomics_gt_cleanup"
DATASETS = list(frag.DATASETS) + [f"synapseweb_{region}" for region in sw.REGIONS]
# One color per rule (RGBA).
COLORS = {
    "crumb": (1.0, 0.1, 0.1, 1.0),
    "small id": (1.0, 0.55, 0.0, 1.0),
    "unsupported": (1.0, 0.0, 1.0, 1.0),
    "enclosed": (0.0, 1.0, 1.0, 1.0),
    "orphan": (1.0, 1.0, 0.0, 1.0),
    "unsupported, large": (0.25, 0.45, 1.0, 1.0),
    "hole": (0.2, 1.0, 0.2, 1.0),
    "stray paint": (1.0, 0.1, 0.1, 1.0),
    "island": (1.0, 1.0, 0.0, 1.0),
    "pinhole": (0.2, 1.0, 0.2, 1.0),
    "block edge": (0.0, 1.0, 1.0, 1.0),
}
ZOOM = 4  # the minimal zoom after a jump, in screen pixels per in-plane voxel


def store_path(dataset, volume=0, roi=None, flag_root=FLAG_ROOT):
    """The path of the precomputed block of a dataset.

    Args:
        dataset: The name of the dataset.
        volume: The index of the volume, for the EMNeuron datasets.
        roi: The block (z0, z1, y0, y1, x0, x1) for the fragment datasets. By default the block in DEFAULT_ROIS.
        flag_root: The folder with the precomputed blocks.

    Returns:
        The path of the zarr store.
    """
    parts = [dataset]
    if dataset.startswith("emneuron_"):
        parts.append(str(volume))
    roi = frag.DEFAULT_ROIS.get(dataset) if roi is None else roi
    if roi is not None:
        parts.append("-".join(str(r) for r in roi))
    return os.path.join(flag_root, "_".join(parts) + ".zarr")


def find_pieces(flags, codes):
    """The flagged pieces (26-connected components of the mask) of each rule.

    Args:
        flags: The flag volume.
        codes: The values of the rules in the flag volume.

    Returns:
        A dict that maps each rule with flagged voxels to an array with one row (z, y, x, voxels) per piece, sorted
        from the largest to the smallest piece. The position is the voxel of the piece closest to its centroid.
    """
    result = {}
    for code in codes:
        pieces = cc3d.connected_components(flags == code, connectivity=26, out_dtype=np.uint32)
        stats = cc3d.statistics(pieces)
        size = stats["voxel_counts"]
        order = np.argsort(size[1:], kind="stable")[::-1] + 1
        rows = np.zeros((len(order), 4), dtype="int64")
        for i, piece in enumerate(order):
            box = stats["bounding_boxes"][piece]
            voxels = np.argwhere(pieces[box] == piece) + np.array([b.start for b in box])
            rows[i, :3] = voxels[np.argmin(((voxels - stats["centroids"][piece]) ** 2).sum(axis=1))]
            rows[i, 3] = size[piece]
        if len(rows) > 0:
            result[code] = rows
    return result


def _camera(viewer):
    """The camera of the viewer (moved to viewer.scene in napari 0.9)."""
    return viewer.scene.camera if hasattr(viewer, "scene") else viewer.camera


def _text_overlay(viewer):
    """The text overlay of the viewer (moved to viewer.canvas.overlays in napari 0.9)."""
    return viewer.canvas.overlays.text if hasattr(viewer, "canvas") else viewer.text_overlay


def _bind_jump_keys(viewer, pieces, scale):
    """Bind 'n' / 'Shift-n' to jump to the next / previous flagged piece of the selected rule layer."""
    scale = np.array(scale, dtype="float64")
    camera, overlay = _camera(viewer), _text_overlay(viewer)
    current = {}  # rule -> index of the current piece

    def jump(step):
        layer = viewer.layers.selection.active
        code = None if layer is None else layer.metadata.get("flag_code")
        if code is None:
            overlay.text = "Select the layer of a rule to jump between its flagged pieces."
            return
        rows = pieces[code]
        index = (current.get(code, -1 if step > 0 else 0) + step) % len(rows)
        current[code] = index
        center = rows[index, :3]
        viewer.dims.set_point(0, center[0] * scale[0])
        camera.center = tuple(center * scale)
        camera.zoom = max(camera.zoom, ZOOM / scale[-1])
        overlay.text = (f"{layer.name}: piece {index + 1} of {len(rows)}, {rows[index, 3]} voxels, "
                        f"at z, y, x = {tuple(int(c) for c in center)}")

    overlay.visible = True
    viewer.bind_key("n", lambda v: jump(1))
    viewer.bind_key("Shift-N", lambda v: jump(-1))


def view_flags(raw, labels, flags, flag_names, scale, components=None, features=None, title=None, run=True,
               pieces=None):
    """Show a volume with one mask layer per rule in napari.

    Args:
        raw: The raw data (z, y, x), a numpy or a zarr array.
        labels: The ground truth labels.
        flags: The flag volume (uint8) with the rule of every voxel, 0 for the voxels that are not flagged.
        flag_names: The dict that maps the values of the flag volume to the names of the rules.
        scale: The voxel size (z, y, x).
        components: The volume with the ids of the flagged components (optional).
        features: The table of the flagged components. Its column 'index' holds the component ids (optional).
        title: The title of the viewer window.
        run: Whether to start the event loop.
        pieces: The flagged pieces of each rule, see find_pieces. By default they are computed from the flags.

    Returns:
        The napari viewer.
    """
    import napari
    from napari.utils.colormaps import DirectLabelColormap

    if pieces is None:
        pieces = find_pieces(np.asarray(flags), list(flag_names))
    viewer = napari.Viewer(title=title or "napari")
    viewer.add_image(raw, scale=scale, name="raw", contrast_limits=(0, 255))
    viewer.add_labels(labels, scale=scale, name="labels", opacity=0.4)
    if components is not None:
        viewer.add_labels(components, scale=scale, name="flagged components", features=features, visible=False)
    transparent = (0.0, 0.0, 0.0, 0.0)
    for code, name in flag_names.items():
        if code not in pieces:
            print(f"No layer for '{name}': nothing is flagged.")
            continue
        # All rule layers share the flag volume. The colormap of each layer shows only the voxels of its rule.
        colormap = DirectLabelColormap(color_dict={None: transparent, 0: transparent, code: COLORS[name]})
        viewer.add_labels(flags, scale=scale, name=name, colormap=colormap, opacity=0.8,
                          metadata={"flag_code": code})
    _bind_jump_keys(viewer, pieces, scale)
    if run:
        napari.run()
    return viewer


def fragment_layers(cc, table, labels):
    """The volume with the ids of the flagged components and their table (a dict of columns) for the viewer."""
    code = table["code"]
    index = np.flatnonzero(code)
    label_id = np.zeros(len(code), dtype=labels.dtype)
    label_id[cc.ravel()] = labels.ravel()
    features = {
        "index": index,
        "label_id": label_id[index],
        "rule_code": code[index],
        "voxels": table["size"][index],
        "no_membrane_share": np.round(table["unsupported"][index], 2),
        "main_neighbor_share": np.round(table["top_share"][index], 2),
    }
    return np.where(code[cc] != 0, cc, 0).astype("uint32"), features


def feature_table(features):
    """The table of the flagged components for napari, with the names of the rules."""
    import pandas as pd

    features = {k: np.asarray(v) for k, v in features.items()}
    features["rule"] = np.array([frag.FLAG_NAMES[c] for c in features.pop("rule_code")], dtype=object)
    columns = ["index", "label_id", "rule", "voxels", "no_membrane_share", "main_neighbor_share"]
    return pd.DataFrame({k: features[k] for k in columns})


def view_fragments(raw, labels, flags, cc, table, resolution, title=None, run=True):
    """Show the result of detect_fragments.detect in napari, see view_flags."""
    components, features = fragment_layers(cc, table, labels)
    return view_flags(raw, labels, flags, frag.FLAG_NAMES, resolution, components, feature_table(features), title,
                      run)


def view_store(path, in_memory=False, run=True):
    """Show a precomputed block in napari.

    Args:
        path: The zarr store written by precompute_gt_errors.py.
        in_memory: Whether to load the arrays into memory. By default they are read slice by slice.
        run: Whether to start the event loop.

    Returns:
        The napari viewer.
    """
    import zarr

    f = zarr.open_group(path, mode="r")
    attrs = dict(f.attrs)
    flag_names = {int(k): v for k, v in attrs["flag_names"].items()}
    arrays = {k: (f[k][:] if in_memory else f[k]) for k in ("raw", "labels", "flags", "components") if k in f}
    features = feature_table({k: f["features"][k][:] for k in f["features"]}) if "features" in f else None
    pieces = {int(k): f["pieces"][k][:] for k in f["pieces"]}
    print(attrs["title"])
    for code, name in flag_names.items():
        rows = pieces.get(code, np.zeros((0, 4), dtype="int64"))
        print(f"  {code} {name:20s} {len(rows):7d} pieces, {rows[:, 3].sum():10d} voxels")
    return view_flags(arrays["raw"], arrays["labels"], arrays["flags"], flag_names, attrs["resolution"],
                      arrays.get("components"), features, attrs["title"], run, pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=DATASETS, nargs="?")
    parser.add_argument("--roi", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
                        help="The block to view, for the fragment datasets.")
    parser.add_argument("--volume", type=int, default=0, help="The index of the volume, for the EMNeuron datasets.")
    parser.add_argument("--flag_root", default=FLAG_ROOT, help="The folder with the precomputed blocks.")
    parser.add_argument("--in_memory", action="store_true", help="Load the block into memory.")
    parser.add_argument("--list", action="store_true", help="Print the precomputed blocks and exit.")
    args = parser.parse_args()

    stores = sorted(os.path.basename(p) for p in glob(os.path.join(args.flag_root, "*.zarr")))
    if args.list:
        print("\n".join(stores))
        return
    if args.dataset is None:
        parser.error("Pass a dataset or --list.")
    path = store_path(args.dataset, args.volume, args.roi, args.flag_root)
    if not os.path.exists(path):
        available = [s for s in stores if s.startswith(args.dataset)]
        parser.error(f"{path} does not exist. Create it with precompute_gt_errors.py. "
                     f"Precomputed for {args.dataset}: {', '.join(available) if available else 'nothing'}")
    view_store(path, args.in_memory)


if __name__ == "__main__":
    main()
