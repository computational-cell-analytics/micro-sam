"""Interactive 3d tracking with micro-sam2: a simulated user tracks every ground-truth track of a 3d+t movie.

The tracking is `micro_sam.v2.prompt_based_tracking.PromptableTracking3D`. For each ground-truth track the user:
1. Draws a box on the largest plane of the object in the first timepoint of the track. Then the user tracks the
   object up to the last timepoint of the track. So the user marks where a track ends or divides.
2. Corrects the track up to 'n_corrections' times. The user finds the timepoint with the lowest 3d IoU below
   'accept_iou'. There the user deletes the prompts and draws the box on the largest plane again.
The script writes the result for each correction budget in CTC format. It scores the result with traccuracy (TRA,
DET, LNK, divisions) and with the SEG score over all timepoints. The lineage of the result is the ground-truth
lineage, because the user starts each daughter track.

The script has two baselines for the tracking, see '--method':
- 'carry_over' has no memory through time. The mask on the largest plane of a timepoint prompts the next timepoint.
- 'projection' tracks the object in the maximum projection along z. The mask of a timepoint then prompts the
  brightest plane of the object in this timepoint.

The data is a CTC set with dense 3d track masks: Fluo-N3DH-SIM+. The dataset can also be an h5 file with a movie
and the tracks of another method as the reference: 'raw' and 'segmentation' with the shape (T, Z, Y, X), and
'lineage' with the columns track, start, end and parent. Then the scores are the agreement with this method.

Usage examples:
    python evaluate_interactive_tracking_3d.py -d Fluo-N3DH-SIM+ -s 02 --frames 0 20
    python evaluate_interactive_tracking_3d.py -d /path/to/C02_nuclei_tracks_fixed.h5 --frames 0 30
"""

import os
import glob
import time
import shutil
import argparse
import tempfile

import h5py
import tifffile
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch

from micro_sam.v2.util import precompute_image_embeddings
from micro_sam.sam_annotator._state import AnnotatorState
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D

from interactive_tracking import box_of, iou
from common import use_tmpdir_for_embeddings
from tracking_util import (
    EXPERIMENT_ROOT, dense_seg_score, frame_window, gt_folder_of, load_frames, tracking_metrics, write_ctc_tracks,
)


def load_h5_movie(path, first, n_frames):
    """Load a window of a 3d+t movie and its reference tracks from an h5 file, see the module description."""
    with h5py.File(path, "r") as f:
        raw = f["raw"][first:first + n_frames]
        masks = f["segmentation"][first:first + n_frames]
        tracks = pd.DataFrame(f["lineage"][:], columns=["track", "start", "end", "parent"])
    _, _, tracks = frame_window(raw, masks, tracks, first, len(raw))
    masks, tracks = split_at_gaps(masks, tracks)
    return raw, masks, tracks


def split_at_gaps(masks, tracks):
    """Split each track at the timepoints without a mask, because the CTC format needs a mask on each timepoint.

    A piece after a gap gets a new id, and the piece before the gap is its parent.
    """
    present = [set(np.unique(frame).tolist()) for frame in masks]
    next_id = int(max(tracks["track"].max(), masks.max())) + 1
    masks, first_pieces, later_pieces, last_piece = masks.copy(), [], [], {}
    for track, start, end, parent in tracks.itertuples(index=False):
        timepoints = [t for t in range(start, end + 1) if track in present[t]]
        if not timepoints:
            continue
        breaks = [i for i in range(1, len(timepoints)) if timepoints[i] != timepoints[i - 1] + 1]
        pieces = [timepoints[i:j] for i, j in zip([0] + breaks, breaks + [len(timepoints)])]
        piece_id = track
        for n, piece in enumerate(pieces):
            if n == 0:
                first_pieces.append({"track": track, "start": piece[0], "end": piece[-1], "parent": parent})
                continue
            previous_id, piece_id, next_id = piece_id, next_id, next_id + 1
            for t in piece:
                masks[t][masks[t] == track] = piece_id
            later_pieces.append({"track": piece_id, "start": piece[0], "end": piece[-1], "parent": previous_id})
        last_piece[track] = piece_id
    # The children of a track follow its last piece. A child of a track without masks becomes a root.
    for row in first_pieces:
        row["parent"] = last_piece.get(row["parent"], 0)
    return masks, pd.DataFrame(first_pieces + later_pieces, columns=["track", "start", "end", "parent"])


def load_movie(dataset_name, sequence, first, n_frames):
    """Load a window of a 3d+t movie: the raw frames, the dense track masks and the lineage table."""
    if dataset_name.endswith(".h5"):
        return load_h5_movie(dataset_name, first, n_frames)
    raw = load_frames(dataset_name, sequence, first, first + n_frames)
    folder = os.path.join(gt_folder_of(dataset_name, sequence), "TRA")
    paths = sorted(glob.glob(os.path.join(folder, "man_track*.tif")))[first:first + n_frames]
    masks = np.stack([tifffile.imread(path) for path in paths])
    tracks = pd.read_csv(
        os.path.join(folder, "man_track.txt"), sep=" ", header=None, names=["track", "start", "end", "parent"]
    )
    _, _, tracks = frame_window(raw, masks, tracks, first, len(raw))
    return raw, masks, tracks


def subsample_time(raw, masks, tracks, stride):
    """Keep every 'stride'-th timepoint of a movie, so the objects move more between two timepoints."""
    tracks = tracks.copy()
    tracks["start"] = -(-tracks["start"] // stride)
    tracks["end"] = tracks["end"] // stride
    # A track between two kept timepoints is gone. Its children become roots.
    tracks = tracks[tracks["start"] <= tracks["end"]].copy()
    tracks["parent"] = tracks["parent"].where(tracks["parent"].isin(tracks["track"]), 0)
    masks = masks[::stride]
    return raw[::stride], np.where(np.isin(masks, tracks["track"]), masks, 0), tracks


def build_tracker(raw, model_type, embedding_path, device):
    """Compute the embeddings of all planes of the movie and build the tracker, as the tracking annotator does."""
    state = AnnotatorState()
    state.reset_state()
    state.initialize_predictor(
        raw, model_type=model_type, save_path=embedding_path, ndim=4, device=device, use_cli=True,
    )
    return state.interactive_segmenter


def add_box(tracker, gt_volume, t):
    """Draw the box of the object on its largest plane."""
    z = int(np.argmax(gt_volume.sum(axis=(1, 2))))
    tracker.add_box_prompts(t, z, [box_of(gt_volume[z])])


def largest_plane(volume_mask):
    return int(np.argmax(volume_mask.sum(axis=(1, 2))))


def volume_from_plane(tracker, t, z, mask):
    """Segment the volume of the object at a timepoint from a mask on one plane, refined on this plane first."""
    tracker._enter_timepoint(t)
    tracker._volume_segmenter.add_mask_prompts(frame_ids=z, masks=[mask], refine=True)
    return tracker._volume_segmenter.predict(early_stop_patience=tracker.z_patience) == 1


def carry_over_track(tracker, t_range):
    """Track the object without a memory through time: the mask of a timepoint prompts the next timepoint."""
    volume_mask = tracker.segment_timepoint(t_range[0])
    track = {}
    for t in range(t_range[0], t_range[1] + 1):
        if t > t_range[0]:
            z = largest_plane(volume_mask)
            volume_mask = volume_from_plane(tracker, t, z, volume_mask[z])
        if not volume_mask.any():
            break
        track[t] = volume_mask
    return track


class ProjectionLift:
    """Track the object in the maximum projection along z, then segment its volume in each timepoint.

    Args:
        tracker: The tracker, which segments the volumes.
        raw: The movie with the shape (T, Z, Y, X).
        embedding_path: The path for the embeddings of the projection.
        device: The torch device.
    """

    def __init__(self, tracker, raw, embedding_path, device):
        self.tracker, self.raw = tracker, raw
        projection = raw.max(axis=1)
        predictor = AnnotatorState().predictor
        self.embeddings = precompute_image_embeddings(
            predictor, projection, save_path=embedding_path, ndim=3, lazy_loading=True,
        )
        self.segmenter = PromptableSegmentation3D(predictor, projection, self.embeddings, device=device)

    def track(self, gt_volume, t_range):
        """Track the object from the box of its projection in the first timepoint."""
        self.segmenter.reset_predictor()
        self.segmenter.add_box_prompts(frame_ids=t_range[0], boxes=[box_of(gt_volume.any(axis=0))])
        projected = self.segmenter.predict(early_stop_patience=None, z_range=t_range) == 1
        track = {}
        for t in range(t_range[0], t_range[1] + 1):
            mask = projected[t]
            if not mask.any():
                continue
            # The object lies on the plane where the projected mask is brightest.
            z = int(np.argmax(self.raw[t][:, mask].mean(axis=1)))
            volume_mask = volume_from_plane(self.tracker, t, z, mask)
            if volume_mask.any():
                track[t] = volume_mask
        return track


def track_ious(track, gt_masks, gt_track, frames):
    """Get the 3d IoU of a predicted track with a ground-truth track on each timepoint."""
    return {t: iou(track[t], gt_masks[t] == gt_track) if t in track else 0.0 for t in frames}


def annotate_track(
    tracker, gt_masks, gt_track, n_corrections, accept_iou, box_every_timepoint=False, method="tracking",
    projection=None,
):
    """Annotate one ground-truth track and return the predicted track after each correction budget.

    The baselines 'carry_over' and 'projection' only take the first prompt, see the module description.

    With 'box_every_timepoint' the user draws the box on every timepoint. Then the tracker does not propagate the
    object through time.
    """
    frames = [t for t in range(gt_masks.shape[0]) if np.any(gt_masks[t] == gt_track)]
    t_range = (frames[0], frames[-1])
    tracker.reset_predictor()
    boxed = set(frames) if box_every_timepoint else {frames[0]}
    for t in sorted(boxed):
        add_box(tracker, gt_masks[t] == gt_track, t)
    if method == "carry_over":
        results = [carry_over_track(tracker, t_range)]
    elif method == "projection":
        results = [projection.track(gt_masks[frames[0]] == gt_track, t_range)]
    else:
        results = [tracker.predict(t_range=t_range)]
    for _ in range(n_corrections):
        ious = track_ious(results[-1], gt_masks, gt_track, frames)
        candidates = [t for t in frames if t not in boxed]
        if not candidates or min(ious.values()) >= accept_iou:
            break
        t = min(candidates, key=ious.get)
        if ious[t] >= accept_iou:
            break
        tracker.remove_prompts(t)
        add_box(tracker, gt_masks[t] == gt_track, t)
        boxed.add(t)
        results.append(tracker.predict(t_range=t_range))
    # An accepted track stays as it is for the larger budgets.
    results += [results[-1]] * (n_corrections + 1 - len(results))
    return results, [track_ious(track, gt_masks, gt_track, frames) for track in results]


def predicted_tracks(segmentation, gt_tracks):
    """Get the lineage table of a prediction that has the ids and the parents of the ground-truth.

    The function splits a track with a gap at the gap. Each later piece is the child of the piece before it.
    """
    segmentation = segmentation.copy()
    parents = dict(zip(gt_tracks["track"], gt_tracks["parent"]))
    next_id = int(max(parents)) + 1
    rows, last_piece = [], {}
    for track in sorted(parents):
        present = [t for t in range(segmentation.shape[0]) if np.any(segmentation[t] == track)]
        if not present:
            continue
        pieces = np.split(np.array(present), np.where(np.diff(present) > 1)[0] + 1)
        piece_id, parent = track, parents[track]
        for i, piece in enumerate(pieces):
            if i > 0:
                parent, piece_id, next_id = piece_id, next_id, next_id + 1
                for t in piece:
                    segmentation[t][segmentation[t] == track] = piece_id
            rows.append({"track": piece_id, "start": int(piece[0]), "end": int(piece[-1]), "parent": parent})
        last_piece[track] = piece_id
    table = pd.DataFrame(rows)
    # The parent of a child is the last piece of its parent track. A child of a track without pixels is a root.
    is_first_piece = table["track"].isin(parents)
    table.loc[is_first_piece, "parent"] = [last_piece.get(parent, 0) for parent in table.loc[is_first_piece, "parent"]]
    return segmentation, table


def run(
    dataset_name, sequence, frames, model_type, n_corrections, accept_iou, output_root, max_tracks=None,
    box_every_timepoint=False, method="tracking", stride=1,
):
    """Annotate all tracks of one movie, then write and score the result of each correction budget."""
    name = os.path.splitext(os.path.basename(dataset_name))[0]
    tag = f"{name}_{sequence}_t{frames[0]}-{frames[0] + frames[1]}_{model_type}_c{n_corrections}"
    if method != "tracking":
        tag += f"_{method}"
    if stride > 1:
        tag += f"_stride{stride}"
    if max_tracks is not None:
        tag += f"_first{max_tracks}"
    if box_every_timepoint:
        tag += "_boxall"
    result_path = os.path.join(output_root, "results", f"{tag}.csv")
    if os.path.exists(result_path):
        print(f"The result is already stored at '{result_path}'.")
        return pd.read_csv(result_path)

    raw, gt_masks, gt_tracks = load_movie(dataset_name, sequence, frames[0], frames[1] * stride)
    if stride > 1:
        raw, gt_masks, gt_tracks = subsample_time(raw, gt_masks, gt_tracks, stride)
    if max_tracks is not None:
        gt_tracks = gt_tracks.sort_values(["start", "track"]).head(max_tracks)
        gt_masks = np.where(np.isin(gt_masks, gt_tracks["track"]), gt_masks, 0)
    print(f"{dataset_name} {sequence}: {raw.shape} {raw.dtype}, {len(gt_tracks)} tracks")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_dir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    budgets = range(n_corrections + 1)
    committed = [np.zeros(gt_masks.shape, dtype="uint16") for _ in budgets]
    iou_rows = []
    try:
        start = time.time()
        tracker = build_tracker(raw, model_type, os.path.join(embedding_dir, "embeddings.zarr"), device)
        projection = None
        if method == "projection":
            projection = ProjectionLift(tracker, raw, os.path.join(embedding_dir, "projection.zarr"), device)
        embedding_time = time.time() - start

        start = time.time()
        for gt_track in tqdm(sorted(gt_tracks["track"]), desc="Annotate tracks"):
            results, ious = annotate_track(
                tracker, gt_masks, gt_track, n_corrections, accept_iou, box_every_timepoint, method, projection,
            )
            for budget in budgets:
                for t, volume_mask in results[budget].items():
                    # A new track does not overwrite a committed object, as in the annotator.
                    committed[budget][t][volume_mask & (committed[budget][t] == 0)] = gt_track
                iou_rows.extend(
                    {"track": gt_track, "t": t, "n_corrections": budget, "iou": value}
                    for t, value in ious[budget].items()
                )
        annotation_time = time.time() - start
    finally:
        shutil.rmtree(embedding_dir, ignore_errors=True)

    pred_root = os.path.join(output_root, "predictions", tag)
    gt_folder = os.path.join(pred_root, "gt", "TRA")
    write_ctc_tracks(gt_masks, gt_tracks, gt_folder)
    iou_table = pd.DataFrame(iou_rows)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    iou_table.to_csv(result_path.replace(".csv", "_ious.csv"), index=False)

    rows = []
    for budget in budgets:
        segmentation, tracks = predicted_tracks(committed[budget], gt_tracks)
        pred_folder = os.path.join(pred_root, f"corrections_{budget}", "TRA")
        write_ctc_tracks(segmentation, tracks, pred_folder)
        scores = tracking_metrics(gt_folder, pred_folder, dense_gt=True)
        scores["SEG"] = dense_seg_score(gt_masks, segmentation)
        scores["track_iou"] = iou_table[iou_table["n_corrections"] == budget].groupby("track")["iou"].mean().mean()
        rows.append({
            "dataset": dataset_name, "sequence": sequence, "first_frame": frames[0], "n_frames": raw.shape[0],
            "model": model_type, "method": method, "stride": stride, "box_every_timepoint": box_every_timepoint,
            "n_gt_tracks": len(gt_tracks), "embedding_time": embedding_time, "annotation_time": annotation_time,
            "n_corrections": budget, **scores,
        })
    result = pd.DataFrame(rows)
    result.to_csv(result_path, index=False)
    print(result.T.to_string(header=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--dataset_name", type=str, default="Fluo-N3DH-SIM+", help="A CTC set or an h5 file.")
    parser.add_argument("-s", "--sequence", type=str, default="02")
    parser.add_argument(
        "--frames", type=int, nargs=2, default=(0, 20),
        help="The first timepoint and the number of timepoints, counted after --stride.",
    )
    parser.add_argument("-m", "--model_type", type=str, default="hvit_l_cells")
    parser.add_argument("--n_corrections", type=int, default=2, help="The largest number of corrections per track.")
    parser.add_argument("--accept_iou", type=float, default=0.9, help="The user accepts a track above this 3d IoU.")
    parser.add_argument(
        "--box_every_timepoint", action="store_true",
        help="The reference without tracking: the user draws the box on every timepoint.",
    )
    parser.add_argument(
        "--method", type=str, default="tracking", choices=("tracking", "carry_over", "projection"),
        help="The tracking of micro-sam2 or a baseline. A baseline needs --n_corrections 0.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Keep every n-th timepoint, for more motion.")
    parser.add_argument("--max_tracks", type=int, default=None, help="Only annotate the first tracks, for a test.")
    parser.add_argument("-o", "--output_root", type=str, default=os.path.join(EXPERIMENT_ROOT, "interactive_3d"))
    args = parser.parse_args()
    if args.method != "tracking" and (args.n_corrections > 0 or args.box_every_timepoint):
        parser.error("A baseline needs --n_corrections 0 and no --box_every_timepoint.")

    use_tmpdir_for_embeddings()
    run(
        args.dataset_name, args.sequence, tuple(args.frames), args.model_type, args.n_corrections, args.accept_iou,
        args.output_root, max_tracks=args.max_tracks, box_every_timepoint=args.box_every_timepoint,
        method=args.method, stride=args.stride,
    )


if __name__ == "__main__":
    main()
