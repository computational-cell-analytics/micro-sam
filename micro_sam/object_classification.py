import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from joblib import load

from skimage.transform import resize
from skimage.measure import regionprops_table

try:
    from napari.utils import progress as tqdm
except ImportError:
    from tqdm import tqdm

import torch

from bioimage_cpp.transformation import resample
from bioimage_cpp.utils import Blocking, take_dict

from . import util
from .v2.util import DEFAULT_MODEL
from .classical_features import compute_classical_object_features


def _compute_object_features_impl(
    embeddings, segmentation, resize_embedding_shape, image_region=None, upsampler=None, pbar_update=None,
):
    # Keep the raw (C, h, w) embedding for the upsampler, which needs the channel axis first.
    embeddings_chw = embeddings

    # Bring the segmentation to a square shape matching the (square) embedding. The encoders pad the
    # image to a square, so we zero-pad the segmentation to match.
    shape = segmentation.shape
    if shape[0] == shape[1]:
        segmentation_rescaled = segmentation
    elif shape[0] > shape[1]:
        segmentation_rescaled = np.pad(segmentation, ((0, 0), (0, shape[0] - shape[1])))
    else:
        segmentation_rescaled = np.pad(segmentation, ((0, shape[1] - shape[0]), (0, 0)))
    assert segmentation_rescaled.shape[0] == segmentation_rescaled.shape[1]
    shape = segmentation_rescaled.shape

    # Resize the segmentation and embeddings to be of the same size.

    # We first resize the embedding, to an intermediate shape (passed as parameter).
    # The motivation for this is to avoid loosing smaller segmented objects when resizing the segmentation
    # to the original embedding shape. On the other hand, we avoid resizing the embeddings to the full segmentation
    # shape for efficiency reasons.
    resize_hw = tuple(min(rsh, sh) for rsh, sh in zip(resize_embedding_shape, shape))
    if upsampler is not None:
        # The embedding covers the square padded image, so the image region is padded in the same way.
        embeddings = upsampler(embeddings_chw, image_region, resize_hw, pad_to_square=True)
    elif all(t >= s for t, s in zip(resize_hw, embeddings_chw.shape[1:])):
        # Upsampling (the usual case): torch is much faster than skimage and matches it, except at the edge.
        embeddings = torch.nn.functional.interpolate(
            torch.from_numpy(np.ascontiguousarray(embeddings_chw, dtype="float32"))[None], size=resize_hw,
            mode="bilinear", align_corners=False,
        )[0].permute(1, 2, 0).numpy().astype(embeddings_chw.dtype, copy=False)  # put the channel axis last
    else:
        # Downsampling (tiny images or corner tiles): bioimage-cpp matches the skimage anti-aliasing, torch does not.
        scale = [s / t for s, t in zip(embeddings_chw.shape[1:], resize_hw)]
        matrix = np.array([
            [1.0, 0.0, 0.0, 0.0], [0.0, scale[0], 0.0, (scale[0] - 1) / 2], [0.0, 0.0, scale[1], (scale[1] - 1) / 2]
        ])
        bounding_box = (slice(0, embeddings_chw.shape[0]),) + tuple(slice(0, t) for t in resize_hw)
        embeddings = resample(
            np.ascontiguousarray(embeddings_chw, dtype="float32"), matrix, bounding_box=bounding_box
        ).transpose(1, 2, 0).astype(embeddings_chw.dtype, copy=False)  # put the channel axis last

    segmentation_rescaled = resize(
        segmentation_rescaled, embeddings.shape[:2], order=0, anti_aliasing=False, preserve_range=True
    ).astype(segmentation.dtype)

    # Which features do we use?
    all_features = regionprops_table(
        segmentation_rescaled, intensity_image=embeddings, properties=("label", "area", "mean_intensity"),
    )
    seg_ids = all_features["label"]
    features = pd.DataFrame(all_features)[
        ["area"] + [f"mean_intensity-{i}" for i in range(embeddings.shape[-1])]
    ].values

    if pbar_update is not None:
        pbar_update(1)
    return seg_ids, features


def _create_seg_and_embed_generator(segmentation, image_embeddings, is_tiled, is_3d, image=None):
    from micro_sam.v2.util import tile_features_in_image, tile_size

    assert is_tiled or is_3d

    if is_tiled:
        tile_embeds = image_embeddings["features"]
        tile_shape, halo = tile_embeds.attrs["tile_shape"], tile_embeds.attrs["halo"]
        # A 3d volume stores (z, y, x), but the tiling is in-plane.
        tiling = Blocking([0, 0], list(tile_embeds.attrs["shape"])[-2:], tile_shape)
        length = tiling.number_of_blocks * segmentation.shape[0] if is_3d else tiling.number_of_blocks
    else:
        tiling = None
        length = segmentation.shape[0]

    # The generators yield (segmentation, embeddings, image_region) per slice / tile. The image
    # region is None unless an image is given (only needed for the upsampling).
    if is_3d and is_tiled:  # 3d data with tiling
        def generator():
            for z in range(segmentation.shape[0]):
                seg_z = segmentation[z]
                image_z = None if image is None else image[z]
                for block_id in range(tiling.number_of_blocks):
                    block = tiling.get_block_with_halo(block_id, halo)

                    # Get the embeddings and segmentation for this block and slice.
                    # The embeddings cover the padded tile, so the part inside of the image is selected.
                    tile = tile_embeds[str(block_id)]
                    embeds = tile_features_in_image(tile[z].squeeze(), tile_size(tile))

                    bb = tuple(slice(beg, end) for beg, end in zip(block.outer_block.begin, block.outer_block.end))
                    seg = seg_z[bb]
                    image_region = None if image_z is None else image_z[bb]

                    yield seg, embeds, image_region

    elif is_3d:  # 3d data no tiling
        def generator():
            for z in range(length):
                seg = segmentation[z]
                embeds = image_embeddings["features"][z].squeeze()
                image_region = None if image is None else image[z]
                yield seg, embeds, image_region

    else:  # 2d data with tiling
        def generator():
            for block_id in range(length):
                block = tiling.get_block_with_halo(block_id, halo)

                # Get the embeddings and segmentation for this block.
                # The embeddings cover the padded tile, so the part inside of the image is selected.
                tile = tile_embeds[str(block_id)]
                embeds = tile_features_in_image(tile[:].squeeze(), tile_size(tile))
                bb = tuple(slice(beg, end) for beg, end in zip(block.outer_block.begin, block.outer_block.end))
                seg = segmentation[bb]
                image_region = None if image is None else image[bb]

                yield seg, embeds, image_region

    return generator, length


def compute_object_features(
    image_embeddings: util.ImageEmbeddings,
    segmentation: np.ndarray,
    resize_embedding_shape: Tuple[int, int] = (256, 256),
    verbose: bool = True,
    image: Optional[np.ndarray] = None,
    upsampler=None,
    classical_features: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute object features based on SAM embeddings.

    Args:
        image_embeddings: The precomputed image embeddings.
        segmentation: The segmentation for which to compute the features.
        resize_embedding_shape: Shape for intermediate resizing of the embeddings.
        verbose: Whether to print a progressbar for the computation.
        image: The original image, required when `upsampler` or `classical_features` is given.
        upsampler: An optional upsampler (see `upsampling.get_upsampler`). When given, the embedding
            is upsampled using the image as guidance instead of plain interpolation.
        classical_features: The classical object features to append to the embedding features, a subset
            of `classical_features.OBJECT_FEATURES`. By default no classical features are used.

    Returns:
        The segmentation ids.
        The object features. The first column is the object area in pixels. The next columns are the mean
            of each embedding channel. The classical features follow, if you pass them.
    """
    if upsampler is not None and image is None:
        raise ValueError("An 'image' is required when an 'upsampler' is given.")
    if classical_features is not None and image is None:
        raise ValueError("An 'image' is required when 'classical_features' are given.")

    seg_ids, features = _compute_embedding_object_features(
        image_embeddings, segmentation, resize_embedding_shape, verbose,
        image=image if upsampler is not None else None, upsampler=upsampler,
    )
    if classical_features is not None:
        classical = compute_classical_object_features(image, segmentation, seg_ids, classical_features)
        features = np.concatenate([features, classical], axis=1)
    return seg_ids, features


def _compute_embedding_object_features(
    image_embeddings, segmentation, resize_embedding_shape, verbose, image=None, upsampler=None
):
    is_tiled = image_embeddings["input_size"] is None
    is_3d = segmentation.ndim == 3

    # The area feature is the pixel count. The resized areas only weight the merge of the means.
    all_ids, sizes = np.unique(segmentation, return_counts=True)

    # If we have simple embeddings, i.e. 2d without tiling, then we can directly compute the features.
    if not is_tiled and not is_3d:
        embeddings = image_embeddings["features"].squeeze()
        # The upsampling is the slow part, so show a progress bar (which also drives napari's activity dots)
        # for the single upsampling call.
        desc = None if upsampler is None else f"Upsampling with {upsampler.name}"
        upsampling_pbar = util._progress_bar(total=1, desc=desc, disable=(not verbose) or (upsampler is None))
        seg_ids, features = _compute_object_features_impl(
            embeddings, segmentation, resize_embedding_shape, image_region=image, upsampler=upsampler,
            pbar_update=upsampling_pbar.update if upsampler is not None else None,
        )
        upsampling_pbar.close()
        # Small objects can vanish in the resized segmentation. Then 'seg_ids' is a subset of 'all_ids'.
        areas = sizes[np.searchsorted(all_ids, seg_ids)]
        return seg_ids, np.concatenate([areas[:, None], features[:, 1:]], axis=1)

    # Otherwise, we compute the features by iterating over slices and/or tiles,
    # compute the features for each slice / tile and accumulate them.

    # First, we compute the segmentation ids and initialize the required data structures.
    seg_ids = all_ids.tolist()
    if seg_ids[0] == 0:
        seg_ids = seg_ids[1:]
    visited = {seg_id: False for seg_id in seg_ids}

    # Then, we create a generator for iterating over the slices and / or tile.
    # This generator returns the respective segmentation and embeddings.
    seg_embed_generator, n_gen = _create_seg_and_embed_generator(
        segmentation, image_embeddings, is_tiled=is_tiled, is_3d=is_3d, image=image
    )

    # Feature vector = object area + per-channel embedding mean, so the width follows the embedding
    # channel count (256 for SAM1/SAM2, larger for e.g. DINO encoders).
    n_channels = int(next(seg_embed_generator())[1].shape[0])
    features = np.zeros((len(seg_ids), n_channels + 1), dtype="float32")

    # With an upsampler, label the bar accordingly since the upsampling is the slow part.
    desc = f"Upsampling with {upsampler.name}" if upsampler is not None else "Compute object features"
    for seg, embeds, image_region in util._progress_bar(
        seg_embed_generator(), total=n_gen, disable=not verbose, desc=desc
    ):
        # Compute this seg ids and features.
        this_seg_ids, this_features = _compute_object_features_impl(
            embeds, seg, resize_embedding_shape, image_region=image_region, upsampler=upsampler
        )
        this_seg_ids = this_seg_ids.tolist()

        # Find which of the seg ids are new (= processed for the first time).
        # And the seg ids that were already visited.
        new_idx = np.array([seg_ids.index(seg_id) for seg_id in this_seg_ids if not visited[seg_id]], dtype="int")
        visited_idx = np.array([seg_ids.index(seg_id) for seg_id in this_seg_ids if visited[seg_id]], dtype="int")

        # Get the corresponding feature indices.
        this_new_idx = np.array(
            [this_seg_ids.index(seg_id) for seg_id in this_seg_ids if not visited[seg_id]], dtype="int"
        )
        this_visited_idx = np.array(
            [this_seg_ids.index(seg_id) for seg_id in this_seg_ids if visited[seg_id]], dtype="int"
        )

        # New features can be written directly.
        features[new_idx] = this_features[this_new_idx]

        # Features that were already visited can be merged.
        if len(visited_idx) > 0:
            # Get the sizes, which are needed for computing the mean.
            prev_size = features[visited_idx, 0:1]
            this_size = this_features[this_visited_idx, 0:1]

            # The sizes themselve are merged by addition.
            features[visited_idx, 0] += this_features[this_visited_idx, 0]

            # Mean values are merged via weighted sum.
            features[visited_idx, 1:] = (
                prev_size * features[visited_idx, 1:] + this_size * this_features[this_visited_idx, 1:]
            ) / (prev_size + this_size)

        # Set all seg ids from this block to visited.
        visited.update({seg_id: True for seg_id in this_seg_ids})

    features[:, 0] = sizes[all_ids != 0]
    return np.array(seg_ids), features


def project_prediction_to_segmentation(
    segmentation: np.ndarray,
    object_prediction: np.ndarray,
    seg_ids: np.ndarray
) -> np.ndarray:
    """Project object level prediction to the corresponding segmentation to obtain a pixel level prediction.

    Args:
        segmentation: The segmentation from which the object prediction is derived.
        object_prediction: The object prediction.
        seg_ids: The segmentation ids matching the object prediction.

    Returns:
        The pixel level object prediction, corresponding to a semantic segmentation.
    """
    assert len(object_prediction) == len(seg_ids)

    # bioimage_cpp.take_dict only accepts these integer label dtypes. Napari label layers can use
    # smaller dtypes such as uint8, so cast only for the relabeling call.
    if segmentation.dtype not in (np.uint32, np.uint64, np.int32, np.int64):
        if segmentation.dtype == bool or np.issubdtype(segmentation.dtype, np.unsignedinteger):
            segmentation_for_relabeling = segmentation.astype("uint32", copy=False)
        elif np.issubdtype(segmentation.dtype, np.signedinteger):
            segmentation_for_relabeling = segmentation.astype("int32", copy=False)
        else:
            raise TypeError(f"The segmentation must have an integer dtype, got dtype={segmentation.dtype}.")
    else:
        segmentation_for_relabeling = segmentation

    prediction = {seg_id: class_pred for seg_id, class_pred in zip(seg_ids, object_prediction)}
    # Find missing segmentation ids. This will include the background id, but may include other ids of small objects.
    # Such objects may get removed in the resizing operations.
    missing_ids = np.setdiff1d(np.unique(segmentation), seg_ids)
    prediction.update({missing_id: 0 for missing_id in missing_ids})
    return take_dict(prediction, segmentation_for_relabeling)


# TODO handle images / segmentations as file paths
# TODO think about the function signature, specially how exactly we pass model and optional embedding path.
# TODO add heuristic for ndim
def run_prediction_with_object_classifier(
    images: Sequence[Union[str, os.PathLike, np.ndarray]],
    segmentations: Sequence[Union[str, os.PathLike, np.ndarray]],
    predictor,
    rf_path: Union[str, os.PathLike],
    image_key: Optional[str] = None,
    segmentation_key: Optional[str] = None,
    project_prediction: bool = True,
    ndim: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    upsampler=None,
    model_type: str = DEFAULT_MODEL,
    classical_features: Optional[Sequence[str]] = None,
    selection: Optional[Dict[str, Any]] = None,
) -> List[np.ndarray]:
    """Run prediction with a pretrained object classifier on a series of images.

    Args:
        images: The images, either given as a list of numpy array or filepaths.
        segmentations: The segmentations, either given as a list of numpy array or filepaths.
        predictor:
        rf_path:
        image_key:
        segmentation_key:
        project_prediction:
        ndim:
        tile_shape: The in-plane tile shape for computing the embeddings. By default, the tiling of the annotation
            tools is used: images larger than `DEFAULT_TILING_THRESHOLD` in-plane are tiled. Pass (0, 0) to turn
            tiling off.
        halo: The in-plane overlap of the tiles. By default, the overlap of the annotation tools is used.
        upsampler: An optional upsampler (see `upsampling.get_upsampler`) to
            upsample the embeddings with the image as guidance instead of plain interpolation.
            Use the same setting that the classifier was trained with.
        model_type: The model family of `predictor`, used to pick the matching embedding function.
            By default, the function uses the SAM2 model `DEFAULT_MODEL`.
        classical_features: The classical object features to append to the embedding features.
            Use the same features that the classifier was trained with.
        selection: The part of each ome-zarr image to use, see `micro_sam.util.load_image_data`.
            It must give one time point.
            A segmentation in an ome-zarr file is loaded with the same selection. Any other segmentation
            must have the shape of the selected image.

    Returns:
        The predictions.
    """
    assert len(images) == len(segmentations)
    # Stored as {'rf': ..., 'model_spec': ...}; older files are a bare classifier.
    obj = load(rf_path)
    rf = obj["rf"] if isinstance(obj, dict) and "rf" in obj else obj
    predictions = []
    for image, segmentation in tqdm(
        zip(images, segmentations), total=len(images), desc="Run prediction with object classifier"
    ):
        # Prepared in the same way as in the annotator, so the features match those of the GUI.
        image, this_ndim, _, resolved = util.load_input(image, image_key, selection, ndim)
        if isinstance(segmentation, (str, os.PathLike)):
            segmentation = util.load_aligned_data(segmentation, segmentation_key, resolved, is_segmentation=True)
        segmentation = util.match_image_shape(segmentation, image.shape[:this_ndim])
        embeddings = util.compute_embeddings_with_default_tiling(
            predictor, image, this_ndim, model_type, tile_shape=tile_shape, halo=halo
        )
        use_image = upsampler is not None or classical_features is not None
        seg_ids, features = compute_object_features(
            embeddings, segmentation, verbose=False, image=image if use_image else None,
            upsampler=upsampler, classical_features=classical_features,
        )
        if len(seg_ids) == 0:
            prediction = np.zeros_like(segmentation, dtype=np.int64) if project_prediction else np.array([])
        else:
            prediction = rf.predict(features)
            if project_prediction:
                prediction = project_prediction_to_segmentation(segmentation, prediction, seg_ids)
        predictions.append(prediction)
    return predictions
