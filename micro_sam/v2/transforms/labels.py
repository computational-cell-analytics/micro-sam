from typing import Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from scipy.ndimage import binary_dilation

from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

from bioimage_cpp.segmentation import label as connected_components, relabel_sequential
from bioimage_cpp.distance import distance_transform, geodesic_distance_field, vector_difference_transform


# The integer dtypes that bioimage-cpp's connected-component labeling accepts.
# Written into the foreground target channel, which otherwise holds 0 or 1, for voxels without ground truth.
FOREGROUND_IGNORE_VALUE = -1

SUPPORTED_LABEL_DTYPES = frozenset(
    np.dtype(name) for name in ("bool", "uint8", "uint16", "uint32", "uint64", "int32", "int64")
)


def _instance_labels(labels):
    """Relabel each connected region as a unique integer instance.

    Wraps a connected-components labeling so that disconnected regions with the
    same label ID get separate consecutive IDs. Used as label_transform2 in the
    interactive generalist dataloaders.
    """
    # bioimage-cpp reads raw bytes as native byte order; some EmbedSeg masks are big-endian.
    if not labels.dtype.isnative:
        labels = labels.byteswap().view(labels.dtype.newbyteorder())
    # bioimage-cpp accepts only bool, uint8/16/32/64 and int32/64. Cast anything else: some datasets store
    # integer ids as floats (MoNuSeg, MoNuSAC) and others as narrow integers (Omnipose masks are int8 or int16).
    if labels.dtype not in SUPPORTED_LABEL_DTYPES:
        labels = labels.astype("int64")
    return connected_components(labels).astype("int64")


def semantic_labels(labels):
    """Convert an instance segmentation into a three class semantic map.

    Args:
        labels: The instance segmentation.

    Returns:
        The semantic map, with 0 for the background, 1 for the object boundary and 2 for the object interior.
    """
    instances = _instance_labels(labels)
    semantic = np.zeros(instances.shape, dtype="int64")
    semantic[instances > 0] = 2
    # The inner boundary mode only marks pixels inside an object, so the boundary stays part of the foreground.
    semantic[find_boundaries(instances, mode="inner")] = 1
    return semantic


def _axondeepseg_pre_label_transform(y):
    """Extract axon instances from AxonDeepSeg semantic labels via connected components.

    Runs before the sampler so MinInstanceSampler can count actual axon instances
    rather than just binary foreground (0/1).
    """
    return connected_components(y == 2).astype("uint32")


def _astih_pre_label_transform(y, min_size=20):
    """Extract axon instances from ASTIH semantic labels (0=background, 1=myelin, 2=axon).

    Same encoding as AxonDeepSeg, so the axon class alone is taken: every myelinated fibre's
    interior is fully ringed by its own sheath, which keeps neighbouring interiors disconnected.
    Running connected components over the whole foreground instead would bridge touching sheaths.
    Objects below *min_size* pixels are annotation specks and are dropped.
    """
    instances = connected_components(y == 2).astype("uint32")
    ids, counts = np.unique(instances, return_counts=True)
    drop = ids[(counts < min_size) & (ids > 0)]
    if drop.size:
        instances[np.isin(instances, drop)] = 0
        instances = connected_components(instances > 0).astype("uint32")
    return instances


def _compact_label_ids(labels, keep=()):
    """Relabel the instances to 1..n, keeping the ids in ``keep`` as they are.

    The flip augmentation casts labels to float32 and back, which merges ids above 2^24: connectomics volumes
    number their neurons far beyond that. Runs as the label_transform, after the sampler and before the flips.
    """
    labels = np.asarray(labels)
    ids = np.unique(labels)
    lut = np.zeros(len(ids), dtype="int64")
    instances = (ids != 0) & ~np.isin(ids, keep)
    lut[instances] = np.arange(1, int(instances.sum()) + 1)
    for value in keep:
        lut[ids == value] = value
    return lut[np.searchsorted(ids, labels)]


def _labels_to_uint32(labels):
    """Widen labels so that an ignore label fits. torch_em recasts labels to their loaded dtype before
    label_transform2, so this has to run as the pre_label_transform."""
    return np.asarray(labels).astype("uint32")


def _connected_components_pre_label_trafo(labels, ignore_label=None, foreground_class=None):
    """Connected components of a patch, as the pre_label_transform, so that the sampler counts instances.

    torch_em runs the sampler before label_transform2, so without this a sampler sees binary or semantic labels as
    one id. Touching objects with different ids stay separate, and the disconnected pieces of one id become separate
    instances. The output is uint32, which torch_em keeps as the loaded dtype.

    Args:
        labels: The label patch.
        ignore_label: The id of the ignored voxels, which keep their id and are not labeled.
        foreground_class: For semantic labels, the class whose mask is labeled; all other classes are background.
    """
    labels = np.asarray(labels)
    ignore = None if ignore_label is None else labels == ignore_label
    if foreground_class is not None:
        labels = labels == foreground_class
    if ignore is not None:
        labels = np.where(ignore, 0, labels)
    if labels.dtype != bool:
        labels = labels.astype("uint32")
    instances = connected_components(labels).astype("uint32")
    if ignore is not None:
        instances[ignore] = ignore_label
    return instances


def _ignore_missing_raw_trafo(
    raw, labels, ignore_label, normalizer=None, min_area=4096, transform=None, any_constant=False
):
    """Mark labels as *ignore_label* where the raw holds a missing tile, normalize the raw, then apply *transform*.

    A missing tile is a connected region of exact zeros in a slice with at least *min_area* pixels. With
    *any_constant*, it is a connected region of any one constant value. Some volumes fill missing data with such a
    value, for example 128 or a saturated 254. The test needs the stored intensities, since a percentile
    normalization clips dark tissue to zero as well, so the leaf's raw_transform must leave the normalization to
    *normalizer*, which runs here after the test. Runs as the joint 'transform', so it sees the raw and precedes
    label_transform2. The loaded label dtype must hold *ignore_label*, see :func:`_labels_to_uint32`.
    """
    raw = np.asarray(raw)
    labels = np.asarray(labels)
    if any_constant:
        # The channels of the prepared raw are copies, so the first one holds the stored intensities.
        values = raw[0] if raw.ndim == labels.ndim + 1 else raw
        zero = np.zeros(values.shape, dtype=bool)
    else:
        zero = np.all(raw == 0, axis=0) if raw.ndim == labels.ndim + 1 else raw == 0
    missing = np.zeros_like(zero)
    slices = zero if zero.ndim == 3 else zero[None]
    out = missing if missing.ndim == 3 else missing[None]
    for z in range(slices.shape[0]):
        if any_constant:
            plane = values[z] if values.ndim == 3 else values
            # Connected components of equal-valued pixels: every value gets an id above the background 0.
            value_ids = np.unique(plane, return_inverse=True)[1].reshape(plane.shape).astype("uint32") + 1
            components = connected_components(value_ids)
        else:
            components = connected_components(slices[z])
        if components.max() == 0:
            continue
        areas = np.bincount(components.ravel().astype("int64"))
        big = np.flatnonzero(areas >= min_area)
        big = big[big > 0]
        if big.size:
            out[z] = np.isin(components, big)
    if missing.any():
        if labels.dtype.kind in "ui" and ignore_label > np.iinfo(labels.dtype).max:
            labels = labels.astype("uint32")
        else:
            labels = labels.copy()
        labels[missing] = ignore_label
    if normalizer is not None:
        raw = normalizer(raw)
    if transform is not None:
        raw, labels = transform(raw, labels)
    return raw, labels


def _ignore_unlabelled_blobs_trafo(raw, labels, ignore_label, min_area=20000, transform=None):
    """Mark large connected unlabelled regions as *ignore_label*, then apply *transform*.

    For volumes where somata or vessels were left out of the segmentation. Extracellular space
    and membranes form thin unlabelled seams far below *min_area*, so they stay background.
    """
    labels = np.asarray(labels)
    background = labels == 0
    blobs = np.zeros_like(background)
    slices = background if background.ndim == 3 else background[None]
    out = blobs if blobs.ndim == 3 else blobs[None]
    for z in range(slices.shape[0]):
        components = connected_components(slices[z])
        if components.max() == 0:
            continue
        areas = np.bincount(components.ravel().astype("int64"))
        big = np.flatnonzero(areas >= min_area)
        big = big[big > 0]
        if big.size:
            out[z] = np.isin(components, big)
    if blobs.any():
        if labels.dtype.kind in "ui" and ignore_label > np.iinfo(labels.dtype).max:
            labels = labels.astype("uint32")
        else:
            labels = labels.copy()
        labels[blobs] = ignore_label
    if transform is not None:
        raw, labels = transform(raw, labels)
    return raw, labels


def _em_cell_label_trafo(y, label_trafo, ignore_label=None):
    # Take the ignore mask before label_trafo, which replaces the instance ids with distances.
    ignore = None if ignore_label is None else np.asarray(y) == ignore_label
    y = label_trafo(y)

    # Prepare the true background.
    instances = y[0]

    bd = find_boundaries(instances.astype("uint32"), mode="outer").astype("uint8")
    fg = (instances > 0).astype("uint8")
    expected_fg = (fg & ~bd).astype("float32")
    if ignore is not None:
        expected_fg[ignore] = FOREGROUND_IGNORE_VALUE

    expected_y = np.concatenate([expected_fg[None], y[2:]], axis=0)

    return expected_y


def _plantseg_label_trafo(y, data, label_trafo):
    """Map the PlantSeg unannotated regions to ignore and the background id to 0.

    In root, label 1 is the background and label 0 the unannotated deeper tissue. In ovules (with the
    'label_with_ignore' key), 0 is the background and -1 marks the unannotated regions.
    """
    if data == "root":
        ignore = y == 0
        y[y == 1] = 0
    elif data == "ovules":
        ignore = y == -1
        y[ignore] = 0
    else:
        raise ValueError

    if label_trafo is None:
        return y

    y = label_trafo(y)
    fg_channel = 1 if getattr(label_trafo, "instances", False) else 0
    y[fg_channel][ignore] = FOREGROUND_IGNORE_VALUE
    return y


def _ignore_label_trafo(y, ignore_label, label_trafo=None):
    """Exclude the voxels that carry *ignore_label* from the foreground target, then apply *label_trafo*.

    The ignored voxels count as background for *label_trafo* and are set to FOREGROUND_IGNORE_VALUE in its
    foreground channel, so that no loss term supervises them. Without a *label_trafo* they are only set to 0.
    """
    ignore = np.asarray(y) == ignore_label
    y = np.where(ignore, 0, y)
    if label_trafo is None:
        return y

    y = label_trafo(y)
    # An instance map without a channel axis has no foreground channel, and its ignored voxels are 0 already.
    if np.ndim(y) == ignore.ndim:
        return y
    if getattr(label_trafo, "instances", False):
        # The instance channel feeds the interactive branch, which samples objects from it.
        y[0][ignore] = 0
        y[1][ignore] = FOREGROUND_IGNORE_VALUE
    else:
        y[0][ignore] = FOREGROUND_IGNORE_VALUE
    return y


def _drop_oversized_label_trafo(y, max_fraction, label_trafo):
    """Drop instances that cover more than `max_fraction` of the patch, then apply the usual transform.

    Some datasets carry a single annotation artefact that covers a large region of tissue as though it were
    one object. NIS3D has one such blob in three of its six volumes, 56x larger than its largest real nucleus,
    so any instance above a few percent of a patch is certainly not a nucleus.
    """
    ids, counts = np.unique(y[y > 0], return_counts=True)
    oversized = ids[counts > max_fraction * y.size]
    if len(oversized) > 0:
        y = y.copy()
        y[np.isin(y, oversized)] = 0

    if label_trafo is None:
        return y

    return label_trafo(y)


def _decode_colour_cycled_labels(y, label_trafo=None):
    """Recover instances from labels that reuse a small palette of ids across many objects.

    NISNet3D stores its instance segmentation as a graph colouring: only 4-5 id values are cycled over
    dozens of nuclei so that no two touching nuclei share one. Running connected components over the whole
    array therefore fuses same-coloured neighbours, while running it within each id separately recovers the
    true objects.
    """
    decoded = np.zeros(y.shape, dtype="int64")
    offset = 0
    for value in np.unique(y):
        if value == 0:
            continue
        components = connected_components((y == value).astype("uint8"))
        mask = components > 0
        decoded[mask] = components[mask].astype("int64") + offset
        offset = int(decoded.max())

    if label_trafo is None:
        return decoded

    return label_trafo(decoded)


def _merge_instance_channels(y, label_trafo=None):
    """Merge a stack of disjoint instance maps into one, offsetting the ids of each channel.

    mnDINO stores nuclei and micronuclei as two separate instance maps of the same image. They never
    overlap, so they can be combined into a single target by shifting the second map's ids past the first.
    """
    merged = np.zeros(y.shape[1:], dtype="int64")
    offset = 0
    for channel in y:
        mask = channel > 0
        if not mask.any():
            continue
        merged[mask] = channel[mask].astype("int64") + offset
        offset = int(merged.max())

    if label_trafo is None:
        return merged

    return label_trafo(merged)


def _background_id_label_trafo(y, background_id, label_trafo):
    """Map a non-zero background id to 0 before applying the usual label transform.

    Some datasets number the background as an ordinary instance rather than 0, so it would otherwise be
    trained as one very large object. PlantSeg root uses id 1 and PNAS Arabidopsis does the same.
    """
    y[y == background_id] = 0

    if label_trafo is None:
        return y

    return label_trafo(y)


def _joint_em_cell_label_trafo(y, label_trafo, ignore_label=None):
    """EM label transform for joint training - keeps instance IDs as channel 0.

    Like :func:`_em_cell_label_trafo` but returns
    ``[instance_ids, expected_fg, d_x, d_y, d_z]`` (5 channels) instead of
    dropping the instance channel. ``label_trafo`` must produce a 5-channel
    array (i.e. be a :class:`_JointLabelTransform` / ``instances=True``).
    """
    ignore = None if ignore_label is None else np.asarray(y) == ignore_label
    y = label_trafo(y)  # (5, H, W) or (5, Z, H, W)
    instances = y[0]
    bd = find_boundaries(instances.astype("uint32"), mode="outer").astype("uint8")
    fg = (instances > 0).astype("uint8")
    expected_fg = (fg & ~bd).astype("float32")
    if ignore is not None:
        expected_fg[ignore] = FOREGROUND_IGNORE_VALUE
        # Channel 0 feeds the interactive branch, which samples objects from it (largest first).
        instances = np.where(ignore, 0, instances)
    return np.concatenate([instances[None], expected_fg[None], y[2:]], axis=0)


def object_boundaries(labels: np.ndarray) -> np.ndarray:
    """Return a dilated mask of all object boundaries.

    The transform dilates each inner boundary once. The target includes isolated objects and objects that touch.
    """
    boundary = find_boundaries(np.asarray(labels), mode="inner")
    if boundary.any():
        boundary = binary_dilation(boundary, iterations=1)
    return boundary


class DirectedPerObjectBoundaryDistanceTransform:
    """Compute directed-distance targets with an optional boundary channel.

    The channel layout is ``[instance_ids?, foreground?, d_z, d_y, d_x, boundaries?]``.

    Args:
        min_size: The minimum object size. The transform removes smaller objects.
        foreground: The flag to prepend the binary foreground mask.
        instances: The flag to prepend the instance IDs.
        apply_label: The flag to relabel the input with connected components.
        sampling: The voxel spacing for anisotropic data.
        with_boundaries: The flag to append the full object-boundary mask.
        n_threads: The number of threads for distance computation across objects.
    """
    eps = 1e-7

    def __init__(
        self,
        min_size: int = 0,
        foreground: bool = True,
        instances: bool = False,
        apply_label: bool = True,
        sampling: Optional[Tuple[float, ...]] = None,
        with_boundaries: bool = False,
        n_threads: int = 1,
    ):
        self.min_size = min_size
        self.n_threads = n_threads
        self.distance_fill_value = 1
        self.foreground = foreground
        self.instances = instances
        self.apply_label = apply_label
        self.sampling = sampling
        self.with_boundaries = with_boundaries

    def compute_normalized_directed_distances(self, labels, label_id, boundaries, bb, distances):
        """@private
        """
        cropped_mask = labels[bb] == label_id
        inv_mask = ~cropped_mask

        cropped_boundary_mask = boundaries[bb]

        # Inverted mask ('== 0') gives the vector to the nearest boundary, matching vigra's
        # 'vectorDistanceTransform' (as migrated in torch_em); 'sampling' replaces 'pixel_pitch'.
        kwargs = {} if self.sampling is None else {"sampling": self.sampling}
        this_distances = vector_difference_transform(cropped_boundary_mask == 0, **kwargs)
        this_distances[inv_mask] = 0

        spatial_axes = tuple(range(labels.ndim))
        this_distances /= (np.abs(this_distances).max(axis=spatial_axes, keepdims=True) + self.eps)

        distances[bb][cropped_mask] = this_distances[cropped_mask]
        return distances

    def __call__(self, labels: np.ndarray) -> np.ndarray:
        """Compute the per object distance transform.

        Args:
            labels: The segmentation

        Returns:
            The distances.
        """
        is_2d = (labels.ndim == 2)

        if labels.ndim == 2:
            labels = labels[None]

        # bioimage-cpp and skimage C extensions read raw bytes as native byte order. Swap if needed.
        if not labels.dtype.isnative:
            labels = labels.byteswap().view(labels.dtype.newbyteorder())

        if self.apply_label:
            # Cast to uint32: connected_components rejects int16 and labels fit uint32.
            labels = connected_components(labels.astype("uint32")).astype("uint32")
        else:  # Otherwise just relabel the segmentation.
            # Cast to uint32: relabel_sequential rejects uint8/16 and labels fit uint32.
            labels = relabel_sequential(labels.astype("uint32"))[0].astype("uint32")

        # Filter out small objects if min_size is specified.
        if self.min_size > 0:
            ids, sizes = np.unique(labels, return_counts=True)
            discard_ids = ids[sizes < self.min_size]
            labels[np.isin(labels, discard_ids)] = 0
            labels = relabel_sequential(labels)[0].astype("uint32")

        # Compute the boundaries.
        boundaries = find_boundaries(labels, mode="inner").astype("uint32")

        # Compute region properties to derive bounding boxes and centers.
        ndim = labels.ndim
        props = regionprops(labels)
        bounding_boxes = {
            prop.label: tuple(slice(prop.bbox[i], prop.bbox[i + ndim]) for i in range(ndim)) for prop in props
        }

        # Compute how many distance channels we have.
        n_channels = 3

        # Compute the per object distances. Each object writes only into its own voxels and the distance
        # solvers release the GIL, so the objects can be processed by a thread pool.
        distances = np.full(labels.shape + (n_channels,), self.distance_fill_value, dtype="float32")

        def compute(prop):
            self.compute_normalized_directed_distances(
                labels, prop.label, boundaries, bounding_boxes[prop.label], distances
            )

        if self.n_threads > 1:
            with ThreadPoolExecutor(self.n_threads) as pool:
                list(pool.map(compute, props))
        else:
            for prop in props:
                compute(prop)

        # Bring the distance channel to the first dimension.
        to_channel_first = (ndim,) + tuple(range(ndim))
        distances = distances.transpose(to_channel_first)

        if self.with_boundaries:
            boundaries = object_boundaries(labels).astype("float32")
            distances = np.concatenate([distances, boundaries[None]], axis=0)

        # Add the foreground mask as first channel if specified.
        if self.foreground:
            binary_labels = (labels > 0).astype("float32")
            distances = np.concatenate([binary_labels[None], distances], axis=0)

        if self.instances:
            distances = np.concatenate([labels[None].astype("float32"), distances], axis=0)

        if is_2d:
            assert distances.ndim == 4
            assert distances.shape[1] == 1
            distances = distances.squeeze(1)

        return distances


def _geodesic_object_center(mask, sampling):
    """Point of maximal distance to the boundary, which always lies inside the object.

    The mask is padded so that the crop face counts as a boundary, which keeps the center off a
    face where an object was cut. The padding does not enter any output field.

    Singleton axes are left unpadded. A 2d input is promoted to a single z slice, and padding that
    axis would put background one voxel away from every single voxel, flattening the distance field
    and making the argmax arbitrary.
    """
    kwargs = {} if sampling is None else {"sampling": sampling}
    pad_width = tuple((1, 1) if extent > 1 else (0, 0) for extent in mask.shape)
    inner = tuple(slice(1, -1) if extent > 1 else slice(None) for extent in mask.shape)
    boundary_distance = distance_transform(np.pad(mask, pad_width), **kwargs)[inner]
    return np.unravel_index(int(np.argmax(np.where(mask, boundary_distance, -1.0))), mask.shape)


def _finite_fill(field, mask):
    """Replace the +inf that a geodesic solve returns for voxels it cannot reach.

    Only disconnected objects have unreachable voxels, which ``apply_label`` already prevents.
    """
    reachable = mask & np.isfinite(field)
    fill = field[reachable].max() if reachable.any() else 0.0
    return np.where(reachable, field, fill).astype("float32")


class GeodesicHybridDistanceTransform(DirectedPerObjectBoundaryDistanceTransform):
    """Directed distances whose direction comes from the geodesic field around the object center.

    Same output layout as :class:`DirectedPerObjectBoundaryDistanceTransform`, so it is a drop-in
    replacement as ``label_transform2``. Only the vector at each pixel differs: it is the gradient
    of the geodesic distance field from the object's center, scaled by the geodesic distance to the
    boundary.

    The two parts do different jobs downstream and neither works alone. The direction makes the
    flow in :func:`micro_sam.v2.postprocessing.flow_instance_segmentation` converge to a single sink
    per object whatever its shape, where a boundary referenced direction converges onto a medial
    axis and so over-segments elongated objects. The magnitude is what
    :func:`micro_sam.v2.postprocessing.watershed_heightmap` inverts into the ridge between touching
    objects, which a unit norm field cannot provide.
    """

    def compute_normalized_directed_distances(self, labels, label_id, boundaries, bb, distances):
        """@private
        """
        cropped_mask = labels[bb] == label_id
        ndim = labels.ndim
        kwargs = {} if self.sampling is None else {"sampling": self.sampling}

        # The object's own part of the inner boundaries: a geodesic solve needs its sources inside the mask
        # it propagates through. The boundaries come from the full labels, because the crop does not contain
        # the neighbors beyond its faces.
        sources = np.argwhere((boundaries[bb] != 0) & cropped_mask)
        if len(sources) == 0:  # The object fills the full patch, so it has no boundary and no direction.
            distances[bb][cropped_mask] = 0.0
            return distances

        boundary_field = _finite_fill(geodesic_distance_field(cropped_mask, sources, **kwargs), cropped_mask)
        center = _geodesic_object_center(cropped_mask, self.sampling)
        gradient = geodesic_distance_field(
            cropped_mask, np.array(center), return_gradient=True, **kwargs
        )[1]
        gradient[~np.isfinite(gradient)] = 0.0

        this_distances = gradient * boundary_field[..., None]
        spatial_axes = tuple(range(ndim))
        this_distances /= (np.abs(this_distances).max(axis=spatial_axes, keepdims=True) + self.eps)

        distances[bb][cropped_mask] = this_distances[cropped_mask]
        return distances


class _JointLabelTransform(DirectedPerObjectBoundaryDistanceTransform):
    """Distance transform for joint interactive + automatic training.

    This transform sets ``instances=True`` by default.
    The output layout is ``[instance_ids, foreground_mask, d_z, d_y, d_x, boundaries?]``.
    Set ``with_boundaries=True`` to append the sixth channel.

    The interactive branch uses channel 0 (cast to int64 as instance IDs)
    and the automatic branch uses channels 1 onward.
    """

    def __init__(self, instances: bool = True, **kwargs):
        super().__init__(instances=instances, **kwargs)


class _JointGeodesicLabelTransform(GeodesicHybridDistanceTransform):
    """Geodesic hybrid distance transform for joint interactive + automatic training.

    The output layout is ``[instance_ids, foreground_mask, d_z, d_y, d_x, boundaries?]``.
    The directed distances come from the geodesic field around each object's center.
    """

    def __init__(self, instances: bool = True, **kwargs):
        super().__init__(instances=instances, **kwargs)
