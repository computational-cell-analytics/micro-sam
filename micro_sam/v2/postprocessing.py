"""Post-processing for the predictions of the segmentation decoder (Hiera-U) for automatic segmentation.

Converts the model's raw outputs (foreground probability + directed distance channels)
into instance segmentation maps. Two strategies are provided:

- ``flow_instance_segmentation``: CellPose-style flow following. Suitable for LM data
  (2D and 3D).
- ``multicut_segmentation``: Slice-wise oversegmentation + graph multicut. Suitable for EM data
  with large, densely-packed objects (2D and 3D).
"""

import math
import inspect
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

import bioimage_py as bp
from bioimage_cpp.flow import compute_flow_density
from bioimage_cpp.graph import edge_weighted_watershed
from bioimage_cpp.segmentation import label, watershed
from bioimage_py.graph import distributed_edge_features
from bioimage_py.segmentation import compute_edge_costs, multicut_decomposition, relabel
from bioimage_py.wrapper import MultiTransformationSource, RoiSource

from .util import DEFAULT_MODEL, DECODER_OUTPUT_CHANNELS, check_block_shape, parameter_family
from .._model_settings import DEFAULT_POSTPROCESSING

# The in-memory path needs about 70 bytes per voxel at its peak, so this limit is about 4.5 GB.
# The limit is fixed, so that the result for an input does not depend on the memory of the machine.
MAX_IN_MEMORY_VOXELS = 2 ** 26
# With the default halo of (18, 52, 52), a 3D block with its halo holds about 13 million voxels (0.8 GB per worker).
DEFAULT_BLOCK_SHAPES = {2: (1024, 1024), 3: (64, 256, 256)}
# The halo of 'sparse' covers the distance that a flow particle travels, up to these values (z, in-plane).
MAX_FLOW_HALO = (16, 128)
# The parameters that None switches off, see `_resolve_parameters`.
SPARSE_OPTIONAL = ("spacing", "boundary_weight", "boundary_mask_threshold")
DENSE_OPTIONAL = ("boundary_weight",)


def check_postprocessing_mode(mode: str) -> None:
    """Check the postprocessing mode of the decoder-based instance segmentation.

    Args:
        mode: The postprocessing mode.

    Raises:
        ValueError: If the mode is neither 'sparse' nor 'dense'.
    """
    if mode not in ("sparse", "dense"):
        raise ValueError(f"Invalid postprocessing mode '{mode}'. Choose 'sparse' or 'dense'.")


def default_postprocessing(
    model_type: str = DEFAULT_MODEL, mode: str = "sparse", is_volume: bool = False, preset: Optional[str] = None,
) -> dict:
    """The default postprocessing parameters for one model, mode and dimensionality.

    Args:
        model_type: The model, e.g. 'hvit_t_cells' or 'hvit_s_em_mito', or a SAM2 backbone, e.g. 'hvit_t', which
            uses the 'cells' defaults. Its family and backbone select the table, see `parameter_family`.
        mode: 'sparse' (`flow_instance_segmentation`) or 'dense' (`multicut_segmentation`).
        is_volume: Whether to use the '3d' table of the 'sparse' mode instead of the '2d' one. The 'dense'
            mode has one table for both.
        preset: A named parameter set to use instead of the default one. The 'dense' mode has the preset 'tem'
            for neurites in serial-section TEM volumes. By default the default set is used.

    Returns:
        The default parameter dict for that model, mode and dimensionality.
    """
    family, backbone = parameter_family(model_type), model_type[:6]
    key = mode if preset is None else f"{mode}_{preset}"
    params = DEFAULT_POSTPROCESSING.get(family, {}).get(backbone, {}).get(key)
    if params is None:
        name = mode if preset is None else f"{mode} ('{preset}' preset)"
        raise ValueError(
            f"No default {name} postprocessing parameters for model type '{model_type}'. They exist for "
            + ", ".join(
                f"{family_name}: {sorted(b for b, modes in table.items() if key in modes)}"
                for family_name, table in DEFAULT_POSTPROCESSING.items()
            ) + "."
        )
    return params["3d" if is_volume else "2d"] if mode == "sparse" else params


def _compute_flow_density(
    directed_distances: np.ndarray,
    fg_mask: np.ndarray,
    n_iter: int = 100,
    dt: float = 0.5,
    sigma: float = 1.0,
    spacing: Optional[Tuple] = None,
    n_threads: int = 8,
) -> np.ndarray:
    """Integrate a flow field and return a convergence-density map.

    Pixels in the foreground are advected along the (negated) directed-distance
    field. The density of where they converge gives one peak per object, which is
    used downstream as seeds for a seeded watershed.

    Args:
        directed_distances: Distance channels stacked along axis 0,
            shape (ndim, *spatial).
        fg_mask: Boolean foreground mask, shape (*spatial).
        n_iter: Number of integration steps.
        dt: Step size per integration step.
        sigma: Gaussian smoothing sigma applied to the density map.
        spacing: Anisotropic voxel spacing for 3D data, e.g. (4, 1, 1).
            Used for physically-isotropic Gaussian smoothing.
        n_threads: Number of threads for ``bioimage_cpp.flow.compute_flow_density``.

    Returns:
        Smoothed convergence-density map, same spatial shape as fg_mask.
    """
    return compute_flow_density(
        -directed_distances, fg_mask,
        n_iter=n_iter, dt=dt, sigma=sigma, spacing=spacing, number_of_threads=n_threads,
    )


def watershed_heightmap(
    foreground: np.ndarray, directed_distances: np.ndarray, foreground_weight: float,
    distance_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Build the heightmap that separates touching objects in the seeded watershed.

    The inverted distance magnitude puts object boundaries at its local minima, which is a weak edge
    signal. The foreground probability carries the actual object edge, so mixing the two in sharpens
    the boundaries. Both terms are scaled to [0, 1] to make the weight meaningful.

    Args:
        foreground: Foreground probability map, shape (*spatial).
        directed_distances: Distance channels stacked along axis 0, shape (ndim, *spatial).
        foreground_weight: Weight of the foreground term. 0 uses the distances only.
        distance_range: The (minimum, maximum) of the distance magnitude that scales the distance term.
            By default the range of the given distances. Pass the range of the full image for a block of it,
            so that all blocks have the same scale.

    Returns:
        The watershed heightmap, float32 array of the same spatial shape as foreground.
    """
    distances = np.linalg.norm(directed_distances, axis=0)
    if distance_range is None:
        distances = distances.max() - distances
        distances /= (distances.max() + 1e-9)
    else:
        minimum, maximum = distance_range
        distances = maximum - distances
        distances /= ((maximum - minimum) + 1e-9)
    hmap = foreground_weight * (1.0 - np.clip(foreground, 0, 1)) + (1.0 - foreground_weight) * distances
    return np.ascontiguousarray(hmap, dtype="float32")


def postprocessing_parameter_names(model_type: str, mode: str, is_volume: bool = False) -> set:
    """Get the names of the parameters that the post-processing for a mode accepts.

    Args:
        model_type: The model the prediction comes from, see `default_postprocessing`.
        mode: 'sparse' (`flow_instance_segmentation`) or 'dense' (`multicut_segmentation`).
        is_volume: Whether the prediction is a volume.

    Returns:
        The parameter names.

    Raises:
        ValueError: If the mode is neither 'sparse' nor 'dense'.
    """
    check_postprocessing_mode(mode)
    function, optional = (
        (multicut_segmentation, DENSE_OPTIONAL) if mode == "dense" else (flow_instance_segmentation, SPARSE_OPTIONAL)
    )
    # The callers pass the mask explicitly, see `micro_sam.v2.automatic_segmentation.automatic_instance_segmentation`.
    names = set(inspect.signature(function).parameters) - {"prediction", "parameters", "mask"}
    return names | set(default_postprocessing(model_type, mode, is_volume)) | set(optional)


def _resolve_parameters(parameters, defaults, optional=()):
    """Combine the given post-processing parameters with the defaults of the model.

    A parameter that is not given gets its default. None is a value for the 'optional' parameters: it switches
    the parameter off, also if the model has a default for it. For the other parameters None selects the default.
    """
    unknown = sorted(set(parameters) - set(defaults) - set(optional))
    if unknown:
        raise TypeError(f"Unknown post-processing parameters: {', '.join(unknown)}.")
    resolved = dict.fromkeys(optional)
    resolved.update(defaults)
    resolved.update({
        name: value for name, value in parameters.items() if value is not None or name in optional
    })
    return resolved


def _uses_boundary(parameters):
    return bool(parameters["boundary_weight"]) or parameters["boundary_mask_threshold"] is not None


def _spatial_shape(prediction):
    shape = tuple(prediction.shape)
    if shape[0] != DECODER_OUTPUT_CHANNELS or len(shape) not in (3, 4):
        raise ValueError(
            f"Expected a prediction with the shape ({DECODER_OUTPUT_CHANNELS}, [Z,] Y, X) (foreground, three "
            f"directed distances, boundary), got {shape}."
        )
    return shape[1:]


def _read_channel(prediction, channel):
    return np.asarray(RoiSource(prediction, (channel,), squeeze=True)[:])


def _get_container(container, spatial_shape, dtype, name):
    if container is None:
        return np.zeros(spatial_shape, dtype=dtype)
    if tuple(container.shape) != tuple(spatial_shape):
        raise ValueError(f"The container '{name}' {tuple(container.shape)} must have the shape {spatial_shape}.")
    return container


class _CallbackProgress:
    """Sends the progress reports of bioimage-py to the callbacks of an external progress bar."""

    def __init__(self, pbar_init, pbar_update):
        self._pbar_init, self._pbar_update = pbar_init, pbar_update

    def start(self, total, name):
        self._pbar_init(total, name)

    def update(self, increment):
        self._pbar_update(increment)


def _progress(verbose, pbar_init, pbar_update):
    if pbar_init is not None:
        return _CallbackProgress(pbar_init, pbar_update)
    return None if verbose else False


def default_block_shape(spatial_shape: Sequence[int], containers: Sequence = ()) -> Optional[Tuple[int, ...]]:
    """Select the block shape for the post-processing of an image or a volume.

    Args:
        spatial_shape: The shape of the image (Y, X) or of the volume (Z, Y, X).
        containers: The chunked containers that the post-processing writes to, e.g. a zarr output.
            The block shape is a multiple of each chunk shape.

    Returns:
        The block shape. None if the input is small enough for the in-memory path.
    """
    if math.prod(spatial_shape) <= MAX_IN_MEMORY_VOXELS:
        return None
    block_shape = DEFAULT_BLOCK_SHAPES[len(spatial_shape)]
    chunk_shapes = [container.chunks for container in containers if getattr(container, "chunks", None) is not None]
    chunks = [math.lcm(*axis_chunks) for axis_chunks in zip(*chunk_shapes)] or [1] * len(block_shape)
    # The in-plane block shape is also a multiple of 8, see `create_intermediates`.
    chunks = chunks[:-2] + [math.lcm(8, chunk) for chunk in chunks[-2:]]
    return tuple(math.ceil(block / chunk) * chunk for block, chunk in zip(block_shape, chunks))


def create_intermediates(group, mode: str, spatial_shape: Sequence[int], block_shape: Sequence[int]) -> dict:
    """Create the on-disk containers for the intermediate results of the block-wise post-processing.

    Args:
        group: The zarr group for the containers.
        mode: The segmentation mode, 'sparse' or 'dense'.
        spatial_shape: The shape of the image (Y, X) or of the volume (Z, Y, X).
        block_shape: The block shape of the post-processing. It is a multiple of the chunk shape of each container.
            It can be larger than the image or the volume. Its in-plane entries must be multiples of 8,
            see `micro_sam.v2.util.check_block_shape`.

    Returns:
        The containers, as keyword arguments for `flow_instance_segmentation` ('sparse')
        or `multicut_segmentation` ('dense').

    Raises:
        ValueError: If an in-plane entry of the block shape is not a multiple of 8.
    """
    from ..util import _aligned_chunk, _create_dataset_without_data

    check_block_shape(block_shape)
    ndim = len(spatial_shape)
    limits = (64,) * (ndim - 2) + (512, 512)
    # The block shape is a multiple of each chunk, also for a block that is larger than the container.
    chunks = tuple(
        _aligned_chunk(int(block), int(size), limit) for block, limit, size in zip(block_shape, limits, spatial_shape)
    )
    if mode == "dense":
        # Each block of the over-segmentation covers full planes, see `_multicut`.
        chunks = (1,) * (ndim - 2) + chunks[-2:]
        dtypes = {"oversegmentation": "uint32"}
    else:
        dtypes = {"seed_mask": "uint8", "seeds": "uint64", "unfiltered": "uint32"}
    shape = tuple(int(size) for size in spatial_shape)
    return {
        name: _create_dataset_without_data(group, name, shape=shape, dtype=dtype, chunks=chunks)
        for name, dtype in dtypes.items()
    }


def _flow_halo(parameters, ndim):
    travel = parameters["n_iter"] * parameters["dt"]
    spacing = parameters["spacing"] if ndim == 3 and parameters["spacing"] is not None else (1.0,) * ndim
    limits = (MAX_FLOW_HALO[0],) * (ndim - 2) + (MAX_FLOW_HALO[1],) * 2
    return tuple(
        int(math.ceil(min(travel, limit) + 4 * parameters["sigma"] / axis_spacing))
        for limit, axis_spacing in zip(limits, spacing)
    )


def _flow_seed_mask(fg_mask, distances, parameters, n_threads):
    density = _compute_flow_density(
        distances, fg_mask, n_iter=parameters["n_iter"], dt=parameters["dt"], sigma=parameters["sigma"],
        spacing=parameters["spacing"], n_threads=n_threads,
    )
    return density > parameters["density_threshold"]


def _flow_heightmap(foreground, distances, boundary, parameters, distance_range=None):
    hmap = watershed_heightmap(foreground, distances, parameters["foreground_weight"], distance_range)
    if parameters["boundary_weight"]:
        # The predicted boundary becomes a ridge, so the fronts of two touching objects meet on it.
        weight = np.float32(parameters["boundary_weight"])
        hmap = np.ascontiguousarray(hmap + weight * np.clip(boundary, 0, 1), dtype="float32")
    return hmap


def _seeded_watershed(hmap, seeds, fg_mask, boundary, boundary_mask_threshold):
    if boundary_mask_threshold is None:
        return watershed(hmap, markers=seeds, mask=fg_mask)
    # Flood everything but the boundary pixels first, then let the instances claim the boundary pixels.
    open_mask = fg_mask & ~(boundary > boundary_mask_threshold)
    first = watershed(hmap, markers=np.where(open_mask, seeds, 0).astype(seeds.dtype), mask=open_mask)
    return watershed(hmap, markers=first, mask=fg_mask)


def _seed_unseeded_regions(seeds: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Add each connected foreground region that touches the border and contains no seed as a seed of its own.

    Only regions at the border of the image or volume are added: there an object can lose its seed because it is
    cut and its centre lies outside. An unseeded region inside is mostly debris or a faint fragment (2026-12-15: 49 of
    50 such regions in the medussa test images were false positives), so it stays background.

    Args:
        seeds: The labelled seeds, shape (*spatial).
        fg_mask: The boolean foreground mask, same shape.

    Returns:
        The seeds with the unseeded border regions added, with labels after the existing ones.
    """
    regions = label(fg_mask)
    seeded = np.unique(regions[seeds > 0])
    faces = [np.take(regions, index, axis=axis) for axis in range(regions.ndim) for index in (0, -1)]
    at_border = np.unique(np.concatenate([face.ravel() for face in faces]))
    unseeded = (regions > 0) & ~np.isin(regions, seeded) & np.isin(regions, at_border)
    if not unseeded.any():
        return seeds
    extra = label(unseeded).astype(seeds.dtype)
    offset = seeds.dtype.type(seeds.max())
    return np.where(unseeded, extra + offset, seeds).astype(seeds.dtype)


def _flow_segmentation(foreground, distances, boundary, parameters, n_threads, fill_unseeded=True):
    fg_mask = foreground > parameters["foreground_threshold"]
    seeds = label(_flow_seed_mask(fg_mask, distances, parameters, n_threads))
    if fill_unseeded:
        seeds = _seed_unseeded_regions(seeds, fg_mask)
    hmap = _flow_heightmap(foreground, distances, boundary, parameters)
    seg = _seeded_watershed(hmap, seeds, fg_mask, boundary, parameters["boundary_mask_threshold"])

    if parameters["min_size"] > 0:
        ids, sizes = np.unique(seg, return_counts=True)
        discard = ids[(sizes < parameters["min_size"]) & (ids > 0)]
        seg[np.isin(seg, discard)] = 0
        seg = watershed(hmap, markers=seg, mask=fg_mask)

    return seg


def _blockwise_flow_segmentation(
    prediction, output, parameters, block_shape, halo, seed_mask, seeds, unfiltered, num_workers, progress,
):
    spatial_shape = _spatial_shape(prediction)
    ndim = len(spatial_shape)
    source = bp.as_source(prediction)
    uses_boundary = _uses_boundary(parameters)
    foreground_threshold, min_size = parameters["foreground_threshold"], parameters["min_size"]

    def run(function, inputs, outputs, **kwargs):
        return bp.get_runner("local").run(
            function, inputs, outputs, block_shape=block_shape, halo=halo, num_workers=num_workers,
            progress=progress, **kwargs,
        )

    def regions(block):
        return bp.to_roi(block.outer_block), bp.to_roi(block.inner_block), bp.to_roi(block.inner_block_local)

    def read(roi, with_boundary):
        foreground = source[(0,) + roi]
        distances = source[(slice(4 - ndim, 4),) + roi]
        return foreground, distances, source[(4,) + roi] if with_boundary else None

    # Each bioimage-cpp call in a block uses one thread, because the blocks already run in parallel.
    def seed_block(block, inputs, outputs, mask):
        outer, inner, local = regions(block)
        foreground, distances, _ = read(outer, with_boundary=False)
        block_seeds = _flow_seed_mask(foreground > foreground_threshold, distances, parameters, n_threads=1)
        outputs[0][inner] = block_seeds[local].astype(outputs[0].dtype)
        magnitude = np.linalg.norm(distances[(slice(None),) + local], axis=0)
        return float(magnitude.min()), float(magnitude.max())

    # The foreground channel defines the domain of the blocks.
    domain = RoiSource(source, (0,), squeeze=True)
    seed_mask = _get_container(seed_mask, spatial_shape, "bool", "seed_mask")
    ranges = run(seed_block, [domain], [seed_mask], has_return_val=True, name="Flow density")
    distance_range = min(minimum for minimum, _ in ranges), max(maximum for _, maximum in ranges)

    seeds = _get_container(seeds, spatial_shape, "uint64", "seeds")
    bp.segmentation.label(
        seed_mask, seeds, connectivity=ndim, block_shape=block_shape, num_workers=num_workers, progress=progress,
    )

    def block_heightmap(outer):
        foreground, distances, boundary = read(outer, uses_boundary)
        hmap = _flow_heightmap(foreground, distances, boundary, parameters, distance_range)
        return hmap, foreground > foreground_threshold, boundary

    def watershed_block(block, inputs, outputs, mask):
        outer, inner, local = regions(block)
        hmap, fg_mask, boundary = block_heightmap(outer)
        seg = _seeded_watershed(hmap, inputs[0][outer], fg_mask, boundary, parameters["boundary_mask_threshold"])
        outputs[0][inner] = seg[local].astype("uint32")

    output = _get_container(output, spatial_shape, "uint32", "output")
    if min_size == 0:
        run(watershed_block, [seeds], [output], name="Watershed")
        return output

    unfiltered = _get_container(unfiltered, spatial_shape, "uint32", "unfiltered")
    run(watershed_block, [seeds], [unfiltered], name="Watershed")
    ids, sizes = bp.stats.unique(
        unfiltered, return_counts=True, block_shape=block_shape, num_workers=num_workers, progress=progress,
    )
    discard = ids[(sizes < min_size) & (ids > 0)]

    # The filter writes to a second container, so that the result does not depend on the order of the blocks.
    def filter_block(block, inputs, outputs, mask):
        outer, inner, local = regions(block)
        seg = np.array(inputs[0][outer])
        small = np.isin(seg, discard)
        if small.any():
            seg[small] = 0
            hmap, fg_mask, _ = block_heightmap(outer)
            seg = watershed(hmap, markers=seg, mask=fg_mask)
        outputs[0][inner] = seg[local].astype("uint32")

    run(filter_block, [unfiltered], [output], name="Size filter")
    return output


def flow_instance_segmentation(
    prediction,
    output=None,
    *,
    model_type: str = DEFAULT_MODEL,
    block_shape: Optional[Tuple[int, ...]] = None,
    halo: Optional[Tuple[int, ...]] = None,
    seed_mask=None,
    seeds=None,
    unfiltered=None,
    num_workers: int = 8,
    verbose: bool = True,
    pbar_init: Optional[Callable] = None,
    pbar_update: Optional[Callable] = None,
    fill_unseeded: bool = True,
    **parameters,
):
    """Instance segmentation from the decoder prediction via flow following.

    Integrates a CellPose-style flow field derived from the directed distances,
    extracts convergence-density seeds, and finalises instances with a seeded
    watershed. Works for both 2D and 3D inputs.

    The function has two paths. Without 'block_shape' it segments the full prediction in memory.
    With 'block_shape' it segments block by block in four passes (flow density, seeds, watershed, size filter)
    and holds only the blocks of the workers in memory. The block-wise result can differ from the in-memory
    result at single pixels. An object that is larger than the halo can be split at a block border.

    Args:
        prediction: The decoder prediction with the shape (5, [Z,] Y, X): foreground, three directed distances
            (z, y, x) and the object boundary. It is a numpy array, a zarr array or a z5py dataset.
            The z distance is not read for a 2D prediction. The boundary is read only if
            'boundary_weight' or 'boundary_mask_threshold' is set.
        output: The container for the segmentation with the shape ([Z,] Y, X) in uint32.
            By default a numpy array is allocated.
        model_type: The model the prediction came from, e.g. 'hvit_t_cells'. Selects the default
            for each parameter below that is not given, see `default_postprocessing`. None also selects the
            default, except for 'spacing', 'boundary_weight' and 'boundary_mask_threshold': for these three,
            None switches the parameter off, also if the model has a default for it.
        block_shape: The block shape for the block-wise path, see `default_block_shape`. It must be a multiple
            of the chunk shape of each on-disk container. None selects the in-memory path.
        halo: The overlap of the blocks on each side. By default the distance that a flow particle travels
            ('n_iter * dt', at most 128 pixels in-plane and 16 slices) plus the smoothing radius.
        seed_mask: The container for the seed mask of the block-wise path, in uint8 or bool.
        seeds: The container for the seeds of the block-wise path, in uint64.
        unfiltered: The container for the segmentation before the size filter of the block-wise path, in uint32.
            A numpy array is allocated for each of these three containers that is not given.
            See `create_intermediates` for containers on disk.
        num_workers: The number of threads for the flow computation (in-memory path) or the number of
            blocks that are processed in parallel (block-wise path).
        verbose: Whether to show a progress bar for the block-wise path.
        pbar_init: Callback that starts an external progress bar with '(total, description)'.
            It is called once for each pass of the block-wise path and replaces the progress bar.
        pbar_update: Callback that advances the external progress bar. Give it together with 'pbar_init'.
        fill_unseeded: Make each connected foreground region that touches the border of the image or volume and has
            no seed one object of its own. An object that is cut by the border can have its centre, where its flow
            converges, outside, so that its density stays below 'density_threshold' and it gets no seed. Unseeded
            regions inside stay background. False keeps only the seeded objects.
            Only the in-memory path applies it, the block-wise path keeps only the seeded objects.
        parameters: The post-processing parameters:
            foreground_threshold: Foreground binarisation threshold.
            n_iter: Number of flow-integration steps.
            dt: Integration step size.
            sigma: Gaussian sigma for smoothing the convergence-density map.
            density_threshold: Convergence-density threshold for seed extraction.
            min_size: Minimum object size (pixels/voxels) to keep.
            foreground_weight: Weight of the foreground term in the watershed heightmap, see
                `watershed_heightmap`.
            spacing: Anisotropic voxel spacing for 3D inputs, e.g. (4, 1, 1). No default. None is isotropic.
            boundary_weight: Adds ``boundary_weight * boundary`` to the watershed height map, so that the fronts of
                two touching objects meet on the predicted boundary. None or 0 leaves the height map unchanged.
            boundary_mask_threshold: Excludes the pixels with ``boundary > threshold`` from the first seeded
                watershed and assigns them afterwards by flooding from the resulting instances, so that no
                instance grows across a predicted boundary. None disables the exclusion.

    Returns:
        The instance segmentation: 'output', or a new uint32 array.
    """
    spatial_shape = _spatial_shape(prediction)
    ndim = len(spatial_shape)
    parameters = _resolve_parameters(
        parameters, default_postprocessing(model_type, "sparse", is_volume=ndim == 3),
        optional=SPARSE_OPTIONAL,
    )
    if block_shape is not None:
        return _blockwise_flow_segmentation(
            prediction, output, parameters, tuple(block_shape),
            _flow_halo(parameters, ndim) if halo is None else tuple(halo),
            seed_mask, seeds, unfiltered, num_workers, _progress(verbose, pbar_init, pbar_update),
        )

    foreground = _read_channel(prediction, 0)
    distances = np.stack([_read_channel(prediction, channel) for channel in range(4 - ndim, 4)])
    boundary = _read_channel(prediction, 4) if _uses_boundary(parameters) else None
    segmentation = _flow_segmentation(
        foreground, distances, boundary, parameters, n_threads=num_workers, fill_unseeded=fill_unseeded,
    )
    if output is None:
        return segmentation.astype("uint32", copy=False)
    output = _get_container(output, spatial_shape, "uint32", "output")
    output[:] = segmentation.astype("uint32", copy=False)
    return output


def multicut_boundary_map(
    foreground: np.ndarray, boundary: Optional[np.ndarray] = None, boundary_weight: Optional[float] = None,
    foreground_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Build the boundary map that `multicut_segmentation` segments.

    The inverted foreground, scaled to [0, 1], marks the membranes between densely packed objects. The predicted
    object boundary (channel 4 of the decoder prediction) can be mixed in.

    Args:
        foreground: Foreground probability map, shape (*spatial).
        boundary: The predicted object-boundary probability, same shape as the foreground.
        boundary_weight: The weight of the predicted boundary in the map,
            ``(1 - boundary_weight) * inverted foreground + boundary_weight * boundary``.
            None or 0 uses the inverted foreground only.
        foreground_range: The (minimum, maximum) of the foreground that scales the map.
            By default the range of the given foreground. Pass the range of the full image for a block of it.

    Returns:
        The boundary map, same shape as the foreground.
    """
    minimum, maximum = (foreground.min(), foreground.max()) if foreground_range is None else foreground_range
    boundary_map = maximum - foreground
    denom = maximum - minimum
    if denom > 0:
        boundary_map = boundary_map / denom
    if boundary_weight is None or boundary_weight == 0:
        return boundary_map
    if boundary is None:
        raise ValueError("'boundary_weight' needs the predicted boundary map.")
    if boundary.shape != foreground.shape:
        raise ValueError(f"The boundary map {boundary.shape} must have the shape of the foreground {foreground.shape}.")
    weight = np.float32(boundary_weight)
    return ((1 - weight) * boundary_map + weight * np.clip(boundary, 0, 1)).astype(boundary_map.dtype, copy=False)


def _oversegment_plane(boundary_map, distances, parameters):
    fg_mask = np.ones(boundary_map.shape, dtype="bool")
    density = _compute_flow_density(
        distances, fg_mask, n_iter=parameters["n_iter"], dt=parameters["dt"], sigma=parameters["sigma"], n_threads=1,
    )
    seeds = label(density > parameters["density_threshold"])
    # A plane without seeds becomes one region. With zeros, the plane would have no node in the graph.
    if seeds.max() == 0:
        seeds = np.ones(boundary_map.shape, dtype=seeds.dtype)
    dtype = boundary_map.dtype if np.issubdtype(boundary_map.dtype, np.floating) else "float32"
    return watershed(np.ascontiguousarray(boundary_map, dtype=dtype), markers=seeds)


def _node_sizes(oversegmentation, n_nodes, block_shape, num_workers, progress, mask):
    """Count the pixels of each region of the over-segmentation, inside of the mask if there is one."""
    if block_shape is None:
        regions = np.asarray(oversegmentation[...])
        regions = regions.ravel() if mask is None else regions[np.asarray(mask, dtype="bool")]
        return np.bincount(regions, minlength=n_nodes)
    ids, counts = bp.stats.unique(
        oversegmentation, return_counts=True, block_shape=block_shape, num_workers=num_workers, mask=mask,
        progress=progress,
    )
    sizes = np.zeros(n_nodes, dtype="int64")
    sizes[ids] = counts
    return sizes


def _filter_small_objects(graph, edge_weights, labeling, node_sizes, min_size):
    """Remove the objects below the minimum size and flood their regions from the remaining neighbours.

    The flooding runs on the region graph, so the result does not depend on the blocking.
    """
    object_sizes = np.bincount(labeling, weights=node_sizes)
    seeds = np.where(object_sizes[labeling] < min_size, 0, labeling).astype("uint32")
    flooded = edge_weighted_watershed(graph, edge_weights, seeds)
    _, consecutive = np.unique(np.concatenate([[0], flooded]), return_inverse=True)
    return consecutive[1:].astype("uint32")


def _multicut(
    boundary_map, distances, output, oversegmentation, block_shape, parameters, num_workers, progress, mask=None,
):
    """Segment a boundary map ([Z,] Y, X) with the in-plane distances (2, [Z,] Y, X). Both are bioimage-py sources.

    The in-memory path and the block-wise path share this code. 'block_shape' is None for the in-memory path.
    """
    spatial_shape = tuple(boundary_map.shape)
    ndim = len(spatial_shape)
    oversegmentation = _get_container(oversegmentation, spatial_shape, "uint32", "oversegmentation")
    output = _get_container(output, spatial_shape, "uint32", "output")
    runner = bp.get_runner("local")

    # A block of the over-segmentation covers full planes, so the over-segmentation does not depend on the blocking.
    # The planes of one block are processed one after the other.
    chunks = getattr(oversegmentation, "chunks", None) or (1,) * ndim
    plane_block = tuple(math.ceil(size / chunk) * chunk for size, chunk in zip(spatial_shape[-2:], chunks[-2:]))
    if ndim == 3:
        plane_block = (int(chunks[0]), *plane_block)

    def planes(roi):
        if ndim == 2:
            return [roi]
        return [(slice(z, z + 1), *roi[1:]) for z in range(roi[0].start, roi[0].stop)]

    def oversegment(block, inputs, outputs, mask):
        counts = []
        for plane in planes(bp.to_roi(block)):
            plane_map = inputs[0][plane]
            plane_shape = plane_map.shape[-2:]
            segmentation = _oversegment_plane(
                plane_map.reshape(plane_shape), distances[(slice(None),) + plane].reshape(2, *plane_shape), parameters,
            )
            counts.append(int(segmentation.max()))
            outputs[0][plane] = segmentation.reshape(plane_map.shape).astype("uint32")
        return counts

    counts = runner.run(
        oversegment, [boundary_map], [oversegmentation], block_shape=plane_block, num_workers=num_workers,
        has_return_val=True, name="Slice-wise oversegmentation", progress=progress,
    )
    counts = [count for block_counts in counts for count in block_counts]
    # The ids of each plane start at one, so node 0 has no pixels.
    n_nodes = sum(counts) + 1
    if n_nodes > np.iinfo("uint32").max:
        raise ValueError(f"The over-segmentation has {n_nodes} regions, which is too many for uint32.")

    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype("uint32")

    def add_offsets(block, inputs, outputs, mask):
        for plane in planes(bp.to_roi(block)):
            offset = offsets[plane[0].start]
            if offset > 0:
                outputs[0][plane] = inputs[0][plane] + offset

    if len(counts) > 1:
        runner.run(
            add_offsets, [oversegmentation], [oversegmentation], block_shape=plane_block, num_workers=num_workers,
            progress=False,
        )

    # bioimage-py runs on the full array only with one worker and without a block shape.
    workers = 1 if block_shape is None else num_workers
    graph, features = distributed_edge_features(
        oversegmentation, boundary_map, feature_type="edge_map", block_shape=block_shape, n_nodes=n_nodes,
        num_workers=workers, progress=progress,
    )

    labeling = np.arange(n_nodes, dtype="uint32")
    if graph.number_of_edges > 0:  # A single region leaves nothing to merge.
        node_slices = np.concatenate([[0], np.repeat(np.arange(len(counts)), counts)])
        uv_ids = graph.uv_ids()
        z_edges = node_slices[uv_ids[:, 0]] != node_slices[uv_ids[:, 1]]
        # 'xyz' weights in-plane and z edges as separate populations, so it needs both to be present.
        if z_edges.all() or not z_edges.any():
            costs = compute_edge_costs(
                features[:, 0], edge_sizes=features[:, 1], weighting_scheme="all", beta=parameters["beta"],
            )
        else:
            costs = compute_edge_costs(
                features[:, 0], edge_sizes=features[:, 1],
                weighting_scheme="xyz", z_edge_mask=z_edges, beta=parameters["beta"],
            )
        node_labels = np.asarray(multicut_decomposition(graph, costs, n_threads=num_workers))
        # Label 0 is the background, so the objects get consecutive ids that start at one.
        object_ids = np.unique(node_labels[1:], return_inverse=True)[1] + 1
        labeling = np.concatenate([[0], object_ids]).astype("uint32")
        if parameters["min_size"] > 0:
            node_sizes = _node_sizes(oversegmentation, n_nodes, block_shape, num_workers, progress, mask)
            labeling = _filter_small_objects(graph, features[:, 0], labeling, node_sizes, parameters["min_size"])

    if mask is None or block_shape is not None:
        # The relabeling leaves the output outside of the mask unchanged, so it stays zero there.
        relabel(
            oversegmentation, labeling, output, block_shape=block_shape, num_workers=workers, mask=mask,
            progress=progress,
        )
    else:
        # bioimage-py does not accept a mask for the in-memory path.
        relabel(oversegmentation, labeling, output, block_shape=block_shape, num_workers=workers, progress=progress)
        output[...] = np.where(mask, output[...], 0)
    return output


def multicut_segmentation(
    prediction,
    output=None,
    *,
    model_type: str = DEFAULT_MODEL,
    preset: Optional[str] = None,
    block_shape: Optional[Tuple[int, ...]] = None,
    oversegmentation=None,
    mask: Optional[np.ndarray] = None,
    num_workers: int = 8,
    verbose: bool = True,
    pbar_init: Optional[Callable] = None,
    pbar_update: Optional[Callable] = None,
    **parameters,
):
    """Instance segmentation from the decoder prediction via slice-wise oversegmentation + multicut.

    For each plane a convergence-density seeded watershed produces an over-segmentation. A region-adjacency
    graph is then built across all planes and a multicut optimisation yields the instances. The instances below
    'min_size' are merged into their neighbours.
    Works for both 2D and 3D inputs.

    The function over-segments one plane at a time. Without 'block_shape' it builds the graph of the
    over-segmentation from the full arrays in memory. With 'block_shape' it builds the graph and writes the result
    block by block. Both paths give the same objects. A worker holds one full plane in memory, and the multicut runs
    on the full graph in memory.

    Args:
        prediction: The decoder prediction with the shape (5, [Z,] Y, X): foreground, three directed distances
            (z, y, x) and the object boundary. It is a numpy array, a zarr array or a z5py dataset.
            The z distance is not read. The boundary is read only if 'boundary_weight' is set.
        output: The container for the segmentation with the shape ([Z,] Y, X) in uint32.
            By default a numpy array is allocated.
        model_type: The model the prediction came from, e.g. 'hvit_t_cells'. Selects the default
            for each parameter below that is not given, see `default_postprocessing`. None also selects the
            default, except for 'boundary_weight': None switches it off, also if the model has a default for it.
        preset: A named set of defaults to use instead of the default one. 'tem' is for neurites in
            serial-section TEM volumes: it merges more and does not use the predicted boundary.
            The parameters below that are given still replace the values of the preset.
        block_shape: The block shape for the block-wise path, see `default_block_shape`. It must be a multiple
            of the chunk shape of each on-disk container. None selects the in-memory path.
        oversegmentation: The container for the over-segmentation in uint32. By default a numpy array is
            allocated. See `create_intermediates` for a container on disk.
        mask: An optional boolean foreground mask with the spatial shape of the prediction.
            The segmentation is zero outside of the mask. A given 'output' must be zero there.
        num_workers: Number of threads.
        verbose: Whether to report the progress.
        pbar_init: Callback that starts an external progress bar with '(total, description)'.
            It is called once for each pass and replaces the progress bar.
        pbar_update: Callback that advances the external progress bar. Give it together with 'pbar_init'.
        parameters: The post-processing parameters:
            beta: Multicut boundary bias. A higher value gives more objects, a lower value merges more.
            density_threshold: Convergence-density threshold for seed extraction
                in the slice-wise oversegmentation.
            n_iter: Flow integration steps for the oversegmentation seeding.
            dt: Flow integration step size.
            sigma: Gaussian sigma for smoothing the convergence-density map.
            min_size: Minimum object size (pixels/voxels) to keep, in 3D for a volume. The neighbours of a smaller
                object take over its pixels. If no object is large enough, the segmentation is empty.
                0 keeps all objects.
            boundary_weight: The weight of the predicted boundary in the boundary map, see
                `multicut_boundary_map`. None or 0 uses the inverted foreground only.

    Returns:
        The instance segmentation: 'output', or a new uint32 array.
    """
    _spatial_shape(prediction)
    parameters = _resolve_parameters(
        parameters, default_postprocessing(model_type, "dense", preset=preset), optional=DENSE_OPTIONAL,
    )
    boundary_weight = parameters.pop("boundary_weight")
    progress = _progress(verbose, pbar_init, pbar_update)

    foreground = RoiSource(prediction, (0,), squeeze=True)
    foreground_range = bp.stats.min_and_max(
        foreground, num_workers=1 if block_shape is None else num_workers, block_shape=block_shape, progress=progress,
    )
    # The range has the data type of the foreground, so that a block gives the same values as the full array.
    foreground_range = tuple(foreground.dtype.type(value) for value in foreground_range)

    def boundary_map(foreground, boundary=None):
        return multicut_boundary_map(foreground, boundary, boundary_weight, foreground_range)

    sources = [foreground] + ([RoiSource(prediction, (4,), squeeze=True)] if boundary_weight else [])
    return _multicut(
        MultiTransformationSource(boundary_map, *sources), RoiSource(prediction, (slice(2, 4),)),
        output, oversegmentation, block_shape, parameters, num_workers, progress, mask=mask,
    )
