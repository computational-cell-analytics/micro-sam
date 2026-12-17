"""Post-processing for UniSAM2 automatic segmentation predictions.

Converts the model's raw outputs (foreground probability + directed distance channels)
into instance segmentation maps. Two strategies are provided:

- ``flow_instance_segmentation``: CellPose-style flow following. Suitable for LM data
  (2D and 3D).
- ``multicut_segmentation``: Slice-wise oversegmentation + graph multicut. Suitable for EM data
  with large, densely-packed objects (2D and 3D).
"""

from concurrent import futures
from typing import Callable, Optional, Tuple

import numpy as np

from bioimage_cpp.flow import compute_flow_density
from bioimage_cpp.graph import project_node_labels_to_pixels, region_adjacency_graph
from bioimage_cpp.graph.features import edge_map_features
from bioimage_cpp.segmentation import label, watershed
from bioimage_py.segmentation import compute_edge_costs, multicut_decomposition
from bioimage_py.wrapper import RoiSource

from .util import DEFAULT_MODEL, UNISAM2_OUTPUT_CHANNELS, parameter_family
from .._model_settings import DEFAULT_POSTPROCESSING


def default_postprocessing(model_type: str = DEFAULT_MODEL, mode: str = "sparse", is_volume: bool = False) -> dict:
    """The default postprocessing parameters for one model, mode and dimensionality.

    Args:
        model_type: The model, e.g. 'hvit_t_cells' or 'hvit_s_em_mito', or a SAM2 backbone, e.g. 'hvit_t', which
            uses the 'cells' defaults. Its family and backbone select the table, see `parameter_family`.
        mode: 'sparse' (`flow_instance_segmentation`) or 'dense' (`multicut_segmentation`).
        is_volume: Whether to use the '3d' table of the 'sparse' mode instead of the '2d' one. The 'dense'
            mode has one table for both.

    Returns:
        The default parameter dict for that model, mode and dimensionality.
    """
    family, backbone = parameter_family(model_type), model_type[:6]
    params = DEFAULT_POSTPROCESSING.get(family, {}).get(backbone, {}).get(mode)
    if params is None:
        raise ValueError(
            f"No default {mode} postprocessing parameters for model type '{model_type}'. They exist for "
            + ", ".join(
                f"{family_name}: {sorted(b for b, modes in table.items() if mode in modes)}"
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
    foreground: np.ndarray, directed_distances: np.ndarray, foreground_weight: float
) -> np.ndarray:
    """Build the heightmap that separates touching objects in the seeded watershed.

    The inverted distance magnitude puts object boundaries at its local minima, which is a weak edge
    signal. The foreground probability carries the actual object edge, so mixing the two in sharpens
    the boundaries. Both terms are scaled to [0, 1] to make the weight meaningful.

    Args:
        foreground: Foreground probability map, shape (*spatial).
        directed_distances: Distance channels stacked along axis 0, shape (ndim, *spatial).
        foreground_weight: Weight of the foreground term. 0 uses the distances only.

    Returns:
        The watershed heightmap, float32 array of the same spatial shape as foreground.
    """
    distances = np.linalg.norm(directed_distances, axis=0)
    distances = distances.max() - distances
    distances /= (distances.max() + 1e-9)
    hmap = foreground_weight * (1.0 - np.clip(foreground, 0, 1)) + (1.0 - foreground_weight) * distances
    return np.ascontiguousarray(hmap, dtype="float32")


def _resolve_parameters(parameters, defaults, optional=()):
    unknown = sorted(set(parameters) - set(defaults) - set(optional))
    if unknown:
        raise TypeError(f"Unknown post-processing parameters: {', '.join(unknown)}.")
    resolved = dict.fromkeys(optional)
    resolved.update(defaults)
    resolved.update({name: value for name, value in parameters.items() if value is not None})
    return resolved


def _spatial_shape(prediction):
    shape = tuple(prediction.shape)
    if shape[0] != UNISAM2_OUTPUT_CHANNELS or len(shape) not in (3, 4):
        raise ValueError(
            f"Expected a prediction with the shape ({UNISAM2_OUTPUT_CHANNELS}, [Z,] Y, X) (foreground, three "
            f"directed distances, boundary), got {shape}."
        )
    return shape[1:]


def _read_channel(prediction, channel):
    return np.asarray(RoiSource(prediction, (channel,), squeeze=True)[:])


def _write_output(segmentation, output):
    if output is None:
        return segmentation.astype("uint32", copy=False)
    if tuple(output.shape) != segmentation.shape:
        raise ValueError(f"The output {tuple(output.shape)} must have the shape {segmentation.shape}.")
    output[:] = segmentation.astype("uint32", copy=False)
    return output


def _flow_segmentation(
    foreground, directed_distances, boundary=None, *, foreground_threshold, n_iter, dt, sigma, spacing,
    density_threshold, min_size, foreground_weight, boundary_weight, boundary_mask_threshold, n_threads,
):
    fg_mask = foreground > foreground_threshold

    density = _compute_flow_density(
        directed_distances, fg_mask, n_iter=n_iter, dt=dt, sigma=sigma, spacing=spacing, n_threads=n_threads,
    )

    seeds = label(density > density_threshold)
    hmap = watershed_heightmap(foreground, directed_distances, foreground_weight)
    if boundary_weight:
        # The predicted boundary becomes a ridge, so the fronts of two touching objects meet on it.
        hmap = np.ascontiguousarray(hmap + np.float32(boundary_weight) * np.clip(boundary, 0, 1), dtype="float32")
    if boundary_mask_threshold is not None:
        # Flood everything but the boundary pixels first, then let the instances claim the boundary pixels.
        open_mask = fg_mask & ~(boundary > boundary_mask_threshold)
        first = watershed(hmap, markers=np.where(open_mask, seeds, 0).astype(seeds.dtype), mask=open_mask)
        seg = watershed(hmap, markers=first, mask=fg_mask)
    else:
        seg = watershed(hmap, markers=seeds, mask=fg_mask)

    if min_size > 0:
        ids, sizes = np.unique(seg, return_counts=True)
        discard = ids[(sizes < min_size) & (ids > 0)]
        seg[np.isin(seg, discard)] = 0
        seg = watershed(hmap, markers=seg, mask=fg_mask)

    return seg


def flow_instance_segmentation(
    prediction, output=None, *, model_type: str = DEFAULT_MODEL, num_workers: int = 8, **parameters,
):
    """Instance segmentation from the decoder prediction via flow following.

    Integrates a CellPose-style flow field derived from the directed distances,
    extracts convergence-density seeds, and finalises instances with a seeded
    watershed. Works for both 2D and 3D inputs.

    Args:
        prediction: The decoder prediction with the shape (5, [Z,] Y, X): foreground, three directed distances
            (z, y, x) and the object boundary. It is a numpy array, a zarr array or a z5py dataset.
            The z distance is not read for a 2D prediction. The boundary is read only if
            'boundary_weight' or 'boundary_mask_threshold' is set.
        output: The container for the segmentation with the shape ([Z,] Y, X) in uint32.
            By default a numpy array is allocated.
        model_type: The model the prediction came from, e.g. 'hvit_t_cells'. Selects the default
            for each parameter below that is not given or None, see `default_postprocessing`.
        num_workers: Number of threads for the flow computation.
        parameters: The post-processing parameters:
            foreground_threshold: Foreground binarisation threshold.
            n_iter: Number of flow-integration steps.
            dt: Integration step size.
            sigma: Gaussian sigma for smoothing the convergence-density map.
            density_threshold: Convergence-density threshold for seed extraction.
            min_size: Minimum object size (pixels/voxels) to keep.
            foreground_weight: Weight of the foreground term in the watershed heightmap, see
                `watershed_heightmap`.
            spacing: Anisotropic voxel spacing for 3D inputs, e.g. (4, 1, 1). No default.
            boundary_weight: Adds ``boundary_weight * boundary`` to the watershed height map, so that the fronts of
                two touching objects meet on the predicted boundary. None or 0 leaves the height map unchanged.
            boundary_mask_threshold: Excludes the pixels with ``boundary > threshold`` from the first seeded
                watershed and assigns them afterwards by flooding from the resulting instances, so that no
                instance grows across a predicted boundary. None disables the exclusion.

    Returns:
        The instance segmentation: 'output', or a new uint32 array.
    """
    ndim = len(_spatial_shape(prediction))
    parameters = _resolve_parameters(
        parameters, default_postprocessing(model_type, "sparse", is_volume=ndim == 3),
        optional=("spacing", "boundary_weight", "boundary_mask_threshold"),
    )
    foreground = _read_channel(prediction, 0)
    distances = np.stack([_read_channel(prediction, channel) for channel in range(4 - ndim, 4)])
    uses_boundary = bool(parameters["boundary_weight"]) or parameters["boundary_mask_threshold"] is not None
    boundary = _read_channel(prediction, 4) if uses_boundary else None
    segmentation = _flow_segmentation(foreground, distances, boundary, n_threads=num_workers, **parameters)
    return _write_output(segmentation, output)


def multicut_boundary_map(
    foreground: np.ndarray, boundary: Optional[np.ndarray] = None, boundary_weight: Optional[float] = None,
) -> np.ndarray:
    """Build the boundary map that `run_multicut` segments.

    The inverted foreground, scaled to [0, 1], marks the membranes between densely packed objects. The predicted
    object boundary (channel 4 of the UniSAM2 prediction) can be mixed in.

    Args:
        foreground: Foreground probability map, shape (*spatial).
        boundary: The predicted object-boundary probability, same shape as the foreground.
        boundary_weight: The weight of the predicted boundary in the map,
            ``(1 - boundary_weight) * inverted foreground + boundary_weight * boundary``.
            None or 0 uses the inverted foreground only.

    Returns:
        The boundary map, same shape as the foreground.
    """
    boundary_map = foreground.max() - foreground
    denom = boundary_map.max()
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


def run_multicut(
    boundary_map: np.ndarray,
    distances: np.ndarray,
    model_type: str = DEFAULT_MODEL,
    beta: Optional[float] = None,
    density_threshold: Optional[float] = None,
    n_iter: Optional[int] = None,
    dt: Optional[float] = None,
    sigma: Optional[float] = None,
    n_threads: int = 8,
    verbose: bool = True,
    pbar_init: Optional[Callable] = None,
    pbar_update: Optional[Callable] = None,
) -> np.ndarray:
    """Instance segmentation for 3D EM data via slice-wise oversegmentation + multicut.

    For each z-slice a convergence-density seeded watershed produces an
    oversegmentation. A region-adjacency graph is then lifted across all
    slices and a multicut optimisation yields the final 3D instances.

    Args:
        boundary_map: Boundary probability map, shape (Z, Y, X).
            Typically ``1 - foreground`` or ``fg.max() - fg``.
        distances: In-plane distance channels (ydist, xdist), shape (2, Z, Y, X).
        model_type: The SAM2 backbone the predictions came from, e.g. 'hvit_t'. Selects the default
            for any of the tunable parameters below left as None, see `default_postprocessing`.
        beta: Multicut boundary bias. A higher value gives more objects, a lower value merges more.
        density_threshold: Convergence-density threshold for seed extraction
            in the slice-wise oversegmentation.
        n_iter: Flow integration steps for the oversegmentation seeding.
        dt: Flow integration step size.
        sigma: Gaussian sigma for smoothing the convergence-density map.
        n_threads: Number of threads for the parallel slice-wise oversegmentation.
        verbose: Whether to report the progress of the slice-wise oversegmentation.
        pbar_init: Callback that starts an external progress bar with '(total, description)'.
            The external progress bar replaces the terminal progress bar.
        pbar_update: Callback that advances the external progress bar by a number of slices.
            Give it together with 'pbar_init'.

    Returns:
        Instance segmentation, uint64 array, shape (Z, Y, X).
    """
    defaults = default_postprocessing(model_type, "dense")
    if beta is None:
        beta = defaults["beta"]
    if density_threshold is None:
        density_threshold = defaults["density_threshold"]
    if n_iter is None:
        n_iter = defaults["n_iter"]
    if dt is None:
        dt = defaults["dt"]
    if sigma is None:
        sigma = defaults["sigma"]

    n_slices = boundary_map.shape[0]
    overseg = np.zeros(boundary_map.shape, dtype="uint64")

    def _run_overseg(z):
        bd = boundary_map[z]
        dists = distances[:, z]
        fg_mask = np.ones(bd.shape, dtype="bool")
        # 1 thread per slice: the ThreadPoolExecutor above already parallelizes across slices, so a
        # higher value here would oversubscribe instead of adding throughput.
        density = _compute_flow_density(dists, fg_mask, n_iter=n_iter, dt=dt, sigma=sigma, n_threads=1)
        seeds = label(density > density_threshold)
        # A slice without seeds becomes one region, else the z offset turns its zeros into the previous slice's last id.
        if seeds.max() == 0:
            seeds = np.ones(bd.shape, dtype=seeds.dtype)
        # watershed requires a float heightmap. Boundary maps are usually float already.
        bd = bd if np.issubdtype(bd.dtype, np.floating) else bd.astype("float32")
        wsz = watershed(bd, markers=seeds)
        overseg[z] = wsz
        return int(wsz.max())

    from micro_sam.util import handle_pbar
    _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)
    pbar_init(n_slices, "Slice-wise oversegmentation")
    ids_per_slice = []
    with futures.ThreadPoolExecutor(n_threads) as tp:
        # The results arrive in the calling thread, so a GUI callback can safely repaint.
        for n_ids in tp.map(_run_overseg, range(n_slices)):
            ids_per_slice.append(n_ids)
            pbar_update(1)
    pbar_close()

    overseg[1:] += np.cumsum(ids_per_slice, dtype="uint64")[:-1, None, None]

    rag = region_adjacency_graph(overseg, number_of_threads=n_threads)
    if rag.number_of_edges == 0:  # A single region leaves nothing to merge.
        return overseg

    features = edge_map_features(rag, overseg, boundary_map, number_of_threads=n_threads)
    # The ids of each slice start at one, so node 0 has no pixels.
    node_slices = np.concatenate([[0], np.repeat(np.arange(n_slices), ids_per_slice)])
    uv_ids = rag.uv_ids()
    z_edges = node_slices[uv_ids[:, 0]] != node_slices[uv_ids[:, 1]]
    # 'xyz' weights in-plane and z edges as separate populations, so it needs both to be present.
    if z_edges.all() or not z_edges.any():
        costs = compute_edge_costs(features[:, 0], edge_sizes=features[:, 1], weighting_scheme="all", beta=beta)
    else:
        costs = compute_edge_costs(
            features[:, 0], edge_sizes=features[:, 1],
            weighting_scheme="xyz", z_edge_mask=z_edges, beta=beta,
        )
    node_labels = multicut_decomposition(rag, costs, n_threads=n_threads)
    return project_node_labels_to_pixels(rag, overseg, node_labels, number_of_threads=n_threads)


def multicut_segmentation(
    prediction, output=None, *, model_type: str = DEFAULT_MODEL, num_workers: int = 8,
    verbose: bool = True, pbar_init: Optional[Callable] = None, pbar_update: Optional[Callable] = None,
    **parameters,
):
    """Instance segmentation from the decoder prediction via slice-wise oversegmentation + multicut.

    Works for both 2D and 3D inputs. See `run_multicut` for the algorithm.

    Args:
        prediction: The decoder prediction with the shape (5, [Z,] Y, X): foreground, three directed distances
            (z, y, x) and the object boundary. It is a numpy array, a zarr array or a z5py dataset.
            The z distance is not read. The boundary is read only if 'boundary_weight' is set.
        output: The container for the segmentation with the shape ([Z,] Y, X) in uint32.
            By default a numpy array is allocated.
        model_type: The model the prediction came from, e.g. 'hvit_t_cells'. Selects the default
            for each parameter below that is not given or None, see `default_postprocessing`.
        num_workers: Number of threads.
        verbose: Whether to report the progress of the slice-wise oversegmentation.
        pbar_init: Callback that starts an external progress bar with '(total, description)'.
            The external progress bar replaces the terminal progress bar.
        pbar_update: Callback that advances the external progress bar by a number of slices.
            Give it together with 'pbar_init'.
        parameters: The post-processing parameters:
            beta: Multicut boundary bias. A higher value gives more objects, a lower value merges more.
            density_threshold: Convergence-density threshold for seed extraction
                in the slice-wise oversegmentation.
            n_iter: Flow integration steps for the oversegmentation seeding.
            dt: Flow integration step size.
            sigma: Gaussian sigma for smoothing the convergence-density map.
            boundary_weight: The weight of the predicted boundary in the boundary map, see
                `multicut_boundary_map`. None or 0 uses the inverted foreground only.

    Returns:
        The instance segmentation: 'output', or a new uint32 array.
    """
    spatial_shape = _spatial_shape(prediction)
    parameters = _resolve_parameters(
        parameters, default_postprocessing(model_type, "dense"), optional=("boundary_weight",),
    )
    boundary_weight = parameters.pop("boundary_weight")
    boundary = _read_channel(prediction, 4) if boundary_weight else None
    boundary_map = multicut_boundary_map(_read_channel(prediction, 0), boundary, boundary_weight)
    distances = np.stack([_read_channel(prediction, 2), _read_channel(prediction, 3)])
    if len(spatial_shape) == 2:  # An image runs as a volume with one slice, which has no z edges.
        boundary_map, distances = boundary_map[None], distances[:, None]
    segmentation = run_multicut(
        boundary_map, distances, n_threads=num_workers,
        verbose=verbose, pbar_init=pbar_init, pbar_update=pbar_update, **parameters,
    )
    return _write_output(segmentation.reshape(spatial_shape), output)
