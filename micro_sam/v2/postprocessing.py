"""Post-processing for UniSAM2 automatic segmentation predictions.

Converts the model's raw outputs (foreground probability + directed distance channels)
into instance segmentation maps. Two strategies are provided:

- ``flow_instance_segmentation``: CellPose-style flow following. Suitable for LM data
  (2D and 3D).
- ``run_multicut``: Slice-wise oversegmentation + graph multicut. Suitable for EM data
  with large, densely-packed objects (3D only).
"""

from concurrent import futures
from typing import Callable, Optional, Tuple

import numpy as np

from bioimage_cpp.flow import compute_flow_density
from bioimage_cpp.segmentation import label, watershed

from .util import DEFAULT_MODEL, parameter_family
from .._model_settings import DEFAULT_POSTPROCESSING


def default_postprocessing(model_type: str = DEFAULT_MODEL, mode: str = "sparse", is_volume: bool = False) -> dict:
    """The default postprocessing parameters for one model, mode and dimensionality.

    Args:
        model_type: The model, e.g. 'hvit_t_cells' or 'hvit_s_em_mito', or a SAM2 backbone, e.g. 'hvit_t', which
            uses the 'cells' defaults. Its family and backbone select the table, see `parameter_family`.
        mode: 'sparse' (`flow_instance_segmentation`) or 'dense' (`run_multicut`).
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


def flow_instance_segmentation(
    foreground: np.ndarray,
    directed_distances: np.ndarray,
    model_type: str = DEFAULT_MODEL,
    foreground_threshold: Optional[float] = None,
    n_iter: Optional[int] = None,
    dt: Optional[float] = None,
    sigma: Optional[float] = None,
    spacing: Optional[Tuple] = None,
    density_threshold: Optional[float] = None,
    min_size: Optional[int] = None,
    foreground_weight: Optional[float] = None,
    n_threads: int = 8,
    boundary: Optional[np.ndarray] = None,
    boundary_weight: Optional[float] = None,
    boundary_mask_threshold: Optional[float] = None,
    fill_unseeded: bool = True,
) -> np.ndarray:
    """Instance segmentation from directed-distance predictions via flow following.

    Integrates a CellPose-style flow field derived from the directed distances,
    extracts convergence-density seeds, and finalises instances with a seeded
    watershed. Works for both 2D and 3D inputs.

    If 3 distance channels are supplied for a 2D foreground map the leading
    z-channel is automatically dropped, so you can always pass the three distance
    channels ``out[1:4]`` regardless of dimensionality. Any other channel count raises,
    so that an auxiliary channel appended to the prediction is never read as a distance.

    Args:
        foreground: Foreground probability map, shape (Y, X) or (Z, Y, X).
        directed_distances: Distance channels stacked along axis 0,
            shape (ndim, *spatial) or (3, *spatial) for 2D input.
        model_type: The SAM2 backbone the predictions came from, e.g. 'hvit_t'. Selects the default
            for any of the tunable parameters below left as None, see `default_postprocessing`.
        foreground_threshold: Foreground binarisation threshold.
        n_iter: Number of flow-integration steps.
        dt: Integration step size.
        sigma: Gaussian sigma for smoothing the convergence-density map.
        spacing: Anisotropic voxel spacing for 3D inputs, e.g. (4, 1, 1).
        density_threshold: Convergence-density threshold for seed extraction.
        min_size: Minimum object size (pixels/voxels) to keep.
        foreground_weight: Weight of the foreground term in the watershed heightmap, see
            `watershed_heightmap`.
        n_threads: Number of threads for the flow computation.
        boundary: The predicted object-boundary probability (channel 4 of the UniSAM2 prediction), same shape as
            the foreground. Only used through the two keywords below.
        boundary_weight: Adds ``boundary_weight * boundary`` to the watershed height map, so that the fronts of
            two touching objects meet on the predicted boundary. None or 0 leaves the height map unchanged.
        boundary_mask_threshold: Excludes the pixels with ``boundary > threshold`` from the first seeded watershed
            and assigns them afterwards by flooding from the resulting instances, so that no instance grows
            across a predicted boundary. None disables the exclusion.
        fill_unseeded: Make each connected foreground region that touches the border of the image or volume and has
            no seed one object of its own. An object that is cut by the border can have its centre, where its flow
            converges, outside, so that its density stays below 'density_threshold' and it gets no seed. Unseeded
            regions inside stay background. False keeps only the seeded objects.

    Returns:
        Instance segmentation, uint32 array, same spatial shape as foreground.
    """
    defaults = default_postprocessing(model_type, "sparse", is_volume=foreground.ndim == 3)
    if foreground_threshold is None:
        foreground_threshold = defaults["foreground_threshold"]
    if n_iter is None:
        n_iter = defaults["n_iter"]
    if dt is None:
        dt = defaults["dt"]
    if sigma is None:
        sigma = defaults["sigma"]
    if density_threshold is None:
        density_threshold = defaults["density_threshold"]
    if min_size is None:
        min_size = defaults["min_size"]
    if foreground_weight is None:
        foreground_weight = defaults["foreground_weight"]

    ndim = foreground.ndim
    if directed_distances.shape[0] == 3 and ndim == 2:
        directed_distances = directed_distances[1:]  # Drop the (pseudo) z channel of a 2d prediction.
    if directed_distances.shape[0] != ndim:
        raise ValueError(
            f"Expected {ndim} distance channels (or 3 for 2d input), got {directed_distances.shape[0]}. Pass the "
            "three distance channels 'prediction[1:4]'; the boundary channel goes into 'boundary'."
        )
    if boundary is None and (boundary_weight is not None or boundary_mask_threshold is not None):
        raise ValueError("'boundary_weight' and 'boundary_mask_threshold' need the predicted boundary map.")
    if boundary is not None and boundary.shape != foreground.shape:
        raise ValueError(f"The boundary map {boundary.shape} must have the shape of the foreground {foreground.shape}.")

    fg_mask = foreground > foreground_threshold

    density = _compute_flow_density(
        directed_distances, fg_mask, n_iter=n_iter, dt=dt, sigma=sigma, spacing=spacing, n_threads=n_threads,
    )

    seeds = label(density > density_threshold)
    if fill_unseeded:
        seeds = _seed_unseeded_regions(seeds, fg_mask)
    hmap = watershed_heightmap(foreground, directed_distances, foreground_weight)
    if boundary is not None and boundary_weight is not None and boundary_weight != 0:
        # The predicted boundary becomes a ridge, so the fronts of two touching objects meet on it.
        hmap = np.ascontiguousarray(hmap + np.float32(boundary_weight) * np.clip(boundary, 0, 1), dtype="float32")
    if boundary is not None and boundary_mask_threshold is not None:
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

    return seg.astype("uint32")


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
        beta: Multicut boundary bias; higher values favour more merging.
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

    from elf.segmentation.features import (
        compute_rag, compute_boundary_mean_and_length,
        compute_z_edge_mask, project_node_labels_to_pixels,
    )
    from elf.segmentation.multicut import compute_edge_costs, multicut_decomposition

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
    offsets = []
    with futures.ThreadPoolExecutor(n_threads) as tp:
        # The results arrive in the calling thread, so a GUI callback can safely repaint.
        for offset in tp.map(_run_overseg, range(n_slices)):
            offsets.append(offset)
            pbar_update(1)
    pbar_close()

    offsets = np.array(offsets, dtype="uint64")
    offsets = np.roll(offsets, 1)
    offsets[0] = 0
    overseg += np.cumsum(offsets)[:, None, None]

    rag = compute_rag(overseg)
    if rag.numberOfEdges == 0:  # A single region leaves nothing to merge.
        return overseg.astype("uint64")

    feats = compute_boundary_mean_and_length(rag, overseg, boundary_map)
    z_edges = None if n_slices == 1 else compute_z_edge_mask(rag, overseg)
    # 'xyz' weights in-plane and z edges as separate populations, so it needs both to be present.
    if z_edges is None or z_edges.all() or not z_edges.any():
        costs = compute_edge_costs(feats[:, 0], edge_sizes=feats[:, 1], weighting_scheme="all", beta=beta)
    else:
        costs = compute_edge_costs(
            feats[:, 0], edge_sizes=feats[:, 1],
            weighting_scheme="xyz", z_edge_mask=z_edges, beta=beta,
        )
    node_labels = multicut_decomposition(rag, costs)
    seg = project_node_labels_to_pixels(rag, overseg, node_labels)

    return seg.astype("uint64")
