import os
import warnings
from pathlib import Path
from functools import partial
from typing import Dict, List, Optional, Union, Tuple, Literal

import numpy as np
from tqdm import tqdm

from torch_em.data.datasets.util import split_kwargs

from .. import util
from .._io import (
    check_output, check_unique_input_names, describe_output, get_input_name, get_input_paths, get_label_name,
    is_ome_zarr_path, load_output, resolve_selection, skip_existing_output, write_segmentation,
)
from .._provenance import (
    IMAGE_ANALYSIS, SEGMENTATION_MAP, default_parameters, image_reference, local_reference, make_step, timestamp,
)
from ..util import AutoSegBase
from .util import get_sam_model, precompute_image_embeddings, get_model_names
from .multi_dimensional_segmentation import automatic_3d_segmentation, automatic_tracking_implementation
from .instance_segmentation import (
    get_instance_segmentation_generator, get_decoder, has_instance_decoder,
    AutomaticMaskGenerator, TiledAutomaticMaskGenerator,
    AutomaticPromptGenerator, TiledAutomaticPromptGenerator,
    InstanceSegmentationWithDecoder, TiledInstanceSegmentationWithDecoder,
    DEFAULT_SEGMENTATION_MODE_WITH_DECODER,
)

# The postfixes of the automatic and of the corrected result of 'annotate=True'.
ANNOTATION_SUFFIXES = ("_automatic", "_corrected")


def get_predictor_and_segmenter(
    model_type: str,
    checkpoint: Optional[Union[os.PathLike, str]] = None,
    device: str = None,
    segmentation_mode: Optional[Literal["amg", "ais", "apg"]] = None,
    is_tiled: bool = False,
    predictor=None,
    state=None,
    **kwargs,
) -> Tuple[util.SamPredictor, AutoSegBase]:
    f"""Get the Segment Anything model and class for automatic instance segmentation.

    Args:
        model_type: The Segment Anything model choice.
        checkpoint: The filepath to the stored model checkpoints.
        device: The torch device. By default, automatically chooses the best available device.
        segmentation_mode: The segmentation mode. One of 'amg', 'ais', or 'apg'.
            By default, '{DEFAULT_SEGMENTATION_MODE_WITH_DECODER}' is used
            if the model has a decoder for instance segmentation, otherwise 'amg' is used.
        is_tiled: Whether to return segmenter for performing segmentation in tiling window style.
            By default, set to 'False'.
        predictor: The pre-loaded predictor (optional).
        state: The pre-loaded state (optional).
        kwargs: Keyword arguments for the automatic mask generation class.

    Returns:
        The Segment Anything model.
        The automatic instance segmentation class.
    """
    # Get the predictor and state for Segment Anything Model.
    if predictor is None:
        device = util.get_device(device=device)
        predictor, state = get_sam_model(
            model_type=model_type, device=device, checkpoint_path=checkpoint, return_state=True
        )
    else:
        assert state is not None

    if segmentation_mode in (None, "auto"):
        segmentation_mode = DEFAULT_SEGMENTATION_MODE_WITH_DECODER if has_instance_decoder(state) else "amg"

    if segmentation_mode.lower() == "amg":
        decoder = None
    else:
        if not has_instance_decoder(state):
            raise RuntimeError(
                f"You have passed 'segmentation_mode={segmentation_mode}', but your model does not contain a decoder "
                "for instance segmentation."
            )
        decoder_state = state["decoder_state"]
        decoder = get_decoder(image_encoder=predictor.model.image_encoder, decoder_state=decoder_state, device=device)

    segmenter = get_instance_segmentation_generator(
        predictor=predictor, is_tiled=is_tiled, decoder=decoder, segmentation_mode=segmentation_mode, **kwargs
    )
    # For the provenance metadata of results.
    segmenter._init_parameters = kwargs
    return predictor, segmenter


def _segmentation_mode(segmenter) -> str:
    if isinstance(segmenter, (AutomaticPromptGenerator, TiledAutomaticPromptGenerator)):
        return "apg"
    return "ais" if isinstance(segmenter, InstanceSegmentationWithDecoder) else "amg"


def _provenance_step(
    predictor, segmenter, input_path, key, output_path, mask_path, mask_key, ndim, tile_shape, halo,
    generate_kwargs, started,
):
    """Get the provenance step for a result of `automatic_instance_segmentation`."""
    parameters = {
        "model_type": getattr(predictor, "model_name", None),
        "segmentation_mode": _segmentation_mode(segmenter),
        "ndim": ndim, "tile_shape": tile_shape, "halo": halo,
    }
    init_parameters = getattr(segmenter, "_init_parameters", None)
    if init_parameters:
        parameters["segmenter"] = init_parameters
    parameters["generate"] = {**default_parameters(segmenter.generate), **generate_kwargs}
    return make_step(
        name="Automatic instance segmentation",
        category="Segmentation",
        entry_point="micro_sam.v1.automatic_segmentation.automatic_instance_segmentation",
        parameters=parameters,
        inputs=[
            image_reference(input_path, key, output_path),
            image_reference(mask_path, mask_key, output_path, name="mask", type=None),
            getattr(predictor, "_weights_reference", None),
            getattr(predictor, "_decoder_reference", None),
        ],
        started=started,
    )


def _add_suffix_to_output_path(output_path: Union[str, os.PathLike], suffix: str) -> str:
    fpath = Path(output_path).resolve()
    if is_ome_zarr_path(fpath):
        return str(fpath.with_name(f"{get_input_name(fpath)}{suffix}.ome.zarr"))
    fext = fpath.suffix if fpath.suffix else ".tif"
    return str(fpath.with_name(f"{fpath.stem}{suffix}{fext}"))


def _get_outputs(output_path: Union[str, os.PathLike], label_name: str, annotate: bool) -> List[Tuple[str, str]]:
    """Get the output path and the label name for the automatic and for the final result.

    Without `annotate`, the automatic result is the final result. With `annotate`, both results are stored:
    an existing ome-zarr image stores them as the label images '<label_name>_automatic' and
    '<label_name>_corrected'. In all other cases each result has its own file, with the same postfix:
    a new ome-zarr file holds only one label image.
    """
    if not annotate:
        return [(output_path, label_name)] * 2
    names = [f"{label_name}{suffix}" for suffix in ANNOTATION_SUFFIXES]
    if is_ome_zarr_path(output_path) and os.path.exists(output_path):
        return [(str(output_path), name) for name in names]
    return [(_add_suffix_to_output_path(output_path, suffix), name) for suffix, name in zip(ANNOTATION_SUFFIXES, names)]


def automatic_tracking(
    predictor: util.SamPredictor,
    segmenter: AutoSegBase,
    input_path: Union[Union[os.PathLike, str], np.ndarray],
    output_path: Optional[Union[os.PathLike, str]] = None,
    embedding_path: Optional[Union[os.PathLike, str]] = None,
    key: Optional[str] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    verbose: bool = True,
    return_embeddings: bool = False,
    annotate: bool = False,
    batch_size: int = 1,
    mode: str = "greedy",
    tracking_model: str = "general_2d",
    **generate_kwargs
) -> Tuple[np.ndarray, List[Dict]]:
    """Run automatic tracking for the input timeseries.

    Args:
        predictor: The Segment Anything model.
        segmenter: The automatic instance segmentation class.
        input_path: input_path: The input image file(s). Can either be a single image file (e.g. tif or png),
            or a container file (e.g. hdf5 or zarr). It can be the URL of a remote ome-zarr file
            ('s3', 'http' or 'https'). A remote input needs an `output_path`.
        output_path: The folder where the tracking outputs will be saved in CTC format.
        embedding_path: The path where the embeddings are cached already / will be saved.
        key: The key to the input file. This is needed for container files (eg. hdf5 or zarr)
            or to load several images as 3d volume. Provide a glob patterm, eg. "*.tif", for this case.
        tile_shape: Shape of the tiles for tiled prediction. By default prediction is run without tiling.
        halo: Overlap of the tiles for tiled prediction. By default prediction is run without tiling.
        verbose: Verbosity flag. By default, set to 'True'.
        return_embeddings: Whether to return the precomputed image embeddings.
            By default, does not return the embeddings.
        annotate: Whether to activate the annotator for continue annotation process.
            By default, does not activate the annotator.
        batch_size: The batch size to compute image embeddings over tiles / z-planes.
            By default, does it sequentially, i.e. one after the other.
        mode: The trackastra linking solver. One of 'greedy_nodiv', 'greedy' or 'ilp'.
            'ilp' uses the motile solver. By default, set to 'greedy'.
        tracking_model: The pretrained trackastra model to use. By default, set to 'general_2d'.
        generate_kwargs: optional keyword arguments for the generate function of the AMG, APG, or AIS class.

    Returns:
        The tracking result as a timeseries, where each object is labeled by its track id.
        The lineages representing cell divisions, stored as a dictionary.
    """
    check_output(input_path, output_path)

    # Load the input image file.
    # We assume that it has to be read from file if it is a str or pathlike.
    # Otherwise we assume it is a numpy array like object.
    image_data = util.load_image_data(input_path, key) if isinstance(input_path, (str, os.PathLike)) else input_path

    if (image_data.ndim != 3) and (image_data.ndim != 4 or image_data.shape[-1] != 3):
        raise ValueError(f"The inputs does not match the shape expectation of 3d inputs: {image_data.shape}")

    gap_closing = generate_kwargs.pop("gap_closing", None)
    min_time_extent = generate_kwargs.pop("min_time_extent", None)
    segmentation, lineage, image_embeddings = automatic_tracking_implementation(
        image_data,
        predictor,
        segmenter,
        embedding_path=embedding_path,
        gap_closing=gap_closing,
        min_time_extent=min_time_extent,
        tile_shape=tile_shape,
        halo=halo,
        verbose=verbose,
        batch_size=batch_size,
        mode=mode,
        tracking_model=tracking_model,
        return_embeddings=True,
        output_folder=output_path,
        **generate_kwargs,
    )

    if annotate:
        # TODO We need to support initialization of the tracking annotator with the tracking result for this.
        raise NotImplementedError("Annotation after running the automated tracking is currently not supported.")

    if return_embeddings:
        return segmentation, lineage, image_embeddings
    else:
        return segmentation, lineage


def automatic_instance_segmentation(
    predictor: util.SamPredictor,
    segmenter: AutoSegBase,
    input_path: Union[Union[os.PathLike, str], np.ndarray],
    output_path: Optional[Union[os.PathLike, str]] = None,
    embedding_path: Optional[Union[os.PathLike, str]] = None,
    mask_path: Optional[Union[Union[os.PathLike, str], np.ndarray]] = None,
    key: Optional[str] = None,
    mask_key: Optional[str] = None,
    ndim: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    verbose: bool = True,
    return_embeddings: bool = False,
    annotate: bool = False,
    batch_size: int = 1,
    label_name: Optional[str] = None,
    overwrite: bool = False,
    **generate_kwargs
) -> np.ndarray:
    """Run automatic segmentation for the input image.

    Args:
        predictor: The Segment Anything model.
        segmenter: The automatic instance segmentation class.
        input_path: input_path: The input image file(s). Can either be a single image file (e.g. tif or png),
            or a container file (e.g. hdf5 or zarr). It can be the URL of a remote ome-zarr file
            ('s3', 'http' or 'https'). A remote input needs an `output_path`.
        output_path: The output path where the instance segmentations will be saved. A path that ends with
            '.ome.zarr' saves them as an ome-zarr label image: as 'labels/<label_name>' with the scale levels of
            an existing ome-zarr image, which can be the input itself, or at the root of a new file.
            Any other path saves them as a tif file, with the suffix '.tif'. If the result exists already,
            the function loads and returns it instead of a new computation, unless `overwrite` is True.
            With `annotate`, the automatic and the corrected result are both saved, with the postfixes
            '_automatic' and '_corrected': as two label images in an existing ome-zarr image,
            otherwise as two files, e.g. 'out_automatic.tif' and 'out_corrected.tif'.
        embedding_path: The path where the embeddings are cached already / will be saved.
        mask_path: The path to an optional foreground mask, or the mask as an array. It must have the spatial shape
            of the input, except for singleton axes. The segmentation is zero outside of the mask.
            Tiled segmentation does not process the tiles that have no mask foreground in the tile or its halo.
        key: The key to the input file. This is needed for container files (eg. hdf5 or zarr)
            or to load several images as 3d volume. Provide a glob patterm, eg. "*.tif", for this case.
        mask_key: The key to the (optional) foreground mask.
        ndim: The dimensionality of the data. By default the dimensionality of the data will be used.
            If you have RGB data you have to specify this explicitly, e.g. pass ndim=2 for 2d segmentation of RGB.
        tile_shape: Shape of the tiles for tiled prediction. By default prediction is run without tiling.
        halo: Overlap of the tiles for tiled prediction. By default prediction is run without tiling.
        verbose: Verbosity flag. By default, set to 'True'.
        return_embeddings: Whether to return the precomputed image embeddings.
            By default, does not return the embeddings.
        annotate: Whether to activate the annotator for continue annotation process.
            By default, does not activate the annotator.
        batch_size: The batch size to compute image embeddings over tiles / z-planes.
            By default, does it sequentially, i.e. one after the other.
        label_name: The name of the label image for an ome-zarr output. By default '<name>_segmentation',
            with the name of the input image for an ome-zarr input, otherwise the normalized name of the input file.
        overwrite: Whether to replace a result that exists already at `output_path`.
        generate_kwargs: optional keyword arguments for the generate function of the AMG or AIS class.

    Returns:
        The segmentation result. If `return_embeddings` is True, also the image embeddings,
            which are None if the result exists already.
    """
    check_output(input_path, output_path)
    if output_path is not None:
        if not is_ome_zarr_path(output_path):
            output_path = Path(output_path).with_suffix(".tif")
        label_name = get_label_name(input_path, key=key, label_name=label_name)
        (_output_path, _label_name), (final_path, final_name) = _get_outputs(output_path, label_name, annotate)
        # A label image may only cover a crop of the requested scale level.
        selection = resolve_selection(input_path, key) if is_ome_zarr_path(final_path) else None
        if skip_existing_output(final_path, final_name, overwrite, selection):
            instances = load_output(final_path, final_name, selection, ndim=ndim)
            return (instances, None) if return_embeddings else instances
    started = timestamp()

    # We assume that it has to be read from file if it is a str or pathlike.
    # Otherwise we assume it is a numpy array like object.
    image_data = util.load_image_data(input_path, key) if isinstance(input_path, (str, os.PathLike)) else input_path

    ndim = image_data.ndim if ndim is None else ndim

    spatial_shape = image_data.shape[:-1] if image_data.ndim == ndim + 1 else image_data.shape
    mask = util.load_mask(mask_path, spatial_shape, mask_key=mask_key)
    if mask is not None and generate_kwargs.get("output_mode", "instance_segmentation") != "instance_segmentation":
        raise ValueError("A mask is only supported for output_mode='instance_segmentation'.")

    if ndim == 2:
        if (image_data.ndim != 2) and (image_data.ndim != 3 or image_data.shape[-1] != 3):
            raise ValueError(f"The inputs does not match the shape expectation of 2d inputs: {image_data.shape}")

        # Precompute the image embeddings.
        image_embeddings = precompute_image_embeddings(
            predictor=predictor,
            input_=image_data,
            save_path=embedding_path,
            ndim=ndim,
            tile_shape=tile_shape,
            halo=halo,
            verbose=verbose,
            batch_size=batch_size,
            mask=mask,
        )
        initialize_kwargs = dict(image=image_data, image_embeddings=image_embeddings, verbose=verbose)
        # Only the tiled segmenters skip the tiles outside of the mask.
        if mask is not None and tile_shape is not None:
            initialize_kwargs["mask"] = mask

        # If we run AIS with tiling then we use the same tile shape for the watershed postprocessing.
        # In this case, we also add the batch size to the initialize kwargs,
        # so that the segmentation decoder can be applied in a batched fashion.
        if isinstance(segmenter, InstanceSegmentationWithDecoder) and tile_shape is not None:
            if not isinstance(segmenter, TiledAutomaticPromptGenerator):
                generate_kwargs.update({"tile_shape": tile_shape, "halo": halo})
            initialize_kwargs["batch_size"] = batch_size

        segmenter.initialize(**initialize_kwargs)
        instances = segmenter.generate(**generate_kwargs)
        instances = util.apply_mask(instances, mask)

    else:
        if (image_data.ndim != 3) and (image_data.ndim != 4 or image_data.shape[-1] != 3):
            raise ValueError(f"The inputs does not match the shape expectation of 3d inputs: {image_data.shape}")

        instances, image_embeddings = automatic_3d_segmentation(
            volume=image_data,
            predictor=predictor,
            segmentor=segmenter,
            embedding_path=embedding_path,
            tile_shape=tile_shape,
            halo=halo,
            verbose=verbose,
            return_embeddings=True,
            batch_size=batch_size,
            mask=mask,
            **generate_kwargs
        )

    # Before starting to annotate, if at all desired, store the automatic segmentations in the first stage.
    if output_path is not None:
        provenance = None
        if is_ome_zarr_path(output_path):
            provenance = [_provenance_step(
                predictor, segmenter, input_path, key, _output_path, mask_path, mask_key, ndim, tile_shape, halo,
                generate_kwargs, started,
            )]
        # With 'annotate', the automatic result of a run that was not finished is replaced.
        write_segmentation(
            _output_path, instances, label_name=_label_name, overwrite=overwrite or annotate, provenance=provenance,
            selection=selection,
        )
        if verbose:
            print(f"The automatic segmentation results are stored in {describe_output(_output_path, _label_name)}.")

    # Allow opening the automatic segmentation in the annotator for further annotation, if desired.
    if annotate:
        from micro_sam.sam_annotator import annotator

        annotation_started = timestamp()
        viewer = annotator(
            image=image_data,
            ndim=ndim,
            model_type=predictor.model_name,
            embedding_path=image_embeddings,  # Providing the precomputed image embeddings.
            segmentation_result=instances,  # Initializes the automatic segmentation to the annotator.
            tile_shape=tile_shape,
            halo=halo,
            return_viewer=True,  # Returns the viewer, which allows the user to store the updated segmentations.
        )

        # Start the GUI here
        import napari
        napari.run()

        # We extract the segmentation in "committed_objects" layer, where the user either:
        # a) Performed interactive segmentation / corrections and committed them, OR
        # b) Did not do anything and closed the annotator, i.e. keeps the segmentations as it is.
        instances = viewer.layers["committed_objects"].data

        # Save the instance segmentation, if 'output_path' provided.
        if output_path is not None:
            if provenance is not None:
                if _output_path == final_path:
                    automatic = {"path": f"labels/{_label_name}", "name": "automatic segmentation"}
                else:
                    automatic = local_reference(_output_path, "automatic segmentation", type=SEGMENTATION_MAP)
                provenance.append(make_step(
                    name="Interactive correction",
                    category="Annotation",
                    entry_point="micro_sam.sam_annotator.annotator",
                    parameters={},
                    inputs=[automatic],
                    started=annotation_started,
                    category_terms=(IMAGE_ANALYSIS,),
                ))
            write_segmentation(
                final_path, instances, label_name=final_name, overwrite=overwrite, provenance=provenance,
                selection=selection,
            )
            if verbose:
                print(f"The final segmentation results are stored in {describe_output(final_path, final_name)}.")

    if return_embeddings:
        return instances, image_embeddings
    else:
        return instances


def main(argv=None):
    """@private"""
    import argparse

    available_models = list(get_model_names())
    available_models = ", ".join(available_models)

    parser = argparse.ArgumentParser(
        description="Run automatic segmentation or tracking for 2d, 3d or timeseries data.\n"
        "Either a single input file or multiple input files are supported. You can specify multiple files "
        "by either providing multiple filepaths to the '--i/--input_paths' argument, or by providing an argument "
        "to '--pattern' to use a wildcard pattern ('*') for selecting multiple files.\n"
        "NOTE: for automatic 3d segmentation or tracking the data has to be stored as volume / timeseries, "
        "stacking individual tif images is not supported.\n"
        "Segmentation is performed using one of the three modes supported by micro_sam: \n"
        "automatic instance segmentation (AIS), automatic prompt generation (APG) or automatic mask generation (AMG).\n"
        "In addition to the options listed below, "
        "you can also passed additional arguments for these three segmentation modes:\n"
        "For AIS: '--center_distance_threshold', '--boundary_distance_threshold' and other arguments of `InstanceSegmentationWithDecoder.generate`.\n"  # noqa
        "FOR APG: '--center_distance_threshold', '--boundary_distance_threshold' and other arguments of `AutomaticPromptGenerator.generate`.\n"  # noqa
        "For AMG: '--pred_iou_thresh', '--stability_score_thresh' and other arguments of `AutomaticMaskGenerator.generate`."  # noqa
    )
    parser.add_argument(
        "-i", "--input_path", required=True, type=str, nargs="+",
        help="The filepath(s) to the image data. Supports all data types that can be read by imageio (e.g. tif, png, ...) "  # noqa
        "or elf.io.open_file (e.g. hdf5, zarr, mrc). For the latter you also need to pass the 'key' parameter."
    )
    parser.add_argument(
        "-o", "--output_path", required=True, type=str,
        help="The filepath to store the results. If multiple inputs are provied, "
        "this should be a folder. For a single image, you should provide the path to a tif file for the output segmentation, "  # noqa
        "or to an ome-zarr file ('*.ome.zarr'). An existing ome-zarr image stores it as 'labels/<label_name>', "
        "a new ome-zarr file as a label image at its root. "
        "NOTE: Segmentation results are stored as tif files or in ome-zarr, tracking results in the CTC file format."
    )
    parser.add_argument(
        "--label_name", default=None, type=str,
        help="The name of the label image for an ome-zarr output. By default '<name>_segmentation', with the name "
        "of the input image for an ome-zarr input, otherwise the name of the input file."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Whether to replace existing results. By default, the inputs with existing results are skipped."
    )
    parser.add_argument(
        "-e", "--embedding_path", default=None, type=str,
        help="An optional path where the embeddings will be saved. If multiple inputs are provided, "
        "this should be a folder. Otherwise you can store embeddings in single zarr file."
    )
    parser.add_argument(
        "--pattern", type=str, help="Pattern / wildcard for selecting files in a folder. To select all files use '*'."
    )
    parser.add_argument(
        "-k", "--key", default=None, type=str,
        help="The key for opening data with elf.io.open_file. This is the internal path for a hdf5 or zarr container, "
        "for an image stack it is a wild-card, e.g. '*.png' and for mrc it is 'data'."
    )
    parser.add_argument(
        "--mask_path", default=None, type=str, nargs="+",
        help="The filepath(s) to optional foreground masks, one per input. The segmentation is zero outside of the "
        "mask. Tiled segmentation does not process the tiles without mask foreground. Folders and '--mask_pattern' "
        "work as for '--input_path'."
    )
    parser.add_argument("--mask_key", default=None, type=str, help="The key for opening the masks.")
    parser.add_argument("--mask_pattern", type=str, help="Pattern / wildcard for selecting masks in a folder.")
    parser.add_argument(
        "-m", "--model_type", default=util.DEFAULT_SAM1_MODEL, type=str,
        help=f"The segment anything model that will be used, one of {available_models}."
    )
    parser.add_argument(
        "-c", "--checkpoint", default=None, type=str, help="Checkpoint from which the SAM model will be loaded."
    )
    parser.add_argument(
        "--tile_shape", nargs="+", type=int,
        help="The tile shape for using tiled prediction. Example: --tile_shape 384 384.", default=None
    )
    parser.add_argument(
        "--halo", nargs="+", type=int,
        help="The halo for using tiled prediction. Example: --tile_shape 64 64.", default=None
    )
    parser.add_argument(
        "-n", "--ndim", default=None, type=int,
        help="The number of spatial dimensions in the data. Please specify this if your data has a channel dimension."
    )
    parser.add_argument(
        "--mode", default="auto", type=str,
        help="The choice of automatic segmentation mode. Either 'auto', 'amg', 'apg', or 'ais'."
    )
    parser.add_argument(
        "--annotate", action="store_true",
        help="Whether to continue annotation after the automatic segmentation is generated. "
        "The automatic and the corrected segmentation are both stored, with the postfixes '_automatic' "
        "and '_corrected'."
    )
    parser.add_argument(
        "-d", "--device", default=None, type=str,
        help="The device to use for the predictor. Can be one of 'cuda', 'cpu' or 'mps' (only MAC)."
        "By default the most performant available device will be selected."
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="The batch size for computing image embeddings over tiles or z-plane. "
        "By default, computes the image embeddings for one tile / z-plane at a time."
    )
    parser.add_argument(
        "--tracking", action="store_true", help="Run automatic tracking instead of instance segmentation. "
        "NOTE: It is only supported for timeseries inputs."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Whether to allow verbosity of outputs.")

    args, parameter_args = parser.parse_known_args(argv)

    def _convert_argval(value):
        # The values for the parsed arguments need to be in the expected input structure as provided.
        # i.e. integers and floats should be in their original types.
        try:
            return int(value)
        except ValueError:
            return float(value)

    # NOTE: the script below allows the possibility to catch additional parsed arguments which correspond to
    # the automatic segmentation post-processing parameters (eg. 'center_distance_threshold' in AIS)
    extra_kwargs = {
        parameter_args[i].lstrip("--"): _convert_argval(parameter_args[i + 1]) for i in range(0, len(parameter_args), 2)
    }

    # Get the filepaths to input images (and other paths to store stuff, eg. segmentations and embeddings)
    # Check whether the inputs are as expected, otherwise assort them.
    input_paths = get_input_paths(args.input_path, args.pattern)
    assert len(input_paths) > 0, "'micro-sam' could not extract any image data internally."
    if args.mask_path is not None and args.tracking:
        raise ValueError("Automatic tracking does not support a mask.")
    mask_paths = util._get_mask_paths(input_paths, args.mask_path, args.mask_pattern)

    output_path = args.output_path
    embedding_path = args.embedding_path
    has_one_input = len(input_paths) == 1
    check_unique_input_names(input_paths)
    if is_ome_zarr_path(output_path) and (args.tracking or not has_one_input):
        raise ValueError(
            f"The ome-zarr output '{output_path}' is only supported for segmentation of a single input. "
            "Pass a folder for multiple inputs."
        )

    # Resolve the output and embedding paths per input, and skip the inputs with existing results.
    jobs = []
    for input_path, mask_path in zip(input_paths, mask_paths):
        if has_one_input:  # When we have only one image / volume.
            _embedding_fpath = embedding_path  # Either folder or zarr file, would work for both.

            output_fdir = os.path.splitext(output_path)[0]
            if not is_ome_zarr_path(output_path):
                os.makedirs(output_fdir, exist_ok=True)

            # For tracking, we ensure that the output path is a folder,
            # i.e. does not have an extension. We throw a warning if the user provided an extension.
            if args.tracking:
                if os.path.splitext(output_path)[-1]:
                    warnings.warn(
                        f"The output folder has an extension '{os.path.splitext(output_path)[-1]}'. "
                        "We remove it and treat it as a folder to store tracking outputs in CTC format."
                    )
                _output_fpath = output_fdir
            elif is_ome_zarr_path(output_path):
                _output_fpath = output_path
            else:  # Otherwise, we can store outputs for user directly in the provided filepath, ensuring extension .tif
                _output_fpath = f"{output_fdir}.tif"

        else:  # When we have multiple images.
            # Get the input filename, without the extension.
            input_name = get_input_name(input_path)

            # Let's check the 'embedding_path'.
            if embedding_path is None:  # For computing embeddings on-the-fly, we don't care about the path logic.
                _embedding_fpath = embedding_path
            else:  # Otherwise, store each embeddings inside a folder.
                embedding_folder = os.path.splitext(embedding_path)[0]  # Treat the provided embedding path as folder.
                os.makedirs(embedding_folder, exist_ok=True)
                _embedding_fpath = os.path.join(embedding_folder, f"{input_name}.zarr")  # Create each embedding file.

            # Get the output folder name.
            output_folder = os.path.splitext(output_path)[0]
            os.makedirs(output_folder, exist_ok=True)

            # Next, let's check for output file to store segmentation (or tracks).
            if args.tracking:  # For tracking, we store CTC outputs in subfolders, with input_name as folder.
                _output_fpath = os.path.join(output_folder, input_name)
            else:  # Otherwise, store each result inside a folder.
                _output_fpath = os.path.join(output_folder, f"{input_name}.tif")

        if not args.tracking and skip_existing_output(
            *_get_outputs(
                _output_fpath, get_label_name(input_path, key=args.key, label_name=args.label_name), args.annotate
            )[1],
            args.overwrite,
            selection=resolve_selection(input_path, args.key) if is_ome_zarr_path(_output_fpath) else None,
        ):
            continue
        jobs.append((input_path, mask_path, _output_fpath, _embedding_fpath))

    # Load the model only if there is something to compute.
    if not jobs:
        return

    # Separate extra arguments as per where they should be passed in the automatic segmentation class.
    # This is done to ensure the extra arguments are allocated to the desired location.
    # eg. for AMG, 'points_per_side' is expected by '__init__',
    # and 'stability_score_thresh' is expected in 'generate' method.
    mode = args.mode
    if mode in ("auto", None):
        # We have to load the state to see if we have a decoder in this case.
        device = util.get_device(device=args.device)
        predictor, state = get_sam_model(
            model_type=args.model_type, device=device, checkpoint_path=args.checkpoint, return_state=True
        )
        mode = DEFAULT_SEGMENTATION_MODE_WITH_DECODER if has_instance_decoder(state) else "amg"
    else:
        predictor, state = None, None

    if mode.lower() == "amg":
        segmenter_class = AutomaticMaskGenerator if args.tile_shape is None else TiledAutomaticMaskGenerator
    elif mode.lower() == "ais":
        segmenter_class = InstanceSegmentationWithDecoder if args.tile_shape is None else\
            TiledInstanceSegmentationWithDecoder
    elif mode.lower() == "apg":
        segmenter_class = AutomaticPromptGenerator if args.tile_shape is None else TiledAutomaticPromptGenerator
    else:
        raise ValueError(f"Invalid segmentation_mode: {mode}. Choose one of 'amg', 'ais', or 'apg'.")
    init_kwargs, generate_kwargs = split_kwargs(segmenter_class, **extra_kwargs)

    predictor, segmenter = get_predictor_and_segmenter(
        model_type=args.model_type,
        checkpoint=args.checkpoint,
        device=args.device,
        segmentation_mode=mode,
        is_tiled=args.tile_shape is not None,
        predictor=predictor,
        state=state,
        **init_kwargs,
    )

    instance_seg_function = automatic_tracking if args.tracking else partial(
        automatic_instance_segmentation, ndim=args.ndim, label_name=args.label_name, overwrite=args.overwrite,
    )

    # Run automatic segmentation per image.
    for input_path, mask_path, _output_fpath, _embedding_fpath in tqdm(
        jobs, desc="Run automatic " + ("tracking" if args.tracking else "segmentation")
    ):
        instance_seg_function(
            predictor=predictor,
            segmenter=segmenter,
            input_path=input_path,
            output_path=_output_fpath,
            embedding_path=_embedding_fpath,
            key=args.key,
            tile_shape=args.tile_shape,
            halo=args.halo,
            annotate=args.annotate,
            verbose=args.verbose,
            batch_size=args.batch_size,
            **({} if mask_path is None else {"mask_path": mask_path, "mask_key": args.mask_key}),
            **generate_kwargs,
        )
