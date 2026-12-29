"""Command line interface for micro_sam.

A single ``micro_sam`` entry point exposes the current (SAM2 / v2) functionality, grouped into
``annotator`` (interactive napari tools) and ``inference`` (automatic, headless prediction), with the
legacy SAM1 (v1) tooling under ``micro_sam v1``. Command callbacks import their heavy dependencies
(torch, napari, ...) lazily, so ``micro_sam --help`` stays fast.
"""

import click


CLI_EPILOG = """\
Examples:

\b
  # Interactive segmentation of a 2d or 3d image
  micro_sam annotator segmentation -i image.tif

\b
  # Automatic segmentation of a folder (quote wildcards so the shell does not expand them)
  micro_sam inference segmentation -i images/ -o results/ --pattern '*.tif'

\b
  # Automatic segmentation only inside of a foreground mask
  micro_sam inference segmentation -i image.tif -o segmentation.tif --mask mask.tif

\b
  # Semantic segmentation with a model that you finetuned with 'micro_sam train --mode semantic'
  micro_sam inference semantic-segmentation -i image.tif -o classes.tif -c checkpoints/sam2_semantic/best.pt

\b
  # Precompute and cache embeddings so they can be reused across sessions
  micro_sam precompute-embeddings -i image.tif -e embeddings.zarr

\b
  # Apply a trained pixel classifier to new images
  micro_sam inference pixel-classification -i image.tif -o prediction.tif --classifier rf.joblib

\b
  # Train a model on your own images and labels, for interactive and automatic segmentation
  micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint
"""


KEY_HELP = (
    "The key of the image data in container files, e.g. the internal path for hdf5 / zarr / n5. "
    "For an ome-zarr file, it is the path or the name of an image, or the full path of an array. "
    "A file with several images needs a key. "
    "Without a key, an ome-zarr file loads the highest resolution of its image, "
    "and a zarr / n5 file loads its single array. "
    "For a whole slide image (svs / ndpi / scn), the pyramid level: '0', the default, is the full resolution."
)
SEGMENTATION_KEY_HELP = (
    "The key of the segmentation in container files. For an ome-zarr file, it is the path of a label image "
    "or the full path of an array. Without a key, an ome-zarr file loads the highest "
    "resolution of its single label image, or of its image if it has no 'labels' group, "
    "and a zarr / n5 file loads its single array."
)
SELECT_HELP = (
    "Select a part of an ome-zarr input by axis name, as '<axis>=<value>'. Pass the option once per axis. "
    "The value is one index ('t=0'), a half-open range ('z=20:80') or, for the channel axis, a list ('c=0,2'). "
    "'s=<index>' selects the scale level, by default the highest resolution. "
    "The indices are pixel coordinates at this scale level."
)
INPUTS_HELP = (
    "image files, container files (e.g. hdf5, zarr, ome-zarr, n5), whole slide images (svs, ndpi, scn), "
    "folders, together with '--pattern', or URLs of remote ome-zarr files ('s3', 'http' or 'https')"
)
PATTERN_HELP = (
    "Glob pattern to select files in a folder, e.g. '*.tif' or '*.ome.zarr'. "
    "Without a pattern, all image files are selected, but no container files."
)
OUTPUT_HELP = (
    "The filepath to store the results. For a single input use a tif file, or an ome-zarr file ('*.ome.zarr'). "
    "An existing ome-zarr image, e.g. the input itself, stores the result as 'labels/<label_name>' with the "
    "scale levels of the image. A new ome-zarr file stores the result as a label image at its root. "
    "For multiple inputs use a folder, which stores a tif file per input."
)
LABEL_NAME_HELP = (
    "The name of the label image for an ome-zarr output. By default the name of the input image "
    "for an ome-zarr input, otherwise the name of the input file, with a postfix for the kind of result, "
    "e.g. '<name>_segmentation'."
)
OVERWRITE_HELP = "Whether to replace existing results. By default, the inputs with existing results are skipped."


def _require_napari():
    from importlib.util import find_spec

    if find_spec("napari") is None:
        raise click.ClickException(
            'napari is required to start the annotation tool. Install it with: pip install "micro_sam[all]"'
        )


def _input_shapes(input_paths, key, selection=None):
    from ._io import iter_input_shapes
    yield from iter_input_shapes(input_paths, key, selection)


def _warn_on_cpu(device, shapes=None, tile_shape=None):
    """Print a warning if the command runs on the CPU, see `micro_sam.util.get_cpu_warning`."""
    from .util import get_cpu_warning

    warning = get_cpu_warning(device, shapes, tile_shape)
    if warning is not None:
        click.secho(f"Warning: {warning}", fg="yellow", err=True)


def _parse_shape(value, ndim=2):
    """Parse a comma-separated shape like '384,384' into a tuple, or return None.

    'none' (or 'off') is the readable spelling of the all-zero shape that turns tiling off, so a
    large image can be run in one piece even though tiling is the default above the size cutoff.
    """
    if value is None:
        return None
    if str(value).strip().lower() in ("none", "off"):
        return (0,) * ndim
    return tuple(int(x) for x in value.replace(" ", "").split(","))


def _join_shape_values(args, names):
    """Join the space-separated values of shape options: '--tile_shape 384 384' becomes '--tile_shape 384,384'.

    Args:
        args: The command line arguments of a command.
        names: The names of the shape options of the command, e.g. '--tile_shape'.

    Returns:
        The arguments with one value per shape option.
    """
    joined, args = [], list(args)
    while args:
        arg = args.pop(0)
        joined.append(arg)
        if arg in names and args and args[0].isdecimal():
            values = [args.pop(0)]
            while args and args[0].isdecimal():
                values.append(args.pop(0))
            joined.append(",".join(values))
    return joined


class _ShapeType(click.ParamType):
    """The type of a shape option, see `_tiling_options`. The command gets the shape as a tuple of integers.

    Args:
        n_entries: The valid numbers of entries of the shape.
    """
    name = "shape"

    def __init__(self, n_entries=(2,)):
        self.n_entries = tuple(n_entries)

    def convert(self, value, param, ctx):
        if isinstance(value, tuple):
            return value
        try:
            shape = _parse_shape(value)
        except ValueError:
            shape = None
        if shape is None or len(shape) not in self.n_entries:
            counts = " or ".join(str(n) for n in self.n_entries)
            self.fail(
                f"Expected {counts} integers, separated by commas or by spaces, e.g. '384,384' or '384 384'. "
                f"Or 'none'. Got '{value}'.", param, ctx,
            )
        return shape


class _Command(click.Command):
    """A command that accepts space-separated values for its shape options, see `_join_shape_values`."""

    def parse_args(self, ctx, args):
        names = {name for param in self.get_params(ctx) if isinstance(param.type, _ShapeType) for name in param.opts}
        return super().parse_args(ctx, _join_shape_values(args, names))


class _Group(click.Group):
    """A group that creates its commands as `_Command` and its groups as `_Group`."""
    command_class = _Command
    group_class = type


CACHED_TILE_SHAPE_HELP = (
    "By default the tiling of already cached embeddings is reused, else images larger than 768 pixels "
    "in-plane are tiled with the default tile shape."
)
CACHED_OVERLAP_HELP = (
    "By default the overlap of already cached embeddings is reused, else the default overlap is used "
    "whenever tiling is active."
)


def _tiling_options(tile_shape_default, overlap_default, n_entries=(2,)):
    """The options '--tile_shape' and '--overlap' (as 'halo'). Each command with tiling must use this function.

    The values are separated by commas or by spaces. 'none' (or 'off') is the all-zero shape. It turns
    tiling off. The space-separated values only work for a command of a `_Group`.

    Args:
        tile_shape_default: The help text for the tile shape that the command uses by default.
        overlap_default: The help text for the overlap that the command uses by default.
        n_entries: The valid numbers of entries: 2 for (y, x), 3 for (z, y, x).

    Returns:
        The decorator that adds the two options to a command.
    """
    if 3 in n_entries:
        tile_shape_example, overlap_example = "'384,384' (2D) or '4,384,384' (3D)", "'64,64' (2D) or '2,64,64' (3D)"
    else:
        tile_shape_example, overlap_example = "'384,384'", "'64,64'"
    separators = "separated by commas or by spaces"

    def decorator(f):
        f = click.option(
            "--overlap", "halo", type=_ShapeType(n_entries), default=None,
            help=f"The tile overlap for tiled prediction, {separators}, e.g. {overlap_example}. {overlap_default}"
        )(f)
        return click.option(
            "--tile_shape", type=_ShapeType(n_entries), default=None,
            help=f"The tile shape for tiled prediction, {separators}, e.g. {tile_shape_example}. "
            f"{tile_shape_default} Pass 'none' to run untiled."
        )(f)

    return decorator


@click.group(cls=_Group, context_settings=dict(help_option_names=["-h", "--help"]), epilog=CLI_EPILOG)
@click.version_option(package_name="micro_sam", prog_name="micro_sam")
def cli():
    """Segment Anything for Microscopy: interactive and automatic microscopy segmentation,
    classification, and tracking."""


@cli.group("annotator")
def annotator_group():
    """Interactive annotation in napari.

    Open the napari GUI of an interactive annotation tool for given image data
    and precompute the image embeddings.
    """


@cli.group("inference")
def inference_group():
    """Automatic prediction for one or many images.

    Enables automatic segmentation, tracking, object classification, and pixel classification.
    """


def _model_options(f):
    """Options shared by every command that loads a Segment Anything model for a single input."""
    options = [
        click.option(
            "-i", "--input", "input_", required=True,
            help="The filepath to the image data. Supports all data types readable by imageio (e.g. tif, png, ...) "
            "or elf.io.open_file (e.g. hdf5, zarr, ome-zarr, n5, mrc). For the latter also pass '--key', "
            "except for an ome-zarr image or a zarr / n5 file with a single array."
        ),
        click.option(
            "-k", "--key", default=None,
            help=f"{KEY_HELP} A wildcard like '*.png' loads an image stack, and 'data' loads an mrc file."
        ),
        click.option(
            "-e", "--embedding_path", default=None,
            help="Filepath for saving or loading the pre-computed image embeddings. Recommended to reuse embeddings "
            "across sessions. Otherwise the tool recomputes them every time."
        ),
        click.option(
            "-m", "--model_type", default=None,
            help="The Segment Anything model to use. By default the finetuned SAM2 model 'hvit_l_cells' is used."
        ),
        click.option("-c", "--checkpoint", "checkpoint_path", default=None, help="Checkpoint to load the model from."),
        click.option(
            "-d", "--device", default=None,
            help="The device for the predictor: 'cuda', 'cpu' or 'mps'. By default the best available is used."
        ),
        _tiling_options(CACHED_TILE_SHAPE_HELP, CACHED_OVERLAP_HELP),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _interactive_options(f):
    """`_model_options` plus the optional decoder weights used by the segmentation / tracking annotators."""
    f = click.option(
        "--decoder_path", default=None,
        help="Optional decoder weights to enable decoder-based instance segmentation. By default the decoder comes "
        "from the checkpoint, or from the file '<name>_decoder' next to it."
    )(f)
    return _model_options(f)


@annotator_group.command("segmentation")
@click.option(
    "-s", "--segmentation_result", default=None,
    help="Optional filepath to a precomputed segmentation to initialize the 'committed_objects' layer. "
    "Supports the same file formats as '--input'."
)
@click.option(
    "-sk", "--segmentation_key", default=None, help=SEGMENTATION_KEY_HELP
)
@click.option(
    "--ndim", type=int, default=None,
    help="The number of spatial dimensions (2 or 3). If not given, auto-detected from the image shape."
)
@click.option(
    "--precompute_autoseg_state/--no_precompute_autoseg_state", default=None,
    help="Whether to compute the automatic segmentation state (the decoder predictions) together with the "
    "embeddings. This needs a model with a decoder. By default the tool computes it for a 2d image and not for "
    "a volume."
)
@click.option(
    "--prefer_decoder/--no_prefer_decoder", default=True,
    help="Whether to use decoder based instance segmentation if the model has an additional decoder for that purpose."
)
@click.option(
    "--view_decoder_predictions", is_flag=True, default=False,
    help="Whether to show the decoder predictions as image layers. You must use a model with a decoder."
)
@_interactive_options
def annotator_segmentation(
    input_, key, embedding_path, model_type, checkpoint_path, decoder_path, device, tile_shape, halo,
    segmentation_result, segmentation_key, ndim, precompute_autoseg_state, prefer_decoder, view_decoder_predictions,
):
    """Interactively segment a 2d or 3d image."""
    _require_napari()
    from .util import load_image_data
    from .sam_annotator.annotator import annotator
    from .v2.util import DEFAULT_MODEL

    model_type = model_type or DEFAULT_MODEL
    _warn_on_cpu(device, _input_shapes([input_], key), tile_shape)
    image = load_image_data(input_, key=key)
    segmentation = None if segmentation_result is None else load_image_data(
        segmentation_result, key=segmentation_key, is_segmentation=True
    )

    annotator(
        image,
        ndim=ndim,
        embedding_path=embedding_path,
        segmentation_result=segmentation,
        model_type=model_type,
        tile_shape=tile_shape,
        halo=halo,
        precompute_autoseg_state=precompute_autoseg_state,
        checkpoint_path=checkpoint_path,
        decoder_path=decoder_path,
        device=device,
        prefer_decoder=prefer_decoder,
        view_decoder_predictions=view_decoder_predictions,
    )


@annotator_group.command("tracking")
@_interactive_options
@click.option(
    "--volumetric/--no-volumetric", default=None,
    help="Whether the input is a 3d timeseries (T, Z, Y, X). By default the tool derives this from its shape.",
)
def annotator_tracking(
    input_, key, embedding_path, model_type, checkpoint_path, decoder_path, device, tile_shape, halo, volumetric,
):
    """Interactively track cells in a 2d or 3d timeseries."""
    _require_napari()
    from .util import load_image_data
    from .sam_annotator.annotator_tracking import annotator_tracking as run_annotator_tracking
    from .v2.util import DEFAULT_MODEL

    model_type = model_type or DEFAULT_MODEL
    _warn_on_cpu(device, _input_shapes([input_], key), tile_shape)
    lazy_loading = key is not None and input_.rstrip("/").lower().endswith((".zarr", ".n5"))
    image = load_image_data(input_, key=key, lazy_loading=lazy_loading)
    run_annotator_tracking(
        image,
        embedding_path=embedding_path,
        model_type=model_type,
        tile_shape=tile_shape,
        halo=halo,
        checkpoint_path=checkpoint_path,
        decoder_path=decoder_path,
        device=device,
        volumetric=volumetric,
    )


@annotator_group.command("pixel-classification")
@click.option(
    "--ndim", type=int, default=None,
    help="The number of spatial dimensions (2 or 3). If not given, auto-detected from the image shape."
)
@_model_options
def annotator_pixel_classification(
    input_, key, embedding_path, model_type, checkpoint_path, device, tile_shape, halo, ndim,
):
    """Interactively train and apply a pixel classifier.

    This tool is well suited to segment different tissue types or
    other areas.
    """
    _require_napari()
    from .util import load_image_data
    from .sam_annotator.pixel_classifier import pixel_classifier
    from .v2.util import DEFAULT_MODEL

    model_type = model_type or DEFAULT_MODEL
    _warn_on_cpu(device, _input_shapes([input_], key), tile_shape)
    image = load_image_data(input_, key=key)
    pixel_classifier(
        image,
        embedding_path=embedding_path,
        model_type=model_type,
        tile_shape=tile_shape,
        halo=halo,
        checkpoint_path=checkpoint_path,
        device=device,
        ndim=ndim,
    )


@annotator_group.command("object-classification")
@click.option(
    "-s", "--segmentation", "segmentation_result", default=None,
    help="Optional segmentation whose objects will be classified. If omitted, start from an empty segmentation."
)
@click.option(
    "-sk", "--segmentation_key", default=None, help=SEGMENTATION_KEY_HELP
)
@click.option(
    "--ndim", type=int, default=None,
    help="The number of spatial dimensions (2 or 3). If not given, auto-detected from the image shape."
)
@_model_options
def annotator_object_classification(
    input_, key, embedding_path, model_type, checkpoint_path, device, tile_shape, halo,
    segmentation_result, segmentation_key, ndim,
):
    """Interactively train and apply an object classifier.

    This tool enables classification of already segmented objects into
    different categories.
    """
    _require_napari()
    import numpy as np
    from .v2.util import DEFAULT_MODEL
    from .util import load_image_data, prepare_annotation_image
    from .sam_annotator.object_classifier import object_classifier

    model_type = model_type or DEFAULT_MODEL
    _warn_on_cpu(device, _input_shapes([input_], key), tile_shape)
    image = load_image_data(input_, key=key)
    if segmentation_result is None:
        # The classifier prepares the image in the same way, so the empty segmentation matches it.
        prepared, seg_ndim, _ = prepare_annotation_image(image, ndim=ndim)
        segmentation = np.zeros(prepared.shape[:seg_ndim], dtype="uint32")
    else:
        segmentation = load_image_data(segmentation_result, key=segmentation_key, is_segmentation=True)

    object_classifier(
        image,
        segmentation,
        embedding_path=embedding_path,
        model_type=model_type,
        tile_shape=tile_shape,
        halo=halo,
        checkpoint_path=checkpoint_path,
        device=device,
        ndim=ndim,
    )


@annotator_group.command("batch")
@click.option(
    "-i", "--input", "input_folder", required=True,
    help="The folder containing the image data: image files or container files (e.g. zarr, ome-zarr, n5)."
)
@click.option("-o", "--output", "output_folder", required=True, help="The folder where the results will be stored.")
@click.option(
    "--task", type=click.Choice(["segmentation", "tracking", "pixel-classification", "object-classification"]),
    default="segmentation", help="Which annotator to launch for the batch. Default 'segmentation'."
)
@click.option(
    "--ndim", type=int, default=None,
    help="The number of spatial dimensions (2 or 3). If not given, auto-detected from the image shape."
)
@click.option(
    "-p", "--pattern", default="*",
    help="Glob pattern to select images from the input folder, e.g. '*.tif'. "
    "By default all files and containers are loaded."
)
@click.option("-k", "--key", default=None, help=KEY_HELP)
@click.option(
    "--initial_segmentation_folder", default=None,
    help="A folder with initial segmentations to load (used by 'segmentation' and 'object-classification')."
)
@click.option(
    "--initial_segmentation_pattern", default="*", help="The glob pattern for '--initial_segmentation_folder'."
)
@click.option("--segmentation_key", default=None, help=SEGMENTATION_KEY_HELP)
@click.option(
    "-e", "--embedding_path", default=None,
    help="Folder for saving / loading the pre-computed image embeddings. Recommended to avoid recomputation."
)
@click.option(
    "-m", "--model_type", default=None,
    help="The Segment Anything model to use. By default the finetuned SAM2 model 'hvit_l_cells' is used."
)
@click.option("-c", "--checkpoint", "checkpoint_path", default=None, help="Checkpoint to load the model from.")
@click.option(
    "-d", "--device", default=None,
    help="The device for the predictor: 'cuda', 'cpu' or 'mps'. By default the best available is used."
)
@_tiling_options(CACHED_TILE_SHAPE_HELP, CACHED_OVERLAP_HELP)
@click.option(
    "--precompute_autoseg_state/--no_precompute_autoseg_state", default=None,
    help="Whether to compute the automatic segmentation state (the decoder predictions) together with the "
    "embeddings. This needs a model with a decoder. By default the segmentation task computes it for 2d images "
    "and the tracking task does not compute it."
)
@click.option(
    "--prefer_decoder/--no_prefer_decoder", default=True,
    help="Whether to use decoder based instance segmentation if the model has an additional decoder for that purpose."
)
@click.option(
    "--skip_segmented/--no_skip_segmented", default=True,
    help="Whether to skip images that were already segmented."
)
@click.option(
    "--precompute_all/--no_precompute_all", default=None,
    help="Whether to compute the embeddings of all images before the annotation starts. By default the tool does "
    "this if '--embedding_path' is given. Without it, the embeddings of an image are computed when the image is "
    "loaded."
)
def annotator_batch(
    input_folder, output_folder, task, ndim, pattern, key, initial_segmentation_folder, initial_segmentation_pattern,
    segmentation_key, embedding_path, model_type, checkpoint_path, device, tile_shape, halo,
    precompute_autoseg_state, prefer_decoder, skip_segmented, precompute_all,
):
    """Annotate multiples images within a folder.

    Choose the annotation tool via '--task'.
    The tools 'segmentation' 'tracking' 'pixel-classification', and 'object-classification'
    are supported.
    """
    _require_napari()
    import os

    from ._io import get_input_paths
    from .v2.util import DEFAULT_MODEL

    model_type = model_type or DEFAULT_MODEL
    images = get_input_paths(input_folder, pattern)
    _warn_on_cpu(device, _input_shapes(images, key), tile_shape)

    if task == "segmentation":
        from .sam_annotator.batch_annotator import image_folder_annotator
        image_folder_annotator(
            input_folder, output_folder, pattern=pattern, ndim=ndim, key=key,
            initial_segmentation_folder=initial_segmentation_folder,
            initial_segmentation_pattern=initial_segmentation_pattern, segmentation_key=segmentation_key,
            embedding_path=embedding_path, model_type=model_type,
            tile_shape=tile_shape, halo=halo,
            precompute_autoseg_state=precompute_autoseg_state,
            checkpoint_path=checkpoint_path, device=device,
            prefer_decoder=prefer_decoder, skip_segmented=skip_segmented, precompute_all=precompute_all,
        )
        return

    if len(images) == 0:
        raise click.UsageError(f"No images matched the pattern '{pattern}' in '{input_folder}'.")

    if task == "tracking":
        from .sam_annotator.annotator_tracking import batch_tracking_annotator
        batch_tracking_annotator(
            images, output_folder, model_type=model_type, embedding_path=embedding_path,
            tile_shape=tile_shape, halo=halo, checkpoint_path=checkpoint_path, device=device,
            precompute_autoseg_state=precompute_autoseg_state,
            skip_done=skip_segmented, precompute_all=precompute_all, key=key,
        )
        return

    # The classifiers take one embedding path per image. The names match the other tasks and the napari launcher.
    embedding_paths = None
    if embedding_path is not None:
        from .sam_annotator._batch import get_entry_name
        os.makedirs(embedding_path, exist_ok=True)
        embedding_paths = [os.path.join(embedding_path, get_entry_name(image) + ".zarr") for image in images]

    if task == "pixel-classification":
        from .sam_annotator.pixel_classifier import batch_pixel_classifier
        batch_pixel_classifier(
            images, output_folder, embedding_paths=embedding_paths, model_type=model_type,
            tile_shape=tile_shape, halo=halo, checkpoint_path=checkpoint_path, device=device, ndim=ndim,
            skip_done=skip_segmented, precompute_all=precompute_all, key=key,
        )
    else:  # object-classification
        from .sam_annotator.object_classifier import batch_object_classifier
        segmentations = None
        if initial_segmentation_folder is not None:
            segmentations = get_input_paths(initial_segmentation_folder, initial_segmentation_pattern)
        batch_object_classifier(
            images, segmentations, output_folder, embedding_paths=embedding_paths, model_type=model_type,
            tile_shape=tile_shape, halo=halo, checkpoint_path=checkpoint_path, device=device, ndim=ndim,
            skip_done=skip_segmented, precompute_all=precompute_all, key=key, segmentation_key=segmentation_key,
        )


def _parse_batch_size(value):
    """Parse the batch size: an integer, or 'auto' to select it independently on every device."""
    if value is None or str(value).lower() == "auto":
        return None
    try:
        return int(value)
    except ValueError:
        raise click.UsageError(f"Expected an integer or 'auto' for '--batch_size', got '{value}'.")


def _parse_devices(value):
    """Parse a comma-separated device list like 'cuda:0,cuda:1', or None for all visible devices."""
    if value is None:
        return None
    devices = [device.strip() for device in value.split(",") if device.strip()]
    return devices or None


def _convert_argval(value):
    """Best-effort conversion of a pass-through option value to int / float / str."""
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _parse_extra(tokens):
    """Parse pass-through postprocessing options, supporting both '--key value' and '--key=value'."""
    kwargs, i = {}, 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("-"):
            raise click.UsageError(f"Expected an option starting with '--', got '{token}'.")
        if "=" in token:
            name, value = token.lstrip("-").split("=", 1)
            i += 1
        elif i + 1 < len(tokens):
            name, value, i = token.lstrip("-"), tokens[i + 1], i + 2
        else:
            raise click.UsageError(f"Missing value for option '{token}'.")
        kwargs[name] = _convert_argval(value)
    return kwargs


def _resolve_output_paths(input_paths, output_path):
    """Resolve per-input output paths.

    A single input maps to a tif or an ome-zarr file, multiple inputs to a folder of tifs.
    """
    import os
    from ._io import check_output, check_unique_input_names, get_input_name, is_ome_zarr_path

    try:
        check_output(None, output_path)
    except ValueError as e:
        raise click.UsageError(str(e))

    if is_ome_zarr_path(output_path):
        if len(input_paths) != 1:
            raise click.UsageError(
                f"The ome-zarr output '{output_path}' is only supported for a single input, "
                f"but there are {len(input_paths)} inputs. Pass a folder to store a tif file per input."
            )
        output_dir = os.path.dirname(output_path.rstrip("/"))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        return [output_path]

    if len(input_paths) == 1:
        output_fpath = f"{os.path.splitext(output_path)[0]}.tif"
        output_dir = os.path.dirname(output_fpath)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        return [output_fpath]

    try:
        check_unique_input_names(input_paths)
    except ValueError as e:
        raise click.UsageError(str(e))
    root, ext = os.path.splitext(output_path)
    image_exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".h5", ".hdf5", ".zarr", ".n5")
    output_folder = root if ext.lower() in image_exts else output_path
    os.makedirs(output_folder, exist_ok=True)
    return [os.path.join(output_folder, f"{get_input_name(p)}.tif") for p in input_paths]


def _select_option(f):
    return click.option("--select", "select", multiple=True, metavar="AXIS=VALUE", help=SELECT_HELP)(f)


def _parse_select(select):
    """Parse the values of '--select'. The result is None without a selection."""
    from ._selection import parse_selection

    try:
        return parse_selection(select) or None
    except ValueError as e:
        raise click.UsageError(str(e))


def _get_input_ndim(path, key, ndim, selection=None):
    """Get the spatial dimensionality of an input. This does not load the data.

    An ome-zarr image gives it with its axes. For any other input the image rule of the segmentation gives it
    from the shape, so that a trailing RGB axis does not become the z axis.
    """
    import warnings

    from ._io import resolve_selection

    selection = resolve_selection(path, key, selection)
    if selection is not None:
        # load_input validates the override against the selected data, which can have fewer axes.
        return selection.ndim if ndim is None else ndim

    import numpy as np

    from ._io import get_image_shape
    from .util import prepare_annotation_image

    image = np.broadcast_to(np.zeros(1, dtype="uint8"), get_image_shape(path, key=key))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prepare_annotation_image(image, ndim=ndim)[1]


def _view_result(image_path, key, segmentation, decoder_prediction_path=None, selection=None):
    """Open a napari viewer that shows an image and a segmentation, so that you can inspect the result.

    If you pass a 'decoder_prediction_path', the viewer also shows the stored decoder predictions.
    Napari reads them lazily from disk.
    """
    import napari
    from .util import load_image_data

    is_explicit = selection is not None and selection.is_explicit
    image = load_image_data(image_path, key=key, selection=selection if is_explicit else None)
    viewer = napari.Viewer()
    viewer.add_image(image, name="image")
    if decoder_prediction_path is not None:
        from .visualization import add_decoder_predictions
        from .precompute_state import open_decoder_predictions
        add_decoder_predictions(viewer, open_decoder_predictions(decoder_prediction_path))
    viewer.add_labels(segmentation, name="segmentation")
    napari.run()


@inference_group.command(
    "segmentation", context_settings=dict(ignore_unknown_options=True, allow_extra_args=True),
)
@click.option(
    "-i", "--input", "input_path", required=True, multiple=True,
    help=f"The image data: {INPUTS_HELP}."
)
@click.option("-o", "--output", "output_path", required=True, help=OUTPUT_HELP)
@click.option("--label_name", default=None, help=LABEL_NAME_HELP)
@click.option("--overwrite", is_flag=True, default=False, help=OVERWRITE_HELP)
@click.option(
    "--decoder_prediction_path", default=None,
    help="Optional Zarr path to store the predictions of the segmentation decoder (engines 'ais' and 'apg'). "
    "A later run with the same input, model and tiling reads them and runs no model. "
    "The engine 'apg' also stores the image embeddings there. For multiple inputs use a folder."
)
@click.option(
    "--pattern", default=None, help=f"{PATTERN_HELP} Quote it so the shell does not expand it first."
)
@click.option("-k", "--key", default=None, help=KEY_HELP)
@_select_option
@click.option(
    "--mask", "mask_path", multiple=True,
    help="Optional foreground mask(s), one per input, as files or a folder together with '--mask_pattern'. "
    "The segmentation is zero outside of the mask, and the model does not run for tiles without mask foreground. "
    "The masks are paired with the inputs in order. The files of a folder are sorted by name. "
    "With '--select', an ome-zarr mask is loaded with the same selection. Any other mask must have the shape "
    "of the selected data."
)
@click.option("--mask_key", default=None, help="The key for opening the masks with elf.io.open_file.")
@click.option("--mask_pattern", default=None, help="Glob pattern to select the masks in a folder, e.g. '*.tif'.")
@click.option(
    "-m", "--model_type", default=None,
    help="The SAM2 model to use. Needs a registered decoder or a '--checkpoint'. Default: 'hvit_l_cells'."
)
@click.option(
    "-c", "--checkpoint", "checkpoint_path", default=None,
    help="Custom checkpoint for the SAM2 model and its decoder. The model size is read from it.",
)
@_tiling_options(
    "By default the tiling of the predictions at '--decoder_prediction_path' is reused, else images larger than "
    "768 pixels in-plane are tiled with the default tile shape.",
    "By default the overlap of the predictions at '--decoder_prediction_path' is reused, else the default "
    "overlap is used.",
    n_entries=(2, 3),
)
@click.option(
    "-n", "--ndim", type=int, default=None,
    help="The number of spatial dimensions. By default, the tool detects it from the image shape. "
    "It reads a trailing axis of size 3 as RGB channels."
)
@click.option(
    "--engine", default="ais", type=click.Choice(["amg", "ais", "apg"]),
    help="The segmentation engine: 'ais' post-processes the decoder prediction, 'amg' uses grid prompts "
         "and no decoder, 'apg' prompts the interactive branch with the decoder's candidates."
)
@click.option(
    "--mode", default="sparse", type=click.Choice(["sparse", "dense"]),
    help="The AIS post-processing mode: 'sparse' (flow, LM data) or 'dense' (multicut, EM data)."
)
@click.option(
    "-d", "--device", default=None,
    help="The device for the predictor: 'cuda', 'cpu' or 'mps'. By default the best available is used."
)
@click.option(
    "--batch_size", default="1",
    help="The number of tiles / slices per model call, or 'auto' to select it per device."
)
@click.option(
    "--devices", default=None,
    help="Comma-separated devices for inference, e.g. 'cuda:0,cuda:1'. By default all visible GPUs are used."
)
@click.option("--view", is_flag=True, default=False, help="Whether to open the results in napari after segmentation.")
@click.option(
    "--view_decoder_predictions", is_flag=True, default=False,
    help="Whether to also show the decoder predictions in napari. This flag also sets '--view'. "
    "It does not work with '--engine amg'."
)
@click.option("-v", "--verbose", is_flag=True, default=False, help="Whether to print verbose output.")
@click.pass_context
def inference_segmentation(
    ctx, input_path, output_path, label_name, overwrite, decoder_prediction_path, pattern, key, select, mask_path,
    mask_key, mask_pattern, model_type, checkpoint_path, tile_shape, halo, ndim, engine, mode, device, batch_size,
    devices, view, view_decoder_predictions, verbose,
):
    """Run automatic instance segmentation.

    Supports both 2D and 3D data with every engine.

    Additional postprocessing parameters (e.g. '--foreground_threshold' for sparse, '--beta' for dense
    or '--candidate_threshold' for apg) can be passed through to the segmentation and are forwarded
    to the segmenter.
    """
    import os
    import shutil

    from tqdm import tqdm

    from .v2.util import DEFAULT_MODEL
    from ._io import get_input_name, get_input_paths, load_output
    from .util import _get_mask_paths, make_temp_embedding_path

    if (view_decoder_predictions or decoder_prediction_path is not None) and engine == "amg":
        raise click.UsageError(
            "The engine 'amg' has no decoder, so it has no decoder predictions to store or show. "
            "Use '--engine ais' or '--engine apg'."
        )
    view = view or view_decoder_predictions
    if view:
        _require_napari()
    from .v2.automatic_segmentation import get_predictor_and_segmenter, automatic_instance_segmentation

    model_type = model_type or DEFAULT_MODEL
    batch_size = _parse_batch_size(batch_size)
    devices = _parse_devices(devices)
    generate_kwargs = _parse_extra(ctx.args)
    selection = _parse_select(select)

    input_paths = get_input_paths(list(input_path), pattern)
    if len(input_paths) == 0:
        raise click.UsageError(
            "'micro_sam' could not find any image data. If you passed a folder, provide '--pattern' and quote it "
            "so the shell does not expand it, e.g. --pattern '*.tif'."
        )

    try:
        mask_paths = _get_mask_paths(input_paths, list(mask_path), mask_pattern)
    except ValueError as e:
        raise click.UsageError(str(e))

    has_one_input = len(input_paths) == 1
    # Check the existing results before the model is loaded.
    outputs, stored, selections = _outputs_to_compute(
        input_paths, output_path, key, label_name, overwrite, selection=selection
    )
    if view:
        for i, output_fpath, name in stored:
            _view_result(
                input_paths[i], key, load_output(output_fpath, name, selections[i], ndim=ndim), selection=selections[i]
            )

    if outputs:
        shapes = _input_shapes([input_paths[i] for i, _, _ in outputs], key, selection)
        _warn_on_cpu(device or (devices[0] if devices else None), shapes, tile_shape)
    predictor, segmenter, segmenter_ndim = None, None, None
    for i, output_fpath, name in tqdm(outputs, desc="Run automatic segmentation"):
        path = input_paths[i]
        # Only APG builds a different segmenter per dimensionality.
        input_ndim = _get_input_ndim(path, key, ndim, selections[i]) if engine == "apg" else 2
        if segmenter is None or input_ndim != segmenter_ndim:
            # The tiling is only an initial guess: 'automatic_instance_segmentation' swaps in the tiling variant
            # that matches the image, rebuilding it from the already loaded model and decoder.
            try:
                predictor, segmenter = get_predictor_and_segmenter(
                    model_type=model_type, checkpoint=checkpoint_path, device=device,
                    segmentation_mode=engine, is_tiled=tile_shape is not None, ndim=input_ndim,
                )
            except ValueError as e:
                raise click.ClickException(str(e))
            segmenter_ndim = input_ndim

        prediction_fpath, temporary_path = decoder_prediction_path, None
        if prediction_fpath is not None and not has_one_input:
            pred_root, pred_ext = os.path.splitext(prediction_fpath)
            prediction_folder = pred_root if pred_ext.lower() in (".zarr", ".n5", ".h5", ".hdf5") else prediction_fpath
            os.makedirs(prediction_folder, exist_ok=True)
            prediction_fpath = os.path.join(prediction_folder, f"{get_input_name(path)}.zarr")
        elif prediction_fpath is None and view_decoder_predictions:
            prediction_fpath = temporary_path = make_temp_embedding_path()

        segmentation = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=path,
            output_path=output_fpath,
            model_type=model_type,
            checkpoint=checkpoint_path,
            key=key,
            ndim=ndim,
            tile_shape=tile_shape,
            halo=halo,
            mode=mode,
            device=device,
            batch_size=batch_size,
            devices=devices,
            verbose=verbose,
            label_name=name,
            overwrite=overwrite,
            decoder_prediction_path=prediction_fpath,
            mask_path=mask_paths[i],
            mask_key=mask_key,
            selection=selections[i],
            **generate_kwargs,
        )
        if view:
            _view_result(
                path, key, segmentation, prediction_fpath if view_decoder_predictions else None,
                selection=selections[i],
            )
        if temporary_path is not None:
            shutil.rmtree(temporary_path, ignore_errors=True)


@inference_group.command(
    "tracking", context_settings=dict(ignore_unknown_options=True, allow_extra_args=True),
)
@click.option(
    "-i", "--input", "input_path", required=True,
    help="The filepath to the timeseries data: an image file, a container file (e.g. hdf5, zarr, ome-zarr, n5), "
    "or a folder together with '--key' as a wildcard."
)
@click.option("-o", "--output", "output_path", required=True, help="The folder to store the tracking result (CTC).")
@click.option(
    "-k", "--key", default=None,
    help=f"{KEY_HELP} For a folder, a wildcard like '*.tif' loads its frames as a stack."
)
@click.option(
    "--select", "select", multiple=True, metavar="AXIS=VALUE",
    help=f"{SELECT_HELP} The selected data must be a 2d timeseries: select a range of time points, for example "
    "'t=0:50', and one channel and one plane of an image with several of them."
)
@click.option(
    "-m", "--model_type", default=None,
    help="The SAM2 model to use. Needs a registered decoder or a '--checkpoint'. Default: 'hvit_l_cells'."
)
@click.option(
    "-c", "--checkpoint", "checkpoint_path", default=None,
    help="Custom checkpoint for the SAM2 model and its decoder. The model size is read from it.",
)
@_tiling_options(
    "The frames are tiled one by one. By default frames larger than 768 pixels in-plane are tiled with the "
    "default tile shape.",
    "By default the default overlap is used whenever tiling is active.",
)
@click.option(
    "--mode", default="sparse", type=click.Choice(["sparse", "dense"]),
    help="The per-frame segmentation mode: 'sparse' (flow, LM data) or 'dense' (multicut, EM data)."
)
@click.option(
    "-d", "--device", default=None,
    help="The device for the predictor: 'cuda', 'cpu' or 'mps'. By default the best available is used."
)
@click.option("-v", "--verbose", is_flag=True, default=False, help="Whether to print verbose output.")
@click.pass_context
def inference_tracking(
    ctx, input_path, output_path, key, select, model_type, checkpoint_path, tile_shape, halo, mode, device, verbose,
):
    """Run automatic tracking for a timeseries.

    Additional postprocessing parameters for the per-frame segmentation (e.g. '--foreground_threshold'
    for sparse or '--beta' for dense) can be passed through and are forwarded.
    """
    from .v2.util import DEFAULT_MODEL
    from .v2.instance_segmentation import NoDecoderError
    from .v1.multi_dimensional_segmentation import _require_trackastra
    from .v2.automatic_segmentation import get_predictor_and_segmenter, automatic_tracking

    # Check before the model is downloaded and loaded.
    _require_trackastra()
    model_type = model_type or DEFAULT_MODEL
    generate_kwargs = _parse_extra(ctx.args)
    selection = _parse_select(select)
    if selection is not None:
        # Check the selection before the model is loaded.
        from ._io import resolve_selection
        try:
            selection = resolve_selection(input_path, key, selection)
        except ValueError as e:
            raise click.UsageError(str(e))

    _warn_on_cpu(device, _input_shapes([input_path], key, selection), tile_shape)
    try:
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=model_type, checkpoint=checkpoint_path, device=device,
            segmentation_mode="ais", is_tiled=tile_shape is not None,
        )
    except NoDecoderError as e:
        raise click.ClickException(str(e))
    automatic_tracking(
        predictor=predictor,
        segmenter=segmenter,
        input_path=input_path,
        output_path=output_path,
        key=key,
        tile_shape=tile_shape,
        halo=halo,
        mode=mode,
        device=device,
        verbose=verbose,
        selection=selection,
        **generate_kwargs,
    )


def _classifier_model_spec(rf_path):
    """Load the model spec stored alongside a trained classifier (empty dict for older / bare files)."""
    from joblib import load
    try:
        obj = load(rf_path)
    except Exception:
        return {}
    return obj.get("model_spec", {}) if isinstance(obj, dict) else {}


def _classifier_predictor(rf_path, model_type, checkpoint_path, tile_shape, halo, ndim, device, shapes):
    """Build the predictor, upsampler and classical features for classifier inference from the training config."""
    from .util import _get_sam_model
    from .upsampling import get_upsampler
    from .v2.util import tiling_is_turned_off

    spec = _classifier_model_spec(rf_path)
    model_type = model_type or spec.get("model_type")
    checkpoint_path = checkpoint_path or spec.get("custom_weights")
    if tile_shape is None and spec.get("tile_shape") is not None:
        tile_shape = tuple(spec["tile_shape"])
    # The overlap of the training run only applies when tiling is on.
    if halo is None and spec.get("halo") is not None and not tiling_is_turned_off(tile_shape):
        halo = tuple(spec["halo"])
    if model_type is None:
        from .v2.util import DEFAULT_MODEL
        model_type = DEFAULT_MODEL
    _warn_on_cpu(device, shapes, tile_shape)
    predictor_ndim = ndim if ndim is not None else spec.get("ndim") or 2

    predictor, _ = _get_sam_model(
        model_type=model_type, ndim=predictor_ndim, device=device,
        checkpoint_path=checkpoint_path, decoder_path=None, use_cli=True,
    )

    upsampler = get_upsampler(spec.get("upsampling") or "interpolation", device=device)

    return predictor, upsampler, spec.get("classical_features"), model_type, tile_shape, halo


@inference_group.command("semantic-segmentation")
@click.option(
    "-i", "--input", "input_path", required=True, multiple=True,
    help=f"The image data: {INPUTS_HELP}."
)
@click.option("-o", "--output", "output_path", required=True, help=OUTPUT_HELP)
@click.option(
    "-c", "--checkpoint", "checkpoint_path", required=True, type=click.Path(exists=True, dir_okay=False),
    help="The model that you finetuned for semantic segmentation: the 'best.pt' file of "
    "'micro_sam train --mode semantic'. The model size and the number of classes are read from it. "
    "The pretrained models do not support semantic segmentation."
)
@click.option("--label_name", default=None, help=LABEL_NAME_HELP)
@click.option("--overwrite", is_flag=True, default=False, help=OVERWRITE_HELP)
@click.option("--pattern", default=None, help=PATTERN_HELP)
@click.option("-k", "--key", default=None, help=KEY_HELP)
@_select_option
@_tiling_options(
    "By default 512,512, with 4 slices for a volume. The tile shape plus the overlap on both sides should be close "
    "to the '--patch_shape' of the training.",
    "By default 128,128, with 2 slices for a volume.",
    n_entries=(2, 3),
)
@click.option(
    "-n", "--ndim", type=int, default=None,
    help="The number of spatial dimensions. By default, the tool detects it from the image shape. "
    "It reads a trailing axis of size 3 as RGB channels."
)
@click.option(
    "-d", "--device", default=None,
    help="The device for the model: 'cuda', 'cpu' or 'mps'. By default the best available is used."
)
@click.option("-v", "--verbose", is_flag=True, default=False, help="Whether to print verbose output.")
def inference_semantic_segmentation(
    input_path, output_path, checkpoint_path, label_name, overwrite, pattern, key, select, tile_shape, halo, ndim,
    device, verbose,
):
    """Run semantic segmentation with a model that you finetuned for it.

    The result holds one class id per pixel. A model for a single class gives a foreground mask.

    \b
    Example:
      micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' \\
        --mode semantic --num_classes 3 --name my_model
      micro_sam inference semantic-segmentation -i image.tif -o classes.tif -c checkpoints/my_model/best.pt
    """
    from tqdm import tqdm

    from ._io import get_input_paths, is_ome_zarr_path, write_segmentation
    from ._provenance import image_reference, local_reference, make_step, timestamp
    from .util import load_input
    from .v2.semantic_segmentation import get_semantic_model, semantic_segmentation

    input_paths = get_input_paths(list(input_path), pattern)
    if len(input_paths) == 0:
        raise click.UsageError("'micro_sam' could not find any image data (quote '--pattern' for folders).")
    selection = _parse_select(select)
    outputs, _, selections = _outputs_to_compute(
        input_paths, output_path, key, label_name, overwrite, suffix="semantic_segmentation", selection=selection,
    )
    if not outputs:
        return

    _warn_on_cpu(device, _input_shapes([input_paths[i] for i, _, _ in outputs], key, selection), tile_shape)
    try:
        model = get_semantic_model(checkpoint_path=checkpoint_path, device=device)
    except ValueError as e:
        raise click.ClickException(str(e))

    for i, output_fpath, name in tqdm(outputs, desc="Run semantic segmentation"):
        started = timestamp()
        raw, input_ndim, is_rgb, resolved = load_input(input_paths[i], key, selections[i], ndim)
        segmentation = semantic_segmentation(
            model, raw, tile_shape=tile_shape, halo=halo, verbose=verbose, with_channels=is_rgb,
        )
        steps = None
        if is_ome_zarr_path(output_fpath):
            steps = [make_step(
                name="Semantic segmentation", category="Segmentation",
                entry_point="micro_sam inference semantic-segmentation",
                parameters=dict(
                    model_type=model.model_type, num_classes=model.out_channels, tile_shape=tile_shape, halo=halo,
                    ndim=input_ndim,
                ),
                inputs=[
                    image_reference(input_paths[i], key, output_fpath, selection=resolved),
                    local_reference(checkpoint_path, "model", with_checksum=True),
                ],
                started=started,
            )]
        write_segmentation(
            output_fpath, segmentation, label_name=name, overwrite=overwrite, provenance=steps, selection=resolved,
        )


def _classifier_common_options(f):
    """Options shared by the classifier inference commands."""
    options = [
        click.option(
            "-i", "--input", "input_path", required=True, multiple=True,
            help=f"The image data: {INPUTS_HELP}."
        ),
        click.option("-o", "--output", "output_path", required=True, help=OUTPUT_HELP),
        click.option("--label_name", default=None, help=LABEL_NAME_HELP),
        click.option("--overwrite", is_flag=True, default=False, help=OVERWRITE_HELP),
        click.option(
            "--classifier", "rf_path", required=True, help="The trained classifier (.joblib) to run prediction with."
        ),
        click.option("--pattern", default=None, help=PATTERN_HELP),
        click.option("-k", "--key", default=None, help=KEY_HELP),
        _select_option,
        click.option(
            "-m", "--model_type", default=None,
            help="The model to compute embeddings with. By default the model the classifier was trained with is used."
        ),
        click.option("-c", "--checkpoint", "checkpoint_path", default=None, help="Checkpoint to load the model from."),
        _tiling_options(
            "By default the tiling of the classifier training is used.",
            "By default the overlap of the classifier training is used.",
        ),
        click.option("-n", "--ndim", type=int, default=None, help="The number of spatial dimensions in the data."),
        click.option(
            "-d", "--device", default=None,
            help="The device for the predictor: 'cuda', 'cpu' or 'mps'. By default the best available is used."
        ),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _outputs_to_compute(
    input_paths, output_path, key, label_name, overwrite, suffix="segmentation", selection=None,
):
    """Get (input index, output path, label name) for the results to compute, and for the stored results.

    The third result is the resolved selection of each input, see `micro_sam._io.resolve_selection`.
    It is None for an input that is not an ome-zarr image. It is also None if it is not needed here,
    so that an input is not opened without a reason: without a selection and without an ome-zarr output.
    """
    from ._io import check_output, get_label_name, is_ome_zarr_path, resolve_selection, skip_existing_output

    outputs, stored, selections = [], [], []
    for i, (path, output_fpath) in enumerate(zip(input_paths, _resolve_output_paths(input_paths, output_path))):
        try:
            check_output(path, output_fpath)
            resolved = None
            if selection is not None or is_ome_zarr_path(output_fpath):
                resolved = resolve_selection(path, key, selection)
            name = get_label_name(path, key=key, label_name=label_name, suffix=suffix)
            is_stored = skip_existing_output(output_fpath, name, overwrite, resolved)
        except ValueError as e:
            raise click.UsageError(str(e))
        selections.append(resolved)
        (stored if is_stored else outputs).append((i, output_fpath, name))
    return outputs, stored, selections


def _classifier_provenance(
    output_path, started, name, category, entry_point, category_terms, rf_path, predictor, data_inputs, **parameters,
):
    """Get the provenance steps of a classifier result. Only an ome-zarr output stores them."""
    from ._io import is_ome_zarr_path
    from ._provenance import local_reference, make_step

    if not is_ome_zarr_path(output_path):
        return None
    model_inputs = [
        getattr(predictor, "_weights_reference", None), local_reference(rf_path, "classifier", with_checksum=True),
    ]
    return [make_step(
        name=name, category=category, entry_point=entry_point, parameters=parameters,
        inputs=[*data_inputs, *model_inputs], started=started, category_terms=category_terms,
    )]


@inference_group.command("pixel-classification")
@_classifier_common_options
def inference_pixel_classification(
    input_path, output_path, label_name, overwrite, rf_path, pattern, key, select, model_type, checkpoint_path,
    tile_shape, halo, ndim, device,
):
    """Apply a trained pixel classifier."""
    from ._io import get_input_paths, write_segmentation
    from ._provenance import IMAGE_ANALYSIS, IMAGE_SEGMENTATION, image_reference, timestamp
    from .pixel_classification import run_prediction_with_pixel_classifier

    input_paths = get_input_paths(list(input_path), pattern)
    if len(input_paths) == 0:
        raise click.UsageError("'micro_sam' could not find any image data (quote '--pattern' for folders).")
    selection = _parse_select(select)
    outputs, _, selections = _outputs_to_compute(
        input_paths, output_path, key, label_name, overwrite, suffix="pixel_classification", selection=selection,
    )
    if not outputs:
        return
    input_paths = [input_paths[i] for i, _, _ in outputs]
    selections = [selections[i] for i, _, _ in outputs]

    predictor, upsampler, classical_features, model_type, tile_shape, halo = _classifier_predictor(
        rf_path, model_type, checkpoint_path, tile_shape, halo, ndim, device,
        _input_shapes(input_paths, key, selection),
    )

    started = timestamp()
    predictions = run_prediction_with_pixel_classifier(
        images=input_paths, predictor=predictor, rf_path=rf_path, image_key=key, ndim=ndim, tile_shape=tile_shape,
        halo=halo, upsampler=upsampler, model_type=model_type, classical_features=classical_features,
        selection=selection,
    )
    for prediction, input_fpath, resolved, (_, output_fpath, name) in zip(
        predictions, input_paths, selections, outputs
    ):
        steps = _classifier_provenance(
            output_fpath, started, "Pixel classification", "Segmentation",
            "micro_sam inference pixel-classification", (IMAGE_ANALYSIS, IMAGE_SEGMENTATION), rf_path, predictor,
            [image_reference(input_fpath, key, output_fpath, selection=resolved)],
            model_type=model_type, tile_shape=tile_shape, halo=halo, ndim=ndim, classical_features=classical_features,
        )
        write_segmentation(
            output_fpath, prediction, label_name=name, overwrite=overwrite, provenance=steps, selection=resolved,
        )


@inference_group.command("object-classification")
@click.option(
    "-s", "--segmentation", "segmentation_path", required=True, multiple=True,
    help="The segmentation data, one per input image: image files, container files or folders, "
    "together with '--segmentation_pattern'."
)
@click.option("-sk", "--segmentation_key", default=None, help=SEGMENTATION_KEY_HELP)
@click.option(
    "--segmentation_pattern", default=None, help="Glob pattern to select segmentations in a folder, e.g. '*.tif'."
)
@_classifier_common_options
def inference_object_classification(
    input_path, output_path, label_name, overwrite, rf_path, pattern, key, select, model_type, checkpoint_path,
    tile_shape, halo, ndim, device, segmentation_path, segmentation_key, segmentation_pattern,
):
    """Apply a trained object classifier."""
    from ._io import get_input_paths, write_segmentation
    from ._provenance import IMAGE_ANALYSIS, SEGMENTATION_MAP, image_reference, timestamp
    from .object_classification import run_prediction_with_object_classifier

    input_paths = get_input_paths(list(input_path), pattern)
    segmentation_paths = get_input_paths(list(segmentation_path), segmentation_pattern)
    if len(input_paths) == 0:
        raise click.UsageError("'micro_sam' could not find any image data (quote '--pattern' for folders).")
    if len(input_paths) != len(segmentation_paths):
        raise click.UsageError(
            f"The number of images ({len(input_paths)}) and segmentations ({len(segmentation_paths)}) must match."
        )
    selection = _parse_select(select)
    outputs, _, selections = _outputs_to_compute(
        input_paths, output_path, key, label_name, overwrite, suffix="object_classification", selection=selection,
    )
    if not outputs:
        return
    input_paths = [input_paths[i] for i, _, _ in outputs]
    selections = [selections[i] for i, _, _ in outputs]
    segmentation_paths = [segmentation_paths[i] for i, _, _ in outputs]

    predictor, upsampler, classical_features, model_type, tile_shape, halo = _classifier_predictor(
        rf_path, model_type, checkpoint_path, tile_shape, halo, ndim, device,
        _input_shapes(input_paths, key, selection),
    )

    started = timestamp()
    predictions = run_prediction_with_object_classifier(
        images=input_paths, segmentations=segmentation_paths, predictor=predictor, rf_path=rf_path,
        image_key=key, segmentation_key=segmentation_key, ndim=ndim, tile_shape=tile_shape, halo=halo,
        upsampler=upsampler, model_type=model_type, classical_features=classical_features, selection=selection,
    )
    for prediction, input_fpath, segmentation_fpath, resolved, (_, output_fpath, name) in zip(
        predictions, input_paths, segmentation_paths, selections, outputs
    ):
        data_inputs = [
            image_reference(input_fpath, key, output_fpath, selection=resolved),
            image_reference(
                segmentation_fpath, segmentation_key, output_fpath, name="segmentation", type=SEGMENTATION_MAP,
                is_segmentation=True,
            ),
        ]
        steps = _classifier_provenance(
            output_fpath, started, "Object classification", "Classification",
            "micro_sam inference object-classification", (IMAGE_ANALYSIS,), rf_path, predictor, data_inputs,
            model_type=model_type, tile_shape=tile_shape, halo=halo, ndim=ndim, classical_features=classical_features,
        )
        write_segmentation(
            output_fpath, prediction, label_name=name, overwrite=overwrite, provenance=steps, selection=resolved,
        )


@cli.command("precompute-embeddings")
@click.option("-i", "--input", "input_path", required=True, help=f"The image data: {INPUTS_HELP}.")
@click.option("-e", "--embedding_path", required=True, help="The path where the embeddings will be saved.")
@click.option("--pattern", default=None, help="Glob pattern to select files in a folder, e.g. '*.tif'.")
@click.option("-k", "--key", default=None, help=KEY_HELP)
@_select_option
@click.option(
    "-m", "--model_type", default=None,
    help="The model to use: SAM1 ('vit_*'), SAM2 ('hvit_*') or a VFM (DINO / UNI) encoder. "
    "By default the model of the annotators, 'hvit_l_cells', is used."
)
@click.option("-c", "--checkpoint", "checkpoint_path", default=None, help="Checkpoint to load the SAM2 model from.")
@click.option(
    "-n", "--ndim", type=int, default=None,
    help="The number of spatial dimensions. By default, the tool detects it from the image shape. "
    "It reads a trailing axis of size 3 as RGB channels."
)
@click.option(
    "--precompute_autoseg_state",
    "precompute_autoseg_state", is_flag=True, default=False,
    help="Whether to also precompute the automatic-segmentation state in the embedding Zarr (SAM2 only)."
)
@click.option(
    "--prefer_decoder/--no_prefer_decoder", default=True,
    help="Whether to use the segmentation decoder for the automatic-segmentation state. "
    "Without the decoder, the tool computes only the embeddings."
)
@click.option(
    "--batch_size", default="auto",
    help="The number of tiles / slices per model call. By default it is selected per device."
)
@click.option(
    "--devices", default=None,
    help="Comma-separated devices for inference, e.g. 'cuda:0,cuda:1'. By default all visible GPUs are used."
)
@_tiling_options(CACHED_TILE_SHAPE_HELP, CACHED_OVERLAP_HELP)
@click.option(
    "--z_block", type=int, default=None,
    help="The number of slices that the segmentation decoder processes together for a volume. "
    "Only used with '--precompute_autoseg_state'. By default the decoder selects it."
)
@click.option(
    "--z_halo", type=int, default=None,
    help="The number of context slices on each side of a Z block of the segmentation decoder."
)
@click.option(
    "--slice_wise", is_flag=True, default=False,
    help="Whether to precompute one decoder prediction per slice for a 3D input. Use it for a time series."
)
def precompute_embeddings(
    input_path, embedding_path, pattern, key, select, model_type, checkpoint_path, ndim,
    precompute_autoseg_state, prefer_decoder, batch_size, devices, tile_shape, halo, z_block, z_halo, slice_wise,
):
    """Precompute image embeddings (and optionally the automatic-segmentation state)."""
    from ._io import get_input_paths
    from .precompute_state import precompute_state

    devices = _parse_devices(devices)
    selection = _parse_select(select)
    input_paths = [input_path] if pattern is None else get_input_paths(input_path, pattern)
    _warn_on_cpu(devices[0] if devices else None, _input_shapes(input_paths, key, selection), tile_shape)
    precompute_state(
        input_path, embedding_path, model_type=model_type, checkpoint_path=checkpoint_path,
        pattern=pattern, key=key, ndim=ndim,
        precompute_autoseg_state=precompute_autoseg_state,
        prefer_decoder=prefer_decoder,
        batch_size=_parse_batch_size(batch_size), devices=devices,
        tile_shape=tile_shape, halo=halo,
        z_block=z_block, z_halo=z_halo, slice_wise=slice_wise, selection=selection,
    )


TRAINING_MODE_HELP = (
    "What to train: 'interactive' (segmentation with points, boxes and masks), 'automatic' (the decoder for "
    "automatic instance segmentation, AIS and APG), 'joint' (both) or 'semantic' (semantic segmentation)."
)


def _resolve_training_data(
    images, image_key, labels, label_key, val_images, val_labels, val_image_key, val_label_key, val_fraction,
):
    """Resolve the training and validation data, and split off validation files if none are given."""
    from .v2.training.loaders import resolve_data_paths, split_train_val_files

    if len(val_images) != len(val_labels) or bool(val_images) != bool(val_labels):
        raise click.UsageError("Pass both '--val_images' and '--val_labels', or neither.")
    if not val_images:
        images, image_key = resolve_data_paths(list(images), image_key)
        labels, label_key = resolve_data_paths(list(labels), label_key, is_segmentation=True)
        if len(images) != len(labels):
            raise click.UsageError(f"There are {len(images)} images, but {len(labels)} label images.")
        try:
            images, labels, val_images, val_labels = split_train_val_files(images, labels, val_fraction)
        except ValueError as e:
            raise click.UsageError(str(e))
        print(f"Training on {len(images)} files and validating on {len(val_images)} files.")
        return (images, image_key, labels, label_key), (val_images, image_key, val_labels, label_key)
    val_image_key = image_key if val_image_key is None else val_image_key
    val_label_key = label_key if val_label_key is None else val_label_key
    return (
        (list(images), image_key, list(labels), label_key),
        (list(val_images), val_image_key, list(val_labels), val_label_key),
    )


@cli.command("train")
@click.option(
    "-i", "--images", multiple=True, required=True,
    help="The training images: image files, a folder (with a pattern in '--image_key') or container files. "
    "Repeat the option for several files or folders."
)
@click.option(
    "-l", "--labels", multiple=True, required=True,
    help="The training labels, in the same form and order as '--images'. Instance segmentations for "
    "'interactive', 'automatic' and 'joint' training, class ids for 'semantic' training. 0 is the background."
)
@click.option(
    "--image_key", default=None,
    help="The key of the images: e.g. 'raw' in a h5, zarr or n5 file, or a pattern like '*.tif' for a folder. "
    "Leave it out for image files and ome-zarr images, which then use their full resolution."
)
@click.option(
    "--label_key", default=None,
    help="The key of the labels: e.g. 'labels' in a h5, zarr or n5 file, the label group in an ome-zarr file, "
    "e.g. 'labels/cells', or a pattern for a folder."
)
@click.option("--val_images", multiple=True, help="The validation images, in the same form as '--images'.")
@click.option("--val_labels", multiple=True, help="The validation labels, in the same form as '--labels'.")
@click.option("--val_image_key", default=None, help="The key of the validation images. By default '--image_key'.")
@click.option("--val_label_key", default=None, help="The key of the validation labels. By default '--label_key'.")
@click.option(
    "--val_fraction", type=float, default=0.1,
    help="Without validation data, this fraction of the training files is used for validation instead."
)
@click.option(
    "--mode", type=click.Choice(["interactive", "automatic", "joint", "semantic"]), default="joint",
    help=TRAINING_MODE_HELP + " By default 'joint'."
)
@click.option(
    "-m", "--model_type", default=None,
    help="The model to start from: a micro-sam2 model, e.g. 'hvit_t_cells', or a SAM2 model, e.g. 'hvit_t'. "
    "By default 'hvit_l_cells'."
)
@click.option(
    "-c", "--checkpoint_path", default=None,
    help="A checkpoint to start from, for example the 'best.pt' of an earlier training. It can hold a decoder, "
    "or have its '_decoder' file next to it. The model size is read from it."
)
@click.option(
    "--patch_shape", default="512,512",
    help="The patch shape, comma-separated: 'y,x' for 2d images or the 2d slices of volumes, 'z,y,x' for 3d "
    "training on volumes. By default '512,512'."
)
@click.option(
    "--num_classes", type=int, default=None,
    help="The number of classes, the background included. Required for 'semantic' training."
)
@click.option("--n_epochs", type=int, default=100, help="The number of epochs to train. By default 100.")
@click.option(
    "--n_iterations", type=int, default=None, help="The number of iterations to train. Overrides '--n_epochs'."
)
@click.option("--batch_size", type=int, default=1, help="The batch size. By default 1.")
@click.option("--num_workers", type=int, default=4, help="The number of data loader workers. By default 4.")
@click.option(
    "--max_num_objects", type=int, default=10,
    help="The number of objects per patch that are prompted in each step of 'interactive' and 'joint' training."
)
@click.option("--lr", type=float, default=1e-5, help="The learning rate. By default 1e-5.")
@click.option("-s", "--save_root", default=None, help="The folder for the checkpoints and logs. By default the cwd.")
@click.option("--name", default=None, help="The name of the checkpoint folder. By default 'sam2_<mode>'.")
@click.option(
    "-d", "--device", default=None,
    help="The device to train on: 'cuda', 'cpu' or 'mps'. By default the best available device is used."
)
def train(
    images, labels, image_key, label_key, val_images, val_labels, val_image_key, val_label_key, val_fraction,
    mode, model_type, checkpoint_path, patch_shape, num_classes, n_epochs, n_iterations, batch_size,
    num_workers, max_num_objects, lr, save_root, name, device,
):
    """Train a micro-sam2 model on your own images and labels.

    \b
    Examples:
      # Interactive and automatic segmentation, on tif files in two folders
      micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint
    \b
      # Automatic segmentation, on 3d patches of volumes in h5 files
      micro_sam train -i train.h5 --image_key raw -l train.h5 --label_key labels \\
        --val_images val.h5 --val_labels val.h5 --mode automatic --patch_shape 8,512,512
    """
    import os
    from .v2.util import DEFAULT_MODEL
    from .v2.training.loaders import default_sam2_loader

    if mode == "semantic" and num_classes is None:
        raise click.UsageError("Pass '--num_classes' for 'semantic' training.")
    _warn_on_cpu(device)
    model_type = DEFAULT_MODEL if model_type is None else model_type
    name = f"sam2_{mode}" if name is None else name
    patch_shape = _parse_shape(patch_shape)
    if len(patch_shape) not in (2, 3):
        raise click.UsageError(f"Expected two or three entries for '--patch_shape', got '{patch_shape}'.")

    train_data, val_data = _resolve_training_data(
        images, image_key, labels, label_key, val_images, val_labels, val_image_key, val_label_key, val_fraction,
    )
    loader_kwargs = dict(patch_shape=patch_shape, mode=mode, num_classes=num_classes, num_workers=num_workers)
    train_loader = default_sam2_loader(*train_data, batch_size=batch_size, **loader_kwargs)
    val_loader = default_sam2_loader(*val_data, batch_size=1, is_train=False, **loader_kwargs)

    kwargs = dict(
        name=name, model_type=model_type, train_loader=train_loader, val_loader=val_loader, n_epochs=n_epochs,
        n_iterations=n_iterations, device=device, lr=lr, save_root=save_root,
    )
    if mode == "interactive":
        from .v2.training import train_sam2
        train_sam2(checkpoint_path=checkpoint_path, max_num_objects=max_num_objects, **kwargs)
    elif mode == "automatic":
        from .v2.training import train_automatic
        train_automatic(checkpoint_path=checkpoint_path, **kwargs)
    elif mode == "joint":
        from .v2.training import train_joint_sam2
        train_joint_sam2(checkpoint_path=checkpoint_path, max_num_objects=max_num_objects, **kwargs)
    else:
        from .v2.training import train_semantic
        train_semantic(checkpoint_path=checkpoint_path, num_classes=num_classes, **kwargs)
    print("The trained model is saved at", os.path.join(save_root or ".", "checkpoints", name, "best.pt"))


@cli.command("train-generalist")
@click.option("-i", "--input_path", required=True, help="Root of the generalist training data (dataset subfolders).")
@click.option("-m", "--model_type", default="hvit_t", help="SAM2 variant: hvit_t, hvit_s, hvit_l.")
@click.option("-s", "--save_root", default=None, help="Directory for checkpoints and logs. Default: current dir.")
@click.option("--name", default=None, help="Checkpoint/log folder name. Auto-generated if unset.")
@click.option("--dataset_choice", default="all", help="Data modality to train on: 'lm', 'em', 'hp' or 'all'.")
@click.option("--n_epochs", type=int, default=100, help="Number of training epochs.")
@click.option("--n_iterations", type=int, default=None, help="Fixed iteration budget (overrides --n_epochs).")
@click.option("--batch_size", type=int, default=1, help="Batch size per GPU for 3d groups.")
@click.option("--batch_size_2d", type=int, default=8, help="Batch size per GPU for 2d groups.")
@click.option("--z_slices", type=int, multiple=True, default=(8,), help="Z-slice counts for 3d groups.")
@click.option("-c", "--checkpoint_path", default=None, help="SAM2 checkpoint to start from; default downloaded.")
def train_generalist(
    input_path, model_type, save_root, name, dataset_choice, n_epochs, n_iterations,
    batch_size, batch_size_2d, z_slices, checkpoint_path,
):
    """Train a joint SAM2 + Hiera-U `micro-sam2` model on the generalist datasets."""
    import os

    import torch

    _warn_on_cpu(None)
    n_gpus = torch.cuda.device_count()
    if name is None:
        name = f"joint_sam2_{model_type}_{'multi' if n_gpus > 1 else 'single'}_gpu"

    # Joint interactive + automatic recipe from finetuning/v2/generalist/train_joint.py.
    kwargs = dict(
        name=name, model_type=model_type, input_path=input_path, save_root=save_root,
        dataset_choice=dataset_choice, n_epochs=n_epochs, n_iterations=n_iterations,
        batch_size=batch_size, batch_size_2d=batch_size_2d, z_slices=list(z_slices),
        n_workers=8, checkpoint_path=checkpoint_path, lr=1e-5, max_num_objects=5,
        prob_to_use_pt_input=1.0, prob_to_use_box_input=0.5, num_frames_to_correct=2,
        rand_frames_to_correct=True, prob_to_sample_from_gt=0.1, add_all_frames_to_correct_as_cond=True,
        num_correction_pt_per_frame=7, num_init_cond_frames=2, clip_grad_norm=None, largest_first=True,
        bidirectional=True, use_focal_loss=True, focal_weight=1.0, use_object_score_loss=True,
        average_over_frames=False,
    )

    if n_gpus > 1:
        if "RANK" not in os.environ:
            raise click.ClickException(
                f"This machine has {n_gpus} GPUs. Start the training on all GPUs with torchrun: "
                f"'torchrun --nproc_per_node={n_gpus} -m micro_sam._cli train-generalist ...'. "
                "To train on one GPU, set CUDA_VISIBLE_DEVICES to this GPU."
            )
        from .v2.training import train_joint_sam2_multi_gpu
        train_joint_sam2_multi_gpu(**kwargs)
    else:
        from .v2.training import train_joint_sam2
        train_joint_sam2(**kwargs)


@cli.command("info")
@click.option(
    "--download", multiple=True, metavar="MODEL",
    help="Download pretrained models by name (repeatable), e.g. '--download vit_b_lm --download hvit_t'. "
    "Use '--download all' to download every available model."
)
def info(download):
    """Display micro_sam and system information."""
    from .util import micro_sam_info
    micro_sam_info(download=list(download) if download else None)


@cli.group("v1")
def v1():
    """Legacy `micro-sam` v1 functionality."""


def _delegate_argv(ctx):
    """Rebuild an argv list from parsed click options, to forward to a legacy argparse ``main(argv)``.

    Value options are emitted only when given (so argparse supplies its own defaults), 'store_true'
    flags only when set, and multi-value options as a single flag followed by the values (matching
    argparse ``nargs``). Unknown pass-through tokens (e.g. the automatic-segmentation postprocessing
    parameters) are appended verbatim.
    """
    argv = []
    for param in ctx.command.params:
        if not isinstance(param, click.Option):
            continue
        value = ctx.params.get(param.name)
        long_opt = next((opt for opt in param.opts if opt.startswith("--")), param.opts[0])
        if param.is_flag:
            if value:
                argv.append(long_opt)
        elif value is None:
            continue
        elif param.multiple or param.nargs > 1:
            values = list(value)
            if values:
                argv.append(long_opt)
                argv.extend(str(v) for v in values)
        else:
            argv.extend([long_opt, str(value)])
    argv.extend(ctx.args)
    return argv


def _run_legacy(module, prog, ctx):
    """Forward the parsed options to a legacy v1 argparse ``main(argv)``, with a proper program name."""
    import sys
    argv = _delegate_argv(ctx)
    original_argv0 = sys.argv[0]
    sys.argv[0] = prog  # so argparse usage / error messages read 'micro_sam v1 <cmd>'.
    try:
        module.main(argv)
    finally:
        sys.argv[0] = original_argv0


@v1.command("train")
@click.option("--images", multiple=True, required=True, help="Filepath(s) to images or the image directory.")
@click.option("--labels", multiple=True, required=True, help="Filepath(s) to labels or the label directory.")
@click.option("--image_key", default=None, help="The key for accessing image data (pattern or elf.io.open_file key).")
@click.option("--label_key", default=None, help="The key for accessing label data (pattern or elf.io.open_file key).")
@click.option("--val_images", multiple=True, help="Filepath(s) to validation images or the directory.")
@click.option("--val_labels", multiple=True, help="Filepath(s) to validation labels or the directory.")
@click.option("--val_image_key", default=None, help="The key for accessing validation image data.")
@click.option("--val_label_key", default=None, help="The key for accessing validation label data.")
@click.option(
    "--configuration", default=None,
    help="The finetuning configuration. By default the best for the available hardware is used."
)
@click.option(
    "--segmentation_decoder", default=None,
    help="Whether to also train a segmentation decoder: 'instances', 'instances_only' or 'None'. Default 'instances'."
)
@click.option(
    "-d", "--device", default=None,
    help="The device for finetuning: 'cuda', 'cpu' or 'mps'. By default the best available is used."
)
@click.option("--patch_shape", multiple=True, type=int, help="The patch shape for training. Default '512 512'.")
@click.option("-m", "--model_type", default=None, help="The Segment Anything model to finetune.")
@click.option("--checkpoint_path", default=None, help="Checkpoint to load the SAM model from for finetuning.")
@click.option("-s", "--save_root", default=None, help="Directory to store trained models and logs. By default the cwd.")
@click.option("--trained_model_name", default=None, help="The trained model sub-folder name. Default 'sam_model'.")
@click.option("--output_path", default=None, help="The directory or filepath to export the trained model to.")
@click.option("--n_epochs", type=int, default=None, help="The number of epochs to train. Default 100.")
@click.option("--num_workers", type=int, default=None, help="The number of dataloader workers. Default 1.")
@click.option("--batch_size", type=int, default=None, help="The training batch size. Default 1.")
@click.option(
    "--preprocess", type=click.Choice(["normalize_minmax", "normalize_percentile"]), default=None,
    help="Optional input normalization. By default no normalization is applied."
)
@click.pass_context
def v1_train(ctx, **kwargs):
    """Finetune a SAM1 model on custom data."""
    from .v1.training import training
    _warn_on_cpu(kwargs["device"])
    _run_legacy(training, "micro_sam v1 train", ctx)


@v1.command("automatic_segmentation", context_settings=dict(ignore_unknown_options=True, allow_extra_args=True))
@click.option(
    "-i", "--input_path", multiple=True, required=True, help="The filepath(s) to the image data (also container files)."
)
@click.option(
    "-o", "--output_path", required=True,
    help="The filepath to store the results. For multiple inputs a folder; for a single image a tif file."
)
@click.option("-e", "--embedding_path", default=None, help="Optional path where the embeddings will be cached.")
@click.option("--pattern", default=None, help="Glob pattern to select files in a folder, e.g. '*'.")
@click.option("-k", "--key", default=None, help=KEY_HELP)
@click.option(
    "--mask_path", multiple=True,
    help="Optional foreground mask(s), one per input. The segmentation is zero outside of the mask.",
)
@click.option("--mask_key", default=None, help="The key for opening the masks.")
@click.option("--mask_pattern", default=None, help="Glob pattern to select masks in a folder, e.g. '*.tif'.")
@click.option("-m", "--model_type", default=None, help="The Segment Anything model to use.")
@click.option("-c", "--checkpoint", default=None, help="Checkpoint to load the SAM model from.")
@click.option("--tile_shape", nargs=2, type=int, help="The tile shape for tiled prediction, e.g. '384 384'.")
@click.option("--halo", nargs=2, type=int, help="The halo for tiled prediction, e.g. '64 64'.")
@click.option("-n", "--ndim", type=int, default=None, help="The number of spatial dimensions in the data.")
@click.option("--mode", default=None, help="The automatic segmentation mode: 'auto', 'amg', 'ais' or 'apg'.")
@click.option("--annotate", is_flag=True, default=False, help="Whether to continue annotation after segmentation.")
@click.option(
    "-d", "--device", default=None,
    help="The device for the predictor: 'cuda', 'cpu' or 'mps'. By default the best available is used."
)
@click.option("--batch_size", type=int, default=None, help="The batch size for computing embeddings over tiles / z.")
@click.option("--tracking", is_flag=True, default=False, help="Run automatic tracking instead of segmentation.")
@click.option("-v", "--verbose", is_flag=True, default=False, help="Whether to print verbose output.")
@click.pass_context
def v1_automatic_segmentation(ctx, **kwargs):
    """Run SAM1 automatic segmentation or tracking for 2D, 3D or timeseries data.

    Additional postprocessing parameters (e.g. '--pred_iou_thresh' for AMG or '--center_distance_threshold'
    for AIS / APG) can be passed through and are forwarded to the chosen segmentation mode.
    """
    from .v1 import automatic_segmentation
    _warn_on_cpu(kwargs["device"])
    _run_legacy(automatic_segmentation, "micro_sam v1 automatic_segmentation", ctx)


@v1.command("evaluate")
@click.option("--labels", multiple=True, required=True, help="Filepath(s) to ground-truth labels or the directory.")
@click.option("--predictions", multiple=True, required=True, help="Filepath(s) to predicted labels or the directory.")
@click.option("--label_key", default=None, help="The key for accessing label data (pattern or elf.io.open_file key).")
@click.option(
    "--prediction_key", default=None, help="The key for accessing prediction data (pattern or elf.io.open_file key)."
)
@click.option("-o", "--output_path", default=None, help="The filepath to store the evaluation results (a csv file).")
@click.option(
    "--threshold", multiple=True, type=float,
    help="Overlap threshold(s) for the segmentation accuracy. By default np.arange(0.5, 1., 0.05) is used."
)
@click.option("-v", "--verbose", is_flag=True, default=False, help="Whether to allow verbosity of evaluation.")
@click.pass_context
def v1_evaluate(ctx, **kwargs):
    """Evaluate instance segmentations against ground-truth with SAM1 tooling."""
    from .v1.evaluation import evaluation
    _run_legacy(evaluation, "micro_sam v1 evaluate", ctx)


@v1.command("benchmark_sam")
@click.option(
    "-i", "--input_folder", required=True, help="Directory where the microscopy datasets are and/or will be stored."
)
@click.option("-m", "--model_type", default=None, help="The segment anything model that will be used.")
@click.option("-c", "--checkpoint_path", default=None, help="Checkpoint to load the SAM model from.")
@click.option(
    "-d", "--dataset_choice", multiple=True,
    help="The dataset(s) to evaluate on. Multiple can be given. By default all datasets are evaluated."
)
@click.option("-o", "--output_folder", required=True, help="The path where the results will be stored as csv files.")
@click.option("--amg", is_flag=True, default=False, help="Whether to run automatic segmentation in AMG mode.")
@click.option(
    "--retain", multiple=True,
    help="Parts of the benchmark to retain: one or more of 'data', 'crops', 'automatic', 'interactive'."
)
@click.option(
    "--evaluate", type=click.Choice(["all", "automatic", "interactive"]), default=None,
    help="The methods to benchmark: 'all', 'automatic' or 'interactive'. Default 'all'."
)
@click.pass_context
def v1_benchmark_sam(ctx, **kwargs):
    """Benchmark Segment Anything models on microscopy datasets."""
    from .v1.evaluation import benchmark_datasets
    _warn_on_cpu(None)
    _run_legacy(benchmark_datasets, "micro_sam v1 benchmark_sam", ctx)


if __name__ == "__main__":
    cli()
