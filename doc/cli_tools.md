# Using the Command Line Interface (CLI)

`micro_sam` provides one command, `micro_sam`, with subcommands for annotation, automatic segmentation, embedding computation and training.
Run `micro_sam --help` for an overview, and add `--help` to any subcommand for its options, for example `micro_sam annotator segmentation --help`.

## Subcommands

The subcommands are:
- `micro_sam info`: Display `micro_sam` and system information. `micro_sam info --download <MODEL>` downloads a model in advance.
- `micro_sam annotator`: Start the [annotation tools](#annotation-tools).
    - `micro_sam annotator segmentation`: Interactive segmentation of a 2d or 3d image.
    - `micro_sam annotator tracking`: Interactive tracking of cells in a timeseries.
    - `micro_sam annotator batch`: Annotation of all images in a folder, for segmentation, tracking, or object or pixel classification (`--task`).
    - `micro_sam annotator object-classification`: Train and apply an object classifier interactively.
    - `micro_sam annotator pixel-classification`: Train and apply a pixel classifier interactively.
- `micro_sam inference`: Automatic prediction for one or many images.
    - `micro_sam inference segmentation`: Automatic instance segmentation. Select the method with `--engine`: `ais` (the default), `apg` or `amg`, see [the automatic segmentation methods](#apg).
    - `micro_sam inference semantic-segmentation`: Semantic segmentation with a model that you finetuned for it, see [training your own model](#training-your-own-model). It needs the checkpoint of your model (`-c`), because the pretrained models do not support semantic segmentation.
    - `micro_sam inference tracking`: Automatic tracking for a 2d timeseries.
    - `micro_sam inference object-classification` and `micro_sam inference pixel-classification`: Apply a trained classifier.
- `micro_sam precompute-embeddings`: Compute the image embeddings in advance and save them, so that the annotation tools can reuse them. With `--precompute_autoseg_state`, it also saves the predictions for the automatic segmentation in the annotation tools. Add `--slice_wise` for a timeseries. For a volume, the segmentation decoder processes `--z_block` slices together, with `--z_halo` context slices on each side. By default it uses 10 and 2, or fewer slices on a device with little free memory.
- `micro_sam train`: Train a model on your own data, see [training your own model](#training-your-own-model).
- `micro_sam train-generalist`: Train a generalist model on the collection of datasets we use for the μSAM2 models.
- `micro_sam v1`: The commands of the previous version for SAM1 models, for example `micro_sam v1 automatic_segmentation` and `micro_sam v1 evaluate`.

## Input data

The commands read these input data:
- Image files, for example tif or png.
- Container files: hdf5, zarr, OME-Zarr or n5. Use `-k` / `--key` to select the data in the file.
- Folders with image or container files. Use `--pattern` to select the files, for example `--pattern '*.ome.zarr'`. Without a pattern, `micro_sam inference` uses all files in the folder, but no zarr, OME-Zarr or n5 files, and `micro_sam annotator batch` uses these too. `micro_sam precompute-embeddings` always needs a pattern for a folder. `micro_sam inference tracking` has no `--pattern`: use `-k '*.tif'` to load the images in a folder as one timeseries.
- Remote OME-Zarr files, given as a URL that starts with `s3://`, `http://` or `https://`.
- Whole slide images: svs, ndpi or scn. Only RGB slides are supported. The commands use the full resolution. Use `-k` / `--key` to select a lower level of the image pyramid, for example `-k 1`. Level `0` is the full resolution.
    - `micro_sam inference segmentation` reads a slide tile by tile, so the image does not have to fit into memory. The segmentation is still held in memory. It needs at least 4 bytes per pixel. `--view` loads the selected level into memory.
    - All other commands, for example the annotation tools and `micro_sam precompute-embeddings`, load the selected level into memory. Select a lower level for a slide that is too large.

## Keys of container files

The key is optional for zarr, OME-Zarr and n5 files, but you always need it for hdf5 files:
- For an OME-Zarr file, the commands use the highest resolution of the image. For a segmentation input, for example `--segmentation_key`, they use the single label image in `labels/`, or the image if the file has no `labels/` group.
- For a zarr or n5 file, the commands use the single array in the file.
- If a file has more than one image or array, the command shows an error that lists them. Then give the key, for example `-k labels/nuclei`.

A key of an OME-Zarr file is one of:
- The path of an image, for example `-k 1` for a series, or `-k labels/nuclei` for a label image.
- The name of an image in the OME-Zarr metadata. The commands use the name if no path matches. The name must be unique in the file.
- The full path of an array, for example `-k 1/s2`.

## Select a part of an OME-Zarr image

The commands `micro_sam inference` and `micro_sam precompute-embeddings` can use a part of an OME-Zarr image. Use `--select <axis>=<value>` to select it. Give the option once per axis. The commands `micro_sam annotator` do not support `--select` yet.
- One index, for example `--select t=0`. The axis is removed.
- A range, for example `--select z=20:80`. The range does not include the stop. You can omit the start or the stop: `--select y=:2048`.
- A list of channels, for example `--select c=0,2`. A list is only valid for the channel axis.
- The scale level, for example `--select s=2`. It is the index of the scale level in the OME-Zarr metadata. The default is `s=0`, the highest resolution. Do not use it together with the full path of an array as key.

These rules apply to a selection:
- The axis names are the names in the OME-Zarr metadata, usually `t`, `c`, `z`, `y` and `x`. An axis without a selection is used in full.
- The indices are pixel coordinates at the selected scale level. A negative index counts from the end of the axis.
- The segmentation and classification commands need one time point and at most four channels: use `--select t=<index>` for an image with a time axis and `--select c=<index>` for an image with more channels. `micro_sam inference tracking` takes a range of time points, for example `--select t=0:50`, and needs one channel and one plane.
- A mask or segmentation input in an OME-Zarr file is loaded with the same selection, without the channel axis. Any other mask or segmentation input must have the shape of the selected data.
- The input must be an OME-Zarr image. For other data, crop the data before you give it to the command.

For example, this command segments a part of one time point and channel at the second scale level:
```bash
micro_sam inference segmentation -i image.ome.zarr -o image.ome.zarr --select s=1 --select t=0 --select c=1 --select z=20:80
```

## Remote OME-Zarr files

These rules apply to a remote OME-Zarr file:
- The data must be OME-Zarr. The commands do not read a remote zarr file without OME-Zarr metadata.
- The access is anonymous. The commands do not support credentials yet.
- The commands load the full array of the highest resolution. Use `--select` to load a lower resolution or a part of a large image, for example `--select s=5`. The commands `micro_sam annotator` do not support `--select`: give the lower resolution as key, for example `-k s5`.
- Remote data is read-only. Give a local path with `-o` / `--output`. The python functions `automatic_instance_segmentation` and `automatic_tracking` need an `output_path` for a remote input.
- An `s3://` URL uses the AWS endpoint. For another S3 server, use its `https://` URL, or set the environment variable `FSSPEC_S3_ENDPOINT_URL`.
- Install the optional packages `fsspec` and `aiohttp` for an `http(s)://` URL, and `fsspec` and `s3fs` for an `s3://` URL.
- The training does not support remote data.

These examples segment parts of a large electron microscopy volume of a Platynereis on a public S3 server. They only download the selected part:
```bash
# Segment the mitochondria in one slice, at the highest resolution.
micro_sam inference segmentation -i https://cba.buckets.embl.de/i2k-2020/platy-raw.ome.zarr -o platy_mito.ome.zarr \
    -m hvit_s_em_mito --tile_shape 384,384 --overlap 64,64 --view \
    --select s=0 --select z=5696 --select y=13200:14224 --select x=12320:13344

# Segment the nuclei in a small volume, at a lower resolution.
micro_sam inference segmentation -i https://cba.buckets.embl.de/i2k-2020/platy-raw.ome.zarr -o platy_nuclei.ome.zarr \
    -m hvit_s_em_nuclei --view \
    --select s=3 --select z=1418:1430 --select y=1458:1970 --select x=1348:1860
```

## Output files

The commands `micro_sam inference segmentation`, `semantic-segmentation`, `pixel-classification` and `object-classification` write these outputs with `-o` / `--output`:
- A tif file for a single input. A path without an extension also writes a tif file.
- An OME-Zarr file (`*.ome.zarr`) for a single input. The command writes the result as an OME-Zarr label image:
    - If the file is an OME-Zarr image, for example the input itself, the command writes the label image `labels/<name>`. The label image has the same scale levels, chunks and shards as the image.
    - If the file does not exist, the command creates it and writes the label image at its root.
    - Use `--label_name` to give the name. By default, the name is the name of the image for an OME-Zarr input, and the file name for other inputs, with a postfix for the command: `<name>_segmentation`, `<name>_semantic_segmentation`, `<name>_pixel_classification` or `<name>_object_classification`.
- A folder with a tif file for each input, if there are multiple inputs.

If a result exists already (the tif file, or the label image in the OME-Zarr file), the command skips this input and shows an info. Use `--overwrite` to replace the result. If the command was interrupted while it wrote to an OME-Zarr file, run it again to write the result. The command does not replace data that is not a label image, even with `--overwrite`.

## Results of a selected part

With `--select`, the commands write the result of the selected part:
- If the output is the input OME-Zarr image, the command writes the result to the selected part of the label image `labels/<name>`, at all scale levels. The rest of the label image stays as it is. You can thus run the command once per time point or region and collect the results in one label image. The label image has the time axis of the image.
- For a multichannel image, reusing or overlapping a stored region requires the same input channels in the same order. If the channels differ or an older result lacks channel information, use another `--label_name` to keep both results or `--overwrite` to replace the region.
- The label image records its stored parts. A result exists already only if a stored part contains the selection at the same scale level. A selection that partially overlaps a stored part replaces the overlap. The label image keeps a record of each untouched portion and its input channels.
- `micro_sam inference segmentation` keeps the label ids unique in the label image: the ids of a new part start after the highest stored id.
- A result for the full image replaces the label image and its stored parts.
- A new OME-Zarr file or a tif file stores only the result of the selected part. The label image in a new OME-Zarr file has the pixel size of the input and the translation of the selected part. Such a file holds the result of one selection: use another output path for another selection.

## Provenance metadata

An OME-Zarr label image also stores how the command made it. The commands write this metadata to the attributes of the label image, according to the [provenance zarr convention](https://github.com/BioImageTools/zarr-convention-provenance/blob/v0.2.0/README.md):
- `provenance:steps` holds one step for the command. With `--select`, it holds one step for each part that you added. The python function `automatic_instance_segmentation` writes the same step.
- `software` gives the `micro_sam` version and the function or command.
- `parameters` gives the model, the segmentation mode, the tiling and the parameters of the segmentation, with the default values.
- `inputs` gives the image, the foreground mask if you give one, the model, and the decoder or classifier. A model from the model registry has its download URL and checksum. A local file has only its file name, and a local model or classifier also has its checksum. A remote input has its URL. The metadata does not contain folder names.

A tif file does not store this metadata.

## Parameters of the automatic segmentation

The automatic segmentation uses the best post-processing parameters for the chosen model by default.
You can change a parameter by passing it to `micro_sam inference segmentation` as `--<PARAMETER_NAME> <VALUE>`, for example `--min_size 100` to remove objects with fewer than 100 pixels.
The defaults are listed by `micro_sam.v2.postprocessing.default_postprocessing` (AIS) and `micro_sam.v2.automatic_prompt_generation.default_prompt_generation` (APG).

AIS and APG run the model once for an image and then derive the segmentation from the predictions of the segmentation decoder.
Pass `--decoder_prediction_path predictions.zarr` to save these predictions. A later call for the same image, model and tiling reads them and does not compute them again, for example to test other post-processing parameters.

## Foreground masks

Pass `--mask mask.tif` to segment only inside of a foreground mask. The mask must have the shape of the image. The segmentation is zero outside of the mask, and an object that crosses the mask border is cut. The model does not run for tiles that have no mask foreground in the tile or its overlap. For several images, give one mask per image: a list of files, or a folder with `--mask_pattern`. The masks are paired with the images in order, and the files of a folder are sorted by name. Use `--mask_key` for masks in a container file. `micro_sam v1 automatic_segmentation` has the same options, with `--mask_path` instead of `--mask`.

## Large images and volumes

`micro_sam inference segmentation` processes a large image or volume in smaller parts, so that it needs less memory. For very large data with AIS:
- `--mode sparse` can split a very large object into several objects.
- `--mode dense` needs more memory than `sparse`.

## Examples

These examples show common commands:
```bash
# Automatic segmentation of all tif images in a folder (quote the pattern so that the shell does not expand it).
micro_sam inference segmentation -i images/ -o segmentations/ --pattern '*.tif'

# Automatic segmentation only inside of the foreground masks, one mask per image.
micro_sam inference segmentation -i images/ -o segmentations/ --pattern '*.tif' --mask masks/ --mask_pattern '*.tif'

# Automatic segmentation with APG and a smaller model.
micro_sam inference segmentation -i image.tif -o segmentation.tif -m hvit_s_cells --engine apg

# Automatic segmentation of all OME-Zarr images in a folder, without a key.
micro_sam inference segmentation -i images/ -o segmentations/ --pattern '*.ome.zarr'

# Automatic segmentation of an OME-Zarr image. The result is written to 'labels/<name>' of the same file.
micro_sam inference segmentation -i image.ome.zarr -o image.ome.zarr --label_name cells

# Semantic segmentation with your own finetuned model.
micro_sam inference semantic-segmentation -i images/ -o classes/ --pattern '*.tif' -c checkpoints/sam2_semantic/best.pt

# Automatic tracking of a timeseries, saved in the Cell Tracking Challenge format.
micro_sam inference tracking -i timeseries.tif -o tracking_result/

# Precompute the embeddings and start the annotator with them.
micro_sam precompute-embeddings -i image.tif -e embeddings.zarr -m hvit_t_cells
micro_sam annotator segmentation -i image.tif -e embeddings.zarr -m hvit_t_cells

# Train a model for interactive and automatic segmentation on your own data.
micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint
```
