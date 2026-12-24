# Using the Command Line Interface (CLI)

`micro_sam` provides one command, `micro_sam`, with subcommands for annotation, automatic segmentation, embedding computation and training.
Run `micro_sam --help` for an overview, and add `--help` to any subcommand for its options, for example `micro_sam annotator segmentation --help`.

The subcommands are:
- `micro_sam info`: Display `micro_sam` and system information. `micro_sam info --download <MODEL>` downloads a model in advance.
- `micro_sam annotator`: Start the [annotation tools](#annotation-tools).
    - `micro_sam annotator segmentation`: Interactive segmentation of a 2d or 3d image.
    - `micro_sam annotator tracking`: Interactive tracking of cells in a timeseries.
    - `micro_sam annotator batch`: Annotation of all images in a folder, for segmentation, tracking, or object or pixel classification (`--task`).
    - `micro_sam annotator object-classification`: Train and apply an object classifier interactively.
    - `micro_sam annotator pixel-classification`: Train and apply a pixel classifier interactively.
- `micro_sam inference`: Automatic prediction for one or many images.
    - `micro_sam inference segmentation`: Automatic instance segmentation. Select the method with `--engine`: `ais` (the default), `apg` or `amg`, see [APG](#apg).
    - `micro_sam inference tracking`: Automatic tracking for a timeseries.
    - `micro_sam inference object-classification` and `micro_sam inference pixel-classification`: Apply a trained classifier.
- `micro_sam precompute-embeddings`: Compute the image embeddings in advance and save them, so that the annotation tools can reuse them. With `--precompute_autoseg_state`, it also saves the predictions for the automatic segmentation in the annotation tools. Add `--slice_wise` for a timeseries. For a volume, the segmentation decoder processes `--z_block` slices together, with `--z_halo` context slices on each side. By default it uses 10 and 2, or fewer slices on a GPU with little free memory.
- `micro_sam train`: Train a model on your own data, see [training your own model](#training-your-own-model).
- `micro_sam train-generalist`: Train a generalist model on the collection of datasets we use for the `micro-sam2` models.
- `micro_sam v1`: The commands of the previous version for SAM1 models, for example `micro_sam v1 automatic_segmentation` and `micro_sam v1 evaluate`.

The commands read these input data:
- Image files, for example tif or png.
- Container files: hdf5, zarr, OME-Zarr or n5. Use `-k` / `--key` to select the data in the file.
- Folders with image or container files. Use `--pattern` to select the files, for example `--pattern '*.ome.zarr'`. Without a pattern, the commands use all image files in the folder, but no container files.
- Remote OME-Zarr files, given as a URL that starts with `s3://`, `http://` or `https://`.

The key is optional for zarr, OME-Zarr and n5 files:
- For an OME-Zarr file, the commands use the highest resolution of the image. For a segmentation input, for example `--segmentation_key`, they use the single label image in `labels/`, or the image if the file has no `labels/` group.
- For a zarr or n5 file, the commands use the single array in the file.
- If a file has more than one image or array, the command shows an error that lists them. Then give the key, for example `-k labels/nuclei`.

These rules apply to a remote OME-Zarr file:
- The data must be OME-Zarr. The commands do not read a remote zarr file without OME-Zarr metadata.
- The access is anonymous. The commands do not support credentials yet.
- The commands load the full array. Use `-k` / `--key` to select a lower resolution of a large image, for example `-k s5`.
- Remote data is read-only. Give a local path with `-o` / `--output`. The python functions `automatic_instance_segmentation` and `automatic_tracking` need an `output_path` for a remote input.
- An `s3://` URL uses the AWS endpoint. For another S3 server, use its `https://` URL, or set the environment variable `FSSPEC_S3_ENDPOINT_URL`.
- Install the optional packages `fsspec` and `aiohttp` for an `http(s)://` URL, and `fsspec` and `s3fs` for an `s3://` URL.
- The training does not support remote data.

The commands `micro_sam inference segmentation`, `pixel-classification` and `object-classification` write these outputs with `-o` / `--output`:
- A tif file for a single input. A path without an extension also writes a tif file.
- An OME-Zarr file (`*.ome.zarr`) for a single input. The command writes the result as an OME-Zarr label image:
    - If the file is an OME-Zarr image, for example the input itself, the command writes the label image `labels/<name>`. The label image has the same scale levels, chunks and shards as the image.
    - If the file does not exist, the command creates it and writes the label image at its root.
    - Use `--label_name` to give the name. By default, the name is the name of the image for an OME-Zarr input, and the file name for other inputs, with a postfix for the command: `<name>_segmentation`, `<name>_pixel_classification` or `<name>_object_classification`.
- A folder with a tif file for each input, if there are multiple inputs.

If a result exists already (the tif file, or the label image in the OME-Zarr file), the command skips this input and shows an info. Use `--overwrite` to replace the result. The command always replaces the incomplete label image of a write that failed.

An OME-Zarr label image also stores how the command made it. The commands write this metadata to the attributes of the label image, according to the [provenance zarr convention](https://github.com/BioImageTools/zarr-convention-provenance/blob/v0.2.0/README.md):
- `provenance:steps` holds one step for the command. The python function `automatic_instance_segmentation` writes the same step.
- `software` gives the `micro_sam` version and the function or command.
- `parameters` gives the model, the segmentation mode, the tiling and the parameters of the segmentation, with the default values.
- `inputs` gives the image, the foreground mask if you give one, the model, and the decoder or classifier. A model from the model registry has its download URL and checksum. A local file has only its file name, and a local model or classifier also has its checksum. A remote input has its URL. The metadata does not contain folder names.

A tif file does not store this metadata.

The automatic segmentation uses the best post-processing parameters for the chosen model by default.
You can change a parameter by passing it to `micro_sam inference segmentation` as `--<PARAMETER_NAME> <VALUE>`, for example `--min_size 100` to remove smaller objects.
The defaults are listed by `micro_sam.v2.postprocessing.default_postprocessing` (AIS) and `micro_sam.v2.automatic_prompt_generation.default_prompt_generation` (APG).

AIS and APG run the model once for an image and then derive the segmentation from the predictions of the segmentation decoder.
Pass `--decoder_prediction_path predictions.zarr` to save these predictions. A later call for the same image, model and tiling reads them and does not run the model again, for example to test other post-processing parameters.

Pass `--mask mask.tif` to segment only inside of a foreground mask. The mask must have the shape of the image. The segmentation is zero outside of the mask, and an object that crosses the mask border is cut. The model does not run for tiles that have no mask foreground in the tile or its overlap. For several images, give one mask per image: a list of files, or a folder with `--mask_pattern`. The masks are paired with the images in order, and the files of a folder are sorted by name. Use `--mask_key` for masks in a container file. `micro_sam v1 automatic_segmentation` has the same options, with `--mask_path` instead of `--mask`.

For a volume or a tiled image, the predictions are kept on disk and not in memory. AIS post-processes a large prediction block by block:
- `sparse` can split an object that is larger than the overlap of the blocks. By default, the overlap is 128 pixels in-plane and 16 slices.
- `dense` needs the memory for one full plane per worker, and it solves the multicut for the full image in memory.

Some examples:
```bash
# Automatic segmentation of all tif images in a folder (quote the pattern so that the shell does not expand it).
micro_sam inference segmentation -i images/ -o segmentations/ --pattern '*.tif'

# Automatic segmentation only inside of the foreground masks, one mask per image.
micro_sam inference segmentation -i images/ -o segmentations/ --pattern '*.tif' --mask masks/ --mask_pattern '*.tif'

# Automatic segmentation with APG and a larger model.
micro_sam inference segmentation -i image.tif -o segmentation.tif -m hvit_s_cells --engine apg

# Automatic segmentation of all OME-Zarr images in a folder, without a key.
micro_sam inference segmentation -i images/ -o segmentations/ --pattern '*.ome.zarr'

# Automatic segmentation of an OME-Zarr image. The result is written to 'labels/<name>' of the same file.
micro_sam inference segmentation -i image.ome.zarr -o image.ome.zarr --label_name cells

# Automatic tracking of a timeseries, saved in the Cell Tracking Challenge format.
micro_sam inference tracking -i timeseries.tif -o tracking_result/

# Precompute the embeddings and start the annotator with them.
micro_sam precompute-embeddings -i image.tif -e embeddings.zarr -m hvit_t_cells
micro_sam annotator segmentation -i image.tif -e embeddings.zarr -m hvit_t_cells

# Train a model for interactive and automatic segmentation on your own data.
micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint
```
