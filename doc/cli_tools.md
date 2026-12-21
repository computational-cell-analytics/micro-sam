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

# Automatic tracking of a timeseries, saved in the Cell Tracking Challenge format.
micro_sam inference tracking -i timeseries.tif -o tracking_result/

# Precompute the embeddings and start the annotator with them.
micro_sam precompute-embeddings -i image.tif -e embeddings.zarr -m hvit_t_cells
micro_sam annotator segmentation -i image.tif -e embeddings.zarr -m hvit_t_cells

# Train a model for interactive and automatic segmentation on your own data.
micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint
```
