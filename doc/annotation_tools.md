# Annotation Tools

`micro_sam` provides applications for fast interactive 2d and 3d segmentation, tracking, and object and pixel classification.
The examples show interactive cell segmentation in phase-contrast microscopy (left), interactive segmentation
of mitochondria in volume EM (middle) and interactive tracking of cells (right).

<img src="gifs/annotator_2d.gif" alt="Interactive cell segmentation" width="256">
<img src="gifs/annotator_3d.gif" alt="Interactive segmentation of a mitochondrion in volume EM" width="256">
<img src="gifs/annotator_tracking.gif" alt="Interactive tracking of cells" width="256">

## Start the tools

You can start the annotation tools from the napari plugin menu (`Plugins -> Segment Anything for Microscopy 2`), from the command line or from python scripts.
The tools are a napari plugin. If you are new to napari, read the [napari quick start](https://napari.org/stable/getting_started/quick_start.html) first.
The tools mainly use three types of napari layers: the [points layer](https://napari.org/stable/howtos/layers/points.html) and the [shapes layer](https://napari.org/stable/howtos/layers/shapes.html) for prompts, and the [labels layer](https://napari.org/stable/howtos/layers/labels.html) for segmentations and annotations. The tracking annotator also shows the committed tracks in a [tracks layer](https://napari.org/stable/howtos/layers/tracks.html).

## Tools in the plugin menu

The plugin menu contains the following tools:
- [Segmentation Annotator](#segmentation-annotator): interactive and automatic segmentation of 2d images and 3d volumes.
- [Tracking Annotator](#tracking-annotator): interactive and automatic tracking of cells in a timeseries.
- [Object Classifier](#object-classifier): classification of segmented objects.
- [Pixel Classifier](#pixel-classifier): semantic segmentation by classifying every pixel.
- [Batch Annotator](#batch-annotator): interactive annotation of the images in a folder or of several image layers, with one of the tools above.

The plugin menu also contains `Settings`, where you can change the cache directory for the models, the sample data and temporary embeddings. The change applies until you close napari. To change the directory permanently, set the environment variable `MICROSAM_CACHEDIR`. You can open sample data from `File -> Open Sample -> Segment Anything for Microscopy 2`.

You can find additional information on the annotation tools [in the FAQ section](#usage-questions).

HINT: Before you start napari or use the command line, activate the environment where you installed `micro_sam`. For the conda installation:

```bash
micromamba activate <ENVIRONMENT_NAME>
napari
```

If you installed `micro_sam` with another tool, see [from pip](#from-pip).

## Image embeddings

All tools need the image embeddings, which you compute with `Compute Embeddings` after selecting the image and the model. Tiling (in `Embedding Settings`) is the most important setting for large images. It is on by default for images that are larger than 768 pixels, see [this FAQ entry](#3-i-have-high-resolution-microscopy-images-micro_sam-does-not-seem-to-work).
After you compute the embeddings, `Show Features` (in `Embedding Settings`) shows the embeddings as an RGB image of their first three principal components, in the `features` layer. Regions with a similar color have similar embeddings. Select `Sharp` next to the button for sharper boundaries, with [AnyUp](https://github.com/wimmerth/anyup) (see [optional packages](#optional-packages)).
Keep the image layer at the bottom of the napari layer list, so that the prompts, annotations and segmentations are shown on top of it.

## Hardware for the annotation tools

The segmentation and tracking tools work best with a GPU or on a Mac with an M-series chip. On a CPU, interactive 2d segmentation is fast once the embeddings are computed, but 3d segmentation and automatic tracking take very long. The classifiers also work on a CPU. Select a smaller `Model Size` to compute the embeddings faster.

## Video tutorials

These videos show the previous version (based on SAM1), but the overall workflow is still the same: compute the embeddings, add prompts, segment the object, correct it and commit it. Only the user interface looks different in the current version: [2d annotator](https://www.youtube.com/watch?v=9xjJBg_Bfuc&list=PLwYZXQJ3f36GQPpKCrSbHjGiH39X4XjSO&index=2), [3d annotator](https://www.youtube.com/watch?v=nqpyNQSyu74&list=PLwYZXQJ3f36GQPpKCrSbHjGiH39X4XjSO&index=3) and [tracking annotator](https://www.youtube.com/watch?v=1gg8OPHqOyc&list=PLwYZXQJ3f36GQPpKCrSbHjGiH39X4XjSO&index=4). New videos for the current version are coming soon.


## Segmentation Annotator

### Start the segmentation annotator

Use the segmentation annotator for 2d images and 3d volumes. You can start it in three ways:
- Start `napari` and click `Segmentation Annotator` in the plugin menu.
- Run `$ micro_sam annotator segmentation -i <IMAGE>` in the command line.
- Call `micro_sam.sam_annotator.annotator` in a python script. See [examples/annotator_2d.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/annotator_2d.py) and [examples/annotator_3d.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/annotator_3d.py) for details.

The tool detects if the image is 2d, 2d with color channels, or 3d. You can change this in the embedding menu if the detection is wrong, for example for a 3d array that is a 2d image with channels.

### Layers of the segmentation annotator

The tool uses the following napari layers:
- `prompts`: shape layer for box and scribble prompts. A rectangle, ellipse or polygon marks the object, like a box. A path or line (`Add path`, `Add polylines` or `Add lines` in the layer controls) is a scribble, which can be positive (on the object) or negative (outside of it).
- `point_prompts`: point layer for point prompts. Positive prompts (green points) mark the object you want to segment, negative prompts (red points) mark the outside of the object.
- `current_object`: label layer for the current object or objects.
- `auto_segmentation`: label layer with the results of the automatic segmentation.
- `committed_objects`: label layer with the committed objects. This is your result.

The tool removes prompts that lie completely outside of the image when you run the segmentation.

### Menus of the segmentation annotator

The tool has the following menus:
- The embedding menu. Select the image and the model, and compute the image embeddings with `Compute Embeddings`. The `Embedding Settings` contain the settings to save the embeddings to a file and to load them from it. They also contain the settings for the tiles of large images, for custom model weights and for the device, and `Show Features`.
    - With tiling, an object that crosses a tile border is continued in the next tile, so the border does not cut it.
    - With `Cache Automatic Segmentation State` (on by default), the model predictions for the automatic segmentation are saved with the embeddings. For a 2d image, they are computed together with the embeddings. If the embeddings are loaded from a file without these predictions, they are computed in the first run of the automatic segmentation.
- The menu for interactive segmentation. `Segment Object` (or `S`) segments the object from the current prompts and shows it in `current_object`. Press `T` (or use the `Prompt` dropdown) to switch the current point or scribble between positive and negative. The next prompts keep this label until you switch it again.
    - With `Batched`, several objects are segmented at once: one object per box or per positive point. A negative point corrects only the objects near to it. `Batched` is not available with scribble prompts.
    - For 3d data, `Apply to Volume` extends the segmentation of the current object through the whole volume. Otherwise only the current slice is segmented. By default, the segmentation of the volume stops after 2 empty slices. You can change this, or select a range of slices, in the `Volume Propagation Settings`.
    - A slice in which a single negative point is the only prompt has a special meaning for `Apply to Volume`. Above or below all slices with other prompts, the point ends the object, and its slice stays empty. If the object continues there and you want to correct its mask, add a positive point in the same slice. Between slices with other prompts, the point corrects the object. With `Batched`, the tool ignores such a point between these slices.
- The menu for automatic segmentation. `Automatic Segmentation` segments all objects and shows them in `auto_segmentation`. It uses AIS, the segmentation with the decoder (see [the automatic segmentation methods](#apg)). The `Mode` selects the post-processing: `sparse` or `dense`. Use `sparse` for cells and nuclei in light microscopy and `dense` for neurites in electron microscopy. The μSAM2 models for mitochondria and nuclei in electron microscopy only have `sparse`. Automatic segmentation needs a model with a decoder, for example one of the μSAM2 models. The other automatic segmentation methods, AMG and APG, are available in the [CLI](#using-the-command-line-interface-cli) and in python.
    - The `Advanced Settings` are post-processing parameters. The model predictions are computed only once, so changing them and running again is fast. For 3d data, the first run for the volume and the first run for each slice compute the predictions.
    - For 3d data, `Apply to Volume` segments the whole volume. Otherwise only the current slice is segmented.
- The menu for committing the segmentation. `Commit` (or `C`) transfers the result of the selected layer (`current_object` or `auto_segmentation`) to `committed_objects`. The layer of the last segmentation is selected automatically, but you can change it. By default, objects that are already committed are not overwritten, see `preserve_mode`.
- The menu for clearing the annotations. `Clear Annotations` (or `Shift + C`) clears the current prompts and the current segmentation. For 3d data, only the current slice is cleared, unless `Apply to Volume` is selected.

### Combine prompts and methods

You can combine point, box and scribble prompts.
You can also combine automatic and interactive segmentation. Commit the result of `Automatic Segmentation`. Then segment the missing objects interactively and commit them.

## Tracking Annotator

### Start the tracking annotator

Use the tracking annotator for 2d and 3d timeseries. You can start it in three ways:
- Start `napari` and click `Tracking Annotator` in the plugin menu.
- Run `$ micro_sam annotator tracking -i <TIMESERIES>` in the command line.
- Call `micro_sam.sam_annotator.annotator_tracking` in a python script. See [examples/annotator_tracking.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/annotator_tracking.py) for details.

### Menus of the tracking annotator

Most elements are the same as in the [segmentation annotator](#segmentation-annotator). These elements are different:
- The tracking settings: `Track State` marks that the object divides in the current frame, and `Track ID` selects the track that you annotate.
- The menu for interactive tracking: `Track Object` (or `S`) segments the object in the current frame. With `Apply to All Frames`, the tool tracks the object from the first frame with a prompt to the end of the timeseries. A single negative point in a later frame ends the track before this frame.
- The menu for automatic tracking: With `Track Timeseries`, `Automatic Tracking` segments each frame and links the objects across frames with [trackastra](https://github.com/weigertlab/trackastra) (the `general_2d` model for 2d timeseries and the `ctc` model for 3d timeseries). Keep the segmentation `Mode` at `sparse` for cells. Automatic tracking takes long without a GPU. With `All Frames` and without `Track Timeseries`, the tool segments each frame on its own and does not link the objects across frames. Without both, it segments only the current frame. Automatic tracking only works before the first commit.
- `Commit` stores the tracks in `committed_objects` and shows them in the `tracks` layer. `Export` saves the tracking results in the Cell Tracking Challenge (CTC), GEFF or TrackMate XML format.

### Track a cell that divides

You can use point, box or scribble prompts to track a cell that divides. The annotator shows a point or a box that marks a division in magenta.
1. Track the mother cell as usual, with `Apply to All Frames`. In the last frame before the division, place a prompt on it, set `Track State` to `division` and run `Track Object` again with `Apply to All Frames`.
2. Go to the first frame after the division and place a prompt on one of the daughter cells. The tool has already set `Track State` back to `track`. Set `Track ID` to a new id (for example from 1 to 2), and track the daughter cell until its next division or the end of the timeseries.
3. Go back to the first frame after the division, place a prompt on the other daughter cell, set `Track ID` to the next new id (for example 3), and track it in the same way.
4. Commit the mother cell and its daughters with `Commit`. Then you can track the next cell.

The tracking annotator supports 2d timeseries (T, Y, X) and 3d timeseries (T, Z, Y, X). Tiling is not available for 3d timeseries.

## Object Classifier

The object classifier classifies segmented objects into the classes you choose. You can start it in three ways:
- Start `napari` and click `Object Classifier` in the plugin menu.
- Run `$ micro_sam annotator object-classification -i <IMAGE> -s <SEGMENTATION>` in the command line.
- Call `micro_sam.sam_annotator.object_classifier.object_classifier` in a python script. See [examples/object_classifier.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/object_classifier.py) for details.

Load an image and a segmentation (for example from the segmentation annotator), select the segmentation layer in the `Segmentation` dropdown, and compute the image embeddings as in the other tools.
Then mark some objects of each class in the `annotations` layer with the paint brush: one brush stroke or dot per object is enough. You can add classes with `Add Class`, and switch to the previous or next class with `Alt + Left` and `Alt + Right`. `Shift + S` shows or hides the segmentation, `Alt + A` the annotations and `Alt + P` the prediction.
`Train and Predict` (or `Shift + T`) trains a random forest classifier on the marked objects and applies it to all objects. The features are the size and the image embeddings of each object. The `prediction` layer shows the result.
You can export the trained classifier in the `Classification Settings` and apply it to other images with `micro_sam inference object-classification`.
To apply an exported classifier in the tool, select it in `Classification Settings` and click `Load Classifier`. The tool predicts on the current image. If the classifier was trained with another model, compute the embeddings again first and then click `Predict`. The train button then shows `Predict` (or `Shift + T`) and only predicts with the classifier. The button also shows `Predict` after you open another image or clear the annotations while a classifier exists. It changes back to `Train and Predict` when you paint an annotation.

The classifiers can use other models than the segmentation and tracking tools. The `Model` dropdown offers the SAM2 models for `Natural Images` and the μSAM2 models for `Microscopy`, `Mitochondria (EM)` and `Nuclei (EM)`. With `Advanced Models` in the `Embedding Settings`, you can also select SAM1, SAM3, the μSAM (SAM1) models, PathoSAM, MedicoSAM, DINOv2, DINOv3, UNI and UNI2-h. This also applies to the pixel classifier. DINOv3, UNI, UNI2-h and SAM3 need access to the model on Hugging Face and an extra package: `transformers` for DINOv3, `timm` for UNI and UNI2-h, and `sam3` for SAM3.

## Pixel Classifier

The pixel classifier assigns a class to every pixel, for example to segment tissue types or cell compartments. You can start it in three ways:
- Start `napari` and click `Pixel Classifier` in the plugin menu.
- Run `$ micro_sam annotator pixel-classification -i <IMAGE>` in the command line.
- Call `micro_sam.sam_annotator.pixel_classifier.pixel_classifier` in a python script. See [examples/pixel_classifier.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/pixel_classifier.py) for details.

Load an image and compute the image embeddings as in the other tools. Then draw brush strokes for each class in the `annotations` layer (switch classes as in the object classifier) and click `Train and Predict` (or `Shift + T`). The tool trains a random forest classifier on the image embeddings of the annotated pixels and applies it to the whole image. The `prediction` layer shows the result. You can add more strokes where the prediction is wrong and train again.
For 3d data, the tool predicts only the current slice, unless you select `Apply to Volume`. After the training, the button shows `Predict`, so that you can go to another slice and predict it with the same classifier. It changes back to `Train and Predict` when you change the annotations or the `Classification Settings`. `Clear Annotations` (or `Shift + C`) also clears only the current slice, unless you select `Apply to Volume`.
The `Classification Settings` add classical image features, or upsample the embeddings with [AnyUp](https://github.com/wimmerth/anyup) for finer details (`Upsampling`: `Sharp`, see [optional packages](#optional-packages)). The object classifier has the same settings, but its classical features are the size, intensity and shape of the objects.
You can export the trained classifier in the `Classification Settings` and apply it to other images with `micro_sam inference pixel-classification`. You can also load it in the tool, as in the object classifier.

## Batch Annotator

### Start the batch annotator

The batch annotator runs one of the other tools for several images, one image after the other. The images are the files in a folder or image layers in napari. You can annotate many images and do not have to restart the tool for every image. You can start it in three ways:
- Start `napari` and click `Batch Annotator` in the plugin menu.
- Run `$ micro_sam annotator batch -i <FOLDER> -o <OUTPUT_FOLDER> --task <TASK>` in the command line. `<TASK>` is `segmentation`, `tracking`, `object-classification` or `pixel-classification`.
- Call `micro_sam.sam_annotator.batch_annotator` or `micro_sam.sam_annotator.image_folder_annotator` in a python script. See [examples/batch_annotator.py](https://github.com/computational-cell-analytics/micro-sam/blob/main/examples/batch_annotator.py) for details.

### Task, images and results

Select these options in the tool:
- The task: segmentation, tracking (only 2d timeseries), object classification or pixel classification.
- The folder with your images.
- A pattern that selects a subset of the images, for example `*.tif`.
- The folder for the results.

For container files, `Key` selects the image in the file and `Segmentation Key` selects the segmentation. Leave them empty if the file has a single image. For segmentation and object classification, you can also select a folder with one segmentation per image. The tool matches the segmentations to the images in the sorted order of the file names. For segmentation, the tool loads them into `committed_objects`. The other options are the settings of the embedding menu. Click `Annotate Images` to start.

### Embeddings of all images

By default, the tool computes the embeddings of an image when it loads the image. If you set `Embeddings Save Path` (`--embedding_path` in the command line), it computes the embeddings of all images before the annotation starts and saves them. You then do not have to wait when you go to the next image. Clear `Precompute All Embeddings` in the `Embedding Settings` (`--no_precompute_all` in the command line) to turn this off.

### Annotate open image layers

You can also annotate images that are open in napari:
1. Set `Input` to `Selected Layers`.
2. Select the image layers in the layer list (`Ctrl` or `Shift` + click). Select only 2d or only 3d images.
3. Select the folder for the results in `Output Folder`.
4. Click `Annotate Images`.

The tool starts with the lowest selected layer in the layer list. It hides the selected layers, and it uses the layer names for the result files. This input has no segmentation folder. For object classification, select the labels layer of each image in the `Segmentation` dropdown. To try this, open the sample data `Image series example data`.

### Move through the images

`Next Image` (or `N`) saves the result of the current image and opens the next one. `Previous Image` (or `Shift + N`) saves the result of the current image and opens the previous image with its saved result. For the classification tasks, `Keep Classifier` trains the classifier on the annotations of all images so far. Clear it to train on the annotations of the current image alone.
The tool skips images that already have a result in the output folder, so you can continue an annotation session later. If you start the classification tasks from the plugin menu, the tool does not skip them. It starts at the first image and loads your saved annotations. For the classification tasks, the output folder also keeps the training data, so the classifier of a later session continues to train on the annotations of the earlier sessions. The tool saves the training data of each image, also while `Keep Classifier` is cleared. For segmentation, clear `Continue Annotation` to start again at the first image, for example to review the results.

## Training a Model

The previous version of `micro_sam` had a graphical interface for finetuning. Version 2 does not have it.
To train a model on your own data, use the command line (`micro_sam train`) or the python library instead, see [training your own model](#training-your-own-model).
