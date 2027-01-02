- **Works on**: 2d images and 3d volumes
- **You get**: One mask for each object in the `committed_objects` layer
- **Without a GPU**: 2d works well, 3d works but is slow

## Step-by-Step in napari {#seg-steps}

*Click a step to see its screenshot*

1. **Open the Segmentation Annotator.** Choose `Plugins -> Segment Anything for Microscopy 2 -> Segmentation Annotator`. The widget opens on the right.
![Empty napari window with the Segmentation Annotator widget on the right](assets/img/segmentation-1.webp "The widget opens on the right.")
2. **Load an image and compute the embeddings.** Open your image or the sample `HeLa 2d example data`. Keep the image layer at the bottom, then click `Compute Embeddings`.
![napari with a grey HeLa image and the Segmentation Annotator widget](assets/img/segmentation-2.webp "The HeLa sample image is loaded.")
3. **Mark a cell.** Select the `point_prompts` layer, select `Add points` in the layer controls and click on a cell. You can also use a box or a scribble.
![A green point on one cell in napari](assets/img/segmentation-3.webp "One positive point marks the cell.")
4. **Segment the cell.** Press `S` or click `Segment Object`. If the mask is wrong, add a prompt there and segment again. Press `T` to make a prompt negative.
![The mask of the marked cell in napari](assets/img/segmentation-4.webp "The mask appears in current_object.")
5. **Commit and repeat.** Press `C` or click `Commit`. Then mark the next cell.
![Four cells with masks in different colors in napari](assets/img/segmentation-5.webp "Four cells are in committed_objects.")
6. **Or segment all cells at once.** Click `Automatic Segmentation` and commit the result with `C`. For a whole image, do this first and then add the missing cells with prompts.
![All cells with masks in different colors in napari](assets/img/segmentation-6.webp "The automatic result is in auto_segmentation.")

## The fields of the widget {#seg-widget}

*Point at a field to find it in the widget*

1. **Image Layer.** The image to segment.
2. **Model.** The kind of model.
3. **Embedding Settings.** Optional. Tiling is the most important setting for large images.
4. **Compute Embeddings.** Click it before you start. You need it again after you change the image or the model.
5. **Prompt.** Positive prompts add to the object, negative prompts remove from it.
6. **Batched.** Segments one object for each box or positive point.
7. **Apply to Volume.** Only for 3d data. `Segment Object` and `Clear Annotations` then work on the whole volume.
8. **Segment Object.** Segments the object from your prompts.
9. **Clear Annotations.** Clears your prompts and the current object.
10. **Mode.** `sparse` for cells and nuclei, `dense` for densely packed structures.
11. **Apply to Volume.** Only for 3d data. `Automatic Segmentation` then works on the whole volume.
12. **Advanced Settings.** Optional. The parameters of the automatic segmentation.
13. **Automatic Segmentation.** Segments all objects.
14. **Layer.** The result to commit: `current_object` or `auto_segmentation`. The tool selects the layer of your last result.
15. **Preserve Mode.** How to keep the objects that are already committed: `pixels`, `objects` or `none`.
16. **Preservation Threshold.** Only for `objects`. How much a new object must overlap with a committed object so that the tool skips it.
17. **Commit.** Adds the result to `committed_objects`.

## Interactive Segmentation {#seg-interactive}

*One object at a time, with prompts*

First complete [the four steps](#start-steps) with the Segmentation Annotator. Then do this for each object:

1. **Choose a prompt type** and mark the object:
    - **Box.** Select the `prompts` layer, select `Add rectangles` in the layer controls (top left) and drag a box around the object.
    - **Points.** Select the `point_prompts` layer, select `Add points` and click on the object (positive) or next to it (negative).
    - **Scribbles.** Select the `prompts` layer, select `Add path` and draw a rough line on the object or outside it.
    - **Polygon.** Select the `prompts` layer, select `Add polygons lasso` and draw a line around the object. This helps for objects with an irregular shape.
2. **Segment.** Press `S` or click `Segment Object`. The mask appears in `current_object`.
3. **Correct if needed.** Add a prompt on the wrong area, press `T` (or use the prompt dropdown) to make it negative, and segment again. The prompt changes its color from green to red.
4. **Commit.** Press `C` or click `Commit` when the mask looks good. To discard it, press `Shift + C` or click `Clear Annotations`.
5. **Repeat** for the next object. To segment several objects at once, select `Batched`. You get one object for each box or positive point. `Batched` does not work with scribbles.

## Automatic Segmentation {#seg-automatic}

*All objects at once*

Click `Automatic Segmentation` to segment all objects. Select the `Mode` for your data:

- `sparse`: For cells and nuclei in light microscopy.
- `dense`: For densely packed structures, for example neurites in electron microscopy.

Change the parameters in `Advanced Settings` to improve the result. The tool does not run the model again after a change, so this is fast. The method APG is available in the [command line](#using-the-command-line-interface-cli) and in python, see [the automatic segmentation methods](#apg).

## A complete session {#seg-session}

*First automatic, then corrections by hand*

1. **Run** `Automatic Segmentation`.
2. **Commit** with `C`. The result moves from `auto_segmentation` to `committed_objects`.
3. **Add the missing objects** with prompts, and commit each object.
4. **Save** the `committed_objects` layer, see [Save the result](#seg-save).

## Save the result {#seg-save}

Your result is the `committed_objects` layer. Select it in the layer list and click `File -> Save Selected Layers...`

The result contains only committed objects. It does not contain a mask that is still in `current_object` or `auto_segmentation`.

## Work in 3d {#seg-3d}

*Volumes and not single images*

Add a prompt for an object in one slice and select `Apply to Volume`. Then `S` segments this object in all slices that contain it. Without `Apply to Volume`, the tool segments only the current slice.

Move through the slices to check the mask. If it is wrong in a slice, add a prompt there and segment again. `C` commits the object in all its slices.

`Clear Annotations` also uses the whole volume if you select `Apply to Volume`. The menu for the automatic segmentation has its own `Apply to Volume` checkbox.

## Shortcuts {#seg-keys}

- `S`: Segment Object
- `T`: Switch positive / negative
- `C`: Commit
- `Shift + C`: Clear Annotations

See [all shortcuts](#shortcuts).
