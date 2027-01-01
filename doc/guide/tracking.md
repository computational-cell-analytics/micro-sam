- **Works on**: Timeseries data
- **You get**: Tracks in the `tracks` layer. You can export them as CTC, GEFF or TrackMate XML.
- **Without a GPU**: Interactive tracking works, automatic tracking works but is slow

## Before you start {#trk-start}

Open `Tracking Annotator` and load a timeseries, for example `File -> Open Sample -> Segment Anything for Microscopy 2 -> Tracking sample dataset`. Keep the image layer at the bottom and compute the embeddings.

The prompts and the keys `S`, `T`, `C` and `Shift + C` are the same as in the [Segmentation Annotator](#segmentation-annotator).

## Step-by-Step in napari {#trk-steps}

*Click a step to see its screenshot*

1. **Open the Tracking Annotator.** Choose `Plugins -> Segment Anything for Microscopy 2 -> Tracking Annotator`. The widget opens on the right.
![Empty napari window with the Tracking Annotator widget on the right](assets/img/tracking-1.webp "The widget opens on the right.")
2. **Load a timeseries and compute the embeddings.** Open your timeseries or the sample `Tracking sample dataset`. Keep the image layer at the bottom, then click `Compute Embeddings`.
![napari with the first frame of a HeLa timeseries and the Tracking Annotator widget](assets/img/tracking-2.webp "The first frame of the sample timeseries.")
3. **Mark a cell in the first frame.** Select the `point_prompts` layer, select `Add points` in the layer controls and click on the cell.
![A green point on one cell in the first frame in napari](assets/img/tracking-3.webp "One positive point marks the cell.")
4. **Track the cell.** Select `Apply to All Frames`, then press `S` or click `Track Object`. Move through the frames to check the mask.
![The mask of the tracked cell in a later frame in napari](assets/img/tracking-4.webp "The tool follows the cell through the frames.")
5. **Mark the division.** Go to the last frame before the cell divides. Click on the cell, set `Track State` to `division` and press `S` again.
![A magenta point on the round cell before it divides in napari](assets/img/tracking-5.webp "The magenta point marks the division.")
6. **Track the daughter cells.** Go to the next frame and click on one daughter cell. Set `Track ID` to `2` and press `S`. Do the same for the other daughter cell with `3`.
![Two daughter cells with masks in different colors in napari](assets/img/tracking-6.webp "Each daughter cell has its own track.")
7. **Commit.** Press `C` or click `Commit`. The `tracks` layer shows the tracks. Click `Export` to save them.
![The committed cells and their tracks as lines in napari](assets/img/tracking-7.webp "The committed cells with their tracks.")

## The fields of the widget {#trk-widget}

*Point at a field to find it in the widget*

1. **Timeseries Layer.** The timeseries to track.
2. **Model.** The kind of model.
3. **Embedding Settings.** Optional. Tiling is the most important setting for large images.
4. **Compute Embeddings.** Click it before you start. You need it again after you change the image or the model.
5. **Prompt.** Positive prompts add to the object, negative prompts remove from it.
6. **Track State.** `division` marks that the cell divides in this frame.
7. **Track ID.** The track that you annotate. After a division, you can select the daughter cells here.
8. **Apply to All Frames.** `Track Object` and `Clear Annotations` then work on all frames.
9. **Track Object.** Segments the cell in the current frame or tracks it through all frames.
10. **Clear Annotations.** Clears your prompts and the current tracks.
11. **Mode.** `sparse` for cells and nuclei, `dense` for densely packed structures.
12. **Track Timeseries.** `Automatic Tracking` then segments all frames and links the cells.
13. **All Frames.** `Automatic Tracking` then segments all frames, but does not link the cells.
14. **Advanced Settings.** Optional. The parameters of the automatic segmentation.
15. **Automatic Tracking.** Segments and tracks all cells. It only works before the first commit.
16. **Layer.** The result to commit: `current_object` or `auto_segmentation`. The tool selects the layer of your last result.
17. **Preserve Mode.** How to keep the objects that are already committed: `pixels`, `objects` or `none`.
18. **Preservation Threshold.** Only for `objects`. How much a new object must overlap with a committed object so that the tool skips it.
19. **Commit.** Adds the result to `committed_objects` and to the `tracks` layer.
20. **Export Format.** CTC, GEFF or TrackMate XML.
21. **Export Folder.** The folder for the export.
22. **Export.** Saves the committed tracks.

## Automatic Tracking {#trk-automatic}

*All cells at once*

Select `Track Timeseries` and click `Automatic Tracking` to segment and track all cells. Keep the `Mode` on `sparse` for cells. Change the segmentation parameters in `Advanced Settings`. Run it before your first commit, it does not work after that.

## Commit and export {#trk-export}

`Commit` stores the tracks in `committed_objects` and shows them in the `tracks` layer. Click `Export` to save the tracks in one of three formats:

- CTC
- GEFF
- TrackMate XML

## Shortcuts {#trk-keys}

- `S`: Track Object
- `T`: Switch positive / negative
- `C`: Commit
- `Shift + C`: Clear Annotations

See [all shortcuts](#shortcuts).
