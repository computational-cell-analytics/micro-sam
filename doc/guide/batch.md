- **Works on**: 2d images, 3d volumes or 2d timeseries, from a folder or from napari
- **Tasks**: Segmentation, tracking, object classification and pixel classification
- **You get**: One result for each image in your output folder

## Step-by-Step in napari {#batch-steps}

*Click a step to see its screenshot*

1. **Open the Batch Annotator.** Choose `Plugins -> Segment Anything for Microscopy 2 -> Batch Annotator`. The widget opens on the right.
![Empty napari window with the Batch Annotator widget on the right](assets/img/batch-1.webp "The widget opens on the right.")
2. **Select your images and the task.** Select the `Input Folder` with your images and the `Output Folder` for the results. Then select the `Task`, here segmentation.
![The Batch Annotator widget with an input folder and an output folder](assets/img/batch-2.webp "Input folder, output folder and task are selected.")
3. **Annotate the first image.** Click `Annotate Images`. The first image opens in the tool for your task. Annotate it as usual, here with `Automatic Segmentation` and `Commit`.
![The first image with many segmented nuclei in napari](assets/img/batch-3.webp "The committed result of the first image.")
4. **Go to the next image.** Press `N` or click `Next Image`. The tool saves the result and opens the next image.
![The second image without a segmentation in napari](assets/img/batch-4.webp "The second of three images.")

## The fields of the widget {#batch-widget}

*Fill them from top to bottom*

1. **Input.** The files in a folder, or the image layers that you select in napari.
2. **Input Folder.** The folder with your images.
3. **Pattern.** The files to use, for example `*.tif`.
4. **Key.** The image in a container file, for example hdf5 or zarr. Leave it empty for a file with one image.
5. **Segmentation Folder.** Optional, for segmentation and object classification. The folder with one segmentation for each image.
6. **Segmentation Key.** The segmentation in a container file.
7. **Output Folder.** The folder for the results.
8. **Continue Annotation.** If you select it, the tool starts at the first image without a result. If you clear it, the tool starts at the first image.
9. **Model.** The kind of model.
10. **Task.** Segmentation, tracking, object classification or pixel classification.
11. **Embedding Settings.** Optional. Tiling is the most important setting for large images.
12. **Annotate Images.** Opens the first image.
