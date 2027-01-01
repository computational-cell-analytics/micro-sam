## Step-by-Step in napari {#obj-steps}

*Click a step to see its screenshot*

1. **Open the Object Classifier.** Choose `Plugins -> Segment Anything for Microscopy 2 -> Object Classifier`. The widget opens on the right.
![Empty napari window with the Object Classifier widget on the right](assets/img/object-1.webp "The widget: Image Layer, Model, Segmentation and Train and Predict.")
2. **Load an image and its segmentation.** Open the image and an instance segmentation of the same image, for example one you made with the Segmentation Annotator. Keep the image layer at the bottom, then click `Compute Embeddings`.
![napari showing a LIVECell image with a colorful instance segmentation overlay](assets/img/object-2.webp "Image and segmentation are loaded.")
3. **Paint a few objects per class.** Pick your segmentation in the `Segmentation` dropdown. Select the `annotations` layer and the paint brush, then scribble over a few objects of class 1. For the next class, click `Add Class` or raise the label number, and scribble again. `Alt + Left` and `Alt + Right` switch between classes.
![Brown strokes on flat cells and blue strokes on round cells in napari](assets/img/object-3.webp "Brown strokes mark class 1, blue strokes mark class 2. Shift + S hides the segmentation.")
4. **Train and Predict.** Press `Shift + T` or click `Train and Predict`. A random forest is trained and every object gets a class. Wrong somewhere? Add strokes there and train again.
![Prediction layer where each segmented cell is colored brown or blue by class](assets/img/object-4.webp "Each object now belongs to class 1 or class 2.")

## Step-by-Step in napari {#pix-steps}

*Click a step to see its screenshot*

1. **Open the Pixel Classifier.** Choose `Plugins -> Segment Anything for Microscopy 2 -> Pixel Classifier`. The widget opens on the right.
![Empty napari window with the Pixel Classifier widget on the right](assets/img/pixel-1.webp "The widget: Image Layer, Model and Train and Predict.")
2. **Load an image.** Open your image or the LIVECell sample. Keep the image layer at the bottom, then click `Compute Embeddings`.
![napari showing a grey LIVECell phase contrast image with the Pixel Classifier widget](assets/img/pixel-2.webp "The LIVECell sample image is loaded.")
3. **Paint strokes on each structure.** Select the `annotations` layer and the paint brush and draw lines on structures of class 1. For the next class, click `Add Class` or raise the label number, and draw again. `Alt + Left` and `Alt + Right` switch between classes. Here: cells and background.
![Brown strokes on cells and blue strokes on background in the LIVECell image](assets/img/pixel-3.webp "Brown strokes mark cells, blue strokes mark background.")
4. **Train and Predict.** Press `Shift + T` or click `Train and Predict`. A random forest is trained and every pixel gets a class. Wrong somewhere? Add strokes there and train again.
![Prediction layer with every pixel colored brown or blue](assets/img/pixel-4.webp "Every pixel now belongs to one of the two classes.")

## The fields of the widget {#obj-widget}

*Point at a field to find it in the widget*

1. **Image Layer.** The image to classify.
2. **Model.** The kind of model.
3. **Embedding Settings.** Optional. Tiling is the most important setting for large images.
4. **Compute Embeddings.** Click it before you start. You need it again after you change the image or the model.
5. **Segmentation.** The segmentation with the objects to classify.
6. **Classification Settings.** Optional. More features, and the options to export and load a classifier.
7. **Train and Predict.** Trains the classifier on your annotations and predicts the class of all objects.
8. **Clear Annotations.** Clears your annotations and the prediction.
9. **Object Label Names.** Your classes. Select a class to paint with it. You can give each class a name.
10. **Add Class.** Adds the next class.

## The fields of the widget {#pix-widget}

*Point at a field to find it in the widget*

1. **Image Layer.** The image to classify.
2. **Model.** The kind of model.
3. **Embedding Settings.** Optional. Tiling is the most important setting for large images.
4. **Compute Embeddings.** Click it before you start. You need it again after you change the image or the model.
5. **Classification Settings.** Optional. More features, and the options to export and load a classifier.
6. **Train and Predict.** Trains the classifier on your annotations and predicts the class of all pixels. For 3d data, it predicts only the current slice, unless you select `Apply to Volume`.
7. **Clear Annotations.** Clears your annotations and the prediction.
8. **Pixel Label Names.** Your classes. Select a class to paint with it. You can give each class a name.
9. **Add Class.** Adds the next class.

## Improve the result {#cls-improve}

If the prediction is wrong, add strokes on the wrong objects or regions. Then press `Shift + T` again. `Shift + C` clears your annotations and the prediction.

## Use a trained classifier again {#cls-reuse}

In the `Classification Settings`, click `Export Classifier` to save a trained classifier and `Load Classifier` to use it again. If it was trained with another model, compute the embeddings again first.

To classify many images, use the [Batch Annotator](#batch-annotator) with `Keep Classifier`. You can also run `micro_sam inference object-classification` or `micro_sam inference pixel-classification` in the terminal.

## Shortcuts {#cls-keys}

- `Shift + T`: Train and Predict
- `Alt + Left` `Right`: Previous / next class
- `Shift + S`: Show or hide segmentation (objects)
- `Alt + A`: Show or hide annotations
- `Alt + P`: Show or hide prediction
- `Shift + C`: Clear Annotations

See [all shortcuts](#shortcuts).
