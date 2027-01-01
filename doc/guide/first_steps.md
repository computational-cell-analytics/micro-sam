## The four steps {#start-steps}

*In this order, for every tool*

1. **Open the Tool.** Activate your environment and run `napari` in the terminal. Choose the tool in `Plugins -> Segment Anything for Microscopy 2`. Its widget opens on the right.
2. **Load an Image.** Drag your file into napari, or open a sample: `File -> Open Sample -> Segment Anything for Microscopy 2 -> LIVECell 2d example data`.
3. **Move the image layer to the bottom.** In the layer list on the left, drag the image layer below all other layers. If it is above them, it covers your prompts and masks.
4. **Compute the embeddings.** Select the image and the model in the widget. Then click `Compute Embeddings`. Wait until this step finishes before you use the tool. See [the models](#finetuned-models).

## Why the tools need embeddings {#start-embeddings}

The μSAM2 encoder must process the whole image before μSAM2 can answer a prompt. The result of the encoder is the embeddings.

This step is slow on a CPU, but you need it only one time for each image and model. Then the tool uses the embeddings for every prompt.

Compute the embeddings again after you load a different image or select a different model. Save them to a file if you want to use the same image again later.

## Embedding Settings {#start-settings}

*(Optional) The default values work for most images*

- **Tiling**: The most important setting for large images. For images that are larger than 768 pixels, tiling is on by default.
- **Image Dimensions**: Select `2d` or `3d` if the tool does not detect the dimensions of your image correctly. Only in the Segmentation Annotator and the Batch Annotator.
- **Model Size**: A larger model is more accurate, but slower.
- **Embeddings Save Path**: Save the embeddings to a file, or load them from it.
- **Custom Weights Path**: The path to your own finetuned model.
- **Device**: The GPU or the CPU for the computation.

## Shortcuts {#shortcuts}

*Hint: the Batch Annotator also has the shortcuts of the selected task*

### Segmentation and Tracking

- `S`: Segment Object / Track Object
- `T`: Switch positive / negative
- `C`: Commit
- `Shift + C`: Clear Annotations

### Classifiers

- `Shift + T`: Train and Predict
- `Alt + Left` `Right`: Previous / next class
- `Shift + S`: Show or hide segmentation (objects)
- `Alt + A`: Show or hide annotations
- `Alt + P`: Show or hide prediction
- `Shift + C`: Clear Annotations

### Batch Annotator

- `N`: Next Image
- `Shift + N`: Previous Image
