import os
from glob import glob

import imageio.v3 as imageio

from micro_sam.util import get_device
from micro_sam.v2.transforms.labels import semantic_labels
from micro_sam.v2.training import default_sam2_loader, train_semantic
from micro_sam.v2.semantic_segmentation import get_semantic_model, semantic_segmentation
from micro_sam.sample_data import fetch_tracking_example_data, fetch_tracking_segmentation_data


DATA_FOLDER = "data"
CHECKPOINT_NAME = "sam2_hela_semantic"
NUM_CLASSES = 3  # The number of classes, the background included.


def get_image_and_label_paths(split):
    """Download the HeLa data and get the image and label paths of the train or val split."""
    assert split in ("train", "val")
    os.makedirs(DATA_FOLDER, exist_ok=True)

    image_dir = fetch_tracking_example_data(DATA_FOLDER)
    segmentation_dir = fetch_tracking_segmentation_data(DATA_FOLDER)

    # Use the first 70 images (frames) for training and the other images for validation.
    split_slice = slice(0, 70) if split == "train" else slice(70, None)
    image_paths = sorted(glob(os.path.join(image_dir, "*.tif")))[split_slice]
    segmentation_paths = sorted(glob(os.path.join(segmentation_dir, "*.tif")))[split_slice]
    return image_paths, segmentation_paths


def get_dataloader(split, patch_shape, batch_size):
    """Get the train or val data loader for semantic segmentation.

    The targets are class ids. The HeLa data has instance labels, so `semantic_labels` converts them to three classes:
    0 for the background, 1 for the cell boundary and 2 for the cell interior.
    If your labels already hold class ids, remove the `label_transform` and change `NUM_CLASSES`.
    """
    image_paths, segmentation_paths = get_image_and_label_paths(split)
    return default_sam2_loader(
        raw_paths=image_paths, raw_key=None,
        label_paths=segmentation_paths, label_key=None,
        patch_shape=patch_shape,
        mode="semantic",
        num_classes=NUM_CLASSES,
        label_transform=semantic_labels,
        batch_size=batch_size,
        is_train=(split == "train"),
        num_workers=8,
    )


def run_training():
    """Finetune the image encoder and the decoder for semantic segmentation."""
    # Start from the micro-sam2 model for cells. Only the output layer for the classes starts from scratch.
    model_type = "hvit_t_cells"

    batch_size = 1  # The training batch size.
    patch_shape = (512, 512)  # The shape of the training patches. For volumes, use (8, 512, 512).

    train_semantic(
        name=CHECKPOINT_NAME,
        model_type=model_type,
        train_loader=get_dataloader("train", patch_shape, batch_size),
        val_loader=get_dataloader("val", patch_shape, batch_size),
        num_classes=NUM_CLASSES,
        n_epochs=50,
        device=get_device(),
    )


def run_prediction(checkpoint_path):
    """Predict the classes for a validation image with the finetuned model.

    You can also use the command line:
    $ micro_sam inference semantic-segmentation -i image.tif -o classes.tif -c <checkpoint_path>
    """
    image_paths, _ = get_image_and_label_paths("val")

    # The checkpoint holds the model size and the number of classes.
    model = get_semantic_model(checkpoint_path=checkpoint_path, device=get_device())
    classes = semantic_segmentation(model, imageio.imread(image_paths[0]))

    output_path = "hela_semantic_segmentation.tif"
    imageio.imwrite(output_path, classes.astype("uint8"), compression="zlib")
    print("The semantic segmentation is saved at", output_path)


def main():
    """Finetune a micro-sam2 model for semantic segmentation, which assigns a class to each pixel.

    This example uses images and segmentations from the Cell Tracking Challenge.
    You can adapt it for other 2d or 3d data.
    """
    run_training()

    checkpoint_path = os.path.join("checkpoints", CHECKPOINT_NAME, "best.pt")
    print("The finetuned model is saved at", checkpoint_path)
    run_prediction(checkpoint_path)


if __name__ == "__main__":
    main()
