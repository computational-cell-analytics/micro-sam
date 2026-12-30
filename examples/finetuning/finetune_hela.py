import os
from glob import glob

from micro_sam.util import get_device
from micro_sam.v2.training import default_sam2_loader, train_joint_sam2
from micro_sam.sample_data import fetch_tracking_example_data, fetch_tracking_segmentation_data


DATA_FOLDER = "data"


def get_dataloader(split, patch_shape, batch_size):
    """Get the train or val data loader for finetuning micro-sam2.

    The data loader must be a torch data loader that returns `x, y` tensors.
    `x` is the image data and `y` are the targets for the training.
    `micro_sam.v2.training.default_sam2_loader` computes the targets from instance labels.
    The labels must have the same spatial shape as the image, and a separate id for each object.
    The id 0 is reserved for the background.

    This example loads the HeLa data. You can adapt it for your own data or write your own torch dataset.
    """
    assert split in ("train", "val")
    os.makedirs(DATA_FOLDER, exist_ok=True)

    # Download the images and the segmentations for the training.
    image_dir = fetch_tracking_example_data(DATA_FOLDER)
    segmentation_dir = fetch_tracking_segmentation_data(DATA_FOLDER)

    # Use the first 70 images (frames) for training and the other images for validation.
    image_paths = sorted(glob(os.path.join(image_dir, "*.tif")))
    segmentation_paths = sorted(glob(os.path.join(segmentation_dir, "*.tif")))
    split_slice = slice(0, 70) if split == "train" else slice(70, None)

    # A list of tif images needs no key. You can also pass a folder with a file pattern as the key, for example
    # 'raw_paths=image_dir, raw_key="*.tif"'. For a container file (hdf5, zarr or ome-zarr), the key selects
    # the data in the file, for example 'raw_paths="data.h5", raw_key="raw"'.
    return default_sam2_loader(
        raw_paths=image_paths[split_slice], raw_key=None,
        label_paths=segmentation_paths[split_slice], label_key=None,
        patch_shape=patch_shape,
        # The mode 'joint' returns the instance labels for interactive segmentation and the decoder targets for
        # automatic segmentation: the foreground, the directed distances and the object boundaries.
        mode="joint",
        batch_size=batch_size,
        is_train=(split == "train"),
        num_workers=8,
    )


def main():
    """Finetune a micro-sam2 model for interactive and automatic segmentation.

    This example uses images and segmentations from the Cell Tracking Challenge.
    You can adapt it for other data, for example for data that you annotated with micro_sam.

    The script trains the model for interactive segmentation and the decoder for automatic segmentation jointly.
    The two parts share the image encoder. The labels must contain all objects in each image.
    To finetune only for automatic segmentation, see 'finetune_hela_instance_segmentation.py'.
    """
    # Start from the micro-sam2 model for cells and its decoder. 'hvit_s_cells' is larger and more accurate.
    # You can also start from a SAM2 model, for example 'hvit_t'. This trains the decoder from scratch.
    model_type = "hvit_t_cells"

    # The training saves the checkpoints in './checkpoints/<checkpoint_name>'.
    checkpoint_name = "sam2_hela"

    batch_size = 1  # The training batch size.
    patch_shape = (512, 512)  # The shape of the training patches.

    train_loader = get_dataloader("train", patch_shape, batch_size)
    val_loader = get_dataloader("val", patch_shape, batch_size)

    train_joint_sam2(
        name=checkpoint_name,
        model_type=model_type,
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=50,
        # The number of objects per image in each training step. Reduce it if the GPU memory is not enough.
        max_num_objects=10,
        device=get_device(),
    )

    # You can use this checkpoint in the annotator, see 'annotator_with_finetuned_model.py'.
    # For automatic segmentation, pass it to 'get_predictor_and_segmenter' in 'micro_sam.v2.automatic_segmentation'.
    print("The finetuned model is saved at", os.path.join("checkpoints", checkpoint_name, "best.pt"))


if __name__ == "__main__":
    main()
