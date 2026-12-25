import os
from glob import glob

from micro_sam.util import get_device
from micro_sam.v2.training import default_sam2_loader, train_joint_sam2
from micro_sam.sample_data import fetch_tracking_example_data, fetch_tracking_segmentation_data


DATA_FOLDER = "data"


def get_dataloader(split, patch_shape, batch_size):
    """Return the train or val data loader for finetuning micro-sam2.

    The data loader must be a torch data loader that returns `x, y` tensors, where `x` is the image data
    and `y` are the targets for the training. The targets are computed from instance labels, i.e. a label mask
    of the same spatial shape as the image, with each object mask having its own ID.
    Important: the ID 0 is reserved for background.

    Here, we use `micro_sam.v2.training.default_sam2_loader` to load the example HeLa data.
    You can adapt this for your own data (see comments below) or write a suitable torch dataset yourself.
    """
    assert split in ("train", "val")
    os.makedirs(DATA_FOLDER, exist_ok=True)

    # This will download the image and segmentation data for training.
    image_dir = fetch_tracking_example_data(DATA_FOLDER)
    segmentation_dir = fetch_tracking_segmentation_data(DATA_FOLDER)

    # The images and labels are stored as tif images in two folders. We select the first 70 images (frames)
    # for the train split and the other images for the val split.
    image_paths = sorted(glob(os.path.join(image_dir, "*.tif")))
    segmentation_paths = sorted(glob(os.path.join(segmentation_dir, "*.tif")))
    split_slice = slice(0, 70) if split == "train" else slice(70, None)

    # 'default_sam2_loader' supports image data in various formats. Here, we pass the lists of tif images,
    # so that 'raw_key' and 'label_key' are None. You can also pass a folder and a pattern for the files in it,
    # e.g. 'raw_paths=image_dir, raw_key="*.tif"', or container files (e.g. hdf5, zarr or ome-zarr) and the key
    # of the data in the file, e.g. 'raw_paths="data.h5", raw_key="raw"'.
    return default_sam2_loader(
        raw_paths=image_paths[split_slice], raw_key=None,
        label_paths=segmentation_paths[split_slice], label_key=None,
        patch_shape=patch_shape,
        # The mode selects the targets for the training. The mode 'joint' returns the instance labels for
        # interactive segmentation and the targets of the decoder for automatic segmentation: the foreground,
        # the directed distances to the object centers and boundaries, and the object boundaries.
        mode="joint",
        batch_size=batch_size,
        is_train=(split == "train"),
        num_workers=8,
    )


def main():
    """Finetune a micro-sam2 model for interactive and automatic segmentation.

    This example uses image data and segmentations from the cell tracking challenge,
    but can easily be adapted for other data (including data you have annotated with micro_sam beforehand).

    The model for interactive segmentation and the decoder for automatic instance segmentation (AIS and APG)
    are trained jointly, with a shared image encoder. The labels have to be densely annotated for this.
    To finetune only for automatic segmentation, see 'finetune_hela_instance_segmentation.py'.
    """
    # The model that is finetuned. We start from the micro-sam2 model for cells, including its decoder.
    # You can also start from a base SAM2 model, e.g. 'hvit_t', which trains the decoder from scratch,
    # or use a larger model, e.g. 'hvit_s_cells'.
    model_type = "hvit_t_cells"

    # The name of the checkpoint. The checkpoints will be stored in './checkpoints/<checkpoint_name>'.
    checkpoint_name = "sam2_hela"

    batch_size = 1  # The training batch size.
    patch_shape = (512, 512)  # The size of the patches for training.

    train_loader = get_dataloader("train", patch_shape, batch_size)
    val_loader = get_dataloader("val", patch_shape, batch_size)

    train_joint_sam2(
        name=checkpoint_name,
        model_type=model_type,
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=50,
        # The number of objects per image that are sampled per training step.
        # Reduce it if the training runs out of GPU memory.
        max_num_objects=10,
        device=get_device(),
    )

    # The best checkpoint holds the model for interactive segmentation and the decoder for automatic segmentation.
    # It can be used directly in the rest of micro_sam, for example in the annotator (see
    # 'annotator_with_finetuned_model.py') or for automatic segmentation with
    # 'micro_sam.v2.automatic_segmentation.get_predictor_and_segmenter(checkpoint=...)'.
    # The model size is read from the checkpoint.
    print("The finetuned model is saved at", os.path.join("checkpoints", checkpoint_name, "best.pt"))


if __name__ == "__main__":
    main()
