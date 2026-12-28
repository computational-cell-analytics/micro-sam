import os

import pooch
import imageio.v3 as imageio
from skimage.measure import label as connected_components

from micro_sam.util import get_device
from micro_sam.v2.training import default_sam2_loader, train_automatic
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter


DATA_FOLDER = os.path.join("data", "lucchi")
CHECKPOINT_NAME = "sam2_lucchi_3d_instance_segmentation"
VAL_START = 140  # The first slice for the validation. The slices before it are for the training.


def get_data_paths():
    """Download the training volume of the Lucchi dataset, and get the paths to it and to its instance labels.

    The data is from https://www.epfl.ch/labs/cvlab/data/data-em/.
    """
    url = "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/%20ElectronMicroscopy_Hippocampus"
    volume_path = pooch.retrieve(
        f"{url}/training.tif", path=DATA_FOLDER, fname="training.tif",
        known_hash="4485ea71cac24cb5e336df154b0f347add7d98c9f9c402c1247654af0788b752",
    )
    label_path = pooch.retrieve(
        f"{url}/training_groundtruth.tif", path=DATA_FOLDER, fname="training_groundtruth.tif",
        known_hash="4ca70cd3b24c472d142669ab96f086d4750d8c8a13b596946de1f98b1fcc8c13",
    )

    # The annotations are a binary mask, but the training needs a separate id for each object.
    instance_path = os.path.join(DATA_FOLDER, "training_instances.tif")
    if not os.path.exists(instance_path):
        labels = connected_components(imageio.imread(label_path) > 0).astype("uint16")
        imageio.imwrite(instance_path, labels, compression="zlib")
    return volume_path, instance_path


def get_dataloader(split, volume_path, label_path, patch_shape, batch_size):
    """Get the train or val data loader for automatic instance segmentation in 3d.

    A tif volume needs no key. For a container file (hdf5, zarr or ome-zarr), the key selects the data in the file,
    for example 'raw_paths="data.h5", raw_key="raw"'. To train on several volumes, pass a list of paths.
    """
    assert split in ("train", "val")
    z_range = slice(0, VAL_START) if split == "train" else slice(VAL_START, None)
    return default_sam2_loader(
        raw_paths=volume_path, raw_key=None,
        label_paths=label_path, label_key=None,
        patch_shape=patch_shape,  # A (z, y, x) patch shape selects the training in 3d.
        # The mode 'automatic' returns the decoder targets: the foreground, the directed distances
        # and the object boundaries.
        mode="automatic",
        rois=[(z_range, slice(None), slice(None))],
        batch_size=batch_size,
        is_train=(split == "train"),
        num_workers=8,
    )


def run_training(volume_path, label_path):
    """Finetune the image encoder and the decoder for automatic instance segmentation on 3d patches."""
    # For your own mitochondria data, start from 'hvit_s_em_mito'. That model was already trained on this volume,
    # so this example starts from the model for cells.
    model_type = "hvit_t_cells"

    batch_size = 1  # The training batch size.
    # The shape of the training patches. Reduce the number of slices if the GPU memory is not enough.
    patch_shape = (8, 512, 512)

    train_automatic(
        name=CHECKPOINT_NAME,
        model_type=model_type,
        train_loader=get_dataloader("train", volume_path, label_path, patch_shape, batch_size),
        val_loader=get_dataloader("val", volume_path, label_path, patch_shape, batch_size),
        n_epochs=50,
        device=get_device(),
    )


def run_prediction(checkpoint_path, volume_path):
    """Segment the validation slices with the finetuned model."""
    volume = imageio.imread(volume_path)[VAL_START:]
    predictor, segmenter = get_predictor_and_segmenter(
        checkpoint=checkpoint_path, segmentation_mode="ais", ndim=3, device=get_device(),
    )
    segmentation = automatic_instance_segmentation(predictor=predictor, segmenter=segmenter, input_path=volume, ndim=3)

    output_path = "lucchi_instance_segmentation.tif"
    imageio.imwrite(output_path, segmentation, compression="zlib")
    print("The instance segmentation is saved at", output_path)


def main():
    """Finetune a micro-sam2 model for automatic instance segmentation in volumes, on 3d patches only.

    This example uses an electron microscopy volume with mitochondria. You can adapt it for other volumes.

    The script trains the image encoder and the decoder for automatic instance segmentation (AIS).
    To train the model for interactive segmentation too, use the mode 'joint' and 'train_joint_sam2',
    see 'finetune_hela.py'.
    """
    volume_path, label_path = get_data_paths()
    run_training(volume_path, label_path)

    checkpoint_path = os.path.join("checkpoints", CHECKPOINT_NAME, "best.pt")
    print("The finetuned model is saved at", checkpoint_path)
    run_prediction(checkpoint_path, volume_path)


if __name__ == "__main__":
    main()
