import os
from glob import glob

from micro_sam.util import get_device
from micro_sam.v2.training import default_sam2_loader, train_joint_sam2
from micro_sam.sample_data import fetch_tracking_example_data, fetch_tracking_segmentation_data


DATA_FOLDER = "data"


def get_dataloader(split, patch_shape, batch_size):
    """Get the train or val data loader. It is the same as in 'finetune_hela.py'."""
    assert split in ("train", "val")
    os.makedirs(DATA_FOLDER, exist_ok=True)

    image_dir = fetch_tracking_example_data(DATA_FOLDER)
    segmentation_dir = fetch_tracking_segmentation_data(DATA_FOLDER)

    # Use the first 70 images (frames) for training and the other images for validation.
    split_slice = slice(0, 70) if split == "train" else slice(70, None)
    return default_sam2_loader(
        raw_paths=sorted(glob(os.path.join(image_dir, "*.tif")))[split_slice], raw_key=None,
        label_paths=sorted(glob(os.path.join(segmentation_dir, "*.tif")))[split_slice], label_key=None,
        patch_shape=patch_shape,
        mode="joint",
        batch_size=batch_size,
        is_train=(split == "train"),
        num_workers=8,
    )


def main():
    """Finetune a micro-sam2 model for interactive and automatic segmentation, with LoRA in the image encoder.

    Low-rank adaptation (LoRA) freezes the pretrained weights of the image encoder.
    Instead, it trains small extra matrices in the attention layers of the image encoder.
    The script trains all other parts of the model as usual, see 'finetune_hela.py'.
    """
    # LoRA is most useful for the larger models, for example 'hvit_l_cells'.
    model_type = "hvit_t_cells"

    # The training saves the checkpoints in './checkpoints/<checkpoint_name>'.
    checkpoint_name = "sam2_hela_lora"

    batch_size = 1  # The training batch size.
    patch_shape = (512, 512)  # The shape of the training patches.

    peft_kwargs = {
        "rank": 4,  # The rank of the LoRA matrices. A higher rank trains more parameters.
        "components": ["image_encoder"],  # Use LoRA only in the image encoder.
    }

    train_joint_sam2(
        name=checkpoint_name,
        model_type=model_type,
        train_loader=get_dataloader("train", patch_shape, batch_size),
        val_loader=get_dataloader("val", patch_shape, batch_size),
        n_epochs=50,
        # The number of objects per image in each training step. Reduce it if the GPU memory is not enough.
        max_num_objects=10,
        peft_kwargs=peft_kwargs,
        device=get_device(),
    )

    # The checkpoint also holds the LoRA settings, so you can use it like the checkpoint of 'finetune_hela.py'.
    print("The finetuned model is saved at", os.path.join("checkpoints", checkpoint_name, "best.pt"))


if __name__ == "__main__":
    main()
