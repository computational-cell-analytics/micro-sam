"""Check QLoRA for SAM1 and SAM2: train briefly on LIVECell, export to LoRA, reload and compare. Needs CUDA.

The input folder must contain h5 files with an image and an instance segmentation of at least 512 x 512 pixels.
"""
import os
import argparse
from glob import glob

import torch

from micro_sam.v1.instance_segmentation import get_predictor_and_decoder
from micro_sam.v1.training import (
    default_sam_loader, export_instance_segmentation_model, train_instance_segmentation, train_sam
)
from micro_sam.v1.util import export_custom_qlora_model, get_sam_model
from micro_sam.v2.training import default_sam2_loader, train_automatic, train_sam2, train_semantic
from micro_sam.v2.semantic_segmentation import get_semantic_model
from micro_sam.v2.util import export_custom_qlora_sam2_model, get_sam2_model

PEFT_KWARGS = {"rank": 4, "quantize": True}


def get_loaders(loader_function, args, val_kwargs, **kwargs):
    paths = sorted(glob(os.path.join(args.input_path, "*.h5")))
    if len(paths) < 4:
        raise ValueError(f"Expected at least 4 h5 files in '{args.input_path}', found {len(paths)}.")
    kwargs.update(raw_key=args.raw_key, label_key=args.label_key, patch_shape=(512, 512), num_workers=0)
    train_loader = loader_function(raw_paths=paths[:-2], label_paths=paths[:-2], n_samples=8, **kwargs)
    val_loader = loader_function(raw_paths=paths[-2:], label_paths=paths[-2:], n_samples=2, **val_kwargs, **kwargs)
    return {"train_loader": train_loader, "val_loader": val_loader}


def get_state(path):
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
    return {k[len("sam."):] if k.startswith("sam.") else k: v for k, v in state.items()}


def check(name, trained, loaded, base, trained_prefix, loaded_prefix="image_encoder."):
    """Compare the exported model with the trained QLoRA model and with the full-precision base model."""
    if not any(".weight.quant_state." in k for k in trained):
        raise RuntimeError(f"{name}: The trained model is not quantized.")
    loaded = {k: v.cpu() for k, v in loaded.items()}
    base = {k: v.cpu() for k, v in base.items()}

    n_lora = 0
    for key, value in trained.items():
        if "w_a_linear" not in key and "w_b_linear" not in key:
            continue
        key = key.replace(trained_prefix, loaded_prefix, 1)
        if not torch.equal(loaded[key], value):
            raise RuntimeError(f"{name}: The LoRA layer '{key}' was not exported correctly.")
        if "w_b_linear" in key and not value.any():
            raise RuntimeError(f"{name}: The LoRA layer '{key}' was not trained.")
        n_lora += 1
    if n_lora == 0:
        raise RuntimeError(f"{name}: The trained model has no LoRA layers.")

    n_encoder = 0
    for key, value in loaded.items():
        if not key.startswith(loaded_prefix) or "w_a_linear" in key or "w_b_linear" in key:
            continue
        base_key = "image_encoder." + key[len(loaded_prefix):].replace(".qkv_proj", "").replace(".mlp_layer", "")
        if not torch.equal(value, base[base_key]):
            raise RuntimeError(f"{name}: The encoder weight '{key}' differs from the base model.")
        n_encoder += 1

    n_other = 0
    for key, value in trained.items():
        if key.startswith(trained_prefix) or key not in loaded:
            continue
        if not torch.equal(loaded[key], value):
            raise RuntimeError(f"{name}: The finetuned weight '{key}' was not exported correctly.")
        n_other += 1
    print(f"PASSED {name}: {n_lora} LoRA, {n_encoder} encoder and {n_other} other tensors are correct.", flush=True)


def check_sam1(args):
    base = get_sam_model("vit_b", device="cpu", return_sam=True)[1].state_dict()
    train_kwargs = dict(
        model_type="vit_b", n_iterations=args.n_iterations, save_root=args.save_root, lr=1e-4, peft_kwargs=PEFT_KWARGS,
    )

    name = "qlora_sam1_interactive"
    loaders = get_loaders(
        default_sam_loader, args, {"is_train": False}, with_segmentation_decoder=False, batch_size=1
    )
    train_sam(
        name=name, n_objects_per_batch=3, n_sub_iteration=2, with_segmentation_decoder=False,
        verify_n_labels_in_loader=None, **loaders, **train_kwargs,
    )
    path = os.path.join(args.save_root, "checkpoints", name, "latest.pt")
    exported_path = os.path.join(args.save_root, f"{name}.pt")
    export_custom_qlora_model(None, path, "vit_b", exported_path)
    _, sam = get_sam_model(
        "vit_b", checkpoint_path=exported_path, return_sam=True, device="cpu", peft_kwargs=PEFT_KWARGS
    )
    check(name, get_state(path), sam.state_dict(), base, "image_encoder.")

    name = "qlora_sam1_instance_segmentation"
    loaders = get_loaders(
        default_sam_loader, args, {"is_train": False}, with_segmentation_decoder=True, batch_size=1,
        train_instance_segmentation_only=True,
    )
    train_instance_segmentation(name=name, **loaders, **train_kwargs)
    path = os.path.join(args.save_root, "checkpoints", name, "latest.pt")
    lora_path = os.path.join(args.save_root, f"{name}_lora.pt")
    exported_path = os.path.join(args.save_root, f"{name}.pt")
    export_custom_qlora_model(None, path, "vit_b", lora_path)
    export_instance_segmentation_model(lora_path, exported_path, "vit_b")
    predictor, decoder = get_predictor_and_decoder("vit_b", exported_path, device="cpu", peft_kwargs=PEFT_KWARGS)
    loaded = {**predictor.model.state_dict(), **decoder.state_dict()}
    check(name, get_state(path), loaded, base, "encoder.")


def check_sam2(args):
    base = get_sam2_model("hvit_t", device="cpu").state_dict()
    trainings = {
        "interactive": (train_sam2, {"max_num_objects": 3}, {}),
        "automatic": (train_automatic, {}, {}),
        "semantic": (train_semantic, {"num_classes": 3}, {"num_classes": 3}),
    }
    for mode, (train_function, train_kwargs, loader_kwargs) in trainings.items():
        name = f"qlora_sam2_{mode}"
        loaders = get_loaders(default_sam2_loader, args, {"is_train": False}, mode=mode, **loader_kwargs)
        train_function(
            name=name, model_type="hvit_t", n_iterations=args.n_iterations, save_root=args.save_root, lr=1e-4,
            peft_kwargs=PEFT_KWARGS, **loaders, **train_kwargs,
        )
        path = os.path.join(args.save_root, "checkpoints", name, "latest.pt")
        exported_path = os.path.join(args.save_root, f"{name}.pt")
        export_custom_qlora_sam2_model(None, path, "hvit_t", exported_path)
        prefix = "image_encoder." if mode == "interactive" else "encoder.inner."
        if mode == "semantic":
            model, loaded_prefix = get_semantic_model(checkpoint_path=exported_path, device="cpu"), prefix
        else:
            model = get_sam2_model("hvit_t", checkpoint_path=exported_path, device="cpu")
            loaded_prefix = "image_encoder."
        check(name, get_state(path), model.state_dict(), base, prefix, loaded_prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input_path", required=True, help="The folder with the h5 files.")
    parser.add_argument("-s", "--save_root", required=True, help="The folder for the checkpoints.")
    parser.add_argument("--raw_key", default="raw", help="The name of the image in the h5 files.")
    parser.add_argument("--label_key", default="labels", help="The name of the segmentation in the h5 files.")
    parser.add_argument("--n_iterations", type=int, default=4, help="The number of training iterations.")
    args = parser.parse_args()

    check_sam1(args)
    check_sam2(args)
    print("PASSED all QLoRA checks.")


if __name__ == "__main__":
    main()
