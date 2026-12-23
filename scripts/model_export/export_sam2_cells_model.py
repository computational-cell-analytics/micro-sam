"""Export a jointly-trained SAM2 + Hiera-U checkpoint into loadable micro-sam weights.

The joint trainer (`micro_sam.v2.training.joint_sam2_trainer`) stores a single torch_em checkpoint with the
interactive SAM2 weights ('model_state'), the Hiera-U decoder ('decoder_state', 'decoder_config' and
'encoder_model_type') and the state of the trainer (optimizer, datasets, ...). This script splits it into two files
without the trainer state, which can be registered in `micro_sam.v2.util.models`:

- `<name>.pt` -> {'model': <SAM2 weights>, 'model_type': 'hvit_t'} (interactive predictor)
- `<name>_decoder.pt` -> the three decoder entries, see `micro_sam.v2.instance_segmentation.get_decoder`

Both files load with `weights_only=True`.
"""

import os
import argparse
from collections import OrderedDict

import torch
import xxhash

from micro_sam.v2.training.decoder_training import load_decoder_checkpoint


def _strip_ddp_prefix(state_dict):
    """Remove a leading 'module.' from keys, in case the checkpoint was saved DDP-wrapped."""
    return OrderedDict(
        (k[len("module."):] if k.startswith("module.") else k, v) for k, v in state_dict.items()
    )


def _compute_xxh128(path):
    """Compute the xxh128 hash of a file, matching the format used by the micro-sam registry."""
    hasher = xxhash.xxh128()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return f"xxh128:{hasher.hexdigest()}"


def export_joint_model(checkpoint_path, output_folder, name, base_model_type):
    """Split a joint SAM2 + Hiera-U checkpoint into a predictor file and a decoder file.

    Args:
        checkpoint_path: Path to the joint trainer checkpoint (e.g. 'best.pt').
        output_folder: Directory where the exported files are written.
        name: Base name for the exported files, e.g. 'hvit_t_cells'.
        base_model_type: The SAM2 backbone the model was trained from, e.g. 'hvit_t'.

    Returns:
        A dict mapping each registry key to (filepath, xxh128 hash).
    """
    state = load_decoder_checkpoint(checkpoint_path)
    decoder_keys = ("decoder_state", "decoder_config", "encoder_model_type")
    missing = [key for key in ("model_state", *decoder_keys) if key not in state]
    if missing:
        raise RuntimeError(f"Expected a joint checkpoint with a Hiera-U decoder. The entries {missing} are missing.")

    model_state = _strip_ddp_prefix(state["model_state"])

    os.makedirs(output_folder, exist_ok=True)
    encoder_path = os.path.join(output_folder, f"{name}.pt")
    decoder_path = os.path.join(output_folder, f"{name}_decoder.pt")

    # The interactive predictor file mirrors a native SAM2 checkpoint: weights under 'model'.
    torch.save({"model": model_state, "model_type": base_model_type}, encoder_path)
    torch.save({key: state[key] for key in decoder_keys}, decoder_path)

    return {
        name: (encoder_path, _compute_xxh128(encoder_path)),
        f"{name}_decoder": (decoder_path, _compute_xxh128(decoder_path)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c", "--checkpoint", required=True, help="Path to the joint SAM2 + Hiera-U trainer checkpoint.",
    )
    parser.add_argument(
        "-o", "--output_folder", default=".",
        help="Folder where the exported '<name>.pt' and '<name>_decoder.pt' files are written.",
    )
    parser.add_argument("-n", "--name", default="hvit_t_cells", help="Base name for the exported files.")
    parser.add_argument("--base_model_type", default="hvit_t", help="The SAM2 backbone the model was trained from.")
    args = parser.parse_args()

    results = export_joint_model(args.checkpoint, args.output_folder, args.name, args.base_model_type)

    print("Exported the following files. Add these entries to 'micro_sam.v2.util.models':")
    for key, (path, file_hash) in results.items():
        size_mb = os.path.getsize(path) / 1e6
        print(f"{key}: {path} ({size_mb:.1f} MB)")
        print(f"registry hash for {key}: \"{file_hash}\"")


if __name__ == "__main__":
    main()
