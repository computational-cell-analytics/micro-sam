from typing import List, Optional

import torch.nn as nn

from micro_sam.models.peft import (
    MLPLoRA, AdaptFormer, FacTSurgery, BiasSurgery, ScaleShiftLayer, ClassicalSurgery,
    AttentionSurgery, SelectiveSurgery, LayerNormSurgery, quantize_linear_layers,
    add_attention_lora, add_mask_decoder_ssf, check_peft_components, get_mask_decoder_blocks,
)


class LoRASurgery(nn.Module):
    """Apply low-rank adaptation to the linear layers of a SAM2 Hiera block or mask decoder block.

    Based on https://github.com/JamesQFreeman/Sam_LoRA/.

    Args:
        rank: The rank of the decomposition matrices for updating weights in each block.
        block: The chosen Hiera block or mask decoder block for implementing LoRA.
        update_matrices: The matrices to update in the block. Choose "q", "k", "v", or "mlp".
    """
    def __init__(self, rank: int, block: nn.Module, update_matrices: Optional[List[str]] = None):
        super().__init__()
        if update_matrices is None:
            update_matrices = ["q", "v"]
        invalid_matrices = set(update_matrices) - {"q", "k", "v", "mlp"}
        if invalid_matrices:
            raise ValueError(f"The update matrix names {sorted(invalid_matrices)} are not valid.")

        self.block = block
        add_attention_lora(rank=rank, block=block, update_matrices=update_matrices)

        # The final attention layer of the mask decoder has no MLP.
        if "mlp" in update_matrices and hasattr(block, "mlp"):
            block.mlp = MLPLoRA(rank=rank, mlp_layer=block.mlp, get_layers=lambda m: (m.layers[0], m.layers[1], m.act))

    def forward(self, x):
        return x


class SSFSurgery(nn.Module):
    """Add scale and shift parameters to each sublayer of a SAM2 Hiera block or mask decoder block.

    Args:
        rank: The unused rank. This argument keeps the PEFT module signatures consistent.
        block: The Hiera block, PatchEmbed or mask decoder block to change.
    """
    def __init__(self, rank: int, block: nn.Module):
        super().__init__()
        self.block = block

        if hasattr(block, "attn"):
            block.attn.qkv = ScaleShiftLayer(block.attn.qkv, block.attn.qkv.out_features)
            block.attn.proj = ScaleShiftLayer(block.attn.proj, block.attn.proj.out_features)
            block.mlp.layers[0] = ScaleShiftLayer(block.mlp.layers[0], block.mlp.layers[0].out_features)
            block.mlp.layers[1] = ScaleShiftLayer(block.mlp.layers[1], block.mlp.layers[1].out_features)
            block.norm1 = ScaleShiftLayer(block.norm1, block.norm1.normalized_shape[0])
            block.norm2 = ScaleShiftLayer(block.norm2, block.norm2.normalized_shape[0])

        elif hasattr(block, "proj"):
            block.proj = ScaleShiftLayer(block.proj, block.proj.out_channels)

        else:
            add_mask_decoder_ssf(block)

    def forward(self, x):
        return x


class PEFT_Sam2(nn.Module):
    """Wrap the SAM2 model for parameter efficient finetuning.

    This class freezes the pretrained weights of the `components` and then applies the PEFT method to them.
    The other parts of the model stay trainable.

    Args:
        model: The Segment Anything 2 model.
        rank: The rank for low-rank adaptation.
        peft_module: The wrapper for the PEFT method.
        attention_layers_to_update: The blocks that use the PEFT method. The default is all blocks.
        quantize: The flag that enables 4-bit encoder precision. This option needs CUDA and bitsandbytes.
        components: The model components that use the PEFT method, "image_encoder" and / or "mask_decoder".
            The default is the image encoder.
            Use `freeze` in the training functions to also freeze other parts of the model.
        module_kwargs: The extra arguments for the PEFT module.
    """

    def __init__(
        self,
        model: nn.Module,
        rank: Optional[int] = None,
        peft_module: nn.Module = LoRASurgery,
        attention_layers_to_update: Optional[List[int]] = None,
        quantize: bool = False,
        components: Optional[List[str]] = None,
        **module_kwargs,
    ):
        super().__init__()
        if components is None:
            components = ["image_encoder"]

        if issubclass(peft_module, (LoRASurgery, FacTSurgery)) and (not rank or rank <= 0):
            raise RuntimeError(f"The rank {rank} is not valid for {peft_module.__name__}. Pass a positive integer.")

        valid_modules = (LoRASurgery, FacTSurgery, SelectiveSurgery, SSFSurgery, AdaptFormer)
        if not issubclass(peft_module, valid_modules):
            raise ValueError(f"The PEFT module {peft_module.__name__} is not valid.")
        check_peft_components(components, attention_layers_to_update)

        encoder_blocks = model.image_encoder.trunk.blocks

        if attention_layers_to_update:
            self.peft_layers = attention_layers_to_update
        else:
            self.peft_layers = list(range(len(encoder_blocks)))

        self.peft_module = peft_module
        self.peft_blocks = []

        if quantize:
            quantize_linear_layers(model.image_encoder)

        # The quantized layers cannot be trained.
        if "image_encoder" in components or quantize:
            for param in model.image_encoder.parameters():
                param.requires_grad = False

        if issubclass(self.peft_module, SSFSurgery) and "image_encoder" in components:
            self.peft_blocks.append(self.peft_module(rank=rank, block=model.image_encoder.trunk.patch_embed))

        if attention_layers_to_update and (set(attention_layers_to_update) - set(list(range(len(encoder_blocks))))):
            raise ValueError(
                f"The Hiera block ids {attention_layers_to_update} are not valid "
                f"for a model with {len(encoder_blocks)} blocks."
            )

        blocks = []
        if "image_encoder" in components:  # Only the chosen layers.
            blocks.extend(blk for i, blk in enumerate(encoder_blocks) if i in self.peft_layers)

        if "mask_decoder" in components:
            for param in model.sam_mask_decoder.parameters():
                param.requires_grad = False
            # The final attention layer has no MLP, which AdaptFormer needs.
            with_final_attention = not issubclass(self.peft_module, AdaptFormer)
            blocks.extend(get_mask_decoder_blocks(model.sam_mask_decoder, with_final_attention))

        for blk in blocks:
            if issubclass(self.peft_module, SelectiveSurgery):
                self.peft_blocks.append(self.peft_module(block=blk))
            else:
                self.peft_blocks.append(self.peft_module(rank=rank, block=blk, **module_kwargs))

        self.peft_blocks = nn.ModuleList(self.peft_blocks)
        self.sam = model

    def forward(self, *args, **kwargs):
        return self.sam(*args, **kwargs)


PEFT_MODULES = {
    cls.__name__: cls
    for cls in (
        LoRASurgery, FacTSurgery, SSFSurgery, AdaptFormer,
        ClassicalSurgery, AttentionSurgery, BiasSurgery, LayerNormSurgery,
    )
}
