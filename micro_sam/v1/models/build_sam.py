# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# https://github.com/facebookresearch/segment-anything/

#
# NOTE: This code has been adapted from Segment Anything.
# - https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/build_sam.py
# This is done in favor of exposing some of the model's hard-coded input parameters for:
# - downstream applications (eg. updating the "num_multimask_outputs" for multi-class semantic segmentation)
#

from functools import partial
from typing import OrderedDict

import torch

from segment_anything.modeling import Sam, ImageEncoderViT, PromptEncoder, MaskDecoder, TwoWayTransformer


def _validate_model_type(state: OrderedDict) -> str:
    # We compare the 'embed_dim' values in the patch embedding stage.
    # The PEFT method SSF wraps the patch embedding, which renames its weight.
    names = ("image_encoder.patch_embed.proj.weight", "image_encoder.patch_embed.proj.layer.weight")
    patch_embed = next((state[name] for name in names if name in state), None)
    if patch_embed is not None:  # for all OG SAM models.
        embed_dim_size = patch_embed.shape[0]

        # Mapping for SAM models based on 'embed_dim'.
        # NOTE: We can make this more flexible to subject this to the 'depth' as well.
        embed_dim_combinations = {768: "vit_b", 1024: "vit_l", 1280: "vit_h"}
        _provided_model_type = embed_dim_combinations[embed_dim_size]

    else:  # for MobileSAM (vit-tiny) models.
        _provided_model_type = "vit_t"

    return _provided_model_type


def build_sam_vit_h(checkpoint=None, num_multimask_outputs=3, image_size=1024):
    return _build_sam(
        encoder_embed_dim=1280,
        encoder_depth=32,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
        checkpoint=checkpoint,
        num_multimask_outputs=num_multimask_outputs,
        image_size=image_size,
    )


build_sam = build_sam_vit_h


def build_sam_vit_l(checkpoint=None, num_multimask_outputs=3, image_size=1024):
    return _build_sam(
        encoder_embed_dim=1024,
        encoder_depth=24,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[5, 11, 17, 23],
        checkpoint=checkpoint,
        num_multimask_outputs=num_multimask_outputs,
        image_size=image_size,
    )


def build_sam_vit_b(checkpoint=None, num_multimask_outputs=3, image_size=1024):
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
        checkpoint=checkpoint,
        num_multimask_outputs=num_multimask_outputs,
        image_size=image_size,
    )


sam_model_registry = {
    "default": build_sam_vit_h,
    "vit_h": build_sam_vit_h,
    "vit_l": build_sam_vit_l,
    "vit_b": build_sam_vit_b,
}


def _build_sam(
    encoder_embed_dim,
    encoder_depth,
    encoder_num_heads,
    encoder_global_attn_indexes,
    checkpoint=None,
    num_multimask_outputs=3,
    image_size=1024,
):
    prompt_embed_dim = 256
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=num_multimask_outputs,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )

    sam.eval()
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            state_dict = torch.load(f)
        sam.load_state_dict(state_dict)

    return sam
