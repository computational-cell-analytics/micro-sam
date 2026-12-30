"""Shared modules for parameter efficient finetuning (PEFT) of SAM and SAM2."""
import math
from typing import Callable, Dict, List, Optional, Tuple, Union

try:
    import bitsandbytes as bnb
    HAVE_BITSANDBYTES = True
except ImportError:
    HAVE_BITSANDBYTES = False

import torch
import torch.nn as nn


PEFT_COMPONENTS = ("image_encoder", "mask_decoder")


def quantize_linear_layers(image_encoder: nn.Module):
    """Replace each linear layer with a 4-bit bitsandbytes layer.

    Args:
        image_encoder: The image encoder module whose linear layers are quantized in place.
    """
    if not HAVE_BITSANDBYTES:
        raise ModuleNotFoundError("'bitsandbytes' is not available. Install it with 'pip install bitsandbytes'.")

    for name, module in image_encoder.named_modules():
        if isinstance(module, torch.nn.Linear):
            *parent_path, layer_name = name.split(".")
            parent_module = image_encoder

            for sub_module in parent_path:
                parent_module = getattr(parent_module, sub_module)

            linear_q = bnb.nn.Linear4bit(
                module.in_features,
                module.out_features,
                bias=False if module.bias is None else True,
            )
            linear_q.weight = bnb.nn.Params4bit(data=module.weight, requires_grad=False)
            if module.bias is not None:
                linear_q.bias = torch.nn.Parameter(module.bias, requires_grad=module.bias.requires_grad)

            setattr(parent_module, layer_name, linear_q)


class AttentionLoRA(nn.Module):
    """Low-rank adaptation on a fused qkv projection.

    This module supports the symmetric SAM projection and the asymmetric SAM2 Hiera projection.

    Args:
        rank: The rank of the decomposition matrices for updating weights in each attention layer.
        block: The chosen qkv projection layer for implementing LoRA.
        update_matrices: The matrices to update in the attention layer. Choose "q", "k", or "v".
    """
    def __init__(self, rank: int, block: nn.Module, update_matrices: Optional[List[str]] = None):
        super().__init__()
        if update_matrices is None:
            update_matrices = ["q", "v"]
        self.qkv_proj = block
        self.in_dim = block.in_features
        self.out_dim = block.out_features // 3
        self.alpha = 1  # The experiments gave the best results with alpha set to 1.
        self.rank = rank

        # By default, we follow LoRA's recommended setup, i.e. update the "q" and "v" matrices.
        if "q" in update_matrices:
            self.w_a_linear_q = nn.Linear(self.in_dim, self.rank, bias=False)
            self.w_b_linear_q = nn.Linear(self.rank, self.out_dim, bias=False)

        if "v" in update_matrices:
            self.w_a_linear_v = nn.Linear(self.in_dim, self.rank, bias=False)
            self.w_b_linear_v = nn.Linear(self.rank, self.out_dim, bias=False)

        if "k" in update_matrices:
            self.w_a_linear_k = nn.Linear(self.in_dim, self.rank, bias=False)
            self.w_b_linear_k = nn.Linear(self.rank, self.out_dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        if hasattr(self, "w_a_linear_q"):
            nn.init.kaiming_uniform_(self.w_a_linear_q.weight, a=math.sqrt(5))
            nn.init.zeros_(self.w_b_linear_q.weight)

        if hasattr(self, "w_a_linear_v"):
            nn.init.kaiming_uniform_(self.w_a_linear_v.weight, a=math.sqrt(5))
            nn.init.zeros_(self.w_b_linear_v.weight)

        if hasattr(self, "w_a_linear_k"):
            nn.init.kaiming_uniform_(self.w_a_linear_k.weight, a=math.sqrt(5))
            nn.init.zeros_(self.w_b_linear_k.weight)

    def forward(self, x):
        qkv = self.qkv_proj(x)  # (..., 3 * out_dim)
        d = self.out_dim

        new_q = self.alpha * self.w_b_linear_q(self.w_a_linear_q(x)) if hasattr(self, "w_a_linear_q") else 0
        new_v = self.alpha * self.w_b_linear_v(self.w_a_linear_v(x)) if hasattr(self, "w_a_linear_v") else 0
        new_k = self.alpha * self.w_b_linear_k(self.w_a_linear_k(x)) if hasattr(self, "w_a_linear_k") else 0
        qkv = torch.cat([qkv[..., :d] + new_q, qkv[..., d:2 * d] + new_k, qkv[..., 2 * d:] + new_v], dim=-1)

        return qkv


class LinearLoRA(nn.Module):
    """Low-rank adaptation on a single linear layer.

    Args:
        rank: The rank of the decomposition matrices.
        layer: The linear layer for implementing LoRA.
    """
    def __init__(self, rank: int, layer: nn.Module):
        super().__init__()
        self.linear_proj = layer
        self.rank = rank
        self.w_a_linear = nn.Linear(layer.in_features, rank, bias=False)
        self.w_b_linear = nn.Linear(rank, layer.out_features, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.w_a_linear.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_b_linear.weight)

    def forward(self, x):
        return self.linear_proj(x) + self.w_b_linear(self.w_a_linear(x))


def get_mask_decoder_attention(block: nn.Module) -> List[nn.Module]:
    """Get the attention layers of a mask decoder block. They have the same names in SAM and SAM2.

    Args:
        block: The mask decoder block or the final attention layer of the mask decoder.

    Returns:
        The attention layers, with the projections 'q_proj', 'k_proj', 'v_proj' and 'out_proj'.
    """
    if hasattr(block, "q_proj"):  # The final attention layer of the mask decoder.
        return [block]
    return [block.self_attn, block.cross_attn_token_to_image, block.cross_attn_image_to_token]


def add_attention_lora(rank: int, block: nn.Module, update_matrices: List[str]) -> None:
    """Add LoRA to the attention layers of an image encoder block or of a mask decoder block.

    The blocks of the image encoder have one fused qkv projection. The mask decoder has separate projections.

    Args:
        rank: The rank of the decomposition matrices.
        block: The image encoder block, the mask decoder block or the final attention layer of the mask decoder.
        update_matrices: The matrices to update in the attention layers. Choose "q", "k", or "v".
    """
    if hasattr(block, "attn"):
        block.attn.qkv = AttentionLoRA(rank=rank, block=block.attn.qkv, update_matrices=update_matrices)
        return

    for attention in get_mask_decoder_attention(block):
        for matrix in ("q", "k", "v"):
            if matrix in update_matrices:
                name = f"{matrix}_proj"
                setattr(attention, name, LinearLoRA(rank=rank, layer=getattr(attention, name)))


def get_mask_decoder_blocks(mask_decoder: nn.Module, with_final_attention: bool = True) -> List[nn.Module]:
    """Get the blocks of a SAM or SAM2 mask decoder that PEFT methods can change.

    Args:
        mask_decoder: The mask decoder.
        with_final_attention: The flag that includes the final attention layer. This layer has no MLP.

    Returns:
        The transformer blocks and the final attention layer.
    """
    transformer = mask_decoder.transformer
    return [*transformer.layers, *([transformer.final_attn_token_to_image] if with_final_attention else [])]


class MLPLoRA(nn.Module):
    """Low-rank adaptation on a two-layer feed forward block.

    The `get_layers` function supports the different MLP layouts in SAM and SAM2.

    Args:
        rank: The rank of the decomposition matrices for updating weights in each feed forward layer.
        mlp_layer: The chosen MLP layer for implementing LoRA.
        get_layers: Callable mapping `mlp_layer` to the tuple `(lin1, lin2, activation)`.
    """
    def __init__(self, rank: int, mlp_layer: nn.Module, get_layers: Callable):
        super().__init__()
        self.mlp_layer = mlp_layer
        self.get_layers = get_layers
        self.rank = rank
        lin1, lin2, _ = get_layers(mlp_layer)
        self.w_a_linear_1 = nn.Linear(lin1.in_features, rank, bias=False)
        self.w_b_linear_1 = nn.Linear(rank, lin1.out_features, bias=False)
        self.w_a_linear_2 = nn.Linear(lin2.in_features, rank, bias=False)
        self.w_b_linear_2 = nn.Linear(rank, lin2.out_features, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.w_a_linear_1.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_a_linear_2.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_b_linear_1.weight)
        nn.init.zeros_(self.w_b_linear_2.weight)

    def forward(self, x):
        lin1, lin2, activation = self.get_layers(self.mlp_layer)
        x = lin1(x) + self.w_b_linear_1(self.w_a_linear_1(x))
        x = activation(x)
        x = lin2(x) + self.w_b_linear_2(self.w_a_linear_2(x))
        return x


class ScaleShiftLayer(nn.Module):
    """Wraps a layer to apply learnable per-channel scale and shift to its output (used by SSF)."""
    def __init__(self, layer, dim):
        super().__init__()
        self.layer = layer
        self.scale = nn.Parameter(torch.normal(mean=1.0, std=0.02, size=(dim,)))
        self.shift = nn.Parameter(torch.normal(mean=0.0, std=0.02, size=(dim,)))
        # The UNETR in torch_em reads the channels of the patch embedding.
        if isinstance(layer, nn.Conv2d):
            self.in_channels, self.out_channels = layer.in_channels, layer.out_channels

    def forward(self, x):
        x = self.layer(x)
        assert self.scale.shape == self.shift.shape
        if x.shape[-1] == self.scale.shape[0]:
            return x * self.scale + self.shift
        elif x.shape[1] == self.scale.shape[0]:
            return x * self.scale.view(1, -1, 1, 1) + self.shift.view(1, -1, 1, 1)
        else:
            raise ValueError(
                f"The input shape {tuple(x.shape)} does not match the scale shape {tuple(self.scale.shape)}."
            )


def add_mask_decoder_ssf(block: nn.Module) -> None:
    """Add scale and shift parameters to each sublayer of a SAM or SAM2 mask decoder block.

    Args:
        block: The mask decoder block or the final attention layer of the mask decoder.
    """
    for attention in get_mask_decoder_attention(block):
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            layer = getattr(attention, name)
            setattr(attention, name, ScaleShiftLayer(layer, layer.out_features))

    if not hasattr(block, "mlp"):  # The final attention layer has no other sublayers.
        return

    # SAM and SAM2 use different attributes for the MLP layers.
    mlp, names = (block.mlp, ("lin1", "lin2")) if hasattr(block.mlp, "lin1") else (block.mlp.layers, ("0", "1"))
    for name in names:
        layer = getattr(mlp, name)
        setattr(mlp, name, ScaleShiftLayer(layer, layer.out_features))
    for name in ("norm1", "norm2", "norm3", "norm4"):
        layer = getattr(block, name)
        setattr(block, name, ScaleShiftLayer(layer, layer.normalized_shape[0]))


class SelectiveSurgery(nn.Module):
    """Allow gradient updates for selected parameters."""
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def allow_gradient_update_for_parameters(
        self,
        prefix: Optional[List[str]] = None,
        suffix: Optional[List[str]] = None,
        infix: Optional[List[str]] = None,
    ):
        """Allow gradient updates for parameter names that match the filters.

        Args:
            prefix: Matches the part of parameter name in front.
            suffix: Matches the part of parameter name at the end.
            infix: Matches parts of parameter name occurring in between.
        """
        for k, v in self.block.named_parameters():
            if prefix is not None and k.startswith(tuple(prefix)):
                v.requires_grad = True

            if suffix is not None and k.endswith(tuple(suffix)):
                v.requires_grad = True

            if infix is not None:
                for per_infix in infix:
                    if k.find(per_infix) != -1:
                        v.requires_grad = True

    def forward(self, x):
        return x


class AttentionSurgery(SelectiveSurgery):
    """Allow gradient updates for parameters in attention layers."""

    def __init__(self, block: nn.Module):
        super().__init__(block=block)
        # The image encoder uses "attn". The mask decoder uses the other names.
        self.allow_gradient_update_for_parameters(
            prefix=["attn", "self_attn", "cross_attn", "q_proj", "k_proj", "v_proj", "out_proj"]
        )


class BiasSurgery(SelectiveSurgery):
    """Allow gradient updates for bias parameters."""

    def __init__(self, block: nn.Module):
        super().__init__(block=block)
        self.allow_gradient_update_for_parameters(suffix=["bias"])


class LayerNormSurgery(SelectiveSurgery):
    """Allow gradient updates for parameters in normalization layers."""

    def __init__(self, block: nn.Module):
        super().__init__(block=block)
        self.allow_gradient_update_for_parameters(infix=["norm1", "norm2", "norm3", "norm4"])


class ClassicalSurgery(SelectiveSurgery):
    """Allow gradient updates for all parameters in selected blocks."""

    def __init__(self, block: nn.Module):
        super().__init__(block=block)
        self.block = block

        for k, v in self.block.named_parameters():
            v.requires_grad = True

    def forward(self, x):
        return x


class AttentionFacT(nn.Module):
    """Factorized attention on a fused qkv projection.

    Based on https://github.com/cchen-cc/MA-SAM/blob/main/MA-SAM/sam_fact_tt_image_encoder.py.
    This module supports the symmetric SAM projection and the asymmetric SAM2 Hiera projection.

    Args:
        rank: The rank of the decomposition matrices for updating weights in each attention layer.
        block: The chosen qkv projection layer for implementing FacT.
        dropout: The dropout rate for the factorized attention.
    """
    def __init__(self, rank: int, block: nn.Module, dropout: Optional[float] = 0.1):
        super().__init__()
        self.qkv_proj = block
        self.in_dim = self.qkv_proj.in_features
        self.out_dim = self.qkv_proj.out_features // 3

        self.q_FacTs = nn.Linear(rank, rank, bias=False)
        self.v_FacTs = nn.Linear(rank, rank, bias=False)

        self.dropout = dropout
        if self.dropout is not None:
            self.dp_q = nn.Dropout(self.dropout)
            self.dp_v = nn.Dropout(self.dropout)

        self.FacTu = nn.Linear(self.in_dim, rank, bias=False)
        self.FacTv = nn.Linear(rank, self.out_dim, bias=False)
        nn.init.zeros_(self.FacTv.weight)

    def forward(self, x):
        qkv = self.qkv_proj(x)
        d = self.out_dim

        new_q = self.q_FacTs(self.FacTu(x))
        new_v = self.v_FacTs(self.FacTu(x))

        if self.dropout is not None:
            new_q = self.dp_q(new_q)
            new_v = self.dp_v(new_v)

        new_q = self.FacTv(new_q)
        new_v = self.FacTv(new_v)

        # The learning rate controls the scale, so the scaling factor is 1.
        qkv = torch.cat([qkv[..., :d] + new_q, qkv[..., d:2 * d], qkv[..., 2 * d:] + new_v], dim=-1)

        return qkv


class LinearFacT(nn.Module):
    """Factorized update of a single linear layer.

    Args:
        layer: The linear layer for implementing FacT.
        FacTu: The first factor. The query and value projections of an attention layer share it.
        FacTv: The last factor. The query and value projections of an attention layer share it.
        dropout: The dropout rate for the factorized update.
    """
    def __init__(self, layer: nn.Module, FacTu: nn.Linear, FacTv: nn.Linear, dropout: Optional[float] = 0.1):
        super().__init__()
        rank = FacTu.out_features
        self.linear_proj = layer
        self.FacTu = FacTu
        self.FacTs = nn.Linear(rank, rank, bias=False)
        self.FacTv = FacTv
        self.dp = nn.Identity() if dropout is None else nn.Dropout(dropout)

    def forward(self, x):
        return self.linear_proj(x) + self.FacTv(self.dp(self.FacTs(self.FacTu(x))))


class FacTSurgery(nn.Module):
    """Apply factorized attention to the attention layers of an image encoder block or of a mask decoder block.

    Args:
        rank: The rank of the decomposition matrices for updating weights in each attention layer.
        block: The image encoder block, the mask decoder block or the final attention layer of the mask decoder.
        dropout: The dropout rate for the factorized attention.
    """
    def __init__(self, rank: int, block: nn.Module, dropout: Optional[float] = 0.1):
        super().__init__()
        self.block = block

        if hasattr(block, "attn"):
            block.attn.qkv = AttentionFacT(rank=rank, block=block.attn.qkv, dropout=dropout)
            return

        for attention in get_mask_decoder_attention(block):
            FacTu = nn.Linear(attention.q_proj.in_features, rank, bias=False)
            FacTv = nn.Linear(rank, attention.q_proj.out_features, bias=False)
            nn.init.zeros_(FacTv.weight)
            attention.q_proj = LinearFacT(attention.q_proj, FacTu, FacTv, dropout)
            attention.v_proj = LinearFacT(attention.v_proj, FacTu, FacTv, dropout)

    def forward(self, x):
        return x


class AdaptFormer(nn.Module):
    """Adds an AdaptFormer module in place of the MLP layers.

    Args:
        rank: The rank is not used in this class but kept here for consistency.
        block: The chosen encoder block for implementing AdaptFormer.
        alpha: The value that scales the adapter path. Pass a number or `"learnable_scalar"`.
        dropout: The dropout rate for the dropout layer between the down and up projection layer.
        projection_size: The size of the projection layer.
    """
    def __init__(
        self,
        rank: int,
        block: nn.Module,
        alpha: Optional[Union[str, float]] = "learnable_scalar",  # Preliminary experiments support this value.
        dropout: Optional[float] = None,  # Preliminary experiments show no clear benefit.
        projection_size: int = 64,  # Preliminary experiments support this value.
    ):
        super().__init__()

        self.mlp_proj = block.mlp
        # SAM and SAM2 use different attributes for the first MLP layer.
        self.n_embd = block.mlp.lin1.in_features if hasattr(block.mlp, "lin1") else block.mlp.layers[0].in_features

        if alpha == 'learnable_scalar':
            self.alpha = nn.Parameter(torch.ones(1))
        else:
            self.alpha = alpha

        self.projection_size = projection_size
        self.dropout = dropout

        self.down_proj = nn.Linear(self.n_embd, self.projection_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.projection_size, self.n_embd)

        block.mlp = self

        if self.dropout is not None:
            self.dropout_layer = nn.Dropout(self.dropout)

        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        mlp_output = self.mlp_proj(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)

        if self.dropout is not None:
            down = self.dropout_layer(down)

        up = self.up_proj(down)
        up = up * self.alpha
        output = up + mlp_output

        return output


def check_peft_components(components: List[str], attention_layers_to_update: Optional[List[int]] = None) -> None:
    """Check the model components that a PEFT method is applied to.

    Args:
        components: The component names, a subset of `PEFT_COMPONENTS`.
        attention_layers_to_update: The selected image encoder blocks, or None.

    Raises:
        ValueError: If the components are not valid.
    """
    if not components or set(components) - set(PEFT_COMPONENTS):
        raise ValueError(f"The PEFT components {components} are not valid. Choose from {list(PEFT_COMPONENTS)}.")
    if attention_layers_to_update and "image_encoder" not in components:
        raise ValueError("'attention_layers_to_update' selects image encoder blocks, so it needs 'image_encoder'.")


def check_peft_freeze(peft_kwargs: Optional[dict], freeze: List[str], parameter_prefixes: Dict[str, str]) -> None:
    """Check that no component with PEFT layers is frozen, because this also freezes the PEFT layers.

    Args:
        peft_kwargs: The PEFT keyword arguments, or None.
        freeze: The prefixes of the parameter names to freeze.
        parameter_prefixes: The mapping from each PEFT component to the prefix of its parameter names.

    Raises:
        ValueError: If a component with PEFT layers is frozen.
    """
    if not peft_kwargs:
        return
    for component in peft_kwargs.get("components", ["image_encoder"]):
        if parameter_prefixes[component].startswith(tuple(freeze)):
            name = component.replace("_", " ")
            raise ValueError(f"You cannot use PEFT and freeze the {name} at the same time.")


def get_encoder_peft_config(peft_config: Optional[dict]) -> Optional[dict]:
    """Get the part of a serialized PEFT config that belongs to the image encoder.

    Args:
        peft_config: The serialized config (as produced by `serialize_peft_kwargs`), or None.

    Returns:
        The config for a model that has only the image encoder, or None if the encoder has no PEFT layers.
    """
    if not peft_config or "mask_decoder" not in peft_config.get("components", []):
        return peft_config
    if "image_encoder" not in peft_config["components"]:
        return None
    return {**peft_config, "components": ["image_encoder"]}


def restore_qlora_encoder(
    model_state: Dict[str, torch.Tensor], base_state: Dict[str, torch.Tensor], prefixes: Tuple[str, ...],
) -> Dict[str, torch.Tensor]:
    """Replace the quantized image encoder weights of a QLoRA model with the full-precision base weights.

    Args:
        model_state: The weights of the finetuned QLoRA model.
        base_state: The weights of the base model, with the image encoder under 'image_encoder.'.
        prefixes: The possible prefixes of the image encoder weights in `model_state`.

    Returns:
        The weights with a full-precision image encoder and all finetuned parameters.

    Raises:
        ValueError: If `model_state` has no image encoder under one of the prefixes, or if its image encoder has
            trained parameters other than LoRA layers.
    """
    prefix = next((p for p in prefixes if any(k.startswith(p) for k in model_state)), None)
    if prefix is None:
        raise ValueError(f"The finetuned model has no image encoder weights. Expected one of the prefixes {prefixes}.")

    # Only the image encoder is quantized, so all other finetuned parameters stay as they are.
    restored = {k: v for k, v in model_state.items() if not k.startswith(prefix)}
    lora = {
        k: v for k, v in model_state.items()
        if k.startswith(prefix) and any(f"{layer}.w_{ab}_linear" in k for layer in ("qkv", "mlp") for ab in "ab")
    }
    restored.update(lora)

    # LoRA wraps the original layers, which renames their weights.
    adapted = {k.split(".w_")[0] for k in lora}
    base_prefix = "image_encoder."
    encoder = {}
    for k, v in base_state.items():
        if not k.startswith(base_prefix):
            continue
        k = prefix + k[len(base_prefix):]
        for layer, wrapped in ((".qkv", "qkv_proj"), (".mlp", "mlp_layer")):
            head, separator, tail = k.partition(layer + ".")
            if separator and head + layer in adapted:
                k = f"{head}{layer}.{wrapped}.{tail}"
        encoder[k] = v

    # bitsandbytes stores its settings as '<layer>.weight.<setting>'.
    quantized = {k.split(".weight.")[0] for k in model_state if ".weight." in k}
    for k, v in model_state.items():
        if not k.startswith(prefix) or k in lora or ".weight." in k:
            continue
        if k not in encoder:
            raise ValueError(f"The export supports only LoRA, but the image encoder has the parameter '{k}'.")
        # The frozen parameters that are not quantized must be the same as in the base model.
        if k.rsplit(".", 1)[0] not in quantized and not torch.equal(v.cpu(), encoder[k].cpu()):
            raise ValueError(
                f"The image encoder parameter '{k}' differs from the base model. Either the base model is not the one "
                "that the training started from, or the training used a PEFT method other than LoRA."
            )
    restored.update(encoder)
    return restored


def serialize_peft_kwargs(peft_kwargs: Optional[dict]) -> Optional[dict]:
    """Convert `peft_kwargs` to a dictionary that a checkpoint can store.

    Args:
        peft_kwargs: The PEFT keyword arguments, or None.

    Returns:
        The serialized config, or None if `peft_kwargs` is empty.
    """
    if not peft_kwargs:
        return None
    serialized = dict(peft_kwargs)
    module = serialized.get("peft_module")
    if module is not None and not isinstance(module, str):
        serialized["peft_module"] = module.__name__
    return serialized


def deserialize_peft_kwargs(config: Optional[dict], module_registry: dict) -> Optional[dict]:
    """Build `peft_kwargs` from a saved configuration.

    Args:
        config: The serialized config (as produced by `serialize_peft_kwargs`), or None.
        module_registry: The mapping from each PEFT module name to its class.

    Returns:
        The deserialized `peft_kwargs`, or None if `config` is empty.
    """
    if not config:
        return None
    deserialized = dict(config)
    module = deserialized.get("peft_module")
    if isinstance(module, str):
        if module not in module_registry:
            raise ValueError(f"Unknown PEFT module '{module}'. Known modules: {sorted(module_registry)}")
        deserialized["peft_module"] = module_registry[module]
    return deserialized
