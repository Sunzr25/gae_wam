from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
from einops import rearrange, repeat
from safetensors.torch import load_file as load_sft

from .flux2_imports import ensure_flux2_importable


class Flux2VideoExpert(nn.Module):
    """ImageWAM video expert wrapper around the official FLUX.2 transformer."""

    block_protocol = "flux2"

    def __init__(self, transformer: nn.Module, variant: str):
        super().__init__()
        self.transformer = transformer
        self.variant = str(variant)
        self.double_blocks = transformer.double_blocks
        self.single_blocks = transformer.single_blocks
        self.hidden_dim = int(transformer.hidden_size)
        self.num_heads = int(transformer.num_heads)
        self.num_kv_heads = self.num_heads
        self.attn_head_dim = self.hidden_dim // self.num_heads
        self.double_layers = len(self.double_blocks)
        self.single_layers = len(self.single_blocks)
        self.use_gradient_checkpointing = bool(getattr(transformer, "gradient_checkpointing", False))
        self.mask_joint_latents_enabled = False
        self.rgb_latent_channels = int(transformer.img_in.in_features)

    @property
    def blocks(self):
        return list(self.double_blocks) + list(self.single_blocks)

    def enable_mask_joint_latents(self) -> None:
        """Expand FLUX.2 image IO from RGB latents to concatenated RGB-mask latents."""
        if self.mask_joint_latents_enabled:
            return
        transformer = self.transformer
        rgb_channels = int(transformer.img_in.in_features)
        if int(transformer.final_layer.linear.out_features) != rgb_channels:
            raise ValueError(
                "FLUX.2 img_in/final_layer channels must match before mask expansion, got "
                f"{rgb_channels} and {transformer.final_layer.linear.out_features}."
            )

        old_img_in = transformer.img_in
        rng_devices = [old_img_in.weight.device.index] if old_img_in.weight.is_cuda else []

        with torch.random.fork_rng(devices=rng_devices):
            expanded_img_in = nn.Linear(
                rgb_channels * 2,
                int(old_img_in.out_features),
                bias=old_img_in.bias is not None,
                device=old_img_in.weight.device,
                dtype=old_img_in.weight.dtype,
            )
        with torch.no_grad():
            expanded_img_in.weight.zero_()
            expanded_img_in.weight[:, :rgb_channels].copy_(old_img_in.weight)
            if old_img_in.bias is not None:
                expanded_img_in.bias.copy_(old_img_in.bias)
        transformer.img_in = expanded_img_in

        old_out = transformer.final_layer.linear
        rng_devices = [old_out.weight.device.index] if old_out.weight.is_cuda else []

        with torch.random.fork_rng(devices=rng_devices):
            expanded_out = nn.Linear(
                int(old_out.in_features),
                rgb_channels * 2,
                bias=old_out.bias is not None,
                device=old_out.weight.device,
                dtype=old_out.weight.dtype,
            )
        with torch.no_grad():
            expanded_out.weight.zero_()
            expanded_out.weight[:rgb_channels].copy_(old_out.weight)
            if old_out.bias is not None:
                expanded_out.bias.zero_()
                expanded_out.bias[:rgb_channels].copy_(old_out.bias)
        transformer.final_layer.linear = expanded_out
        transformer.in_channels = rgb_channels * 2
        transformer.out_channels = rgb_channels * 2
        self.rgb_latent_channels = rgb_channels
        self.mask_joint_latents_enabled = True

    def adapt_checkpoint_state_for_mask(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        prefix: str,
    ) -> dict[str, torch.Tensor]:
        """Expand legacy RGB-only IO tensors while leaving mask-model checkpoints unchanged."""
        if not self.mask_joint_latents_enabled:
            return state_dict
        adapted = dict(state_dict)
        current = self.state_dict()
        suffixes = (
            "transformer.img_in.weight",
            "transformer.final_layer.linear.weight",
            "transformer.final_layer.linear.bias",
        )
        for suffix in suffixes:
            key = f"{prefix}{suffix}"
            local_key = suffix
            if key not in adapted or local_key not in current:
                continue
            source = adapted[key]
            target = current[local_key]
            if tuple(source.shape) == tuple(target.shape):
                continue
            expanded = torch.zeros_like(target, device=source.device, dtype=source.dtype)
            if suffix.endswith("img_in.weight") and source.shape[0] == target.shape[0]:
                expanded[:, : source.shape[1]].copy_(source)
            elif suffix.endswith("linear.weight") and source.shape[1] == target.shape[1]:
                expanded[: source.shape[0]].copy_(source)
            elif suffix.endswith("linear.bias") and source.ndim == target.ndim == 1:
                expanded[: source.shape[0]].copy_(source)
            else:
                raise ValueError(
                    f"Cannot expand legacy mask checkpoint tensor {key}: {tuple(source.shape)} -> {tuple(target.shape)}"
                )
            adapted[key] = expanded
        return adapted

    @classmethod
    def from_pretrained(
        cls,
        flux2_model_path: str,
        variant: str = "klein-base-4b",
        flux2_src_path: str | None = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "Flux2VideoExpert":
        ensure_flux2_importable(flux2_src_path)
        from flux2.model import Flux2, Klein4BParams, Klein9BParams

        key = str(variant).lower().replace("_", "-")
        if key in {"klein-base-4b", "flux.2-klein-base-4b", "4b", "base-4b"}:
            params = Klein4BParams()
        elif key in {"klein-base-9b", "flux.2-klein-base-9b", "9b", "base-9b"}:
            params = Klein9BParams()
        else:
            raise ValueError(f"Unsupported FLUX.2 Klein variant: {variant!r}")

        with torch.device("meta"):
            transformer = Flux2(params).to(torch_dtype)
        state_dict = load_sft(str(flux2_model_path), device=str(device))
        transformer.load_state_dict(state_dict, strict=True, assign=True)
        return cls(transformer.to(device=device, dtype=torch_dtype), variant=key)

    @staticmethod
    def build_txt_ids(
        batch_size: int,
        seq_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ids = torch.zeros(batch_size, seq_len, 4, device=device, dtype=dtype)
        ids[..., 3] = torch.arange(seq_len, device=device, dtype=dtype)[None, :]
        return ids

    @staticmethod
    def build_img_ids(
        batch_size: int,
        token_height: int,
        token_width: int,
        *,
        time_value: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ids = torch.zeros(token_height, token_width, 4, device=device, dtype=dtype)
        ids[..., 0] = float(time_value)
        ids[..., 1] = torch.arange(token_height, device=device, dtype=dtype)[:, None]
        ids[..., 2] = torch.arange(token_width, device=device, dtype=dtype)[None, :]
        return repeat(ids, "h w c -> b (h w) c", b=batch_size)

    @staticmethod
    def pack_latents(latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 4:
            raise ValueError(f"`latents` must be [B,C,H,W], got {tuple(latents.shape)}")
        return rearrange(latents, "b c h w -> b (h w) c")

    @staticmethod
    def unpack_latents(tokens: torch.Tensor, latent_height: int, latent_width: int) -> torch.Tensor:
        return rearrange(tokens, "b (h w) c -> b c h w", h=latent_height, w=latent_width)

    def pre_dit(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        ref_image_hidden_states: torch.Tensor | None = None,
        target_img_ids: torch.Tensor | None = None,
        ref_img_ids: torch.Tensor | None = None,
        **_: Any,
    ) -> Dict[str, Any]:
        if x.ndim != 3:
            raise ValueError(f"`x` must be FLUX.2 image tokens [B,N,128], got {tuple(x.shape)}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be [B,L,D], got {tuple(context.shape)}")
        batch_size, target_len = int(x.shape[0]), int(x.shape[1])
        cond_len = 0 if ref_image_hidden_states is None else int(ref_image_hidden_states.shape[1])
        if target_img_ids is None:
            raise ValueError("`target_img_ids` is required for Flux2VideoExpert.pre_dit().")
        if ref_image_hidden_states is not None and ref_img_ids is None:
            raise ValueError("`ref_img_ids` is required when `ref_image_hidden_states` is provided.")
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be [B], got {tuple(timestep.shape)}")
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"`timestep` length must match batch size {batch_size}, got {timestep.shape[0]}")

        transformer = self.transformer
        img_tokens = x if ref_image_hidden_states is None else torch.cat([ref_image_hidden_states, x], dim=1)
        img_ids = target_img_ids if ref_img_ids is None else torch.cat([ref_img_ids, target_img_ids], dim=1)

        from flux2.model import timestep_embedding

        vec = transformer.time_in(timestep_embedding(timestep, 256))
        txt = transformer.txt_in(context)
        img = transformer.img_in(img_tokens)
        txt_ids = self.build_txt_ids(
            batch_size=batch_size,
            seq_len=txt.shape[1],
            device=img.device,
            dtype=img_ids.dtype,
        )
        txt_pe = transformer.pe_embedder(txt_ids)
        img_pe = transformer.pe_embedder(img_ids)
        double_mod_img = transformer.double_stream_modulation_img(vec)
        double_mod_txt = transformer.double_stream_modulation_txt(vec)
        single_mod, _ = transformer.single_stream_modulation(vec)

        if context_mask is None:
            text_mask = torch.ones(batch_size, txt.shape[1], device=img.device, dtype=torch.bool)
        else:
            text_mask = context_mask.to(device=img.device, dtype=torch.bool)

        return {
            "tokens": {"txt": txt, "img": img},
            "freqs": {"txt": txt_pe, "img": img_pe},
            "t_mod": {
                "vec": vec,
                "double_img": double_mod_img,
                "double_txt": double_mod_txt,
                "single": single_mod,
            },
            "context": None,
            "context_mask": text_mask,
            "txt_len": int(txt.shape[1]),
            "target_len": target_len,
            "cond_len": cond_len,
            "text_mask": text_mask,
            "meta": {
                "batch_size": batch_size,
                "txt_len": int(txt.shape[1]),
                "target_len": target_len,
                "cond_len": cond_len,
            },
        }

    def post_dit(self, tokens: Dict[str, torch.Tensor], pre_state: Dict[str, Any]) -> torch.Tensor:
        img = tokens["img"] if isinstance(tokens, dict) else tokens
        cond_len = int(pre_state["cond_len"])
        target_len = int(pre_state["target_len"])
        target = img[:, cond_len : cond_len + target_len]
        return self.transformer.final_layer(target, pre_state["t_mod"]["vec"])
