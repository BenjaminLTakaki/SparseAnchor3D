"""DINOv2 backbone wrapper (frozen) for SparseAnchor3D.

Loads dinov2_vitb14_reg from facebookresearch/dinov2 via torch.hub.
Extracts patch tokens with positional embedding interpolation for
arbitrary rectangular inputs.
"""

from __future__ import annotations

import contextlib
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2Backbone(nn.Module):
    """Frozen DINOv2-base wrapper that extracts patch token features.

    Args:
        model_name: Hub model name, default 'dinov2_vitb14_reg'.
        freeze: If True (default), freezes all parameters.
    """

    PATCH_SIZE: int = 14
    EMBED_DIM: int = 768

    def __init__(
        self,
        model_name: str = "dinov2_vitb14_reg",
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.patch_size = self.PATCH_SIZE
        self.embed_dim = self.EMBED_DIM

        # Load from torch.hub (cached after first download)
        self.dino = torch.hub.load(
            "facebookresearch/dinov2",
            model_name,
            pretrained=True,
        )

        if freeze:
            for param in self.dino.parameters():
                param.requires_grad_(False)
            self.dino.eval()

        self._frozen = freeze
        # Cache interpolated pos embeds keyed by (h_patches, w_patches) so we
        # never allocate a new nn.Parameter on every forward pass.
        # Assumes uniform image_size across calls (true for DataLoader batches;
        # add LRU eviction if using arbitrary-resolution inference).
        self._pos_embed_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Positional embedding interpolation
    # ------------------------------------------------------------------

    def _interpolate_pos_embed(
        self,
        pos_embed: torch.Tensor,
        h_patches: int,
        w_patches: int,
    ) -> torch.Tensor:
        """Interpolate DINOv2 positional embeddings to (h_patches, w_patches).

        DINOv2's pos_embed has shape [1, 1 + n_registers + n_base_patches, D].
        Registers are kept as-is; only the spatial patch tokens are interpolated.

        Args:
            pos_embed: Original positional embedding tensor.
            h_patches: Target height in patches.
            w_patches: Target width in patches.

        Returns:
            Interpolated positional embedding [1, 1 + n_reg + h*w, D].
        """
        # DINOv2 registers: CLS + register tokens precede spatial patch tokens
        # dinov2_vitb14_reg has 4 registers
        n_registers = getattr(self.dino, "num_register_tokens", 0)
        # prefix = CLS + registers
        n_prefix = 1 + n_registers

        prefix_tokens = pos_embed[:, :n_prefix]           # [1, n_prefix, D]
        patch_tokens = pos_embed[:, n_prefix:]             # [1, n_patch, D]

        # Original grid size
        n_orig = patch_tokens.shape[1]
        h0 = w0 = int(math.sqrt(n_orig))
        assert h0 * w0 == n_orig, (
            f"Expected square patch grid, got {n_orig} patches."
        )

        if h0 == h_patches and w0 == w_patches:
            return pos_embed

        # Reshape to spatial for bicubic interpolation
        patch_tokens = patch_tokens.reshape(1, h0, w0, -1).permute(0, 3, 1, 2)
        patch_tokens = F.interpolate(
            patch_tokens,
            size=(h_patches, w_patches),
            mode="bicubic",
            align_corners=False,
        )
        patch_tokens = patch_tokens.permute(0, 2, 3, 1).reshape(
            1, h_patches * w_patches, -1
        )

        return torch.cat([prefix_tokens, patch_tokens], dim=1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Extract patch token features from image.

        Args:
            image: Float tensor [B, 3, H, W], values in [0, 1] or
                   already ImageNet-normalised – the caller is responsible.

        Returns:
            Patch tokens [B, N_patches, 768] where
            N_patches = (H // 14) * (W // 14).
        """
        B, C, H, W = image.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, (
            f"Image dims must be multiples of {self.patch_size}, got {H}x{W}."
        )
        h_p = H // self.patch_size
        w_p = W // self.patch_size

        cache_key = (h_p, w_p)
        if cache_key not in self._pos_embed_cache:
            with torch.no_grad():
                self._pos_embed_cache[cache_key] = self._interpolate_pos_embed(
                    self.dino.pos_embed, h_p, w_p
                )

        new_embed = self._pos_embed_cache[cache_key]
        orig_data = self.dino.pos_embed.data

        # Swap pos_embed data in-place (avoids allocating new Parameter objects).
        # Restore immediately after the forward call.
        ctx = torch.no_grad() if self._frozen else contextlib.nullcontext()
        with ctx:
            needs_swap = new_embed.shape != orig_data.shape
            if needs_swap:
                self.dino.pos_embed.data = new_embed
            out = self.dino.forward_features(image)
            if needs_swap:
                self.dino.pos_embed.data = orig_data

        # DINOv2 returns a dict; extract x_norm_patchtokens
        if isinstance(out, dict):
            patch_tokens = out["x_norm_patchtokens"]  # [B, N_patches, D]
        else:
            # Fallback: strip prefix tokens manually
            n_registers = getattr(self.dino, "num_register_tokens", 0)
            n_prefix = 1 + n_registers
            patch_tokens = out[:, n_prefix:]

        return patch_tokens  # [B, h_p*w_p, 768]

    def extract_masked_features(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return mean feature over masked patches and all patch tokens.

        Args:
            image: [B, 3, H, W] input image.
            mask: [B, 1, H, W] binary mask (float, 1 = foreground). Will be
                  downsampled to patch resolution by average pooling.

        Returns:
            Tuple of:
              - masked_feat: [B, 768] average of features inside the mask.
              - patch_tokens: [B, N_patches, 768] all patch tokens.
        """
        patch_tokens = self.forward(image)  # [B, N, D]
        B, N, D = patch_tokens.shape

        H, W = image.shape[2], image.shape[3]
        h_p = H // self.patch_size
        w_p = W // self.patch_size

        # Downsample mask to patch resolution
        mask_patches = F.adaptive_avg_pool2d(mask, (h_p, w_p))  # [B, 1, h_p, w_p]
        mask_patches = mask_patches.reshape(B, N)  # [B, N]

        # Weighted average of patch features
        weights = mask_patches.unsqueeze(-1)  # [B, N, 1]
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        masked_feat = (patch_tokens * weights).sum(dim=1) / denom.squeeze(1)  # [B, D]

        return masked_feat, patch_tokens

    def train(self, mode: bool = True) -> "DINOv2Backbone":
        """Keep DINOv2 in eval mode when frozen."""
        super().train(mode)
        if self._frozen:
            self.dino.eval()
        return self
