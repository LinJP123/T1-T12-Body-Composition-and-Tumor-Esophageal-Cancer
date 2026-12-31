from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn


Size3D = tuple[int, int, int]


def _to_3tuple(value: int | Sequence[int], name: str) -> Size3D:
    if isinstance(value, int):
        return (value, value, value)
    if len(value) != 3:
        raise ValueError(f"{name} must contain exactly three values: (D, H, W)")
    return (int(value[0]), int(value[1]), int(value[2]))


def _check_divisible(input_size: Size3D, patch_size: Size3D) -> None:
    if any(dim % patch != 0 for dim, patch in zip(input_size, patch_size)):
        raise ValueError(
            "input_size must be divisible by patch_size for every dimension; "
            f"got input_size={input_size}, patch_size={patch_size}"
        )


@dataclass(frozen=True)
class ViT3DConfig:
    in_channels: int
    input_size: Size3D
    patch_size: Size3D
    embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float = 4.0
    dropout: float = 0.0


class ViT3DEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        input_size: int | Sequence[int],
        patch_size: int | Sequence[int],
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        input_size_3d = _to_3tuple(input_size, "input_size")
        patch_size_3d = _to_3tuple(patch_size, "patch_size")
        _check_divisible(input_size_3d, patch_size_3d)

        self.config = ViT3DConfig(
            in_channels=in_channels,
            input_size=input_size_3d,
            patch_size=patch_size_3d,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        grid_size = tuple(dim // patch for dim, patch in zip(input_size_3d, patch_size_3d))
        num_patches = grid_size[0] * grid_size[1] * grid_size[2]

        self.patch_embed = nn.Conv3d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size_3d,
            stride=patch_size_3d,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.kaiming_normal_(self.patch_embed.weight, mode="fan_out", nonlinearity="relu")
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)

    def forward(self, x: Tensor) -> Tensor:
        expected = self.config.input_size
        if x.ndim != 5:
            raise ValueError(f"ViT3DEncoder input must be [B, C, D, H, W], got {tuple(x.shape)}")
        if x.shape[1] != self.config.in_channels:
            raise ValueError(f"Expected {self.config.in_channels} channels, got {x.shape[1]}")
        if tuple(x.shape[2:]) != expected:
            raise ValueError(f"Expected spatial size {expected}, got {tuple(x.shape[2:])}")

        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.transformer(x)
        x = self.norm(x)
        return x[:, 0]


class MultiModalFeatureExtractor(nn.Module):
    def __init__(
        self,
        input_size: int | Sequence[int],
        patch_size: int | Sequence[int],
        in_channels: int = 2,
        embed_dim: int = 256,
        encoder_depth: int = 4,
        encoder_num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = ViT3DEncoder(
            in_channels=in_channels,
            input_size=input_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            dropout=dropout,
        )

    def forward(self, image: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        tensors = [tensor for tensor in (image, mask) if tensor is not None]
        if not tensors:
            raise ValueError("MultiModalFeatureExtractor requires at least one tensor input")
        x = torch.cat(tensors, dim=1)
        return self.encoder(x)
