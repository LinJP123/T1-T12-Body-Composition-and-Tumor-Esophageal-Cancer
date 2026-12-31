from __future__ import annotations

from torch import Tensor, nn


class VolumeFeatureEncoder(nn.Module):
    def __init__(
        self,
        in_features: int,
        embed_dim: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or max(embed_dim, in_features)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError(f"Volume features must be [B, C], got {tuple(x.shape)}")
        return self.net(x)
