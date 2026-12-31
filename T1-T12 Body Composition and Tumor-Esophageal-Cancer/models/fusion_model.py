from __future__ import annotations

import torch
from torch import Tensor, nn


class FusionTransformer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_cls_token: bool = False,
        num_modalities: int = 4,
    ) -> None:
        super().__init__()
        self.use_cls_token = use_cls_token
        self.num_modalities = num_modalities
        self.modality_embed = nn.Parameter(torch.zeros(1, num_modalities, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if use_cls_token else None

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

        nn.init.trunc_normal_(self.modality_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, fusion_tokens: Tensor) -> Tensor:
        if fusion_tokens.ndim != 3 or fusion_tokens.shape[1] != self.num_modalities:
            raise ValueError(
                f"FusionTransformer expects tokens [B, {self.num_modalities}, E], "
                f"got {tuple(fusion_tokens.shape)}"
            )

        x = fusion_tokens + self.modality_embed
        if self.cls_token is not None:
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)

        x = self.transformer(x)
        x = self.norm(x)
        return x[:, 0] if self.cls_token is not None else x.mean(dim=1)


class MultiModalFusionClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        fusion_depth: int = 2,
        fusion_num_heads: int = 8,
        classifier_hidden_dim: int = 128,
        dropout: float = 0.0,
        use_fusion_cls_token: bool = False,
    ) -> None:
        super().__init__()
        self.fusion_transformer = FusionTransformer(
            embed_dim=embed_dim,
            depth=fusion_depth,
            num_heads=fusion_num_heads,
            dropout=dropout,
            use_cls_token=use_fusion_cls_token,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, 2),
        )

    def forward(
        self,
        tumor_feature: Tensor,
        sm_feature: Tensor,
        at_feature: Tensor,
        clinical_feature: Tensor,
    ) -> Tensor:
        fusion_tokens = torch.stack(
            [tumor_feature, sm_feature, at_feature, clinical_feature],
            dim=1,
        )
        fused = self.fusion_transformer(fusion_tokens)
        return self.classifier(fused)


def build_loss() -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss()


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


@torch.no_grad()
def recurrence_risk_score(logits: Tensor) -> Tensor:
    return torch.softmax(logits, dim=1)[:, 1]
