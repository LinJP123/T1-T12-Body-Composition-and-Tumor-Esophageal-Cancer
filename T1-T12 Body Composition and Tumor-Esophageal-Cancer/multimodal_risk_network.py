from __future__ import annotations

import torch
from torch import Tensor, nn

from models import ClinicalEncoder, FusionTransformer, MultiModalFeatureExtractor, VolumeFeatureEncoder


class MultiModalRiskNetwork(nn.Module):
    def __init__(
        self,
        clinical_in_features: int,
        volume_in_features: int,
        input_size: tuple[int, int, int] = (24, 128, 128),
        patch_size: tuple[int, int, int] = (4, 16, 16),
        embed_dim: int = 64,
        image_encoder_depth: int = 2,
        image_encoder_num_heads: int = 8,
        fusion_depth: int = 2,
        fusion_num_heads: int = 8,
        risk_hidden_dim: int = 128,
        dropout: float = 0.1,
        active_modalities: list[str] | None = None,
        use_image_channel: bool = True,
    ) -> None:
        super().__init__()
        self.active_modalities = active_modalities or ["tumor", "fat", "muscle", "clinical", "body"]
        self.use_image_channel = use_image_channel
        image_mask_channels = 1 + int(use_image_channel)
        if "image" in self.active_modalities:
            self.image_encoder = MultiModalFeatureExtractor(
                input_size=input_size,
                patch_size=patch_size,
                in_channels=1,
                embed_dim=embed_dim,
                encoder_depth=image_encoder_depth,
                encoder_num_heads=image_encoder_num_heads,
                dropout=dropout,
            )
        if "tumor" in self.active_modalities:
            self.tumor_encoder = MultiModalFeatureExtractor(
                input_size=input_size,
                patch_size=patch_size,
                in_channels=image_mask_channels,
                embed_dim=embed_dim,
                encoder_depth=image_encoder_depth,
                encoder_num_heads=image_encoder_num_heads,
                dropout=dropout,
            )
        if "fat" in self.active_modalities:
            self.fat_encoder = MultiModalFeatureExtractor(
                input_size=input_size,
                patch_size=patch_size,
                in_channels=image_mask_channels,
                embed_dim=embed_dim,
                encoder_depth=image_encoder_depth,
                encoder_num_heads=image_encoder_num_heads,
                dropout=dropout,
            )
        if "muscle" in self.active_modalities:
            self.muscle_encoder = MultiModalFeatureExtractor(
                input_size=input_size,
                patch_size=patch_size,
                in_channels=image_mask_channels,
                embed_dim=embed_dim,
                encoder_depth=image_encoder_depth,
                encoder_num_heads=image_encoder_num_heads,
                dropout=dropout,
            )
        if "clinical" in self.active_modalities:
            self.clinical_encoder = ClinicalEncoder(
                in_features=clinical_in_features,
                embed_dim=embed_dim,
                dropout=dropout,
            )
        if "body" in self.active_modalities:
            self.volume_encoder = VolumeFeatureEncoder(
                in_features=volume_in_features,
                embed_dim=embed_dim,
                dropout=dropout,
            )
        if not self.active_modalities:
            raise ValueError("MultiModalRiskNetwork requires at least one active modality")
        self.fusion = FusionTransformer(
            embed_dim=embed_dim,
            depth=fusion_depth,
            num_heads=fusion_num_heads,
            dropout=dropout,
            use_cls_token=True,
            num_modalities=len(self.active_modalities),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(embed_dim, risk_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(risk_hidden_dim, 1),
        )

    def forward(
        self,
        image: Tensor | None = None,
        tumor_mask: Tensor | None = None,
        fat_mask: Tensor | None = None,
        muscle_mask: Tensor | None = None,
        clinical_features: Tensor | None = None,
        volume_features: Tensor | None = None,
        return_logit: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        features = []
        if "image" in self.active_modalities:
            features.append(self.image_encoder(image=image))
        if "tumor" in self.active_modalities:
            features.append(self.tumor_encoder(image=image if self.use_image_channel else None, mask=tumor_mask))
        if "fat" in self.active_modalities:
            features.append(self.fat_encoder(image=image if self.use_image_channel else None, mask=fat_mask))
        if "muscle" in self.active_modalities:
            features.append(self.muscle_encoder(image=image if self.use_image_channel else None, mask=muscle_mask))
        if "clinical" in self.active_modalities:
            features.append(self.clinical_encoder(clinical_features))
        if "body" in self.active_modalities:
            features.append(self.volume_encoder(volume_features))

        fusion_tokens = torch.stack(features, dim=1)
        fused = self.fusion(fusion_tokens)
        risk_logit = self.risk_head(fused).squeeze(1)
        risk_score = torch.sigmoid(risk_logit)
        if return_logit:
            return risk_score, risk_logit
        return risk_score
