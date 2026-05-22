from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    def __init__(self, embedding_dim1=512, projection_dim1=128, drop=0.0):
        super().__init__()
        self.projection = nn.Linear(embedding_dim1, projection_dim1)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim1, projection_dim1)
        self.dropout = nn.Dropout(drop)
        self.layer_norm = nn.BatchNorm1d(projection_dim1)
        self.projection1 = nn.Linear(projection_dim1, embedding_dim1)
        self.gelu1 = nn.GELU()
        self.fc1 = nn.Linear(embedding_dim1, embedding_dim1)
        self.dropout1 = nn.Dropout(drop)
        self.layer_norm1 = nn.BatchNorm1d(embedding_dim1)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        x = self.layer_norm(x)

        projected1 = self.projection1(x)
        x = self.gelu1(projected1)
        x = self.fc1(x)
        x = self.dropout1(x)
        x = x + projected1
        x = self.layer_norm1(x)
        return x


def top_k_matching_rate(matrix, k):
    sample_count = matrix.shape[0]
    count = 0
    for index in range(sample_count):
        _, indices = matrix[index].topk(k)
        if index in indices:
            count += 1
    return count / sample_count


class Cross_CPC_RA(nn.Module):
    def __init__(self, embedding_dim, projection_dim, drop=0.1, default_device: str = "auto"):
        super().__init__()
        self.CLIP_linear_rna = ProjectionHead(embedding_dim1=embedding_dim, projection_dim1=projection_dim, drop=drop)
        self.CLIP_linear_atac = ProjectionHead(embedding_dim1=embedding_dim, projection_dim1=projection_dim, drop=drop)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.default_device = default_device

    def forward(self, rna_embedding, atac_embedding, device=None):
        chosen_device = device
        if chosen_device in (None, "auto"):
            chosen_device = str(rna_embedding.device)

        rna_embedding_linear = self.CLIP_linear_rna(rna_embedding)
        atac_embedding_linear = self.CLIP_linear_atac(atac_embedding)

        rna_embedding_norm = rna_embedding_linear / rna_embedding_linear.norm(dim=1, keepdim=True)
        atac_embedding_norm = atac_embedding_linear / atac_embedding_linear.norm(dim=1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits_per_rna = logit_scale * rna_embedding_norm @ atac_embedding_norm.t()
        logits_per_atac = logits_per_rna.t()

        out_atac = torch.nn.functional.softmax(logits_per_atac, dim=-1)
        out_rna = torch.nn.functional.softmax(logits_per_rna, dim=-1)
        label = torch.arange(out_rna.shape[0]).to(chosen_device)
        loss_cross_entropy = torch.nn.CrossEntropyLoss(reduction="mean")
        loss1 = loss_cross_entropy(logits_per_rna, label)
        loss2 = loss_cross_entropy(logits_per_atac, label)
        contrastive_loss = (loss1 + loss2) / 2

        ra_acc = top_k_matching_rate(out_rna, 1)
        ar_acc = top_k_matching_rate(out_atac, 1)
        top5_ra_acc = top_k_matching_rate(out_rna, 5)
        top5_ar_acc = top_k_matching_rate(out_atac, 5)

        return contrastive_loss, ra_acc, ar_acc, top5_ra_acc, top5_ar_acc, rna_embedding_norm, atac_embedding_norm


__all__ = ["Cross_CPC_RA"]
