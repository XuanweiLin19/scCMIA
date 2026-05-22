from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import Dropout, LayerNorm, Linear, Module, MultiheadAttention
from torch.nn import functional as F

from sccmia.utils.nn import _get_activation_fn, _get_clones


class scRNA_Encoder(nn.Module):
    def __init__(self, scRNA_dim, hidden_dim):
        super().__init__()
        self.scRNA_linear = nn.Linear(scRNA_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.scRNA_linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()

    def forward(self, scRNA_feat):
        scRNA_feat = self.relu(self.scRNA_linear(scRNA_feat))
        return self.relu2(self.scRNA_linear2(scRNA_feat))


class scATAC_Encoder(nn.Module):
    def __init__(self, scATAC_dim, hidden_dim):
        super().__init__()
        self.scATAC_linear = nn.Linear(scATAC_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.scATAC_linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()

    def forward(self, scATAC_feat):
        scATAC_feat = self.relu1(self.scATAC_linear(scATAC_feat))
        return self.relu2(self.scATAC_linear2(scATAC_feat))


class scRNA_Decoder(nn.Module):
    def __init__(self, input_dim, output_dim, vq_dim):
        super().__init__()
        self.relu = nn.ReLU()
        self.scRNA_rec = nn.Linear(input_dim + 128, output_dim)
        self.scRNA_linear = nn.Linear(vq_dim, input_dim)

    def forward(self, scRNA_encoder_result, scRNA_vq):
        scRNA_vq_result = self.scRNA_linear(scRNA_vq)
        scRNA_encoder_result = torch.cat([scRNA_vq_result, scRNA_encoder_result], dim=1)
        return self.relu(self.scRNA_rec(scRNA_encoder_result))


class scATAC_Decoder(nn.Module):
    def __init__(self, input_dim, output_dim, vq_dim):
        super().__init__()
        self.relu = nn.ReLU()
        self.scATAC_rec = nn.Linear(input_dim + 128, output_dim)
        self.scATAC_linear = nn.Linear(vq_dim, input_dim)

    def forward(self, scATAC_encoder_result, scATAC_vq):
        scATAC_vq_result = self.scATAC_linear(scATAC_vq)
        scATAC_encoder_result = torch.cat([scATAC_vq_result, scATAC_encoder_result], dim=1)
        return self.relu(self.scATAC_rec(scATAC_encoder_result))


class Encoder(Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src):
        output = src
        for layer_index in range(self.num_layers):
            output = self.layers[layer_index](output)
        if self.norm:
            output = self.norm(output)
        return output


class EncoderLayer(Module):
    def __init__(self, d_model, nhead, dim_feedforward=256, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    def forward(self, src):
        src2 = self.self_attn(src, src, src)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class InternalRelationModule(nn.Module):
    def __init__(self, input_dim, d_model):
        super().__init__()
        self.encoder_layer = EncoderLayer(d_model=d_model, nhead=4)
        self.encoder = Encoder(self.encoder_layer, num_layers=2)
        self.affine_matrix = nn.Linear(input_dim, d_model)

    def forward(self, feature):
        feature = self.affine_matrix(feature)
        return self.encoder(feature)


class Cross_VQEmbeddingEMA_RA(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25, decay=0.99, epsilon=1e-5):
        super().__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._commitment_cost = commitment_cost
        self._decay = decay
        self._epsilon = epsilon
        self.register_buffer("unactivated_count", -torch.ones(num_embeddings))
        nn.init.normal_(self._embedding.weight, mean=0, std=self._embedding_dim ** -0.5)
        for parameter in self._embedding.parameters():
            parameter.requires_grad = False
        self.embedding_proj = nn.Linear(self._embedding_dim, self._embedding_dim)

    def forward(self, scRNA_semantic, scATAC_semantic, flag):
        del flag
        scR_flat = scRNA_semantic.detach()
        scA_flat = scATAC_semantic.detach()
        quant_codebook = self.embedding_proj(self._embedding.weight)

        scR_distances = (
            torch.sum(scR_flat ** 2, dim=1, keepdim=True)
            + torch.sum(quant_codebook ** 2, dim=1)
            - 2 * torch.matmul(scR_flat, quant_codebook.t())
        )
        scA_distances = (
            torch.sum(scA_flat ** 2, dim=1, keepdim=True)
            + torch.sum(quant_codebook ** 2, dim=1)
            - 2 * torch.matmul(scA_flat, quant_codebook.t())
        )

        scRNA_encoding_indices = torch.argmin(scR_distances, dim=1).unsqueeze(1)
        scRNA_encodings = torch.zeros(scRNA_encoding_indices.shape[0], self._num_embeddings, device=scR_distances.device).double()
        scRNA_encodings.scatter_(1, scRNA_encoding_indices, 1)
        scRNA_quantized = torch.matmul(scRNA_encodings.double(), quant_codebook).view(scRNA_semantic.shape)

        scATAC_encoding_indices = torch.argmin(scA_distances, dim=1).unsqueeze(1)
        scATAC_encodings = torch.zeros(scATAC_encoding_indices.shape[0], self._num_embeddings, device=scR_distances.device).double()
        scATAC_encodings.scatter_(1, scATAC_encoding_indices, 1)
        scATAC_quantized = torch.matmul(scATAC_encodings.double(), quant_codebook).view(scATAC_semantic.shape)

        scRNA_e_latent_loss = F.mse_loss(scRNA_semantic, scRNA_quantized.detach())
        scRNA_loss = 2 * self._commitment_cost * scRNA_e_latent_loss

        scATAC_scRNA_vq_forward_loss = (
            F.mse_loss(scATAC_quantized, scATAC_semantic.detach())
            + F.mse_loss(scRNA_quantized, scRNA_semantic.detach())
            + 0.1 * F.mse_loss(scATAC_quantized, scRNA_semantic.detach())
            + 0.1 * F.mse_loss(scRNA_quantized, scATAC_semantic.detach())
        )
        scATAC_e_latent_loss = F.mse_loss(scATAC_semantic, scATAC_quantized.detach())
        scATAC_loss = 2 * self._commitment_cost * scATAC_e_latent_loss + self._commitment_cost * scATAC_scRNA_vq_forward_loss

        scRNA_quantized = scRNA_semantic + (scRNA_quantized - scRNA_semantic).detach()
        scATAC_quantized = scATAC_semantic + (scATAC_quantized - scATAC_semantic).detach()

        scRNA_avg_probs = torch.mean(scRNA_encodings, dim=0)
        scRNA_perplexity = torch.exp(-torch.sum(scRNA_avg_probs * torch.log(scRNA_avg_probs + 1e-10)))
        scATAC_avg_probs = torch.mean(scATAC_encodings, dim=0)
        scATAC_perplexity = torch.exp(-torch.sum(scATAC_avg_probs * torch.log(scATAC_avg_probs + 1e-10)))

        return scRNA_quantized, scATAC_quantized, scRNA_loss, scATAC_loss, scRNA_perplexity, scATAC_perplexity


class RA_VQVAE_Encoder(nn.Module):
    def __init__(self, scRNA_dim, scATAC_dim, scRNA_output_dim, scATAC_output_dim, embedding_dim, n_embed=400):
        super().__init__()
        self.scRNA_encoder = scRNA_Encoder(scRNA_dim, scRNA_output_dim)
        self.scATAC_encoder = scATAC_Encoder(scATAC_dim, scATAC_output_dim)
        self.Cross_quantizer = Cross_VQEmbeddingEMA_RA(n_embed, embedding_dim)
        self.scRNA_self_att = InternalRelationModule(input_dim=scRNA_dim, d_model=embedding_dim)
        self.scATAC_self_att = InternalRelationModule(input_dim=scATAC_dim, d_model=embedding_dim)

    def forward(self, scRNA_feature, scATAC_feature, flag, cpc):
        scRNA_semantic_result = self.scRNA_self_att(scRNA_feature)
        scATAC_semantic_result = self.scATAC_self_att(scATAC_feature)
        scRNA_encoder_result = self.scRNA_encoder(scRNA_feature)
        scATAC_encoder_result = self.scATAC_encoder(scATAC_feature)

        _, _, _, _, _, Alignment_scRNA_Semantic, Alignment_scATAC_Semantic = cpc(scRNA_semantic_result, scATAC_semantic_result)
        scRNA_quantized, scATAC_quantized, scRNA_loss, scATAC_loss, scRNA_perplexity, scATAC_perplexity = self.Cross_quantizer(
            Alignment_scRNA_Semantic,
            Alignment_scATAC_Semantic,
            flag,
        )
        del scRNA_perplexity, scATAC_perplexity
        return (
            scRNA_semantic_result,
            scATAC_semantic_result,
            scRNA_encoder_result,
            scATAC_encoder_result,
            scRNA_quantized,
            scATAC_quantized,
            scRNA_loss,
            scATAC_loss,
            Alignment_scRNA_Semantic,
            Alignment_scATAC_Semantic,
        )


class RA_VQVAE_Decoder(nn.Module):
    def __init__(self, scRNA_dim, scATAC_dim, scRNA_output_dim, scATAC_output_dim):
        super().__init__()
        self.scRNA_decoder = scRNA_Decoder(scRNA_dim, scRNA_output_dim, 128)
        self.scATAC_decoder = scATAC_Decoder(scATAC_dim, scATAC_output_dim, 128)

    def forward(self, scRNA_feat, scATAC_feat, scRNA_encoder_result, scATAC_encoder_result, scRNA_vq, scATAC_vq):
        scRNA_recon_result = self.scRNA_decoder(scRNA_encoder_result, scRNA_vq)
        scATAC_recon_result = self.scATAC_decoder(scATAC_encoder_result, scATAC_vq)
        scRNA_recon_loss = F.mse_loss(scRNA_recon_result, scRNA_feat)
        scATAC_recon_loss = F.mse_loss(scATAC_recon_result, scATAC_feat)
        return scRNA_recon_loss, scATAC_recon_loss, scRNA_recon_result, scATAC_recon_result
