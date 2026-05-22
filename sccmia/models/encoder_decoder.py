from __future__ import annotations

from typing import Any

from sccmia.models.club import CLUBSample_group
from sccmia.models.components import RA_VQVAE_Decoder, RA_VQVAE_Encoder
from sccmia.models.rta import Cross_CPC_RA


def build_model_bundle(config: dict[str, Any]) -> dict[str, object]:
    model_cfg = config["model"]

    encoder = RA_VQVAE_Encoder(
        model_cfg["scrna_dim"],
        model_cfg["scatac_dim"],
        model_cfg["scrna_encoder_output_dim"],
        model_cfg["scatac_encoder_output_dim"],
        model_cfg["embedding_dim"],
        model_cfg["n_embeddings"],
    )
    cpc = Cross_CPC_RA(
        model_cfg["cpc_dim"],
        model_cfg["projection_dim"],
        default_device="auto",
    )
    rna_mi_net = CLUBSample_group(
        x_dim=model_cfg["embedding_dim"],
        y_dim=model_cfg["scrna_encoder_output_dim"],
        hidden_size=256,
    )
    atac_mi_net = CLUBSample_group(
        x_dim=model_cfg["embedding_dim"],
        y_dim=model_cfg["scatac_encoder_output_dim"],
        hidden_size=256,
    )
    decoder = RA_VQVAE_Decoder(
        model_cfg["scrna_dim"],
        model_cfg["scatac_dim"],
        model_cfg["scrna_output_dim"],
        model_cfg["scatac_output_dim"],
    )

    return {
        "encoder": encoder,
        "cpc": cpc,
        "rna_mi_net": rna_mi_net,
        "atac_mi_net": atac_mi_net,
        "decoder": decoder,
    }
