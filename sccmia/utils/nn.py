from __future__ import annotations

import copy
from torch.nn import ModuleList
from torch.nn import functional as F
import torch


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count


def _get_clones(module, count: int) -> ModuleList:
    return ModuleList([copy.deepcopy(module) for _ in range(count)])


def _get_activation_fn(activation: str):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


def model_to_double(all_model: list[torch.nn.Module], device: torch.device) -> None:
    for model in all_model:
        model.double()
        model.to(device)


def save_models(
    cpc: torch.nn.Module,
    encoder: torch.nn.Module,
    rna_mi_net: torch.nn.Module,
    atac_mi_net: torch.nn.Module,
    decoder: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_rna_mi: torch.optim.Optimizer,
    optimizer_atac_mi: torch.optim.Optimizer,
    epoch: int,
    total_step: int,
    save_path: str,
) -> None:
    state_dict = {
        "Encoder_parameters": encoder.state_dict(),
        "CPC_parameters": cpc.state_dict(),
        "scRNA_mi_net_parameters": rna_mi_net.state_dict(),
        "scATAC_mi_net_parameters": atac_mi_net.state_dict(),
        "Decoder_parameters": decoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "optimizer_scRNA_mi_net": optimizer_rna_mi.state_dict(),
        "optimizer_scATAC_mi_net": optimizer_atac_mi.state_dict(),
        "epoch": epoch,
        "total_step": total_step,
    }
    torch.save(state_dict, save_path)
