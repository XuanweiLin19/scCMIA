from __future__ import annotations

import inspect
from itertools import chain

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from sccmia.utils.nn import AverageMeter


def _encoder_accepts_device_arg(encoder):
    if not hasattr(encoder, "_accepts_device_arg"):
        sig = inspect.signature(encoder.forward)
        encoder._accepts_device_arg = "device" in sig.parameters
    return encoder._accepts_device_arg


def _call_encoder(encoder, scRNA_feat, scATAC_feat, flag, cpc, device):
    if _encoder_accepts_device_arg(encoder):
        return encoder(scRNA_feat, scATAC_feat, flag, cpc, device=device)
    return encoder(scRNA_feat, scATAC_feat, flag, cpc)


def _decoder_expects_encoder_states(decoder):
    if not hasattr(decoder, "_expects_encoder_states"):
        sig = inspect.signature(decoder.forward)
        decoder._expects_encoder_states = len(sig.parameters) >= 6
    return decoder._expects_encoder_states


def _call_decoder(decoder, scRNA_ori, scATAC_ori, scRNA_encoder_result, scATAC_encoder_result, scRNA_vq, scATAC_vq):
    if _decoder_expects_encoder_states(decoder):
        return decoder(scRNA_ori, scATAC_ori, scRNA_encoder_result, scATAC_encoder_result, scRNA_vq, scATAC_vq)
    return decoder(scRNA_ori, scATAC_ori, scRNA_vq, scATAC_vq)


def _unpack_encoder_outputs(outputs):
    if len(outputs) == 11:
        return outputs
    if len(outputs) == 10:
        return (*outputs, None)
    raise ValueError("Encoder outputs must contain 10 or 11 tensors")


def _unpack_decoder_outputs(outputs):
    if len(outputs) == 8:
        return outputs
    if len(outputs) == 4:
        return (*outputs, None, None, None, None)
    raise ValueError("Decoder outputs must contain 4 or 8 tensors")


def _set_train(models, device):
    for model in models:
        model.train()
        model.to(device)


def _set_eval(models, device):
    for model in models:
        model.eval()
        model.to(device)


def _pairwise_foscttm(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape != y.shape:
        raise ValueError("Shapes do not match for FOSCTTM computation.")
    diff = x[:, None, :] - y[None, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=-1))
    diagonal = np.diag(distances)
    foscttm_x = (distances < diagonal[:, None]).mean(axis=1)
    foscttm_y = (distances < diagonal[None, :]).mean(axis=0)
    return float((foscttm_x.mean() + foscttm_y.mean()) / 2.0)


def _compute_mi_snapshot(scRNA_raw_embedding, scATAC_raw_embedding, encoder, scRNA_mi_net, scATAC_mi_net, flag, cpc, device):
    with torch.no_grad():
        encoder_outputs = _call_encoder(encoder, scRNA_raw_embedding, scATAC_raw_embedding, flag, cpc, device)
        (
            scRNA_semantic_result,
            scATAC_semantic_result,
            scRNA_encoder_result,
            scATAC_encoder_result,
            _scRNA_vq,
            _scATAC_vq,
            _scRNA_embedding_loss,
            _scATAC_embedding_loss,
            _Alignment_scRNA_Semantic,
            _Alignment_scATAC_Semantic,
            _extras,
        ) = _unpack_encoder_outputs(encoder_outputs)
        mi_scRNA_loss = scRNA_mi_net.mi_est(scRNA_semantic_result, scRNA_encoder_result)
        mi_scATAC_loss = scATAC_mi_net.mi_est(scATAC_semantic_result, scATAC_encoder_result)
    return float(mi_scRNA_loss.item()), float(mi_scATAC_loss.item())


def multimodal_decoupling_step(scRNA_raw_embedding, scATAC_raw_embedding, encoder, scRNA_mi_net, scATAC_mi_net, optimizer_scRNA_mi_net, optimizer_scATAC_mi_net, flag, cpc, device):
    optimizer_scRNA_mi_net.zero_grad()
    optimizer_scATAC_mi_net.zero_grad()

    encoder_outputs = _call_encoder(encoder, scRNA_raw_embedding, scATAC_raw_embedding, flag, cpc, device)
    (
        scRNA_semantic_result,
        scATAC_semantic_result,
        scRNA_encoder_result,
        scATAC_encoder_result,
        _scRNA_vq,
        _scATAC_vq,
        _scRNA_embedding_loss,
        _scATAC_embedding_loss,
        _Alignment_scRNA_Semantic,
        _Alignment_scATAC_Semantic,
        _extras,
    ) = _unpack_encoder_outputs(encoder_outputs)

    scRNA_semantic_result = scRNA_semantic_result.detach()
    scATAC_semantic_result = scATAC_semantic_result.detach()
    scRNA_encoder_result = scRNA_encoder_result.detach()
    scATAC_encoder_result = scATAC_encoder_result.detach()

    lld_scRNA_loss = -scRNA_mi_net.loglikeli(scRNA_semantic_result, scRNA_encoder_result)
    lld_scRNA_loss.backward()
    optimizer_scRNA_mi_net.step()

    lld_scATAC_loss = -scATAC_mi_net.loglikeli(scATAC_semantic_result, scATAC_encoder_result)
    lld_scATAC_loss.backward()
    optimizer_scATAC_mi_net.step()

    return optimizer_scRNA_mi_net, optimizer_scATAC_mi_net, lld_scRNA_loss, lld_scATAC_loss


def multimodal_decoupling_second_forward(cpc, scRNA_raw_embedding, scATAC_raw_embedding, encoder, scRNA_mi_net, scATAC_mi_net, decoder, flag, scRNA_ori_data, scATAC_ori_data, device):
    encoder_outputs = _call_encoder(encoder, scRNA_raw_embedding, scATAC_raw_embedding, flag, cpc, device)
    (
        scRNA_semantic_result,
        scATAC_semantic_result,
        scRNA_encoder_result,
        scATAC_encoder_result,
        scRNA_vq,
        scATAC_vq,
        scRNA_embedding_loss,
        scATAC_embedding_loss,
        _Alignment_scRNA_Semantic,
        _Alignment_scATAC_Semantic,
        _extras,
    ) = _unpack_encoder_outputs(encoder_outputs)

    mi_scRNA_loss = scRNA_mi_net.mi_est(scRNA_semantic_result, scRNA_encoder_result)
    mi_scATAC_loss = scATAC_mi_net.mi_est(scATAC_semantic_result, scATAC_encoder_result)

    cpc_loss, accuracy1, accuracy2, top5_acc1, top5_acc2, _, _ = cpc(scRNA_semantic_result, scATAC_semantic_result, device=str(device))

    decoder_outputs = _call_decoder(
        decoder,
        scRNA_ori_data,
        scATAC_ori_data,
        scRNA_encoder_result,
        scATAC_encoder_result,
        scRNA_vq,
        scATAC_vq,
    )
    (
        scRNA_recon_loss,
        scATAC_recon_loss,
        _scRNA_recon_result,
        _scATAC_recon_result,
        cross_loss_rna,
        cross_loss_atac,
        _cross_scRNA_result,
        _cross_ATAC_result,
    ) = _unpack_decoder_outputs(decoder_outputs)

    return (
        scRNA_embedding_loss,
        scATAC_embedding_loss,
        mi_scRNA_loss,
        mi_scATAC_loss,
        accuracy1,
        accuracy2,
        cpc_loss,
        scRNA_recon_loss,
        scATAC_recon_loss,
        top5_acc1,
        top5_acc2,
        cross_loss_rna,
        cross_loss_atac,
    )


def pretrain_step(cpc, encoder, scRNA_mi_net, scATAC_mi_net, decoder, train_dataloader: DataLoader, optimizer, optimizer_scRNA_mi_net, optimizer_scATAC_mi_net, flag, total_step, device, max_batches: int | None = None):
    losses = AverageMeter()
    scRNA_recon_loss_meter = AverageMeter()
    scATAC_recon_loss_meter = AverageMeter()
    mi_scRNA_loss_meter = AverageMeter()
    mi_scATAC_loss_meter = AverageMeter()
    models = [cpc, encoder, scRNA_mi_net, scATAC_mi_net, decoder]
    _set_train(models, device)

    tmp_RA_acc = 0.0
    tmp_AR_acc = 0.0
    top5_tmp_RA_acc = 0.0
    top5_tmp_AR_acc = 0.0
    optimizer.zero_grad()
    mi_iters = 10

    train_dataloader = tqdm(train_dataloader, leave=False)
    processed_batches = 0
    for n_iter, batch_data in enumerate(train_dataloader):
        if max_batches is not None and n_iter >= max_batches:
            break
        processed_batches += 1
        scRNA_ori_data, scRNA_raw_embedding, scATAC_ori_data, scATAC_raw_embedding, _labels = batch_data
        scRNA_ori_data = scRNA_ori_data.to(device)
        scATAC_ori_data = scATAC_ori_data.to(device)
        scRNA_raw_embedding = scRNA_raw_embedding.to(device)
        scATAC_raw_embedding = scATAC_raw_embedding.to(device)

        for _ in range(mi_iters):
            optimizer_scRNA_mi_net, optimizer_scATAC_mi_net, _lld_scRNA_loss, _lld_scATAC_loss = multimodal_decoupling_step(
                scRNA_raw_embedding,
                scATAC_raw_embedding,
                encoder,
                scRNA_mi_net,
                scATAC_mi_net,
                optimizer_scRNA_mi_net,
                optimizer_scATAC_mi_net,
                flag,
                cpc,
                device,
            )

        (
            scRNA_embedding_loss,
            scATAC_embedding_loss,
            mi_scRNA_loss,
            mi_scATAC_loss,
            accuracy1,
            accuracy2,
            cpc_loss,
            scRNA_recon_loss,
            scATAC_recon_loss,
            top5_acc1,
            top5_acc2,
            cross_loss_rna,
            cross_loss_atac,
        ) = multimodal_decoupling_second_forward(
            cpc,
            scRNA_raw_embedding,
            scATAC_raw_embedding,
            encoder,
            scRNA_mi_net,
            scATAC_mi_net,
            decoder,
            flag,
            scRNA_ori_data,
            scATAC_ori_data,
            device,
        )

        tmp_RA_acc += accuracy1
        tmp_AR_acc += accuracy2
        top5_tmp_RA_acc += top5_acc1
        top5_tmp_AR_acc += top5_acc2

        loss = (
            cpc_loss
            + (mi_scRNA_loss + mi_scATAC_loss)
            + 0.8 * (scRNA_embedding_loss + scATAC_embedding_loss)
            + scRNA_recon_loss
            + scATAC_recon_loss
        )
        if cross_loss_rna is not None and cross_loss_atac is not None:
            loss = loss + cross_loss_rna + cross_loss_atac

        loss.backward()
        torch.nn.utils.clip_grad_norm_(chain(encoder.parameters(), cpc.parameters(), decoder.parameters()), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

        losses.update(loss.item(), scRNA_raw_embedding.size(0))
        scRNA_recon_loss_meter.update(scRNA_recon_loss.item(), scRNA_raw_embedding.size(0))
        scATAC_recon_loss_meter.update(scATAC_recon_loss.item(), scRNA_raw_embedding.size(0))
        mi_scRNA_loss_meter.update(mi_scRNA_loss.item(), scRNA_raw_embedding.size(0))
        mi_scATAC_loss_meter.update(mi_scATAC_loss.item(), scRNA_raw_embedding.size(0))

    batch_count = max(1, processed_batches)
    return (
        losses.avg,
        total_step + processed_batches,
        float(tmp_RA_acc / batch_count),
        float(tmp_AR_acc / batch_count),
        torch.tensor(scRNA_recon_loss_meter.avg),
        torch.tensor(scATAC_recon_loss_meter.avg),
        torch.tensor(mi_scRNA_loss_meter.avg),
        torch.tensor(mi_scATAC_loss_meter.avg),
        float(top5_tmp_RA_acc / batch_count),
        float(top5_tmp_AR_acc / batch_count),
    )


def validate_test_epoch(cpc, encoder, validate_test_dataloader: DataLoader, flag, device, _validate_type, epoch, decoder, scRNA_mi_net, scATAC_mi_net, max_batches: int | None = None):
    eval_models = [cpc, encoder, decoder, scRNA_mi_net, scATAC_mi_net]
    _set_eval(eval_models, device)

    losses = AverageMeter()
    ra_acc_meter = AverageMeter()
    ar_acc_meter = AverageMeter()
    top5_ra_acc_meter = AverageMeter()
    top5_ar_acc_meter = AverageMeter()
    foscttm_meter = AverageMeter()

    validate_test_dataloader = tqdm(validate_test_dataloader, desc=f"Epoch {epoch} Validation", leave=False)
    processed_batches = 0

    with torch.no_grad():
        for _n_iter, batch_data in enumerate(validate_test_dataloader):
            if max_batches is not None and _n_iter >= max_batches:
                break
            processed_batches += 1
            scRNA_ori_data, scRNA_raw_embedding, scATAC_ori_data, scATAC_raw_embedding, _labels = batch_data
            batch_size = scRNA_raw_embedding.size(0)

            scRNA_ori_data = scRNA_ori_data.to(device)
            scATAC_ori_data = scATAC_ori_data.to(device)
            scRNA_raw_embedding = scRNA_raw_embedding.to(device)
            scATAC_raw_embedding = scATAC_raw_embedding.to(device)

            encoder_outputs = _call_encoder(encoder, scRNA_raw_embedding, scATAC_raw_embedding, flag, cpc, device)
            (
                scRNA_semantic_result,
                scATAC_semantic_result,
                scRNA_encoder_result,
                scATAC_encoder_result,
                scRNA_vq,
                scATAC_vq,
                scRNA_embedding_loss,
                scATAC_embedding_loss,
                _Alignment_scRNA_Semantic,
                _Alignment_scATAC_Semantic,
                _extras,
            ) = _unpack_encoder_outputs(encoder_outputs)

            cpc_loss, accuracy1, accuracy2, to5_acc1, top5acc2, rna_embedding_norm, atac_embedding_norm = cpc(
                scRNA_semantic_result,
                scATAC_semantic_result,
                device=str(device),
            )

            ra_acc_meter.update(accuracy1, 1)
            ar_acc_meter.update(accuracy2, 1)
            top5_ra_acc_meter.update(to5_acc1, 1)
            top5_ar_acc_meter.update(top5acc2, 1)

            foscttm_val = _pairwise_foscttm(
                rna_embedding_norm.detach().cpu().numpy(),
                atac_embedding_norm.detach().cpu().numpy(),
            )
            foscttm_meter.update(foscttm_val, 1)

            decoder_outputs = _call_decoder(
                decoder,
                scRNA_ori_data,
                scATAC_ori_data,
                scRNA_encoder_result,
                scATAC_encoder_result,
                scRNA_vq,
                scATAC_vq,
            )
            scRNA_recon_loss, scATAC_recon_loss, _a, _b, cross_loss_rna, cross_loss_atac, _c, _d = _unpack_decoder_outputs(decoder_outputs)

            mi_scRNA_loss = scRNA_mi_net.mi_est(scRNA_semantic_result, scRNA_encoder_result)
            mi_scATAC_loss = scATAC_mi_net.mi_est(scATAC_semantic_result, scATAC_encoder_result)

            batch_loss = (
                cpc_loss
                + mi_scRNA_loss
                + mi_scATAC_loss
                + 0.8 * (scRNA_embedding_loss + scATAC_embedding_loss)
                + scRNA_recon_loss
                + scATAC_recon_loss
            )
            if cross_loss_rna is not None and cross_loss_atac is not None:
                batch_loss = batch_loss + cross_loss_rna + cross_loss_atac
            losses.update(batch_loss.item(), batch_size)

    return (
        losses.avg,
        ra_acc_meter.avg,
        ar_acc_meter.avg,
        top5_ra_acc_meter.avg,
        top5_ar_acc_meter.avg,
        foscttm_meter.avg,
    )
