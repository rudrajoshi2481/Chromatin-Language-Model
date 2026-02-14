"""
Hi-C Foundation Model - Multi-Task Multi-Modal Training
==========================================================
Joint training with:
  1. Masked Contact Modeling (MLM)
  2. Contact Enhancement (multi-scale wavelet)
  3. Cell-type Classification
  4. Latent Regularization (KL divergence)
  5. Sequence → Contact prediction (DNA → Hi-C)
"""

import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from config import Config
from model import build_model
from data import create_dataloaders
from utils import set_seed, download_file


def compute_losses(outputs: dict, batch: dict, cfg, device) -> dict:
    """Compute all multi-task losses."""
    pred = outputs['pred_contact']
    target = batch['original_contact'].to(device)
    mask_labels = batch['mask_labels'].to(device)
    B, W, _ = pred.shape

    # --- 1. MLM loss: MSE on masked positions ---
    row_mask = mask_labels.unsqueeze(2).expand_as(pred)
    col_mask = mask_labels.unsqueeze(1).expand_as(pred)
    mask_2d = (row_mask + col_mask).clamp(max=1.0)
    diff_sq = (pred - target) ** 2
    mlm_loss = (diff_sq * mask_2d).sum() / mask_2d.sum().clamp(min=1.0)

    # Pearson on masked
    mask_bool = mask_2d > 0.5
    if mask_bool.sum() > 10:
        p, t = pred[mask_bool], target[mask_bool]
        pc, tc = p - p.mean(), t - t.mean()
        pearson = ((pc * tc).sum() / torch.sqrt((pc**2).sum() * (tc**2).sum() + 1e-8)).item()
    else:
        pearson = 0.0

    # --- 2. Enhancement loss ---
    enhance_loss = torch.tensor(0.0, device=device)
    if outputs['enhanced'] is not None:
        enhance_loss = F.mse_loss(outputs['enhanced'], target)

    # --- 3. Classification loss ---
    cell_ids = batch['cell_line_id'].to(device)
    classify_loss = F.cross_entropy(outputs['cell_logits'], cell_ids)
    cell_acc = (outputs['cell_logits'].argmax(dim=1) == cell_ids).float().mean().item()

    # --- 4. KL divergence for latent regularization ---
    mu, logvar = outputs['mu'], outputs['logvar']
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # --- 5. Sequence → Contact loss ---
    seq2contact_loss = torch.tensor(0.0, device=device)
    seq2contact_r = 0.0
    if outputs['seq2contact'] is not None:
        seq2contact_loss = F.mse_loss(outputs['seq2contact'], target)
        # Pearson for seq2contact
        s2c = outputs['seq2contact']
        sp, st = s2c.reshape(-1), target.reshape(-1)
        spc, stc = sp - sp.mean(), st - st.mean()
        seq2contact_r = ((spc * stc).sum() / torch.sqrt(
            (spc**2).sum() * (stc**2).sum() + 1e-8)).item()

    # --- Total ---
    total = (cfg.training.w_mlm * mlm_loss
             + cfg.training.w_enhance * enhance_loss
             + cfg.training.w_classify * classify_loss
             + cfg.training.w_latent * kl_loss
             + cfg.training.w_seq2contact * seq2contact_loss)

    return {
        'total': total,
        'mlm': mlm_loss.item(),
        'enhance': enhance_loss.item(),
        'classify': classify_loss.item(),
        'kl': kl_loss.item(),
        'seq2contact': seq2contact_loss.item(),
        'pearson': pearson,
        'cell_acc': cell_acc,
        'seq2contact_r': seq2contact_r,
    }


def _forward_batch(model, batch, device):
    """Prepare batch and run forward pass with all modalities."""
    masked_contact = batch['masked_contact'].to(device)
    mask_labels = batch['mask_labels'].to(device)
    distance = batch['distance'].to(device)
    cell_line_id = batch['cell_line_id'].to(device)
    low_res = batch['low_res_contact'].to(device)
    seq_tokens = batch['seq_tokens'].to(device)
    gene_features = batch['gene_features'].to(device)
    rda_source_tc = batch['rda_source_tc'].to(device)
    rda_target_tc = batch['rda_target_tc'].to(device)

    outputs = model(masked_contact, mask_labels, distance, cell_line_id,
                    low_res, seq_tokens, gene_features,
                    rda_source_tc, rda_target_tc)
    return outputs


def train(cfg: Config):
    set_seed(cfg.seed)
    device = cfg.get_device()

    exp_dir = os.path.join(cfg.output_dir, f'foundation_{int(time.time())}')
    os.makedirs(exp_dir, exist_ok=True)
    cfg.save(os.path.join(exp_dir, 'config.json'))
    print(f"Experiment: {exp_dir}", flush=True)
    print(f"Device: {device}", flush=True)

    cytoband_path = cfg.data.cytoband_path
    try:
        download_file(cfg.data.cytoband_url, cytoband_path)
    except Exception as e:
        print(f"Cytoband download failed: {e}")
        cytoband_path = None

    print("\n--- Data ---")
    train_loader, val_loader = create_dataloaders(
        cfg.data, cfg.mlm, cfg.training.batch_size, cytoband_path
    )
    print(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches", flush=True)

    model = build_model(cfg.model).to(device)
    print(f"\nModel: {model.count_parameters():,} parameters", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    total_steps = cfg.training.num_epochs * len(train_loader)
    warmup_steps = cfg.training.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    metric_keys = ['mlm', 'enhance', 'classify', 'kl', 'seq2contact',
                   'pearson', 'cell_acc', 'seq2contact_r']
    history = {f'train_{k}': [] for k in metric_keys}
    history.update({f'val_{k}': [] for k in metric_keys})
    history['lr'] = []
    best_val_loss = float('inf')

    print(f"\n--- Training {cfg.training.num_epochs} epochs ---\n", flush=True)

    use_mps = (device.type == 'mps')
    t_start = time.time()

    for epoch in range(1, cfg.training.num_epochs + 1):
        ep_start = time.time()
        model.train()
        ep = {k: [] for k in metric_keys}

        for batch in train_loader:
            outputs = _forward_batch(model, batch, device)
            losses = compute_losses(outputs, batch, cfg, device)

            optimizer.zero_grad(set_to_none=True)
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()
            scheduler.step()

            for k in ep:
                ep[k].append(losses[k])

        if use_mps:
            torch.mps.synchronize()
        ep_time = time.time() - ep_start

        lr = optimizer.param_groups[0]['lr']
        history['lr'].append(float(lr))
        for k in ep:
            history[f'train_{k}'].append(float(np.mean(ep[k])))

        # --- Validate ---
        if epoch % cfg.training.eval_every == 0 or epoch == cfg.training.num_epochs:
            model.eval()
            vep = {k: [] for k in metric_keys}
            with torch.no_grad():
                for batch in val_loader:
                    outputs = _forward_batch(model, batch, device)
                    losses = compute_losses(outputs, batch, cfg, device)
                    for k in vep:
                        vep[k].append(losses[k])

            for k in vep:
                history[f'val_{k}'].append(float(np.mean(vep[k])))

            val_mlm = history['val_mlm'][-1]
            if val_mlm < best_val_loss:
                best_val_loss = val_mlm
                torch.save(model.state_dict(), os.path.join(exp_dir, 'best_model.pt'))

        # --- Log ---
        if epoch % cfg.training.log_every == 0 or epoch == 1:
            t = history
            val_str = ""
            if t['val_mlm']:
                val_str = (f" | v_mlm={t['val_mlm'][-1]:.4f}"
                           f" v_r={t['val_pearson'][-1]:.3f}"
                           f" v_acc={t['val_cell_acc'][-1]:.2f}")
                if t['val_seq2contact_r']:
                    val_str += f" v_s2c={t['val_seq2contact_r'][-1]:.3f}"
            elapsed = time.time() - t_start
            print(f"[{epoch:>3d}/{cfg.training.num_epochs}] "
                  f"{ep_time:.1f}s "
                  f"lr={lr:.1e} "
                  f"mlm={t['train_mlm'][-1]:.4f} "
                  f"enh={t['train_enhance'][-1]:.4f} "
                  f"s2c={t['train_seq2contact'][-1]:.4f} "
                  f"r={t['train_pearson'][-1]:.3f} "
                  f"s2c_r={t['train_seq2contact_r'][-1]:.3f} "
                  f"acc={t['train_cell_acc'][-1]:.2f}"
                  f"{val_str}"
                  f" [{elapsed:.0f}s]", flush=True)

        if epoch % cfg.training.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
            }, os.path.join(exp_dir, f'checkpoint_ep{epoch}.pt'))

    torch.save(model.state_dict(), os.path.join(exp_dir, 'final_model.pt'))
    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Best val MLM loss: {best_val_loss:.6f}", flush=True)
    print(f"Saved to: {exp_dir}", flush=True)
    return exp_dir, model, history


if __name__ == '__main__':
    cfg = Config()
    train(cfg)
