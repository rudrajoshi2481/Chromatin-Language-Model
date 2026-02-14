"""
Hi-C Foundation Model v2 - Training Script
=============================================
Enhanced with:
  - Regulatory element prediction loss (BCE multi-label)
  - Cross-modal attention fusion training
  - Fast overfit mode for quick validation on MPS
  - v1 weight loading support
"""

import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import set_seed, download_file, distance_matrix

from v2.config_v2 import Config, CELL_LINES
from v2.model_v2 import build_model_v2
from v2.data_v2 import create_dataloaders_v2


def _gradient_loss(pred, target):
    """Spatial gradient loss: penalizes blurriness by matching edge structure."""
    # Horizontal and vertical gradients
    pred_dx = pred[:, :, 1:] - pred[:, :, :-1]
    pred_dy = pred[:, 1:, :] - pred[:, :-1, :]
    tgt_dx = target[:, :, 1:] - target[:, :, :-1]
    tgt_dy = target[:, 1:, :] - target[:, :-1, :]
    return F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy)


def compute_losses_v2(outputs, batch, cfg, device):
    """Compute all v2 losses including regulatory prediction."""
    pred = outputs['pred_contact']
    target = batch['original_contact'].to(device)
    mask_labels = batch['mask_labels'].to(device)
    B, W, _ = pred.shape

    # --- 1. MLM loss: MSE + L1 + gradient sharpness ---
    row_mask = mask_labels.unsqueeze(2).expand_as(pred)
    col_mask = mask_labels.unsqueeze(1).expand_as(pred)
    mask_2d = (row_mask + col_mask).clamp(max=1.0)
    diff_sq = (pred - target) ** 2
    masked_loss = (diff_sq * mask_2d).sum() / mask_2d.sum().clamp(min=1.0)
    # Global reconstruction: MSE + L1 (L1 preserves sharpness better than MSE)
    global_mse = diff_sq.mean()
    global_l1 = F.l1_loss(pred, target)
    # Gradient loss: match spatial edges
    grad_loss = _gradient_loss(pred, target)
    # Combine: masked + global + sharpness
    mlm_loss = 0.5 * masked_loss + 0.2 * global_mse + 0.15 * global_l1 + 0.15 * grad_loss

    # Pearson on full matrix (not just masked)
    p_flat, t_flat = pred.reshape(-1), target.reshape(-1)
    pc, tc = p_flat - p_flat.mean(), t_flat - t_flat.mean()
    pearson = ((pc * tc).sum() / torch.sqrt(
        (pc**2).sum() * (tc**2).sum() + 1e-8)).item()

    # --- 2. Enhancement loss: MSE + L1 + gradient ---
    enhance_loss = torch.tensor(0.0, device=device)
    if outputs['enhanced'] is not None:
        enh_mse = F.mse_loss(outputs['enhanced'], target)
        enh_l1 = F.l1_loss(outputs['enhanced'], target)
        enh_grad = _gradient_loss(outputs['enhanced'], target)
        enhance_loss = 0.5 * enh_mse + 0.25 * enh_l1 + 0.25 * enh_grad

    # --- 3. Classification loss ---
    cell_ids = batch['cell_line_id'].to(device)
    classify_loss = F.cross_entropy(outputs['cell_logits'], cell_ids)
    cell_acc = (outputs['cell_logits'].argmax(dim=1) == cell_ids).float().mean().item()

    # --- 4. KL divergence ---
    mu, logvar = outputs['mu'], outputs['logvar']
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # --- 5. Seq → Contact loss (padding-aware) ---
    seq2contact_loss = torch.tensor(0.0, device=device)
    seq2contact_r = 0.0
    if outputs['seq2contact'] is not None:
        s2c = outputs['seq2contact']
        # Only compute loss on non-zero (non-padded) regions
        s2c_mask = (s2c.abs() > 1e-8).float()
        n_valid = s2c_mask.sum().clamp(min=1.0)
        seq2contact_loss = ((s2c - target) ** 2 * s2c_mask).sum() / n_valid
        # Pearson on valid regions only
        valid_idx = s2c_mask > 0.5
        if valid_idx.sum() > 10:
            sp, st = s2c[valid_idx], target[valid_idx]
            spc, stc = sp - sp.mean(), st - st.mean()
            seq2contact_r = ((spc * stc).sum() / torch.sqrt(
                (spc**2).sum() * (stc**2).sum() + 1e-8)).item()
        else:
            seq2contact_r = 0.0

    # --- 6. (NEW) Regulatory element prediction loss ---
    regulatory_loss = torch.tensor(0.0, device=device)
    reg_acc = 0.0
    if outputs['regulatory_logits'] is not None:
        reg_labels = batch['regulatory_labels'].to(device)  # (B, W, 5)
        reg_logits = outputs['regulatory_logits']            # (B, W, 5)
        # Multi-label BCE loss
        regulatory_loss = F.binary_cross_entropy_with_logits(
            reg_logits, reg_labels)
        # Accuracy: per-class threshold at 0.5
        reg_preds = (torch.sigmoid(reg_logits) > 0.5).float()
        reg_acc = (reg_preds == reg_labels).float().mean().item()

    # --- Total ---
    total = (cfg.training.w_mlm * mlm_loss
             + cfg.training.w_enhance * enhance_loss
             + cfg.training.w_classify * classify_loss
             + cfg.training.w_latent * kl_loss
             + cfg.training.w_seq2contact * seq2contact_loss
             + cfg.training.w_regulatory * regulatory_loss)

    return {
        'total': total,
        'mlm': mlm_loss.item(),
        'enhance': enhance_loss.item(),
        'classify': classify_loss.item(),
        'kl': kl_loss.item(),
        'seq2contact': seq2contact_loss.item(),
        'regulatory': regulatory_loss.item(),
        'pearson': pearson,
        'cell_acc': cell_acc,
        'seq2contact_r': seq2contact_r,
        'reg_acc': reg_acc,
    }


def _forward_batch_v2(model, batch, device):
    """Prepare batch and run forward pass."""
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


def train_v2(cfg: Config, v1_model_path: str = None,
             overfit_batches: int = 0):
    """
    Train v2 model.

    Args:
        cfg: v2 Config
        v1_model_path: optional path to v1 best_model.pt for weight init
        overfit_batches: if > 0, only train on this many batches (fast test)
    """
    set_seed(cfg.seed)
    device = cfg.get_device()

    tag = 'overfit' if overfit_batches > 0 else 'full'
    exp_dir = os.path.join(cfg.output_dir,
                           f'v2_{tag}_{int(time.time())}')
    os.makedirs(exp_dir, exist_ok=True)
    cfg.save(os.path.join(exp_dir, 'config.json'))
    print(f"Experiment: {exp_dir}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Version: v2 (cross-modal attention + regulatory head)", flush=True)

    cytoband_path = cfg.data.cytoband_path
    try:
        download_file(cfg.data.cytoband_url, cytoband_path)
    except Exception as e:
        print(f"Cytoband download failed: {e}")
        cytoband_path = None

    print("\n--- Data (v2) ---", flush=True)
    train_loader, val_loader = create_dataloaders_v2(
        cfg.data, cfg.mlm, cfg.training.batch_size, cytoband_path)
    print(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches",
          flush=True)

    model = build_model_v2(cfg.model).to(device)
    print(f"\nModel v2: {model.count_parameters():,} parameters", flush=True)

    # Optionally load v1 weights
    if v1_model_path and os.path.exists(v1_model_path):
        print(f"\nLoading v1 weights from {v1_model_path}...", flush=True)
        v1_state = torch.load(v1_model_path, map_location=device,
                              weights_only=True)
        model.load_v1_weights(v1_state)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay)

    effective_batches = overfit_batches if overfit_batches > 0 else len(train_loader)
    total_steps = cfg.training.num_epochs * effective_batches
    warmup_steps = cfg.training.warmup_epochs * effective_batches

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    metric_keys = ['mlm', 'enhance', 'classify', 'kl', 'seq2contact',
                   'regulatory', 'pearson', 'cell_acc', 'seq2contact_r', 'reg_acc']
    history = {f'train_{k}': [] for k in metric_keys}
    history.update({f'val_{k}': [] for k in metric_keys})
    history['lr'] = []
    best_val_loss = float('inf')

    print(f"\n--- Training {cfg.training.num_epochs} epochs "
          f"({'overfit ' + str(overfit_batches) + ' batches' if overfit_batches > 0 else 'full'}) ---\n",
          flush=True)

    use_mps = (device.type == 'mps')
    t_start = time.time()

    # For overfit mode: cache the first N batches
    overfit_cache = []
    if overfit_batches > 0:
        for i, batch in enumerate(train_loader):
            if i >= overfit_batches:
                break
            overfit_cache.append(batch)
        print(f"Cached {len(overfit_cache)} batches for overfitting", flush=True)

    for epoch in range(1, cfg.training.num_epochs + 1):
        ep_start = time.time()
        model.train()
        epoch_metrics = {k: 0.0 for k in metric_keys}
        n_batches = 0

        data_iter = overfit_cache if overfit_batches > 0 else train_loader

        with torch.set_grad_enabled(True):
            for batch in data_iter:
                outputs = _forward_batch_v2(model, batch, device)
                losses = compute_losses_v2(outputs, batch, cfg, device)

                optimizer.zero_grad(set_to_none=True)
                losses['total'].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.training.grad_clip)
                optimizer.step()
                scheduler.step()

                for k in metric_keys:
                    epoch_metrics[k] += losses.get(k, 0.0)
                n_batches += 1

        for k in metric_keys:
            epoch_metrics[k] /= max(n_batches, 1)
            history[f'train_{k}'].append(epoch_metrics[k])
        history['lr'].append(scheduler.get_last_lr()[0])

        # Validation
        if epoch % cfg.training.eval_every == 0 or epoch == cfg.training.num_epochs:
            model.eval()
            val_metrics = {k: 0.0 for k in metric_keys}
            n_val = 0
            with torch.no_grad():
                val_iter = overfit_cache[:1] if overfit_batches > 0 else val_loader
                for batch in val_iter:
                    outputs = _forward_batch_v2(model, batch, device)
                    losses = compute_losses_v2(outputs, batch, cfg, device)
                    for k in metric_keys:
                        val_metrics[k] += losses.get(k, 0.0)
                    n_val += 1

            for k in metric_keys:
                val_metrics[k] /= max(n_val, 1)
                history[f'val_{k}'].append(val_metrics[k])

            val_total = (cfg.training.w_mlm * val_metrics['mlm']
                        + cfg.training.w_enhance * val_metrics['enhance']
                        + cfg.training.w_seq2contact * val_metrics['seq2contact']
                        + cfg.training.w_regulatory * val_metrics['regulatory'])

            if val_total < best_val_loss:
                best_val_loss = val_total
                torch.save(model.state_dict(),
                          os.path.join(exp_dir, 'best_model.pt'))

        ep_time = time.time() - ep_start
        elapsed = time.time() - t_start

        if epoch % cfg.training.log_every == 0 or epoch == 1:
            print(f"E{epoch:>3d} | "
                  f"mlm={epoch_metrics['mlm']:.4f} "
                  f"enh={epoch_metrics['enhance']:.4f} "
                  f"s2c={epoch_metrics['seq2contact']:.4f} "
                  f"reg={epoch_metrics['regulatory']:.4f} | "
                  f"r={epoch_metrics['pearson']:.3f} "
                  f"s2c_r={epoch_metrics['seq2contact_r']:.3f} "
                  f"cl={epoch_metrics['cell_acc']:.2f} "
                  f"reg_acc={epoch_metrics['reg_acc']:.3f} | "
                  f"{ep_time:.1f}s ({elapsed:.0f}s total)",
                  flush=True)

        # Save checkpoint
        if epoch % cfg.training.save_every == 0:
            torch.save(model.state_dict(),
                      os.path.join(exp_dir, f'model_ep{epoch}.pt'))

    # Save final
    torch.save(model.state_dict(), os.path.join(exp_dir, 'final_model.pt'))

    # Save history
    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Results saved to {exp_dir}", flush=True)
    return exp_dir, history


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train Hi-C Foundation Model v2')
    parser.add_argument('--overfit', type=int, default=0,
                        help='Number of batches for fast overfit test (0=full training)')
    parser.add_argument('--epochs', type=int, default=0,
                        help='Override number of epochs')
    parser.add_argument('--v1-weights', type=str, default='',
                        help='Path to v1 best_model.pt for weight initialization')
    parser.add_argument('--batch-size', type=int, default=0,
                        help='Override batch size')
    args = parser.parse_args()

    cfg = Config()

    if args.epochs > 0:
        cfg.training.num_epochs = args.epochs
    if args.batch_size > 0:
        cfg.training.batch_size = args.batch_size

    # For overfit test: smaller epochs, frequent logging
    if args.overfit > 0:
        if args.epochs == 0:
            cfg.training.num_epochs = 100
        cfg.training.log_every = 1
        cfg.training.eval_every = 10
        cfg.training.save_every = 50

    train_v2(cfg, v1_model_path=args.v1_weights or None,
             overfit_batches=args.overfit)
