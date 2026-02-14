"""
Hi-C Foundation Model - Evaluation & Visualization
=====================================================
Multi-task evaluation: MLM, enhancement, clustering, classification.
"""

import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report
from typing import Dict, Optional

from config import Config, CELL_LINES
from model import build_model
from data import create_dataloaders
from utils import set_seed, download_file, distance_matrix


plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'figure.dpi': 150, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})


def compute_metrics(pred: np.ndarray, target: np.ndarray,
                    mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    if mask is not None:
        p, t = pred[mask > 0.5], target[mask > 0.5]
    else:
        p, t = pred.flatten(), target.flatten()
    mse = float(np.mean((p - t) ** 2))
    mae = float(np.mean(np.abs(p - t)))
    if len(p) > 2 and np.std(p) > 1e-8 and np.std(t) > 1e-8:
        r, _ = pearsonr(p, t)
        rho, _ = spearmanr(p, t)
    else:
        r, rho = 0.0, 0.0
    return {'mse': mse, 'mae': mae, 'pearson': float(r), 'spearman': float(rho)}


def plot_contact_comparison(original, masked, predicted, mask_1d,
                            save_path, title='', enhanced=None):
    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    cmap = 'YlOrRd'
    ncols = 5 if enhanced is not None else 4
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

    for ax, data, t in zip(axes[:3],
                           [original, masked, predicted],
                           ['Original', f'Masked ({mask_1d.sum():.0f}/{len(mask_1d)})', 'Predicted']):
        im = ax.matshow(data, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(t)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    error = np.abs(predicted - original)
    im = axes[3].matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
    axes[3].set_title('Abs Error')
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    if enhanced is not None and ncols == 5:
        im = axes[4].matshow(enhanced, cmap=cmap, vmin=0, vmax=vmax)
        axes[4].set_title('Enhanced (low→high)')
        plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_training_curves(history: dict, save_path: str):
    n_train = len(history.get('train_mlm', []))
    if n_train == 0:
        return
    epochs = range(1, n_train + 1)
    n_val = len(history.get('val_mlm', []))
    val_epochs = np.linspace(1, n_train, n_val) if n_val > 0 else []

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Row 1: losses
    for ax, key, title in zip(axes[0],
                               ['mlm', 'enhance', 'classify'],
                               ['MLM Loss', 'Enhancement Loss', 'Classification Loss']):
        ax.plot(epochs, history[f'train_{key}'], 'b-', label='Train', lw=1.5)
        if n_val > 0 and f'val_{key}' in history:
            ax.plot(val_epochs, history[f'val_{key}'], 'r-o', label='Val', lw=1.5, ms=3)
        ax.set_xlabel('Epoch')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        if key != 'classify':
            ax.set_yscale('log')

    # Row 2: metrics
    ax = axes[1][0]
    ax.plot(epochs, history['train_pearson'], 'b-', label='Train', lw=1.5)
    if n_val > 0:
        ax.plot(val_epochs, history['val_pearson'], 'r-o', label='Val', lw=1.5, ms=3)
    ax.set_title('Pearson r (masked)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1][1]
    ax.plot(epochs, history['train_cell_acc'], 'b-', label='Train', lw=1.5)
    if n_val > 0:
        ax.plot(val_epochs, history['val_cell_acc'], 'r-o', label='Val', lw=1.5, ms=3)
    ax.set_title('Cell-type Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1][2]
    if 'train_kl' in history:
        ax.plot(epochs, history['train_kl'], 'g-', label='KL div', lw=1.5)
    ax.plot(epochs, history['lr'], 'k--', label='LR', lw=1)
    ax.set_title('KL Divergence & LR')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_scatter(pred, target, save_path, title='Predicted vs Original'):
    fig, ax = plt.subplots(figsize=(6, 6))
    n = len(pred)
    if n > 50000:
        idx = np.random.choice(n, 50000, replace=False)
        pred, target = pred[idx], target[idx]
    ax.scatter(target, pred, alpha=0.1, s=1, c='steelblue')
    lim = max(target.max(), pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'r--', lw=1, label='y=x')
    r, _ = pearsonr(pred, target)
    ax.set_xlabel('Original')
    ax.set_ylabel('Predicted')
    ax.set_title(f'{title}\nPearson r = {r:.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_latent_clustering(z_all, labels, save_path, num_cell_lines=4):
    """t-SNE visualization of latent space colored by cell line."""
    if len(z_all) < 5:
        return
    perp = min(30, len(z_all) - 1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, n_iter=500)
    z2d = tsne.fit_transform(z_all)

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.Set2(np.linspace(0, 1, num_cell_lines))
    cl_names = CELL_LINES[:num_cell_lines]

    for cl_id in range(num_cell_lines):
        mask = labels == cl_id
        if mask.sum() == 0:
            continue
        ax.scatter(z2d[mask, 0], z2d[mask, 1], c=[colors[cl_id]], s=20,
                   alpha=0.7, label=cl_names[cl_id], edgecolors='none')

    ax.set_title('Latent Space (t-SNE) — Cell-Line Clustering')
    ax.legend(fontsize=10, markerscale=2)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_enhancement_comparison(low_res, enhanced, original, save_path, title=''):
    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    cmap = 'YlOrRd'
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    for ax, data, t in zip(axes, [low_res, enhanced, original],
                           ['Low-Res Input', 'Enhanced', 'Original (Target)']):
        im = ax.matshow(data, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(t)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def evaluate_model(cfg: Config, model_path: str, save_dir: str):
    set_seed(cfg.seed)
    device = cfg.get_device()
    os.makedirs(save_dir, exist_ok=True)

    model = build_model(cfg.model).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded model from {model_path}")

    cytoband_path = cfg.data.cytoband_path
    try:
        download_file(cfg.data.cytoband_url, cytoband_path)
    except:
        cytoband_path = None

    _, val_loader = create_dataloaders(
        cfg.data, cfg.mlm, cfg.training.batch_size, cytoband_path
    )

    all_pred, all_target, all_mask, all_z, all_cl = [], [], [], [], []
    all_enhanced, all_low_res = [], []
    all_s2c = []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            mc = batch['masked_contact'].to(device)
            ml = batch['mask_labels'].to(device)
            dist = batch['distance'].to(device)
            cl = batch['cell_line_id'].to(device)
            lr = batch['low_res_contact'].to(device)
            seq = batch['seq_tokens'].to(device)
            gf = batch['gene_features'].to(device)
            s_tc = batch['rda_source_tc'].to(device)
            t_tc = batch['rda_target_tc'].to(device)

            outputs = model(mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)

            pred_np = outputs['pred_contact'].cpu().numpy()
            orig_np = batch['original_contact'].numpy()
            mask_np = batch['mask_labels'].numpy()
            masked_np = batch['masked_contact'].numpy()
            z_np = outputs['z'].cpu().numpy()
            cl_np = batch['cell_line_id'].numpy()
            lr_np = batch['low_res_contact'].numpy()

            all_pred.append(pred_np)
            all_target.append(orig_np)
            all_mask.append(mask_np)
            all_z.append(z_np)
            all_cl.append(cl_np)
            all_low_res.append(lr_np)

            enh_np = None
            if outputs['enhanced'] is not None:
                enh_np = outputs['enhanced'].cpu().numpy()
                all_enhanced.append(enh_np)

            if outputs.get('seq2contact') is not None:
                all_s2c.append(outputs['seq2contact'].cpu().numpy())

            if i < 3:
                for j in range(min(2, pred_np.shape[0])):
                    e = enh_np[j] if enh_np is not None else None
                    cl_name = CELL_LINES[cl_np[j]] if cl_np[j] < len(CELL_LINES) else f'CL{cl_np[j]}'
                    plot_contact_comparison(
                        orig_np[j], masked_np[j], pred_np[j], mask_np[j],
                        os.path.join(save_dir, f'sample_b{i}_s{j}.png'),
                        title=f'{cl_name} — Batch {i}, Sample {j}',
                        enhanced=e,
                    )
                    if e is not None:
                        plot_enhancement_comparison(
                            lr_np[j], e, orig_np[j],
                            os.path.join(save_dir, f'enhance_b{i}_s{j}.png'),
                            title=f'{cl_name} — Enhancement',
                        )

    all_pred = np.concatenate(all_pred)
    all_target = np.concatenate(all_target)
    all_mask = np.concatenate(all_mask)
    all_z = np.concatenate(all_z)
    all_cl = np.concatenate(all_cl)

    B, W, _ = all_pred.shape
    row_mask = all_mask[:, :, None] * np.ones((1, 1, W))
    col_mask = all_mask[:, None, :] * np.ones((1, W, 1))
    mask_2d = np.clip(row_mask + col_mask, 0, 1)

    metrics_masked = compute_metrics(all_pred, all_target, mask_2d)
    metrics_full = compute_metrics(all_pred, all_target)

    # Enhancement metrics
    enhance_metrics = {}
    if all_enhanced:
        all_enh = np.concatenate(all_enhanced)
        all_lr = np.concatenate(all_low_res)
        enhance_metrics = compute_metrics(all_enh, all_target)
        lr_metrics = compute_metrics(all_lr, all_target)
        print(f"\n--- Enhancement ---")
        print(f"  Low-res baseline: Pearson={lr_metrics['pearson']:.4f}")
        print(f"  Enhanced:         Pearson={enhance_metrics['pearson']:.4f}")

    print(f"\n--- MLM Evaluation ---")
    print(f"  Masked: MSE={metrics_masked['mse']:.6f}, r={metrics_masked['pearson']:.4f}")
    print(f"  Full:   MSE={metrics_full['mse']:.6f}, r={metrics_full['pearson']:.4f}")

    # Scatter plots
    plot_scatter(all_pred[mask_2d > 0.5], all_target[mask_2d > 0.5],
                 os.path.join(save_dir, 'scatter_masked.png'),
                 'Masked: Predicted vs Original')
    plot_scatter(all_pred.flatten(), all_target.flatten(),
                 os.path.join(save_dir, 'scatter_full.png'),
                 'Full: Predicted vs Original')

    # Latent clustering
    plot_latent_clustering(all_z, all_cl, os.path.join(save_dir, 'latent_tsne.png'),
                           num_cell_lines=cfg.model.num_cell_lines)

    # Seq2Contact metrics + plots
    s2c_metrics = {}
    if all_s2c:
        all_s2c_np = np.concatenate(all_s2c)
        s2c_metrics = compute_metrics(all_s2c_np, all_target)
        print(f"\n--- Seq→Contact ---")
        print(f"  Pearson={s2c_metrics['pearson']:.4f}, MSE={s2c_metrics['mse']:.6f}")

        # Scatter plot: seq2contact predicted vs original
        plot_scatter(all_s2c_np.flatten(), all_target.flatten(),
                     os.path.join(save_dir, 'scatter_seq2contact.png'),
                     f'Seq→Contact: Predicted vs Original (r={s2c_metrics["pearson"]:.4f})')

        # Contact comparison plots for first few samples
        for j in range(min(3, len(all_s2c_np))):
            vmax = np.percentile(all_target[j][all_target[j] > 0], 95) if (all_target[j] > 0).any() else 1.0
            cmap = 'YlOrRd'
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            fig.suptitle(f'Seq→Contact — Sample {j}', fontsize=14, fontweight='bold', y=1.02)
            im0 = axes[0].matshow(all_target[j], cmap=cmap, vmin=0, vmax=vmax)
            axes[0].set_title('Original (Hi-C)')
            plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
            im1 = axes[1].matshow(all_s2c_np[j], cmap=cmap, vmin=0, vmax=vmax)
            axes[1].set_title('Predicted (DNA seq only)')
            plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
            error = np.abs(all_s2c_np[j] - all_target[j])
            im2 = axes[2].matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
            axes[2].set_title('Abs Error')
            plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'seq2contact_sample_{j}.png'))
            plt.close()

    results = {
        'masked': metrics_masked, 'full': metrics_full,
        'enhancement': enhance_metrics,
        'seq2contact': s2c_metrics,
        'n_samples': int(len(all_pred)),
        'n_cell_lines': int(cfg.model.num_cell_lines),
    }
    with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nAll plots saved to {save_dir}")
    return results
