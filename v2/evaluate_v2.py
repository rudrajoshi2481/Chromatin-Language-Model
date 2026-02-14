"""
Hi-C Foundation Model v2 - Comprehensive Evaluation
======================================================
Generates all plots for:
  - Knowledge space visualization (gene features, regulatory labels)
  - All task head results (reconstruction, enhancement, s2c, classification, regulatory)
  - Cross-modal attention analysis
  - v1 vs v2 comparison
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix
from typing import Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import set_seed, download_file, distance_matrix, simulate_cell_line, quantile_clip
from data import (load_chromosome, extract_windows, make_low_res,
                  extract_window_seq_tokens, extract_window_gene_features)
from utils import load_genome_fasta, extract_bin_sequences

from v2.config_v2 import Config, CELL_LINES
from v2.model_v2 import build_model_v2
from v2.utils_v2 import compute_gene_features_v2, compute_regulatory_labels

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'figure.dpi': 150, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})

REG_NAMES = ['promoter', 'prox_enh', 'dist_enh', 'ctcf', 'exon', 'intron', 'intergenic']
FEAT_NAMES = [
    'gene_count', 'gene_density', 'avg_length', 'strand_bias',
    'promoter_overlap', 'exon_overlap', 'intron_overlap', 'intergenic',
    'min_tss_dist', 'min_tes_dist', 'reg_density', 'gc_content'
]


def compute_metrics(pred, target, mask=None):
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


def _forward_single(model, window, cell_id, cfg, device,
                     seq_tokens=None, gene_features=None,
                     mask_labels=None, low_res=None):
    """Run single-window forward pass."""
    W = window.shape[0]
    mc = torch.from_numpy(window).unsqueeze(0).to(device)
    ml = torch.from_numpy(mask_labels).unsqueeze(0).to(device) if mask_labels is not None \
        else torch.zeros(1, W, device=device)
    dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).to(device)
    cl = torch.tensor([cell_id], dtype=torch.long, device=device)
    lr = torch.from_numpy(low_res).unsqueeze(0).to(device) if low_res is not None else mc.clone()
    seq = torch.from_numpy(seq_tokens).unsqueeze(0).to(device) if seq_tokens is not None \
        else torch.full((1, W, cfg.data.seq_per_bin), 4096, dtype=torch.int32, device=device)
    gf = torch.from_numpy(gene_features).unsqueeze(0).to(device) if gene_features is not None \
        else torch.zeros(1, W, cfg.data.gene_feature_dim, device=device)
    s_tc = torch.ones(1, device=device)
    t_tc = torch.ones(1, device=device)

    with torch.no_grad():
        out = model(mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)
    return out


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_knowledge_space(gene_feats, reg_labels, save_dir, chrom='chr22'):
    """Plot gene feature distributions and regulatory label stats."""
    n_valid = gene_feats.shape[0]

    # 1. Gene feature distributions
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    fig.suptitle(f'v2 Knowledge Space — Gene Features ({chrom}, {n_valid} bins)',
                 fontsize=14, fontweight='bold')
    for i, (ax, name) in enumerate(zip(axes.flat, FEAT_NAMES)):
        vals = gene_feats[:, i]
        ax.hist(vals, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
        ax.set_title(f'[{i}] {name}\nmean={vals.mean():.3f}')
        ax.set_xlabel('Value [0,1]')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'knowledge_gene_features.png'))
    plt.close()

    # 2. Feature correlation
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = np.corrcoef(gene_feats.T)
    im = ax.matshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(12)); ax.set_xticklabels(FEAT_NAMES, rotation=45, ha='left', fontsize=8)
    ax.set_yticks(range(12)); ax.set_yticklabels(FEAT_NAMES, fontsize=8)
    for i in range(12):
        for j in range(12):
            ax.text(j, i, f'{corr[i,j]:.2f}', ha='center', va='center', fontsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title('Gene Feature Correlation', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'knowledge_feature_correlation.png'))
    plt.close()

    # 3. Regulatory label distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    reg_counts = reg_labels.sum(axis=0)
    colors = ['#e74c3c', '#f39c12', '#e67e22', '#3498db', '#2ecc71', '#9b59b6', '#95a5a6']
    bars = ax.bar(REG_NAMES, reg_counts, color=colors)
    for bar, count in zip(bars, reg_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{int(count)}\n({count/n_valid:.1%})', ha='center', fontsize=9)
    ax.set_ylabel('Bins')
    ax.set_title(f'ENCODE cCRE Regulatory Elements — {chrom} ({n_valid} bins)',
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'knowledge_regulatory_distribution.png'))
    plt.close()

    # 4. Co-occurrence of regulatory elements
    fig, ax = plt.subplots(figsize=(8, 7))
    n_reg = reg_labels.shape[1]
    cooccur = np.zeros((n_reg, n_reg))
    for i in range(n_reg):
        for j in range(n_reg):
            cooccur[i, j] = ((reg_labels[:, i] > 0.5) & (reg_labels[:, j] > 0.5)).sum()
    im = ax.matshow(cooccur, cmap='YlOrRd')
    ax.set_xticks(range(n_reg)); ax.set_xticklabels(REG_NAMES, rotation=45, ha='left')
    ax.set_yticks(range(n_reg)); ax.set_yticklabels(REG_NAMES)
    for i in range(n_reg):
        for j in range(n_reg):
            ax.text(j, i, f'{int(cooccur[i,j])}', ha='center', va='center', fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title('Regulatory Element Co-occurrence', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'knowledge_regulatory_cooccurrence.png'))
    plt.close()

    print(f'  Knowledge space plots saved to {save_dir}')


def plot_window_knowledge(window, gene_feats_win, reg_labels_win, save_path, title=''):
    """Plot contact matrix with gene features and regulatory labels for one window."""
    W = window.shape[0]
    fig = plt.figure(figsize=(22, 14))
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')

    ax1 = fig.add_subplot(3, 1, 1)
    vmax = np.percentile(window[window > 0], 95) if (window > 0).any() else 1.0
    im = ax1.matshow(window, cmap='YlOrRd', vmin=0, vmax=vmax, aspect='auto')
    ax1.set_title('Contact Matrix')
    plt.colorbar(im, ax=ax1, fraction=0.02, pad=0.02)

    ax2 = fig.add_subplot(3, 1, 2)
    im2 = ax2.matshow(gene_feats_win.T, cmap='viridis', aspect='auto')
    ax2.set_yticks(range(12))
    ax2.set_yticklabels(FEAT_NAMES, fontsize=7)
    ax2.set_title('Gene Features (12-dim)')
    plt.colorbar(im2, ax=ax2, fraction=0.02, pad=0.02)

    ax3 = fig.add_subplot(3, 1, 3)
    colors_map = plt.cm.Set1(np.linspace(0, 1, 7))
    im3 = ax3.matshow(reg_labels_win.T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax3.set_yticks(range(7))
    ax3.set_yticklabels(REG_NAMES, fontsize=9)
    ax3.set_title('Regulatory Labels (ENCODE cCRE)')
    plt.colorbar(im3, ax=ax3, fraction=0.02, pad=0.02)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_reconstruction(original, masked, predicted, mask_labels, save_path, title=''):
    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    metrics = compute_metrics(predicted, original)
    n_masked = int(mask_labels.sum())
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(f'{title} (r={metrics["pearson"]:.4f})', fontsize=14, fontweight='bold')
    for ax, data, t in zip(axes[:3],
                           [original, masked, predicted],
                           ['Original', f'Masked ({n_masked}/{len(mask_labels)})', 'Predicted']):
        im = ax.matshow(data, cmap='YlOrRd', vmin=0, vmax=vmax)
        ax.set_title(t)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    error = np.abs(predicted - original)
    im = axes[3].matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
    axes[3].set_title(f'Abs Error (MAE={error.mean():.4f})')
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return metrics


def plot_enhancement(low_res, enhanced, original, save_path, title=''):
    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    enh_m = compute_metrics(enhanced, original)
    lr_m = compute_metrics(low_res, original)
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    fig.suptitle(f'{title} (r: {lr_m["pearson"]:.3f} → {enh_m["pearson"]:.3f})',
                 fontsize=14, fontweight='bold')
    for ax, data, t in zip(axes[:3],
                           [low_res, enhanced, original],
                           [f'Low-Res (r={lr_m["pearson"]:.3f})',
                            f'Enhanced (r={enh_m["pearson"]:.3f})',
                            'Original (Target)']):
        im = ax.matshow(data, cmap='YlOrRd', vmin=0, vmax=vmax)
        ax.set_title(t)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    diff = np.abs(enhanced - original)
    im = axes[3].matshow(diff, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
    axes[3].set_title(f'|Enh-Orig| MAE={diff.mean():.4f}')
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return enh_m, lr_m


def plot_seq2contact(predicted, original, save_path, title=''):
    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    metrics = compute_metrics(predicted, original)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'{title} (r={metrics["pearson"]:.4f})', fontsize=14, fontweight='bold')
    im0 = axes[0].matshow(original, cmap='YlOrRd', vmin=0, vmax=vmax)
    axes[0].set_title('Original (Hi-C)')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].matshow(predicted, cmap='YlOrRd', vmin=0, vmax=vmax)
    axes[1].set_title('Predicted (DNA+Gene)')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    error = np.abs(predicted - original)
    im2 = axes[2].matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
    axes[2].set_title(f'Abs Error (MAE={error.mean():.4f})')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return metrics


def plot_regulatory_predictions(all_preds, all_true, save_path):
    """Plot regulatory prediction accuracy per class."""
    n_classes = all_true.shape[1]
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle('Regulatory Element Prediction — Per-Class Analysis',
                 fontsize=14, fontweight='bold')

    # Per-class ROC-like analysis
    for j in range(min(n_classes, 7)):
        ax = axes.flat[j]
        pred_j = all_preds[:, j]
        true_j = all_true[:, j]
        # Histogram of predictions by true label
        pos = pred_j[true_j > 0.5]
        neg = pred_j[true_j < 0.5]
        ax.hist(neg, bins=30, alpha=0.6, color='blue', label=f'Neg ({len(neg)})', density=True)
        ax.hist(pos, bins=30, alpha=0.6, color='red', label=f'Pos ({len(pos)})', density=True)
        acc = ((pred_j > 0.5) == (true_j > 0.5)).mean()
        ax.set_title(f'{REG_NAMES[j]} (acc={acc:.3f})')
        ax.legend(fontsize=8)
        ax.set_xlabel('Predicted probability')

    # Summary bar chart
    ax = axes.flat[7]
    accs = []
    for j in range(n_classes):
        acc = ((all_preds[:, j] > 0.5) == (all_true[:, j] > 0.5)).mean()
        accs.append(acc)
    colors = ['#e74c3c', '#f39c12', '#e67e22', '#3498db', '#2ecc71', '#9b59b6', '#95a5a6']
    ax.bar(REG_NAMES, accs, color=colors[:n_classes])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Accuracy')
    ax.set_title('Per-Class Accuracy')
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    for i, acc in enumerate(accs):
        ax.text(i, acc + 0.02, f'{acc:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return accs


def plot_training_curves(history, save_path):
    """Plot training curves from history dict."""
    n_epochs = len(history.get('train_mlm', []))
    if n_epochs == 0:
        return
    epochs = range(1, n_epochs + 1)

    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle('v2 Training Curves', fontsize=14, fontweight='bold')

    plot_specs = [
        ('mlm', 'MLM Loss', True),
        ('enhance', 'Enhancement Loss', True),
        ('seq2contact', 'Seq→Contact Loss', True),
        ('regulatory', 'Regulatory Loss', True),
        ('pearson', 'MLM Pearson r', False),
        ('seq2contact_r', 'S2C Pearson r', False),
        ('cell_acc', 'Cell-line Accuracy', False),
        ('reg_acc', 'Regulatory Accuracy', False),
    ]

    for ax, (key, title, use_log) in zip(axes.flat, plot_specs):
        train_key = f'train_{key}'
        val_key = f'val_{key}'
        if train_key in history and len(history[train_key]) > 0:
            ax.plot(epochs, history[train_key], 'b-', label='Train', lw=1.5)
        if val_key in history and len(history[val_key]) > 0:
            val_epochs = np.linspace(1, n_epochs, len(history[val_key]))
            ax.plot(val_epochs, history[val_key], 'r-o', label='Val', lw=1.5, ms=3)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        if use_log:
            ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_v2(cfg: Config, model_path: str, save_dir: str):
    """Run comprehensive v2 evaluation with all plots."""
    set_seed(cfg.seed)
    device = cfg.get_device()
    os.makedirs(save_dir, exist_ok=True)

    # Load model
    model = build_model_v2(cfg.model).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded v2 model: {model.count_parameters():,} params from {model_path}")

    # Load data
    cytoband_path = cfg.data.cytoband_path
    try:
        download_file(cfg.data.cytoband_url, cytoband_path)
    except:
        cytoband_path = None

    chrom = cfg.data.val_chroms[0] if cfg.data.val_chroms else 'chr22'
    print(f"\nLoading {chrom}...")
    base_mat, n_valid, bins_df, valid_mask = load_chromosome(
        cfg.data.mcool_path, chrom, cfg.data.resolution, cytoband_path)

    genome_seq = load_genome_fasta(cfg.data.genome_dir, chrom)
    all_bin_tokens = extract_bin_sequences(
        genome_seq, bins_df, valid_mask, cfg.data.kmer_size, cfg.data.seq_per_bin)

    gene_feats = compute_gene_features_v2(
        bins_df, valid_mask, cfg.data.gtf_path, cfg.data.resolution, genome_seq=genome_seq)
    reg_labels = compute_regulatory_labels(
        bins_df, valid_mask, cfg.data.gtf_path, cfg.data.resolution,
        ccre_path=cfg.data.ccre_path)

    W = cfg.data.window_size
    num_cl = cfg.model.num_cell_lines

    all_windows, all_cell_ids = [], []
    all_seq_list, all_gene_list, all_reg_list, all_bin_ranges = [], [], [], []

    for cl_id in range(num_cl):
        mat = base_mat if cl_id == 0 else quantile_clip(simulate_cell_line(base_mat, cl_id), q=0.995)
        if cl_id > 0:
            mx = mat.max()
            if mx > 0: mat = mat / mx
        wins, _, bin_ranges = extract_windows(mat, W, cfg.data.stride, 0, cfg.data.min_contact_frac)
        if len(wins) > 0:
            all_windows.append(wins)
            all_cell_ids.append(np.full(len(wins), cl_id, dtype=np.int32))
            all_seq_list.append(extract_window_seq_tokens(all_bin_tokens, bin_ranges))
            all_gene_list.append(extract_window_gene_features(gene_feats, bin_ranges))
            all_reg_list.append(extract_window_gene_features(reg_labels, bin_ranges))
            all_bin_ranges.extend(bin_ranges)

    windows = np.concatenate(all_windows)
    cell_ids = np.concatenate(all_cell_ids)
    win_seq = np.concatenate(all_seq_list)
    win_genes = np.concatenate(all_gene_list)
    win_reg = np.concatenate(all_reg_list)
    print(f"Loaded {len(windows)} windows, {num_cl} cell lines")

    # ---- 0. Knowledge Space Plots ----
    print("\n--- Knowledge Space ---")
    plot_knowledge_space(gene_feats, reg_labels, save_dir, chrom)

    # Window-level knowledge
    for i in range(min(3, len(windows))):
        plot_window_knowledge(
            windows[i], win_genes[i], win_reg[i],
            os.path.join(save_dir, f'knowledge_window_{i}.png'),
            title=f'Window {i} — Knowledge Space')

    # ---- 1. Reconstruction ----
    print("\n--- Task 1: Reconstruction ---")
    for cl_id in range(min(num_cl, 3)):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0: continue
        idx = np.where(cl_mask)[0][0]
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'

        n_mask = max(1, int(W * 0.3))
        mask_idx = np.random.permutation(W)[:n_mask]
        mask_labels_arr = np.zeros(W, dtype=np.float32)
        mask_labels_arr[mask_idx] = 1.0
        masked = windows[idx].copy()
        for mi in mask_idx:
            masked[mi, :] = 0.0; masked[:, mi] = 0.0

        out = _forward_single(model, masked, cl_id, cfg, device,
                              seq_tokens=win_seq[idx], gene_features=win_genes[idx],
                              mask_labels=mask_labels_arr)
        predicted = out['pred_contact'][0].cpu().numpy()
        m = plot_reconstruction(
            windows[idx], masked, predicted, mask_labels_arr,
            os.path.join(save_dir, f'reconstruct_{cl_name}.png'),
            title=f'{cl_name} — Reconstruction')
        print(f"  {cl_name}: r={m['pearson']:.4f}, MSE={m['mse']:.6f}")

    # ---- 2. Enhancement ----
    print("\n--- Task 2: Enhancement ---")
    for cl_id in range(min(num_cl, 3)):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0: continue
        idx = np.where(cl_mask)[0][0]
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'

        low_res = make_low_res(windows[idx][np.newaxis], ratio=cfg.data.downsample_ratio)[0]
        out = _forward_single(model, windows[idx], cl_id, cfg, device,
                              seq_tokens=win_seq[idx], gene_features=win_genes[idx],
                              low_res=low_res)
        if out['enhanced'] is not None:
            enhanced = out['enhanced'][0].cpu().numpy()
            enh_m, lr_m = plot_enhancement(
                low_res, enhanced, windows[idx],
                os.path.join(save_dir, f'enhance_{cl_name}.png'),
                title=f'{cl_name} — Enhancement')
            print(f"  {cl_name}: LR r={lr_m['pearson']:.4f} → Enh r={enh_m['pearson']:.4f}")

    # ---- 3. Cell-line Classification ----
    print("\n--- Task 3: Classification ---")
    correct, total = 0, 0
    for cl_id in range(num_cl):
        cl_mask = cell_ids == cl_id
        test_idx = np.where(cl_mask)[0][:5]
        for idx in test_idx:
            out = _forward_single(model, windows[idx], cl_id, cfg, device,
                                  seq_tokens=win_seq[idx], gene_features=win_genes[idx])
            pred_cl = out['cell_logits'][0].argmax().item()
            if pred_cl == cl_id: correct += 1
            total += 1
    acc = correct / max(total, 1)
    print(f"  Accuracy: {correct}/{total} = {acc:.1%}")

    # ---- 4. Latent Clustering ----
    print("\n--- Task 4: Latent Clustering ---")
    all_z = []
    for i in range(0, len(windows), 16):
        batch_w = windows[i:i+16]
        batch_cl = cell_ids[i:i+16]
        B = len(batch_w)
        mc = torch.from_numpy(batch_w).to(device)
        ml = torch.zeros(B, W, device=device)
        dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).expand(B, -1, -1).to(device)
        cl = torch.tensor(batch_cl, dtype=torch.long, device=device)
        lr = mc.clone()
        seq = torch.from_numpy(win_seq[i:i+B]).to(device)
        gf = torch.from_numpy(win_genes[i:i+B]).to(device)
        s_tc = torch.ones(B, device=device)
        t_tc = torch.ones(B, device=device)
        with torch.no_grad():
            out = model(mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)
        all_z.append(out['z'].cpu().numpy())
    z_all = np.concatenate(all_z)

    perp = min(30, len(z_all) - 1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, n_iter=500)
    z2d = tsne.fit_transform(z_all)
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.Set2(np.linspace(0, 1, num_cl))
    for cl_id in range(num_cl):
        mask = cell_ids == cl_id
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'
        ax.scatter(z2d[mask, 0], z2d[mask, 1], c=[colors[cl_id]], s=30,
                  alpha=0.7, label=cl_name, edgecolors='none')
    ax.set_title('v2 Latent Space (t-SNE)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, markerscale=2)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'latent_tsne.png'))
    plt.close()
    print(f"  Latent shape: {z_all.shape}")

    # ---- 5. Seq → Contact ----
    print("\n--- Task 5: Seq → Contact ---")
    s2c_results = {}
    for cl_id in range(min(num_cl, 3)):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0: continue
        idx = np.where(cl_mask)[0][0]
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'

        # Zero contact — prediction from DNA+genes only
        zero_win = np.zeros_like(windows[idx])
        mask_all = np.ones(W, dtype=np.float32)
        out = _forward_single(model, zero_win, cl_id, cfg, device,
                              seq_tokens=win_seq[idx], gene_features=win_genes[idx],
                              mask_labels=mask_all)
        if out['seq2contact'] is not None:
            s2c = out['seq2contact'][0].cpu().numpy()
            m = plot_seq2contact(
                s2c, windows[idx],
                os.path.join(save_dir, f'seq2contact_{cl_name}.png'),
                title=f'{cl_name} — Seq→Contact')
            s2c_results[cl_name] = m
            print(f"  {cl_name}: r={m['pearson']:.4f}")

    # ---- 5b. Padding Test ----
    print("\n--- Task 5b: Padding Test ---")
    idx = 0
    PAD_IDX = 4096

    # Full padding: should produce blank output
    full_pad_seq = np.full_like(win_seq[idx], PAD_IDX)
    out_pad = _forward_single(model, np.zeros_like(windows[idx]), 0, cfg, device,
                               seq_tokens=full_pad_seq, gene_features=win_genes[idx],
                               mask_labels=np.ones(W, dtype=np.float32))
    s2c_pad = out_pad['seq2contact'][0].cpu().numpy()
    print(f"  Full padding: max={s2c_pad.max():.6f}, mean={s2c_pad.mean():.6f}")
    print(f"  All blank: {'YES' if s2c_pad.max() < 0.01 else 'NO'}")

    # Half padding: first 32 real, last 32 padding
    half_seq = np.full_like(win_seq[idx], PAD_IDX)
    half_seq[:32] = win_seq[idx][:32]
    out_half = _forward_single(model, np.zeros_like(windows[idx]), 0, cfg, device,
                                seq_tokens=half_seq, gene_features=win_genes[idx],
                                mask_labels=np.ones(W, dtype=np.float32))
    s2c_half = out_half['seq2contact'][0].cpu().numpy()
    real_region = s2c_half[:32, :32].mean()
    pad_region = s2c_half[32:, 32:].mean()
    cross_region = s2c_half[:32, 32:].mean()
    print(f"  Half padding:")
    print(f"    Real (0:32,0:32): {real_region:.4f}")
    print(f"    Pad (32:64,32:64): {pad_region:.6f}")
    print(f"    Cross (0:32,32:64): {cross_region:.6f}")
    print(f"    Padding zeroed: {'YES' if pad_region < 0.01 else 'NO'}")

    # Plot padding test
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Padding Test — Seq→Contact', fontsize=14, fontweight='bold')
    im0 = axes[0].matshow(s2c_pad, cmap='YlOrRd', vmin=0, vmax=0.01)
    axes[0].set_title(f'Full Padding (max={s2c_pad.max():.4f})')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].matshow(s2c_half, cmap='YlOrRd', vmin=0,
                           vmax=max(0.01, np.percentile(s2c_half[s2c_half>0], 95) if (s2c_half>0).any() else 0.01))
    axes[1].set_title('Half Padding (0:32 real, 32:64 pad)')
    axes[1].axhline(y=31.5, color='cyan', lw=2, ls='--')
    axes[1].axvline(x=31.5, color='cyan', lw=2, ls='--')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    # Full real for comparison
    out_real = _forward_single(model, np.zeros_like(windows[idx]), 0, cfg, device,
                                seq_tokens=win_seq[idx], gene_features=win_genes[idx],
                                mask_labels=np.ones(W, dtype=np.float32))
    s2c_real = out_real['seq2contact'][0].cpu().numpy()
    vmax_real = np.percentile(s2c_real[s2c_real>0], 95) if (s2c_real>0).any() else 1.0
    im2 = axes[2].matshow(s2c_real, cmap='YlOrRd', vmin=0, vmax=vmax_real)
    axes[2].set_title(f'Full Real (r={compute_metrics(s2c_real, windows[idx])["pearson"]:.4f})')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'padding_test.png'))
    plt.close()

    # ---- 5c. Knowledge Space Understanding Test ----
    print("\n--- Task 5c: Knowledge Space Understanding ---")
    # Test: does gene knowledge actually improve seq2contact?
    out_with_genes = _forward_single(model, windows[idx], 0, cfg, device,
                                      seq_tokens=win_seq[idx], gene_features=win_genes[idx])
    out_no_genes = _forward_single(model, windows[idx], 0, cfg, device,
                                    seq_tokens=win_seq[idx],
                                    gene_features=np.zeros_like(win_genes[idx]))
    s2c_wg = out_with_genes['seq2contact'][0].cpu().numpy()
    s2c_ng = out_no_genes['seq2contact'][0].cpu().numpy()
    r_wg = compute_metrics(s2c_wg, windows[idx])['pearson']
    r_ng = compute_metrics(s2c_ng, windows[idx])['pearson']
    print(f"  S2C with genes: r={r_wg:.4f}")
    print(f"  S2C without genes: r={r_ng:.4f}")
    print(f"  Gene knowledge impact: {r_wg - r_ng:+.4f}")

    # Regulatory prediction with/without genes
    reg_wg = torch.sigmoid(out_with_genes['regulatory_logits'][0]).cpu().numpy()
    reg_ng = torch.sigmoid(out_no_genes['regulatory_logits'][0]).cpu().numpy()
    reg_true_w0 = win_reg[idx]
    acc_wg = ((reg_wg > 0.5) == (reg_true_w0 > 0.5)).mean()
    acc_ng = ((reg_ng > 0.5) == (reg_true_w0 > 0.5)).mean()
    print(f"  Reg acc with genes: {acc_wg:.3f}")
    print(f"  Reg acc without genes: {acc_ng:.3f}")
    print(f"  Gene knowledge impact on reg: {acc_wg - acc_ng:+.3f}")

    # Plot knowledge understanding
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle('Knowledge Space Understanding Test', fontsize=14, fontweight='bold')
    vmax = np.percentile(windows[idx][windows[idx]>0], 95) if (windows[idx]>0).any() else 1.0
    im = axes[0,0].matshow(windows[idx], cmap='YlOrRd', vmin=0, vmax=vmax)
    axes[0,0].set_title('Original Contact')
    plt.colorbar(im, ax=axes[0,0], fraction=0.046, pad=0.04)
    vmax_s = max(np.percentile(s2c_wg[s2c_wg>0], 95) if (s2c_wg>0).any() else 0.01, 0.01)
    im = axes[0,1].matshow(s2c_wg, cmap='YlOrRd', vmin=0, vmax=vmax_s)
    axes[0,1].set_title(f'S2C WITH genes (r={r_wg:.4f})')
    plt.colorbar(im, ax=axes[0,1], fraction=0.046, pad=0.04)
    im = axes[0,2].matshow(s2c_ng, cmap='YlOrRd', vmin=0, vmax=vmax_s)
    axes[0,2].set_title(f'S2C WITHOUT genes (r={r_ng:.4f})')
    plt.colorbar(im, ax=axes[0,2], fraction=0.046, pad=0.04)
    # Difference
    diff = np.abs(s2c_wg - s2c_ng)
    im = axes[1,0].matshow(diff, cmap='hot_r', vmin=0, vmax=diff.max()*0.5+1e-6)
    axes[1,0].set_title(f'|With - Without| genes (max={diff.max():.4f})')
    plt.colorbar(im, ax=axes[1,0], fraction=0.046, pad=0.04)
    # Reg prediction comparison
    im = axes[1,1].matshow(reg_wg.T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    axes[1,1].set_yticks(range(7)); axes[1,1].set_yticklabels(REG_NAMES, fontsize=8)
    axes[1,1].set_title(f'Reg WITH genes (acc={acc_wg:.3f})')
    plt.colorbar(im, ax=axes[1,1], fraction=0.02, pad=0.02)
    im = axes[1,2].matshow(reg_ng.T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    axes[1,2].set_yticks(range(7)); axes[1,2].set_yticklabels(REG_NAMES, fontsize=8)
    axes[1,2].set_title(f'Reg WITHOUT genes (acc={acc_ng:.3f})')
    plt.colorbar(im, ax=axes[1,2], fraction=0.02, pad=0.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'knowledge_understanding.png'))
    plt.close()

    # ---- 6. Regulatory Prediction ----
    print("\n--- Task 6: Regulatory Prediction ---")
    all_reg_preds, all_reg_true = [], []
    for i in range(min(len(windows), 50)):
        out = _forward_single(model, windows[i], int(cell_ids[i]), cfg, device,
                              seq_tokens=win_seq[i], gene_features=win_genes[i])
        if out['regulatory_logits'] is not None:
            pred = torch.sigmoid(out['regulatory_logits'][0]).cpu().numpy()
            all_reg_preds.append(pred)
            all_reg_true.append(win_reg[i])

    if all_reg_preds:
        reg_preds = np.concatenate(all_reg_preds)
        reg_true = np.concatenate(all_reg_true)
        accs = plot_regulatory_predictions(
            reg_preds, reg_true,
            os.path.join(save_dir, 'regulatory_predictions.png'))
        print(f"  Per-class accuracy: {dict(zip(REG_NAMES, [f'{a:.3f}' for a in accs]))}")

        # Predicted vs True for first window
        fig, axes = plt.subplots(1, 2, figsize=(16, 4))
        fig.suptitle('Regulatory Prediction — Window 0', fontsize=14, fontweight='bold')
        im0 = axes[0].matshow(all_reg_true[0].T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        axes[0].set_yticks(range(7)); axes[0].set_yticklabels(REG_NAMES, fontsize=8)
        axes[0].set_title('Ground Truth (ENCODE)'); axes[0].set_xlabel('Bin')
        plt.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.02)
        im1 = axes[1].matshow(all_reg_preds[0].T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        axes[1].set_yticks(range(7)); axes[1].set_yticklabels(REG_NAMES, fontsize=8)
        axes[1].set_title('Model Prediction'); axes[1].set_xlabel('Bin')
        plt.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.02)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'regulatory_window0.png'))
        plt.close()

    # ---- Load and plot training curves if available ----
    history_path = os.path.join(os.path.dirname(model_path), 'history.json')
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        plot_training_curves(history, os.path.join(save_dir, 'training_curves.png'))
        print(f"\n  Training curves plotted from {history_path}")

    # ---- Save summary ----
    summary = {
        'n_windows': int(len(windows)),
        'n_cell_lines': int(num_cl),
        'classification_accuracy': float(acc),
        'latent_dim': int(z_all.shape[1]),
        'regulatory_classes': int(reg_labels.shape[1]),
        'model_params': int(model.count_parameters()),
        'version': 'v2_fixed',
        's2c_results': {k: v['pearson'] for k, v in s2c_results.items()},
        'padding_test': {
            'full_pad_blank': bool(s2c_pad.max() < 0.01),
            'half_pad_zeroed': bool(pad_region < 0.01),
        },
        'knowledge_test': {
            's2c_with_genes': float(r_wg),
            's2c_without_genes': float(r_ng),
            'gene_impact': float(r_wg - r_ng),
            'reg_acc_with_genes': float(acc_wg),
            'reg_acc_without_genes': float(acc_ng),
        },
    }
    with open(os.path.join(save_dir, 'eval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll v2 evaluation results saved to {save_dir}")
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-dir', type=str, required=True)
    args = parser.parse_args()

    cfg_path = os.path.join(args.exp_dir, 'config.json')
    cfg = Config.load(cfg_path) if os.path.exists(cfg_path) else Config()

    model_path = os.path.join(args.exp_dir, 'best_model.pt')
    if not os.path.exists(model_path):
        model_path = os.path.join(args.exp_dir, 'final_model.pt')

    save_dir = os.path.join(args.exp_dir, 'eval_v2')
    evaluate_v2(cfg, model_path, save_dir)
