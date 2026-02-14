"""
Hi-C Foundation Model - Multi-Modal Inference (v3)
=====================================================
Standalone inference for all tasks:
  1. Contact reconstruction (MLP head + Conv2D head comparison)
  2. Enhancement (low-res -> high-res via wavelet)
  3. Cell-line classification (identify cell type)
  4. Latent embedding extraction (for clustering)
  5. Sequence → Contact prediction (DNA only → Hi-C) with DNA string display
"""

import os
import json
import textwrap
import numpy as np
import torch
import matplotlib
try:
    get_ipython()  # exists in Jupyter/IPython
except NameError:
    matplotlib.use('Agg')  # headless only when not in notebook
import matplotlib.pyplot as plt

from config import Config, CELL_LINES
from model import build_model
from data import (load_chromosome, extract_windows, make_low_res,
                  extract_window_seq_tokens, extract_window_gene_features)
from utils import (set_seed, download_file, distance_matrix,
                   simulate_cell_line, quantile_clip,
                   load_genome_fasta, extract_bin_sequences,
                   load_gene_annotations, compute_gene_features)
from evaluate import (plot_contact_comparison, plot_enhancement_comparison,
                      plot_latent_clustering, plot_scatter, compute_metrics)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IDX_TO_BASE = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}


def _kmer_token_to_str(token: int, k: int = 6) -> str:
    """Convert a k-mer token ID back to a DNA string."""
    if token >= 4**k:
        return 'N' * k
    bases = []
    for _ in range(k):
        bases.append(_IDX_TO_BASE[token % 4])
        token //= 4
    return ''.join(reversed(bases))


def _tokens_to_dna_preview(tokens: np.ndarray, k: int = 6, max_show: int = 12) -> str:
    """Convert first few k-mer tokens to a readable DNA string preview."""
    valid = tokens[tokens < 4**k]
    if len(valid) == 0:
        return 'N' * k
    show = valid[:max_show]
    kmers = [_kmer_token_to_str(int(t), k) for t in show]
    seq = kmers[0]
    for km in kmers[1:]:
        seq += km[-1]  # overlap by k-1
    if len(valid) > max_show:
        seq += '...'
    return seq


def _extract_raw_dna_for_window(genome_seq, bins_df, valid_mask, bin_range,
                                 resolution, max_chars=200):
    """Extract actual raw DNA string for a window's genomic region."""
    if genome_seq is None:
        return None, None, None
    start_bin, end_bin = bin_range
    valid_idx = np.where(valid_mask)[0]
    if start_bin >= len(valid_idx) or end_bin > len(valid_idx):
        return None, None, None
    first_valid = valid_idx[start_bin]
    last_valid = valid_idx[min(end_bin - 1, len(valid_idx) - 1)]
    gstart = int(bins_df['start'].iloc[first_valid])
    gend = int(bins_df['end'].iloc[last_valid])
    raw = genome_seq[gstart:min(gstart + max_chars, gend)]
    return raw, gstart, gend


def load_model(cfg, model_path, device):
    model = build_model(cfg.model).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    # Handle both full state_dict and checkpoint format
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    else:
        state = ckpt
    # Allow loading old models that lack conv_contact_head weights
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def _make_dummy_modals(B, W, cfg, device):
    """Create default/dummy tensors for optional modalities."""
    seq = torch.full((B, W, cfg.data.seq_per_bin), 4096, dtype=torch.int32, device=device)
    gf = torch.zeros(B, W, 4, device=device)
    s_tc = torch.ones(B, device=device)
    t_tc = torch.ones(B, device=device)
    return seq, gf, s_tc, t_tc


def _forward(model, mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc):
    """Run model forward pass with all modalities."""
    with torch.no_grad():
        return model(mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)


# ---------------------------------------------------------------------------
# Task inference functions
# ---------------------------------------------------------------------------

def infer_reconstruct(model, window, cell_id, cfg, mask_ratio=0.3, device='cpu',
                      seq_tokens=None, gene_features=None):
    """Reconstruct a contact matrix with masked bins predicted."""
    W = window.shape[0]
    n_mask = max(1, int(W * mask_ratio))
    idx = np.random.permutation(W)
    mask_idx = idx[:n_mask]

    mask_labels = np.zeros(W, dtype=np.float32)
    mask_labels[mask_idx] = 1.0

    masked = window.copy()
    for i in mask_idx:
        masked[i, :] = 0.0
        masked[:, i] = 0.0

    mc = torch.from_numpy(masked).unsqueeze(0).to(device)
    ml = torch.from_numpy(mask_labels).unsqueeze(0).to(device)
    dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).to(device)
    cl = torch.tensor([cell_id], dtype=torch.long, device=device)
    lr = mc.clone()

    seq, gf, s_tc, t_tc = _make_dummy_modals(1, W, cfg, device)
    if seq_tokens is not None:
        seq = torch.from_numpy(seq_tokens).unsqueeze(0).to(device)
    if gene_features is not None:
        gf = torch.from_numpy(gene_features).unsqueeze(0).to(device)

    out = _forward(model, mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)

    return {
        'original': window,
        'masked': masked,
        'predicted': out['pred_contact'][0].cpu().numpy(),
        'mask_labels': mask_labels,
        'z': out['z'][0].cpu().numpy(),
        'cell_logits': out['cell_logits'][0].cpu().numpy(),
    }


def infer_enhance(model, window, cell_id, cfg, downsample_ratio=16, device='cpu',
                  seq_tokens=None, gene_features=None):
    """Enhance a low-resolution contact matrix."""
    W = window.shape[0]
    low_res = make_low_res(window[np.newaxis], ratio=downsample_ratio)[0]

    mc = torch.from_numpy(window).unsqueeze(0).to(device)
    ml = torch.zeros(1, W, device=device)
    dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).to(device)
    cl = torch.tensor([cell_id], dtype=torch.long, device=device)
    lr = torch.from_numpy(low_res).unsqueeze(0).to(device)

    seq, gf, s_tc, t_tc = _make_dummy_modals(1, W, cfg, device)
    if seq_tokens is not None:
        seq = torch.from_numpy(seq_tokens).unsqueeze(0).to(device)
    if gene_features is not None:
        gf = torch.from_numpy(gene_features).unsqueeze(0).to(device)

    out = _forward(model, mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)

    enhanced = out['enhanced']
    return {
        'original': window,
        'low_res': low_res,
        'enhanced': enhanced[0].cpu().numpy() if enhanced is not None else None,
    }


def infer_seq2contact(model, cfg, device='cpu',
                      seq_tokens=None, gene_features=None):
    """Predict Hi-C contact matrix from DNA sequence alone (no contact input)."""
    W = cfg.data.window_size

    # Zero contact input — prediction comes purely from sequence
    mc = torch.zeros(1, W, W, device=device)
    ml = torch.ones(1, W, device=device)  # all masked
    dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).to(device)
    cl = torch.tensor([0], dtype=torch.long, device=device)
    lr = torch.zeros(1, W, W, device=device)

    seq, gf, s_tc, t_tc = _make_dummy_modals(1, W, cfg, device)
    if seq_tokens is not None:
        seq = torch.from_numpy(seq_tokens).unsqueeze(0).to(device)
    if gene_features is not None:
        gf = torch.from_numpy(gene_features).unsqueeze(0).to(device)

    out = _forward(model, mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)

    s2c = out.get('seq2contact')
    return {
        'seq2contact': s2c[0].cpu().numpy() if s2c is not None else None,
    }


def infer_latent(model, windows, cell_ids, cfg, device='cpu',
                 all_seq_tokens=None, all_gene_features=None):
    """Extract latent embeddings for a batch of windows."""
    W = windows.shape[1]
    all_z = []
    bs = 16
    for i in range(0, len(windows), bs):
        batch_w = windows[i:i+bs]
        batch_cl = cell_ids[i:i+bs]
        B = len(batch_w)

        mc = torch.from_numpy(batch_w).to(device)
        ml = torch.zeros(B, W, device=device)
        dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).expand(B, -1, -1).to(device)
        cl = torch.tensor(batch_cl, dtype=torch.long, device=device)
        lr = mc.clone()

        seq, gf, s_tc, t_tc = _make_dummy_modals(B, W, cfg, device)
        if all_seq_tokens is not None:
            seq = torch.from_numpy(all_seq_tokens[i:i+bs]).to(device)
        if all_gene_features is not None:
            gf = torch.from_numpy(all_gene_features[i:i+bs]).to(device)

        out = _forward(model, mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)
        all_z.append(out['z'].cpu().numpy())

    return np.concatenate(all_z)


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_reconstruction(original, masked, predicted, mask_labels,
                        save_path, title=''):
    """Plot reconstruction: Original | Masked | Predicted | Error."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    cmap = 'YlOrRd'

    im0 = axes[0].matshow(original, cmap=cmap, vmin=0, vmax=vmax)
    axes[0].set_title('Original')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    n_masked = int(mask_labels.sum())
    im1 = axes[1].matshow(masked, cmap=cmap, vmin=0, vmax=vmax)
    axes[1].set_title(f'Masked ({n_masked}/{len(mask_labels)})')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].matshow(predicted, cmap=cmap, vmin=0, vmax=vmax)
    axes[2].set_title('Predicted')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    error = np.abs(predicted - original)
    im3 = axes[3].matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
    axes[3].set_title('Abs Error')
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_seq2contact_with_dna(predicted, original, save_path,
                               dna_preview='', genomic_region='',
                               title=''):
    """Plot seq→contact with DNA sequence info shown on the figure."""
    vmax = np.percentile(original[original > 0], 95) if (original > 0).any() else 1.0
    cmap = 'YlOrRd'
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Main title with genomic region
    main_title = title or 'DNA Sequence → Contact Prediction'
    if genomic_region:
        main_title += f'\n{genomic_region}'
    fig.suptitle(main_title, fontsize=13, fontweight='bold', y=1.05)

    im0 = axes[0].matshow(original, cmap=cmap, vmin=0, vmax=vmax)
    axes[0].set_title('Original (from Hi-C)', fontsize=11)
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].matshow(predicted, cmap=cmap, vmin=0, vmax=vmax)
    axes[1].set_title('Predicted (from DNA seq only)', fontsize=11)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    error = np.abs(predicted - original)
    im2 = axes[2].matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
    axes[2].set_title('Abs Error', fontsize=11)
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Show DNA sequence preview at the bottom
    if dna_preview:
        wrapped = textwrap.fill(dna_preview, width=100)
        fig.text(0.5, -0.02,
                 f'Input DNA (first {len(dna_preview)} bp): {wrapped}',
                 ha='center', va='top', fontsize=8, fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow',
                           edgecolor='gray', alpha=0.8))

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Main inference pipeline
# ---------------------------------------------------------------------------

def run_full_inference(cfg, model_path, save_dir):
    """Run all inference tasks and generate plots."""
    set_seed(cfg.seed)
    device = cfg.get_device()
    os.makedirs(save_dir, exist_ok=True)

    model = load_model(cfg, model_path, device)
    print(f"Model loaded: {model.count_parameters():,} params")

    cytoband_path = cfg.data.cytoband_path
    try:
        download_file(cfg.data.cytoband_url, cytoband_path)
    except:
        cytoband_path = None

    # Load gene annotations
    gene_df = None
    try:
        gene_df = load_gene_annotations(cfg.data.gtf_path)
    except:
        pass

    # Load base chromosome
    chrom = cfg.data.val_chroms[0] if cfg.data.val_chroms else 'chr22'
    print(f"\nLoading {chrom} @ {cfg.data.resolution // 1000}kb...")
    base_mat, n_valid, bins_df, valid_mask = load_chromosome(
        cfg.data.mcool_path, chrom, cfg.data.resolution, cytoband_path
    )

    # Load genome sequence and gene features for this chromosome
    genome_seq = load_genome_fasta(cfg.data.genome_dir, chrom)
    all_bin_tokens = None
    all_gene_feats = None
    if genome_seq is not None:
        all_bin_tokens = extract_bin_sequences(
            genome_seq, bins_df, valid_mask, cfg.data.kmer_size, cfg.data.seq_per_bin)
        print(f"  Genome loaded: {len(genome_seq):,} bp, tokenized {all_bin_tokens.shape[0]} bins")
    if gene_df is not None:
        all_gene_feats = compute_gene_features(
            bins_df, valid_mask, gene_df, cfg.data.resolution)
        print(f"  Gene features: {all_gene_feats.shape}")

    num_cl = cfg.model.num_cell_lines
    all_windows, all_cell_ids = [], []
    all_seq_tokens_list, all_gene_feats_list = [], []
    all_bin_ranges = []

    for cl_id in range(num_cl):
        if cl_id == 0:
            mat = base_mat
        else:
            mat = simulate_cell_line(base_mat, cl_id)
            mat = quantile_clip(mat, q=0.995)
            mx = mat.max()
            if mx > 0:
                mat = mat / mx

        wins, _, bin_ranges = extract_windows(mat, cfg.data.window_size, cfg.data.stride,
                                              0, cfg.data.min_contact_frac)
        if len(wins) > 0:
            all_windows.append(wins)
            all_cell_ids.append(np.full(len(wins), cl_id, dtype=np.int32))
            wst = extract_window_seq_tokens(all_bin_tokens, bin_ranges)
            wgf = extract_window_gene_features(all_gene_feats, bin_ranges)
            all_seq_tokens_list.append(wst)
            all_gene_feats_list.append(wgf)
            all_bin_ranges.append(bin_ranges)

    windows = np.concatenate(all_windows)
    cell_ids = np.concatenate(all_cell_ids)
    win_seq_tokens = np.concatenate(all_seq_tokens_list) if all_seq_tokens_list else None
    win_gene_feats = np.concatenate(all_gene_feats_list) if all_gene_feats_list else None
    bin_ranges_all = []
    for br in all_bin_ranges:
        bin_ranges_all.extend(br)
    print(f"Loaded {len(windows)} windows across {num_cl} cell lines")

    # ---- 1. Reconstruction (MLP vs Conv2D) ----
    print("\n--- Task 1: Contact Reconstruction ---")
    for cl_id in range(min(num_cl, 3)):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0:
            continue
        idx = np.where(cl_mask)[0][0]
        st = win_seq_tokens[idx] if win_seq_tokens is not None else None
        gf = win_gene_feats[idx] if win_gene_feats is not None else None
        result = infer_reconstruct(model, windows[idx], cl_id, cfg, device=device,
                                   seq_tokens=st, gene_features=gf)
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'

        metrics = compute_metrics(result['predicted'], result['original'])
        print(f"  {cl_name}: Pearson={metrics['pearson']:.4f}, MSE={metrics['mse']:.6f}")

        plot_reconstruction(
            result['original'], result['masked'],
            result['predicted'], result['mask_labels'],
            os.path.join(save_dir, f'reconstruct_{cl_name}.png'),
            title=f'{cl_name} — Contact Reconstruction',
        )

    # ---- 2. Enhancement ----
    print("\n--- Task 2: Contact Enhancement ---")
    for cl_id in range(min(num_cl, 3)):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0:
            continue
        idx = np.where(cl_mask)[0][0]
        st = win_seq_tokens[idx] if win_seq_tokens is not None else None
        gf = win_gene_feats[idx] if win_gene_feats is not None else None
        result = infer_enhance(model, windows[idx], cl_id, cfg,
                               downsample_ratio=cfg.data.downsample_ratio, device=device,
                               seq_tokens=st, gene_features=gf)
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'

        if result['enhanced'] is not None:
            enh_metrics = compute_metrics(result['enhanced'], result['original'])
            lr_metrics = compute_metrics(result['low_res'], result['original'])
            print(f"  {cl_name}: Low-res r={lr_metrics['pearson']:.4f} -> Enhanced r={enh_metrics['pearson']:.4f}")

            plot_enhancement_comparison(
                result['low_res'], result['enhanced'], result['original'],
                os.path.join(save_dir, f'enhance_{cl_name}.png'),
                title=f'{cl_name} — Enhancement',
            )

    # ---- 3. Cell-line Classification ----
    print("\n--- Task 3: Cell-line Classification ---")
    correct, total = 0, 0
    W = cfg.data.window_size
    for cl_id in range(num_cl):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0:
            continue
        test_idx = np.where(cl_mask)[0][:5]
        for idx in test_idx:
            mc = torch.from_numpy(windows[idx]).unsqueeze(0).to(device)
            ml = torch.zeros(1, W, device=device)
            dist = torch.from_numpy(distance_matrix(W)).unsqueeze(0).to(device)
            cl = torch.tensor([cl_id], dtype=torch.long, device=device)
            lr = mc.clone()
            seq, gf, s_tc, t_tc = _make_dummy_modals(1, W, cfg, device)
            if win_seq_tokens is not None:
                seq = torch.from_numpy(win_seq_tokens[idx]).unsqueeze(0).to(device)
            if win_gene_feats is not None:
                gf = torch.from_numpy(win_gene_feats[idx]).unsqueeze(0).to(device)
            out = _forward(model, mc, ml, dist, cl, lr, seq, gf, s_tc, t_tc)
            pred_cl = out['cell_logits'][0].argmax().item()
            if pred_cl == cl_id:
                correct += 1
            total += 1

    acc = correct / max(total, 1)
    print(f"  Classification accuracy: {correct}/{total} = {acc:.2%}")

    # ---- 4. Latent Clustering ----
    print("\n--- Task 4: Latent Space Clustering ---")
    z_all = infer_latent(model, windows, cell_ids, cfg, device=device,
                         all_seq_tokens=win_seq_tokens,
                         all_gene_features=win_gene_feats)
    print(f"  Latent shape: {z_all.shape}")

    plot_latent_clustering(z_all, cell_ids,
                           os.path.join(save_dir, 'latent_tsne.png'),
                           num_cell_lines=num_cl)

    # ---- 5. Sequence → Contact Prediction (with DNA display) ----
    print("\n--- Task 5: Sequence → Contact Prediction ---")
    s2c_results = []
    for cl_id in range(min(num_cl, 3)):
        cl_mask = cell_ids == cl_id
        if cl_mask.sum() == 0:
            continue
        idx = np.where(cl_mask)[0][0]
        st = win_seq_tokens[idx] if win_seq_tokens is not None else None
        gf = win_gene_feats[idx] if win_gene_feats is not None else None

        result = infer_seq2contact(model, cfg, device=device,
                                   seq_tokens=st, gene_features=gf)
        cl_name = CELL_LINES[cl_id] if cl_id < len(CELL_LINES) else f'CL{cl_id}'

        if result['seq2contact'] is not None:
            s2c_metrics = compute_metrics(result['seq2contact'], windows[idx])
            print(f"  {cl_name}: Pearson={s2c_metrics['pearson']:.4f}, MSE={s2c_metrics['mse']:.6f}")
            s2c_results.append(s2c_metrics)

            # Extract DNA sequence info for display
            dna_preview = ''
            genomic_region = ''
            if st is not None:
                # Show k-mer tokens as DNA string for first bin
                dna_preview = _tokens_to_dna_preview(st[0], k=cfg.data.kmer_size, max_show=30)
                print(f"    DNA input (bin 0): ...{dna_preview[:80]}...")

            if idx < len(bin_ranges_all) and genome_seq is not None:
                br = bin_ranges_all[idx]
                raw_dna, gstart, gend = _extract_raw_dna_for_window(
                    genome_seq, bins_df, valid_mask, br, cfg.data.resolution)
                if raw_dna is not None:
                    genomic_region = f'{chrom}:{gstart:,}-{gend:,} ({(gend-gstart)/1e6:.2f} Mb)'
                    dna_preview = raw_dna[:150]
                    print(f"    Region: {genomic_region}")
                    print(f"    Raw DNA: {raw_dna[:60]}...{raw_dna[-20:]}")

            plot_seq2contact_with_dna(
                result['seq2contact'], windows[idx],
                os.path.join(save_dir, f'seq2contact_{cl_name}.png'),
                dna_preview=dna_preview,
                genomic_region=genomic_region,
                title=f'{cl_name} — DNA Sequence → Contact Prediction',
            )

    # Save summary
    summary = {
        'n_windows': int(len(windows)),
        'n_cell_lines': int(num_cl),
        'classification_accuracy': float(acc),
        'latent_dim': int(z_all.shape[1]),
        'seq2contact_results': s2c_results,
    }
    with open(os.path.join(save_dir, 'inference_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll inference results saved to {save_dir}")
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

    save_dir = os.path.join(args.exp_dir, 'inference_v3')
    run_full_inference(cfg, model_path, save_dir)
