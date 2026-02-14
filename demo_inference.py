"""
Comprehensive Inference Demo — Shows every step of the pipeline in detail.
Generates detailed plots and prints step-by-step explanations.
"""

import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import Config, CELL_LINES
from model import build_model
from data import load_chromosome, extract_windows, make_low_res
from utils import (set_seed, download_file, distance_matrix,
                   simulate_cell_line, quantile_clip, log1p_normalize,
                   scale_to_unit, LearnableWaveletLayer)
from evaluate import compute_metrics

# ──────────────────────────────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────────────────────────────

EXP_DIR = './experiments/foundation_1770738938'
SAVE_DIR = os.path.join(EXP_DIR, 'demo')
os.makedirs(SAVE_DIR, exist_ok=True)

cfg = Config.load(os.path.join(EXP_DIR, 'config.json'))
set_seed(cfg.seed)
device = cfg.get_device()

print("=" * 70)
print("  Hi-C FOUNDATION MODEL — COMPREHENSIVE INFERENCE DEMO")
print("=" * 70)

# Load model
model_path = os.path.join(EXP_DIR, 'best_model.pt')
model = build_model(cfg.model).to(device)
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.eval()
print(f"\nModel loaded: {model.count_parameters():,} parameters")
print(f"Device: {device}")

# Load data
cytoband_path = cfg.data.cytoband_path
try:
    download_file(cfg.data.cytoband_url, cytoband_path)
except:
    cytoband_path = None

chrom = 'chr22'
print(f"\nLoading {chrom} @ {cfg.data.resolution//1000}kb resolution...")
base_mat, n_valid = load_chromosome(
    cfg.data.mcool_path, chrom, cfg.data.resolution, cytoband_path
)
print(f"  Compact matrix shape: {base_mat.shape}")
print(f"  Value range: [{base_mat.min():.4f}, {base_mat.max():.4f}]")
print(f"  Nonzero fraction: {(base_mat > 0).sum() / base_mat.size:.2%}")

# Extract windows
wins, pos = extract_windows(base_mat, cfg.data.window_size, cfg.data.stride,
                            0, cfg.data.min_contact_frac)
print(f"  Extracted {len(wins)} windows of size {cfg.data.window_size}×{cfg.data.window_size}")

# ──────────────────────────────────────────────────────────────────────
# DEMO 1: Step-by-step tokenization visualization
# ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  DEMO 1: TOKENIZATION — How a contact window becomes tokens")
print("=" * 70)

win = wins[5]  # Pick a representative window
W = win.shape[0]

print(f"\n  Window shape: ({W}, {W})")
print(f"  This represents {W} genomic bins × {cfg.data.resolution//1000}kb = {W * cfg.data.resolution // 1000}kb = {W * cfg.data.resolution / 1e6:.1f} Mb of genome")
print(f"\n  Each ROW is one 'token' — the contact profile of one 25kb bin:")
print(f"  Token 0 (bin 0):  [{', '.join(f'{v:.3f}' for v in win[0, :8])} ... ] ({W} values)")
print(f"  Token 1 (bin 1):  [{', '.join(f'{v:.3f}' for v in win[1, :8])} ... ] ({W} values)")
print(f"  Token 2 (bin 2):  [{', '.join(f'{v:.3f}' for v in win[2, :8])} ... ] ({W} values)")
print(f"  ...")
print(f"  Token 63 (bin 63): [{', '.join(f'{v:.3f}' for v in win[63, :8])} ... ] ({W} values)")

# Visualize the window and its token structure
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('DEMO 1: Tokenization — Contact Window → Token Rows', fontsize=14, fontweight='bold')

# Full window
vmax = np.percentile(win[win > 0], 95) if (win > 0).any() else 1.0
im = axes[0].matshow(win, cmap='YlOrRd', vmin=0, vmax=vmax)
axes[0].set_title(f'Full Contact Window\n({W}×{W} = {W} tokens)')
axes[0].set_xlabel('Bin index (token index)')
axes[0].set_ylabel('Bin index (token index)')
plt.colorbar(im, ax=axes[0], fraction=0.046)

# Show individual token rows
token_ids = [0, 10, 30, 50, 63]
colors = plt.cm.Set1(np.linspace(0, 1, len(token_ids)))
for i, (tid, color) in enumerate(zip(token_ids, colors)):
    axes[1].plot(win[tid, :], color=color, label=f'Token {tid}', alpha=0.8, lw=1.5)
axes[1].set_title('Token Values (Contact Profiles)\nEach row = one token')
axes[1].set_xlabel('Target bin index')
axes[1].set_ylabel('Contact frequency (normalized)')
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)

# Distance matrix
dist = distance_matrix(W)
im2 = axes[2].matshow(dist, cmap='viridis')
axes[2].set_title('Genomic Distance Matrix\n|bin_i - bin_j|')
axes[2].set_xlabel('Bin index')
axes[2].set_ylabel('Bin index')
plt.colorbar(im2, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'demo1_tokenization.png'), dpi=150)
plt.close()
print(f"\n  Saved: demo1_tokenization.png")

# ──────────────────────────────────────────────────────────────────────
# DEMO 2: Masking process visualization
# ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  DEMO 2: MASKING — BERT-style masking for Hi-C")
print("=" * 70)

np.random.seed(42)
n_mask = max(1, int(W * 0.30))
all_idx = np.random.permutation(W)
mask_idx = sorted(all_idx[:n_mask])

print(f"\n  Masking {n_mask} out of {W} bins (30%)")
print(f"  Masked bin indices: {mask_idx[:10]}... (showing first 10)")

mask_labels = np.zeros(W, dtype=np.float32)
mask_labels[mask_idx] = 1.0

masked = win.copy()
for i in mask_idx:
    masked[i, :] = 0.0
    masked[:, i] = 0.0

fig, axes = plt.subplots(1, 4, figsize=(24, 6))
fig.suptitle('DEMO 2: BERT-Style Masking for Hi-C Contact Matrix', fontsize=14, fontweight='bold')

im = axes[0].matshow(win, cmap='YlOrRd', vmin=0, vmax=vmax)
axes[0].set_title(f'Original\n({W}×{W})')
plt.colorbar(im, ax=axes[0], fraction=0.046)

im = axes[1].matshow(masked, cmap='YlOrRd', vmin=0, vmax=vmax)
axes[1].set_title(f'Masked Input\n({n_mask}/{W} bins zeroed)')
plt.colorbar(im, ax=axes[1], fraction=0.046)

# Show mask pattern
mask_2d = np.zeros_like(win)
for i in mask_idx:
    mask_2d[i, :] = 1.0
    mask_2d[:, i] = 1.0
im = axes[2].matshow(mask_2d, cmap='Blues', vmin=0, vmax=1)
axes[2].set_title(f'Mask Pattern\n(blue = hidden from model)')
plt.colorbar(im, ax=axes[2], fraction=0.046)

# Show what model must predict
target_masked = win.copy()
target_masked[mask_2d < 0.5] = 0
im = axes[3].matshow(target_masked, cmap='YlOrRd', vmin=0, vmax=vmax)
axes[3].set_title('Target: What Model Must Predict\n(only masked positions)')
plt.colorbar(im, ax=axes[3], fraction=0.046)

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'demo2_masking.png'), dpi=150)
plt.close()
print(f"  Saved: demo2_masking.png")

# ──────────────────────────────────────────────────────────────────────
# DEMO 3: Full model forward pass with detailed outputs
# ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  DEMO 3: MODEL FORWARD PASS — Step by step")
print("=" * 70)

mc = torch.from_numpy(masked).unsqueeze(0).to(device)
ml = torch.from_numpy(mask_labels).unsqueeze(0).to(device)
dist_t = torch.from_numpy(distance_matrix(W)).unsqueeze(0).to(device)
cl = torch.tensor([0], dtype=torch.long, device=device)
lr_win = make_low_res(win[np.newaxis], ratio=cfg.data.downsample_ratio)[0]
lr_t = torch.from_numpy(lr_win).unsqueeze(0).to(device)

print(f"\n  Input tensors:")
print(f"    masked_contact:  {mc.shape}  (1 window, {W}×{W})")
print(f"    mask_labels:     {ml.shape}  ({int(ml.sum().item())} bins masked)")
print(f"    distance:        {dist_t.shape}")
print(f"    cell_line_id:    {cl.shape}  (cell line: {CELL_LINES[cl.item()]})")
print(f"    low_res_contact: {lr_t.shape}")

with torch.no_grad():
    # Step-by-step forward pass
    print(f"\n  Step 1: Value Embedding")
    contact_emb = model.value_embed(mc)
    print(f"    contact_emb: {contact_emb.shape}  (each bin's row → 128-dim)")

    print(f"\n  Step 2: Position + Cell-Line Embedding")
    pos_emb = model.pos_embed(torch.arange(W, device=device))
    cell_emb = model.cell_proj(model.cell_embed(cl))
    print(f"    pos_emb: {pos_emb.shape}  (64 positions → 128-dim each)")
    print(f"    cell_emb: {cell_emb.shape}  (K562 → 128-dim)")

    print(f"\n  Step 3: Wavelet Decomposition")
    mat_2d = mc.unsqueeze(1)
    wav_low, wav_high = model.wavelet(mat_2d)
    print(f"    low_freq:  {wav_low.shape}  (structure/TADs)")
    print(f"    high_freq: {wav_high.shape}  (details/boundaries)")
    wav_cat = torch.cat([wav_low, wav_high], dim=1)
    wav_pool = wav_cat.mean(dim=-1).mean(dim=-1)
    wav_emb = model.wavelet_proj(wav_pool)
    print(f"    wavelet_emb: {wav_emb.shape}  (global freq features → 128-dim)")

    print(f"\n  Step 4: Fusion")
    cell_exp = cell_emb.unsqueeze(1).expand(-1, W, -1)
    wav_exp = wav_emb.unsqueeze(1).expand(-1, W, -1)
    fused = model.fusion(torch.cat([
        contact_emb + pos_emb.unsqueeze(0), cell_exp, wav_exp
    ], dim=-1))
    print(f"    fused: {fused.shape}  (384-dim → 128-dim per bin)")

    print(f"\n  Step 5: Asymmetric Encoder (visible bins only)")
    visible_mask = (ml < 0.5)
    n_visible = int(visible_mask.sum().item())
    print(f"    visible bins: {n_visible}/{W} ({n_visible/W:.0%})")
    enc_inputs, enc_pad_mask = model._gather_visible(fused, visible_mask)
    enc_out = model.encoder(enc_inputs, src_key_padding_mask=enc_pad_mask)
    print(f"    encoder input:  {enc_inputs.shape}")
    print(f"    encoder output: {enc_out.shape}")

    print(f"\n  Step 6: Decoder (all 64 positions)")
    dec_input = model._build_decoder_input(enc_out, visible_mask, pos_emb, 1, W, device)
    dec_out = model.decoder(dec_input, enc_out, memory_key_padding_mask=enc_pad_mask)
    dec_out = model.norm(dec_out)
    print(f"    decoder output: {dec_out.shape}  (all 64 bins reconstructed)")

    print(f"\n  Step 7: Latent Bottleneck")
    pooled = dec_out.mean(dim=1)
    z, mu, logvar, h_recon = model.latent(pooled)
    print(f"    pooled: {pooled.shape}  (mean over 64 bins)")
    print(f"    z (latent): {z.shape}  (64-dim latent vector)")
    print(f"    mu: [{', '.join(f'{v:.3f}' for v in mu[0, :8].numpy())} ...]")
    print(f"    logvar: [{', '.join(f'{v:.3f}' for v in logvar[0, :8].numpy())} ...]")

    print(f"\n  Step 8a: Contact Reconstruction Head")
    pred_contact = model._reconstruct_contacts(dec_out)
    print(f"    pred_contact: {pred_contact.shape}")

    print(f"\n  Step 8b: Enhancement Head")
    lr_low, lr_high = model.wavelet(lr_t.unsqueeze(1))
    enhanced = model.enhance_head(lr_low, lr_high)
    enhanced = torch.nn.functional.softplus(enhanced.squeeze(1))
    if enhanced.shape[-1] != W:
        enhanced = torch.nn.functional.interpolate(
            enhanced.unsqueeze(1), size=(W, W), mode='bilinear', align_corners=False
        ).squeeze(1)
    enhanced = (enhanced + enhanced.transpose(1, 2)) / 2.0
    print(f"    enhanced: {enhanced.shape}")

    print(f"\n  Step 8c: Classification Head")
    cell_logits = model.classify_head(z)
    probs = torch.softmax(cell_logits, dim=-1)
    print(f"    logits: [{', '.join(f'{v:.3f}' for v in cell_logits[0].numpy())}]")
    print(f"    probs:  [{', '.join(f'{v:.3f}' for v in probs[0].numpy())}]")
    pred_cl = cell_logits.argmax(dim=-1).item()
    print(f"    predicted: {CELL_LINES[pred_cl]} (confidence: {probs[0, pred_cl]:.1%})")

# Convert to numpy for plotting
pred_np = pred_contact[0].numpy()
enh_np = enhanced[0].numpy()

# Compute metrics
mlm_metrics = compute_metrics(pred_np, win)
enh_metrics = compute_metrics(enh_np, win)
lr_metrics = compute_metrics(lr_win, win)

print(f"\n  ── RESULTS ──")
print(f"  MLM Reconstruction:  Pearson={mlm_metrics['pearson']:.4f}  MSE={mlm_metrics['mse']:.6f}")
print(f"  Enhancement:         Pearson={enh_metrics['pearson']:.4f}  MSE={enh_metrics['mse']:.6f}")
print(f"  Low-res baseline:    Pearson={lr_metrics['pearson']:.4f}  MSE={lr_metrics['mse']:.6f}")

# ──────────────────────────────────────────────────────────────────────
# DEMO 4: Comprehensive result visualization
# ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  DEMO 4: COMPREHENSIVE RESULTS VISUALIZATION")
print("=" * 70)

fig = plt.figure(figsize=(28, 20))
gs = gridspec.GridSpec(3, 4, hspace=0.35, wspace=0.3)
fig.suptitle('Hi-C Foundation Model — Complete Inference Demo\n'
             f'chr22, K562, Window 5 ({W}×{W} bins = {W*25}kb)',
             fontsize=16, fontweight='bold', y=0.98)

# Row 1: MLM task
ax = fig.add_subplot(gs[0, 0])
im = ax.matshow(win, cmap='YlOrRd', vmin=0, vmax=vmax)
ax.set_title('Original Contact', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[0, 1])
im = ax.matshow(masked, cmap='YlOrRd', vmin=0, vmax=vmax)
ax.set_title(f'Masked Input ({n_mask}/{W} bins)', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[0, 2])
im = ax.matshow(pred_np, cmap='YlOrRd', vmin=0, vmax=vmax)
ax.set_title(f'MLM Predicted (r={mlm_metrics["pearson"]:.3f})', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[0, 3])
error = np.abs(pred_np - win)
im = ax.matshow(error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
ax.set_title(f'Absolute Error (MSE={mlm_metrics["mse"]:.4f})', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

# Row 2: Enhancement task
ax = fig.add_subplot(gs[1, 0])
im = ax.matshow(lr_win, cmap='YlOrRd', vmin=0, vmax=vmax)
ax.set_title(f'Low-Res Input (16× downsample)\nr={lr_metrics["pearson"]:.3f}', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 1])
im = ax.matshow(enh_np, cmap='YlOrRd', vmin=0, vmax=vmax)
ax.set_title(f'Enhanced Output\nr={enh_metrics["pearson"]:.3f}', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 2])
im = ax.matshow(win, cmap='YlOrRd', vmin=0, vmax=vmax)
ax.set_title('Original (Target)', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 3])
enh_error = np.abs(enh_np - win)
im = ax.matshow(enh_error, cmap='hot_r', vmin=0, vmax=vmax * 0.3)
ax.set_title(f'Enhancement Error (MSE={enh_metrics["mse"]:.4f})', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

# Row 3: Wavelet + Latent + Classification
ax = fig.add_subplot(gs[2, 0])
wav_low_np = wav_low[0, 0].numpy()
im = ax.matshow(wav_low_np, cmap='YlOrRd')
ax.set_title('Wavelet Low-Freq\n(structure/TADs)', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[2, 1])
wav_high_np = wav_high[0].numpy()
wav_combined = np.sqrt((wav_high_np ** 2).sum(axis=0))
im = ax.matshow(wav_combined, cmap='inferno')
ax.set_title('Wavelet High-Freq (combined)\n(edges/boundaries)', fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[2, 2])
z_np = z[0].numpy()
ax.bar(range(len(z_np)), z_np, color='steelblue', alpha=0.7, width=1.0)
ax.set_title(f'Latent Vector z (64-dim)\nUsed for clustering & classification', fontsize=11)
ax.set_xlabel('Latent dimension')
ax.set_ylabel('Value')
ax.grid(True, alpha=0.3)

ax = fig.add_subplot(gs[2, 3])
probs_np = probs[0].numpy()
cl_names = CELL_LINES[:len(probs_np)]
bars = ax.barh(cl_names, probs_np, color=['#2ecc71' if i == pred_cl else '#95a5a6' for i in range(len(probs_np))])
ax.set_title(f'Cell-Type Classification\nPredicted: {CELL_LINES[pred_cl]}', fontsize=11)
ax.set_xlabel('Probability')
ax.set_xlim(0, 1.1)
for i, (bar, p) in enumerate(zip(bars, probs_np)):
    ax.text(p + 0.02, bar.get_y() + bar.get_height()/2, f'{p:.1%}',
            va='center', fontsize=10, fontweight='bold' if i == pred_cl else 'normal')

plt.savefig(os.path.join(SAVE_DIR, 'demo4_comprehensive.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: demo4_comprehensive.png")

# ──────────────────────────────────────────────────────────────────────
# DEMO 5: Multi-cell-line clustering
# ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  DEMO 5: MULTI-CELL-LINE CLUSTERING")
print("=" * 70)

num_cl = cfg.model.num_cell_lines
all_z, all_cl_ids = [], []

for cl_id in range(num_cl):
    if cl_id == 0:
        mat = base_mat
    else:
        mat = simulate_cell_line(base_mat, cl_id)
        mat = quantile_clip(mat, q=0.995)
        mx = mat.max()
        if mx > 0:
            mat = mat / mx

    cl_wins, _ = extract_windows(mat, cfg.data.window_size, cfg.data.stride,
                                  0, cfg.data.min_contact_frac)
    if len(cl_wins) == 0:
        continue

    for i in range(0, len(cl_wins), 16):
        batch = cl_wins[i:i+16]
        B = len(batch)
        mc_b = torch.from_numpy(batch).to(device)
        ml_b = torch.zeros(B, W, device=device)
        dist_b = torch.from_numpy(distance_matrix(W)).unsqueeze(0).expand(B, -1, -1).to(device)
        cl_b = torch.tensor([cl_id] * B, dtype=torch.long, device=device)

        with torch.no_grad():
            out = model(mc_b, ml_b, dist_b, cl_b)
        all_z.append(out['z'].cpu().numpy())
        all_cl_ids.append(np.full(B, cl_id, dtype=np.int32))

    print(f"  {CELL_LINES[cl_id]}: {len(cl_wins)} windows → latent embeddings extracted")

all_z = np.concatenate(all_z)
all_cl_ids = np.concatenate(all_cl_ids)
print(f"\n  Total: {len(all_z)} latent vectors of dimension {all_z.shape[1]}")

# t-SNE
from sklearn.manifold import TSNE
perp = min(30, len(all_z) - 1)
tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
z2d = tsne.fit_transform(all_z)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle('DEMO 5: Latent Space Clustering — Cell-Line Separation', fontsize=14, fontweight='bold')

colors = plt.cm.Set2(np.linspace(0, 1, num_cl))
for cl_id in range(num_cl):
    mask = all_cl_ids == cl_id
    axes[0].scatter(z2d[mask, 0], z2d[mask, 1], c=[colors[cl_id]], s=30,
                    alpha=0.7, label=CELL_LINES[cl_id], edgecolors='none')
axes[0].set_title('t-SNE of Latent Space (64-dim → 2-dim)')
axes[0].legend(fontsize=11, markerscale=2)
axes[0].set_xlabel('t-SNE 1')
axes[0].set_ylabel('t-SNE 2')
axes[0].grid(True, alpha=0.2)

# Pairwise distance heatmap
from scipy.spatial.distance import cdist
centroids = []
for cl_id in range(num_cl):
    mask = all_cl_ids == cl_id
    centroids.append(all_z[mask].mean(axis=0))
centroids = np.stack(centroids)
dists = cdist(centroids, centroids, metric='cosine')

im = axes[1].matshow(dists, cmap='YlOrRd_r')
axes[1].set_xticks(range(num_cl))
axes[1].set_yticks(range(num_cl))
axes[1].set_xticklabels(CELL_LINES[:num_cl], rotation=45, ha='left')
axes[1].set_yticklabels(CELL_LINES[:num_cl])
axes[1].set_title('Cosine Distance Between\nCell-Line Centroids')
plt.colorbar(im, ax=axes[1], fraction=0.046)
for i in range(num_cl):
    for j in range(num_cl):
        axes[1].text(j, i, f'{dists[i,j]:.2f}', ha='center', va='center', fontsize=11,
                     color='white' if dists[i,j] > 0.5 else 'black')

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'demo5_clustering.png'), dpi=150)
plt.close()
print(f"  Saved: demo5_clustering.png")

# ──────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  SUMMARY")
print("=" * 70)

summary = {
    'model_params': model.count_parameters(),
    'window_size': W,
    'resolution_bp': cfg.data.resolution,
    'num_cell_lines': num_cl,
    'mlm_reconstruction': {
        'pearson': float(mlm_metrics['pearson']),
        'mse': float(mlm_metrics['mse']),
        'spearman': float(mlm_metrics['spearman']),
        'mask_ratio': 0.30,
    },
    'enhancement': {
        'low_res_pearson': float(lr_metrics['pearson']),
        'enhanced_pearson': float(enh_metrics['pearson']),
        'improvement': float(enh_metrics['pearson'] - lr_metrics['pearson']),
        'downsample_ratio': cfg.data.downsample_ratio,
    },
    'classification': {
        'predicted_cell_line': CELL_LINES[pred_cl],
        'confidence': float(probs_np[pred_cl]),
    },
    'latent_space': {
        'dimension': int(all_z.shape[1]),
        'total_samples': int(len(all_z)),
    },
}

with open(os.path.join(SAVE_DIR, 'demo_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n  MLM Reconstruction:   Pearson r = {mlm_metrics['pearson']:.4f}")
print(f"  Enhancement:          {lr_metrics['pearson']:.4f} → {enh_metrics['pearson']:.4f}")
print(f"  Classification:       {CELL_LINES[pred_cl]} ({probs_np[pred_cl]:.1%} confidence)")
print(f"  Latent clustering:    {num_cl} cell lines, {len(all_z)} samples")
print(f"\n  All outputs saved to: {SAVE_DIR}/")
print(f"    demo1_tokenization.png")
print(f"    demo2_masking.png")
print(f"    demo4_comprehensive.png")
print(f"    demo5_clustering.png")
print(f"    demo_summary.json")
print("\n" + "=" * 70)
