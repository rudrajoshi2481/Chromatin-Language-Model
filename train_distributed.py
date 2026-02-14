"""
Hi-C Foundation Model - Distributed Multi-GPU Training
=========================================================
Supports:
  - Loading from preprocessed .npz files (fast, no cooler dependency on GPU server)
  - Multi-GPU training via PyTorch DDP (DistributedDataParallel)
  - Single-GPU / CPU fallback
  - All 5 tasks: MLM, Enhancement, Classification, Latent, Seq→Contact

Usage (single GPU / CPU):
    python train_distributed.py --preprocessed-dir ./preprocessed

Usage (multi-GPU, 8x A100):
    torchrun --nproc_per_node=8 train_distributed.py \
        --preprocessed-dir ./preprocessed \
        --batch-size 32 \
        --epochs 300

Usage (multi-node):
    torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d \
        --rdzv_endpoint=HOST:PORT train_distributed.py \
        --preprocessed-dir ./preprocessed
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config, MLMConfig, CELL_LINES
from model import build_model
from utils import set_seed, distance_matrix, download_file


# ---------------------------------------------------------------------------
# Dataset that loads from preprocessed .npz files
# ---------------------------------------------------------------------------

class PreprocessedHiCDataset(Dataset):
    """
    Loads preprocessed .npz files from disk.
    Each .npz contains: windows, positions, low_res, seq_tokens?, gene_features?
    All data is memory-mapped for efficiency.
    """

    def __init__(self, npz_dir: str, metadata: dict, chroms: list,
                 mlm_cfg: MLMConfig, seq_per_bin: int = 256):
        self.mlm_cfg = mlm_cfg
        self.seq_per_bin = seq_per_bin

        cell_to_id = metadata['cell_line_to_id']
        window_size = metadata['window_size']
        self.W = window_size

        # Load all matching .npz files into memory
        self.windows = []
        self.low_res = []
        self.positions = []
        self.cell_ids = []
        self.seq_tokens = []
        self.gene_features = []
        self.has_seq = False
        self.has_genes = False

        for cell_name, cell_id in cell_to_id.items():
            for chrom in chroms:
                tag = f"{cell_name}_{chrom}"
                npz_path = os.path.join(npz_dir, f"{tag}.npz")
                if not os.path.exists(npz_path):
                    continue

                data = np.load(npz_path)
                n = len(data['windows'])
                self.windows.append(data['windows'])
                self.low_res.append(data['low_res'])
                self.positions.append(data['positions'])
                self.cell_ids.append(np.full(n, cell_id, dtype=np.int32))

                if 'seq_tokens' in data:
                    self.seq_tokens.append(data['seq_tokens'])
                    self.has_seq = True
                else:
                    self.seq_tokens.append(
                        np.full((n, window_size, seq_per_bin), 4096, dtype=np.int32))

                if 'gene_features' in data:
                    self.gene_features.append(data['gene_features'])
                    self.has_genes = True
                else:
                    self.gene_features.append(
                        np.zeros((n, window_size, 4), dtype=np.float32))

        if not self.windows:
            raise RuntimeError(f"No .npz files found for chroms {chroms} in {npz_dir}")

        self.windows = np.concatenate(self.windows)
        self.low_res = np.concatenate(self.low_res)
        self.positions = np.concatenate(self.positions)
        self.cell_ids = np.concatenate(self.cell_ids)
        self.seq_tokens = np.concatenate(self.seq_tokens)
        self.gene_features = np.concatenate(self.gene_features)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        original = self.windows[idx].copy()
        low_res = self.low_res[idx].copy()
        W = self.W

        # BERT-style masking
        n_mask = max(1, int(W * self.mlm_cfg.mask_ratio))
        all_idx = np.random.permutation(W)
        mask_idx = all_idx[:n_mask]

        mask_labels = np.zeros(W, dtype=np.float32)
        mask_labels[mask_idx] = 1.0

        masked = original.copy()
        for i in mask_idx:
            r = np.random.rand()
            if r < (1.0 - self.mlm_cfg.replace_with_random - self.mlm_cfg.keep_original):
                masked[i, :] = self.mlm_cfg.mask_value
                masked[:, i] = self.mlm_cfg.mask_value
            elif r < (1.0 - self.mlm_cfg.keep_original):
                rand_row = np.random.rand(W).astype(np.float32) * 0.5
                masked[i, :] = rand_row
                masked[:, i] = rand_row

        dist_mat = distance_matrix(W)
        rda_target_tc = float(original.sum())
        rda_source_tc = float(masked.sum())

        result = {
            'masked_contact': torch.from_numpy(masked),
            'original_contact': torch.from_numpy(original),
            'low_res_contact': torch.from_numpy(low_res),
            'mask_labels': torch.from_numpy(mask_labels),
            'cell_line_id': torch.tensor(int(self.cell_ids[idx]), dtype=torch.long),
            'distance': torch.from_numpy(dist_mat),
            'position': torch.from_numpy(self.positions[idx].astype(np.int64)),
            'rda_source_tc': torch.tensor(rda_source_tc, dtype=torch.float32),
            'rda_target_tc': torch.tensor(rda_target_tc, dtype=torch.float32),
            'seq_tokens': torch.from_numpy(self.seq_tokens[idx]),
            'gene_features': torch.from_numpy(self.gene_features[idx]),
        }
        return result


# ---------------------------------------------------------------------------
# Loss computation (same as train.py)
# ---------------------------------------------------------------------------

def compute_losses(outputs, batch, cfg, device):
    pred = outputs['pred_contact']
    target = batch['original_contact'].to(device)
    mask_labels = batch['mask_labels'].to(device)
    B, W, _ = pred.shape

    row_mask = mask_labels.unsqueeze(2).expand_as(pred)
    col_mask = mask_labels.unsqueeze(1).expand_as(pred)
    mask_2d = (row_mask + col_mask).clamp(max=1.0)
    diff_sq = (pred - target) ** 2
    mlm_loss = (diff_sq * mask_2d).sum() / mask_2d.sum().clamp(min=1.0)

    mask_bool = mask_2d > 0.5
    if mask_bool.sum() > 10:
        p, t = pred[mask_bool], target[mask_bool]
        pc, tc = p - p.mean(), t - t.mean()
        pearson = ((pc * tc).sum() / torch.sqrt((pc**2).sum() * (tc**2).sum() + 1e-8)).item()
    else:
        pearson = 0.0

    enhance_loss = torch.tensor(0.0, device=device)
    if outputs['enhanced'] is not None:
        enhance_loss = F.mse_loss(outputs['enhanced'], target)

    cell_ids = batch['cell_line_id'].to(device)
    classify_loss = F.cross_entropy(outputs['cell_logits'], cell_ids)
    cell_acc = (outputs['cell_logits'].argmax(dim=1) == cell_ids).float().mean().item()

    mu, logvar = outputs['mu'], outputs['logvar']
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    seq2contact_loss = torch.tensor(0.0, device=device)
    seq2contact_r = 0.0
    if outputs['seq2contact'] is not None:
        seq2contact_loss = F.mse_loss(outputs['seq2contact'], target)
        s2c = outputs['seq2contact']
        sp, st = s2c.reshape(-1), target.reshape(-1)
        spc, stc = sp - sp.mean(), st - st.mean()
        seq2contact_r = ((spc * stc).sum() / torch.sqrt(
            (spc**2).sum() * (stc**2).sum() + 1e-8)).item()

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


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def setup_ddp():
    """Initialize DDP if launched with torchrun."""
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        dist.init_process_group('nccl')
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def print_main(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    rank, local_rank, world_size = setup_ddp()
    is_distributed = world_size > 1

    # Device: CUDA > MPS (Apple Silicon) > CPU
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{local_rank}')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    set_seed(args.seed + rank)

    # Load metadata
    meta_path = os.path.join(args.preprocessed_dir, 'metadata.json')
    with open(meta_path) as f:
        metadata = json.load(f)

    print_main(f"Cell lines: {metadata['cell_lines']}")
    print_main(f"Num cell lines: {metadata['num_cell_lines']}")

    # Config
    cfg = Config()
    cfg.model.num_cell_lines = metadata['num_cell_lines']
    cfg.data.window_size = metadata['window_size']
    cfg.data.kmer_size = metadata['kmer_size']
    cfg.data.seq_per_bin = metadata['seq_per_bin']
    cfg.training.num_epochs = args.epochs
    cfg.training.batch_size = args.batch_size

    # Parse chroms
    train_chroms = args.train_chroms or metadata['chroms']
    val_chroms = args.val_chroms or []

    # Datasets
    mlm_cfg = cfg.mlm
    print_main(f"\nLoading training data (chroms: {train_chroms})...")
    train_ds = PreprocessedHiCDataset(
        args.preprocessed_dir, metadata, train_chroms, mlm_cfg, cfg.data.seq_per_bin)
    print_main(f"  Train: {len(train_ds)} windows, seq={train_ds.has_seq}, genes={train_ds.has_genes}")

    val_ds = None
    val_loader = None
    if val_chroms:
        print_main(f"Loading validation data (chroms: {val_chroms})...")
        try:
            val_ds = PreprocessedHiCDataset(
                args.preprocessed_dir, metadata, val_chroms, mlm_cfg, cfg.data.seq_per_bin)
            print_main(f"  Val: {len(val_ds)} windows")
        except RuntimeError as e:
            print_main(f"  No val data: {e}")

    # DataLoaders
    train_sampler = DistributedSampler(train_ds, shuffle=True) if is_distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )

    if val_ds is not None:
        val_sampler = DistributedSampler(val_ds, shuffle=False) if is_distributed else None
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size,
            shuffle=False, sampler=val_sampler,
            num_workers=args.num_workers, pin_memory=True,
        )

    # Model
    model = build_model(cfg.model).to(device)
    if is_distributed:
        model = DDP(model, device_ids=[local_rank])
    raw_model = model.module if is_distributed else model

    print_main(f"Model: {raw_model.count_parameters():,} parameters")
    print_main(f"Device: {device} | World size: {world_size}")

    # Experiment dir
    exp_dir = os.path.join(args.output_dir, f'foundation_{int(time.time())}')
    if is_main_process():
        os.makedirs(exp_dir, exist_ok=True)
        cfg.save(os.path.join(exp_dir, 'config.json'))
    print_main(f"Experiment: {exp_dir}")

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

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

    print_main(f"\n--- Training {args.epochs} epochs ---\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ep = {k: [] for k in metric_keys}

        for batch in train_loader:
            outputs = _forward_batch(model, batch, device)
            losses = compute_losses(outputs, batch, cfg, device)

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            for k in ep:
                ep[k].append(losses[k])

        lr = optimizer.param_groups[0]['lr']
        history['lr'].append(float(lr))
        for k in ep:
            history[f'train_{k}'].append(float(np.mean(ep[k])))

        # Validate
        if val_loader and (epoch % args.eval_every == 0 or epoch == args.epochs):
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
            if val_mlm < best_val_loss and is_main_process():
                best_val_loss = val_mlm
                torch.save(raw_model.state_dict(),
                           os.path.join(exp_dir, 'best_model.pt'))

        # Log
        if is_main_process() and (epoch % args.log_every == 0 or epoch == 1):
            t = history
            val_str = ""
            if t['val_mlm']:
                val_str = (f" | v_mlm={t['val_mlm'][-1]:.4f}"
                           f" v_r={t['val_pearson'][-1]:.3f}"
                           f" v_acc={t['val_cell_acc'][-1]:.2f}")
                if t['val_seq2contact_r']:
                    val_str += f" v_s2c={t['val_seq2contact_r'][-1]:.3f}"
            print(f"[{epoch:>3d}/{args.epochs}] "
                  f"lr={lr:.1e} "
                  f"mlm={t['train_mlm'][-1]:.4f} "
                  f"enh={t['train_enhance'][-1]:.4f} "
                  f"s2c={t['train_seq2contact'][-1]:.4f} "
                  f"r={t['train_pearson'][-1]:.3f} "
                  f"s2c_r={t['train_seq2contact_r'][-1]:.3f} "
                  f"acc={t['train_cell_acc'][-1]:.2f}"
                  f"{val_str}")

        # Save checkpoint
        if is_main_process() and epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': raw_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
            }, os.path.join(exp_dir, f'checkpoint_ep{epoch}.pt'))

    # Final save
    if is_main_process():
        torch.save(raw_model.state_dict(), os.path.join(exp_dir, 'final_model.pt'))
        with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        print(f"\nDone. Best val MLM loss: {best_val_loss:.6f}")
        print(f"Saved to: {exp_dir}")

    cleanup_ddp()
    return exp_dir


def main():
    parser = argparse.ArgumentParser(description='Hi-C Foundation Model — Distributed Training')
    parser.add_argument('--preprocessed-dir', type=str, required=True,
                        help='Directory with preprocessed .npz files + metadata.json')
    parser.add_argument('--output-dir', type=str, default='./experiments',
                        help='Experiment output directory')
    parser.add_argument('--train-chroms', nargs='+', default=None,
                        help='Training chromosomes (default: all from metadata)')
    parser.add_argument('--val-chroms', nargs='+', default=None,
                        help='Validation chromosomes (default: none)')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--warmup-epochs', type=int, default=15)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--num-workers', type=int, default=4,
                        help='DataLoader workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()
