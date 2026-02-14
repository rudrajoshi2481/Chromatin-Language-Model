"""
Hi-C Foundation Model v2 - Data Pipeline
==========================================
Enhanced with:
  - 12-dim gene features (v2 rich biological knowledge)
  - Regulatory element labels for new prediction task
  - Backward compatible with v1 data loading
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict
import gc
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import (
    load_chromosome, extract_windows, make_low_res,
    extract_window_seq_tokens, extract_window_gene_features,
)
from utils import (
    VALID_CHROMS, load_genome_fasta, extract_bin_sequences,
    quantile_clip, simulate_cell_line, distance_matrix,
)
from v2.config_v2 import DataConfig, MLMConfig
from v2.utils_v2 import (
    compute_gene_features_v2, compute_regulatory_labels,
)


class HiCDatasetV2(Dataset):
    """
    v2 dataset: same as v1 but with 12-dim gene features and regulatory labels.

    Each sample provides:
      - original_contact, masked_contact, low_res_contact, mask_labels
      - cell_line_id, distance, position
      - seq_tokens: DNA k-mer tokens (W, seq_per_bin)
      - gene_features: 12-dim per bin (W, 12) — v2 enhanced
      - regulatory_labels: per-bin multi-label (W, 5) — v2 new task
      - rda_source_tc, rda_target_tc
    """

    def __init__(self, windows: np.ndarray, positions: np.ndarray,
                 cell_line_ids: np.ndarray, low_res_windows: np.ndarray,
                 seq_tokens: Optional[np.ndarray],
                 gene_features: Optional[np.ndarray],
                 regulatory_labels: Optional[np.ndarray],
                 mlm_cfg: MLMConfig,
                 gene_feature_dim: int = 12):
        self.windows = windows
        self.positions = positions
        self.cell_line_ids = cell_line_ids
        self.low_res = low_res_windows
        self.seq_tokens = seq_tokens
        self.gene_features = gene_features
        self.regulatory_labels = regulatory_labels
        self.mlm_cfg = mlm_cfg
        self.W = windows.shape[1]
        self.gene_feature_dim = gene_feature_dim

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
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

        dist = distance_matrix(W)
        rda_target_tc = float(original.sum())
        rda_source_tc = float(masked.sum())

        result = {
            'masked_contact': torch.from_numpy(masked),
            'original_contact': torch.from_numpy(original),
            'low_res_contact': torch.from_numpy(low_res),
            'mask_labels': torch.from_numpy(mask_labels),
            'cell_line_id': torch.tensor(self.cell_line_ids[idx], dtype=torch.long),
            'distance': torch.from_numpy(dist),
            'position': torch.from_numpy(self.positions[idx].astype(np.int64)),
            'rda_source_tc': torch.tensor(rda_source_tc, dtype=torch.float32),
            'rda_target_tc': torch.tensor(rda_target_tc, dtype=torch.float32),
        }

        # DNA sequence tokens
        if self.seq_tokens is not None:
            result['seq_tokens'] = torch.from_numpy(self.seq_tokens[idx])
        else:
            result['seq_tokens'] = torch.full((W, 128), 4096, dtype=torch.long)

        # Gene features (v2: 12-dim)
        if self.gene_features is not None:
            result['gene_features'] = torch.from_numpy(self.gene_features[idx])
        else:
            result['gene_features'] = torch.zeros(W, self.gene_feature_dim,
                                                   dtype=torch.float32)

        # Regulatory labels (v2: 7-class with ENCODE cCREs)
        if self.regulatory_labels is not None:
            result['regulatory_labels'] = torch.from_numpy(
                self.regulatory_labels[idx])
        else:
            result['regulatory_labels'] = torch.zeros(W, 7, dtype=torch.float32)

        return result


def build_dataset_v2(data_cfg: DataConfig, mlm_cfg: MLMConfig,
                     chroms: List[str],
                     cytoband_path: Optional[str] = None) -> HiCDatasetV2:
    """Build v2 dataset with enhanced gene features and regulatory labels."""
    all_windows, all_positions, all_cell_ids = [], [], []
    all_low_res, all_seq_tokens = [], []
    all_gene_feats, all_reg_labels = [], []
    chrom_to_idx = {c: i for i, c in enumerate(VALID_CHROMS)}
    num_cl = data_cfg.num_cell_lines
    has_seq = False

    for chrom in chroms:
        if chrom not in VALID_CHROMS:
            continue

        print(f"  {chrom} @ {data_cfg.resolution // 1000}kb ...", end=' ', flush=True)
        try:
            base_mat, n_valid, bins_df, valid_mask = load_chromosome(
                data_cfg.mcool_path, chrom, data_cfg.resolution, cytoband_path)
        except Exception as e:
            print(f"FAILED: {e}", flush=True)
            continue

        cidx = chrom_to_idx.get(chrom, 0)

        # Load DNA sequence
        genome_seq = load_genome_fasta(data_cfg.genome_dir, chrom)
        chrom_bin_tokens = None
        if genome_seq is not None:
            chrom_bin_tokens = extract_bin_sequences(
                genome_seq, bins_df, valid_mask,
                kmer_size=data_cfg.kmer_size, max_tokens=data_cfg.seq_per_bin)
            has_seq = True

        # v2: Compute 12-dim gene features (with GC content from genome)
        chrom_gene_feats = compute_gene_features_v2(
            bins_df, valid_mask, data_cfg.gtf_path,
            data_cfg.resolution, genome_seq=genome_seq)
        print(f"gene_feats={chrom_gene_feats.shape}", end=' ', flush=True)

        # v2: Compute regulatory labels (with ENCODE cCREs)
        ccre_path = getattr(data_cfg, 'ccre_path', '')
        chrom_reg_labels = compute_regulatory_labels(
            bins_df, valid_mask, data_cfg.gtf_path, data_cfg.resolution,
            ccre_path=ccre_path)
        print(f"reg_labels={chrom_reg_labels.shape}", end=' ', flush=True)

        if genome_seq is not None:
            del genome_seq

        # Cell lines
        for cl_id in range(num_cl):
            if cl_id == 0:
                mat = base_mat
            else:
                mat = simulate_cell_line(base_mat, cl_id)
                mat = quantile_clip(mat, q=0.995)
                mx = mat.max()
                if mx > 0:
                    mat = mat / mx

            wins, pos, bin_ranges = extract_windows(
                mat, data_cfg.window_size, data_cfg.stride,
                cidx, data_cfg.min_contact_frac)
            if len(wins) == 0:
                continue

            low = make_low_res(wins, ratio=data_cfg.downsample_ratio)

            all_windows.append(wins)
            all_positions.append(pos)
            all_cell_ids.append(np.full(len(wins), cl_id, dtype=np.int32))
            all_low_res.append(low)

            # Sequence tokens
            win_seq = extract_window_seq_tokens(chrom_bin_tokens, bin_ranges)
            all_seq_tokens.append(win_seq)

            # v2: Gene features per window
            win_genes = extract_window_gene_features(chrom_gene_feats, bin_ranges)
            all_gene_feats.append(win_genes)

            # v2: Regulatory labels per window
            win_reg = extract_window_gene_features(chrom_reg_labels, bin_ranges)
            all_reg_labels.append(win_reg)

        print(f"compact={base_mat.shape[0]} bins, {num_cl} cell lines", flush=True)
        del base_mat
        gc.collect()

    if not all_windows:
        raise RuntimeError("No valid windows from any chromosome!")

    windows = np.concatenate(all_windows)
    positions = np.concatenate(all_positions)
    cell_ids = np.concatenate(all_cell_ids)
    low_res = np.concatenate(all_low_res)

    seq_tokens = None
    if has_seq and all(x is not None for x in all_seq_tokens):
        seq_tokens = np.concatenate(all_seq_tokens)

    gene_feats = np.concatenate(all_gene_feats) if all_gene_feats else None
    reg_labels = np.concatenate(all_reg_labels) if all_reg_labels else None

    print(f"  Total: {len(windows)} windows, {num_cl} cell lines"
          f", seq={seq_tokens is not None}"
          f", genes={gene_feats is not None} (dim={gene_feats.shape[-1] if gene_feats is not None else 0})"
          f", reg_labels={reg_labels is not None}", flush=True)

    return HiCDatasetV2(windows, positions, cell_ids, low_res,
                         seq_tokens, gene_feats, reg_labels, mlm_cfg,
                         gene_feature_dim=data_cfg.gene_feature_dim)


def create_dataloaders_v2(data_cfg: DataConfig, mlm_cfg: MLMConfig,
                          batch_size: int,
                          cytoband_path: Optional[str] = None
                          ) -> Tuple[DataLoader, DataLoader]:
    print("Building v2 training set:", flush=True)
    train_ds = build_dataset_v2(data_cfg, mlm_cfg, data_cfg.train_chroms,
                                cytoband_path)
    print("Building v2 validation set:", flush=True)
    val_ds = build_dataset_v2(data_cfg, mlm_cfg, data_cfg.val_chroms,
                              cytoband_path)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, drop_last=True,
        pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=2,
        pin_memory=True, persistent_workers=True)
    return train_loader, val_loader
