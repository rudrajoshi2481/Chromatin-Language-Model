"""
Hi-C Foundation Model - Data Pipeline
========================================
Multi-modal, multi-cell-line dataset with:
  - BERT-style masking for MLM
  - Low-res pairs for enhancement (with multi-scale wavelet targets)
  - DNA sequence k-mer tokens per bin
  - Gene annotation features per bin
  - Read-depth-aware (RDA) downsampling (scFoundation)
  - Cell-line IDs for classification/clustering
"""

import numpy as np
import cooler
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict
import gc

from config import DataConfig, MLMConfig
from utils import (
    get_valid_bin_mask, compact_matrix,
    log1p_normalize, quantile_clip, scale_to_unit,
    distance_matrix, simulate_cell_line, downsample_matrix,
    load_genome_fasta, extract_bin_sequences,
    load_gene_annotations, compute_gene_features,
    VALID_CHROMS
)


class HiCFoundationDataset(Dataset):
    """
    Multi-modal multi-task dataset for Hi-C foundation model.

    Each sample provides:
      - original_contact: high-res target (W, W)
      - masked_contact: MLM input with masked bins (W, W)
      - low_res_contact: downsampled for enhancement task (W, W)
      - mask_labels: which bins are masked (W,)
      - cell_line_id: integer cell-line label
      - distance: genomic distance matrix (W, W)
      - position: (chrom_idx, start_bin, end_bin)
      - seq_tokens: DNA k-mer token IDs per bin (W, seq_per_bin)
      - gene_features: gene annotation features per bin (W, 4)
      - rda_source_tc: source total count (scFoundation RDA)
      - rda_target_tc: target total count (scFoundation RDA)
    """

    def __init__(self, windows: np.ndarray, positions: np.ndarray,
                 cell_line_ids: np.ndarray, low_res_windows: np.ndarray,
                 seq_tokens: Optional[np.ndarray],
                 gene_features: Optional[np.ndarray],
                 mlm_cfg: MLMConfig):
        self.windows = windows              # (N, W, W)
        self.positions = positions          # (N, 3)
        self.cell_line_ids = cell_line_ids  # (N,)
        self.low_res = low_res_windows      # (N, W, W)
        self.seq_tokens = seq_tokens        # (N, W, seq_per_bin) or None
        self.gene_features = gene_features  # (N, W, 4) or None
        self.mlm_cfg = mlm_cfg
        self.W = windows.shape[1]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        original = self.windows[idx].copy()
        low_res = self.low_res[idx].copy()
        W = self.W

        # BERT-style masking on rows (bins)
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

        # RDA total counts (approximate from normalized values)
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
            # Dummy: all PAD tokens
            result['seq_tokens'] = torch.full((W, 128), 4096, dtype=torch.long)

        # Gene features
        if self.gene_features is not None:
            result['gene_features'] = torch.from_numpy(self.gene_features[idx])
        else:
            result['gene_features'] = torch.zeros(W, 4, dtype=torch.float32)

        return result


def load_chromosome(mcool_path: str, chrom: str, resolution: int,
                    cytoband_path: Optional[str] = None
                    ) -> Tuple[np.ndarray, int, 'pd.DataFrame', np.ndarray]:
    """Load chromosome, return (matrix, n_valid, bins_df, valid_mask)."""
    clr = cooler.Cooler(f"{mcool_path}::/resolutions/{resolution}")
    raw = clr.matrix(balance=False).fetch(chrom)
    bins_df = clr.bins().fetch(chrom)

    valid_mask = get_valid_bin_mask(bins_df, cytoband_path)
    mat = compact_matrix(raw.astype(np.float32), valid_mask)
    mat = (mat + mat.T) / 2.0
    mat = quantile_clip(mat, q=0.995)
    mat = log1p_normalize(mat)
    mat, _ = scale_to_unit(mat)

    return mat, int(valid_mask.sum()), bins_df, valid_mask


def extract_windows(matrix: np.ndarray, window_size: int, stride: int,
                    chrom_idx: int, min_contact_frac: float
                    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Returns windows, positions, and (start, end) bin indices."""
    n = matrix.shape[0]
    windows, positions, bin_ranges = [], [], []
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        win = matrix[start:end, start:end]
        nnz_frac = (win > 0).sum() / win.size
        if nnz_frac < min_contact_frac:
            continue
        windows.append(win)
        positions.append([chrom_idx, start, end])
        bin_ranges.append((start, end))
    if not windows:
        return np.array([]), np.array([]), []
    return np.stack(windows).astype(np.float32), np.array(positions, dtype=np.int32), bin_ranges


def make_low_res(windows: np.ndarray, ratio: int = 16) -> np.ndarray:
    out = []
    for i in range(len(windows)):
        w = windows[i]
        counts = np.expm1(w * 10.0).astype(np.float32)
        down = downsample_matrix(counts, ratio=ratio, seed=i)
        down = log1p_normalize(down)
        mx = down.max()
        if mx > 0:
            down = down / mx
        out.append(down)
    return np.stack(out).astype(np.float32)


def extract_window_seq_tokens(all_bin_tokens: np.ndarray,
                              bin_ranges: List[Tuple[int, int]]) -> np.ndarray:
    """Extract per-window sequence tokens from chromosome-level bin tokens."""
    if all_bin_tokens is None or len(bin_ranges) == 0:
        return None
    result = []
    for start, end in bin_ranges:
        result.append(all_bin_tokens[start:end])
    return np.stack(result)


def extract_window_gene_features(all_gene_feats: np.ndarray,
                                 bin_ranges: List[Tuple[int, int]]) -> np.ndarray:
    """Extract per-window gene features from chromosome-level features."""
    if all_gene_feats is None or len(bin_ranges) == 0:
        return None
    result = []
    for start, end in bin_ranges:
        result.append(all_gene_feats[start:end])
    return np.stack(result)


def build_dataset(data_cfg: DataConfig, mlm_cfg: MLMConfig,
                  chroms: List[str],
                  cytoband_path: Optional[str] = None,
                  gene_df=None) -> HiCFoundationDataset:
    """Build multi-cell-line, multi-modal dataset."""
    all_windows, all_positions, all_cell_ids = [], [], []
    all_low_res, all_seq_tokens, all_gene_feats = [], [], []
    chrom_to_idx = {c: i for i, c in enumerate(VALID_CHROMS)}
    num_cl = data_cfg.num_cell_lines
    has_seq = False
    has_genes = gene_df is not None and not gene_df.empty

    for chrom in chroms:
        if chrom not in VALID_CHROMS:
            continue

        print(f"  {chrom} @ {data_cfg.resolution // 1000}kb ...", end=' ', flush=True)
        try:
            base_mat, n_valid, bins_df, valid_mask = load_chromosome(
                data_cfg.mcool_path, chrom, data_cfg.resolution, cytoband_path
            )
        except Exception as e:
            print(f"FAILED: {e}", flush=True)
            continue

        cidx = chrom_to_idx.get(chrom, 0)

        # Load DNA sequence for this chromosome
        genome_seq = load_genome_fasta(data_cfg.genome_dir, chrom)
        chrom_bin_tokens = None
        if genome_seq is not None:
            chrom_bin_tokens = extract_bin_sequences(
                genome_seq, bins_df, valid_mask,
                kmer_size=data_cfg.kmer_size, max_tokens=data_cfg.seq_per_bin
            )
            has_seq = True
            del genome_seq

        # Compute gene features for this chromosome
        chrom_gene_feats = None
        if has_genes:
            chrom_gene_feats = compute_gene_features(
                bins_df, valid_mask, gene_df, data_cfg.resolution
            )

        # Cell line 0 = original data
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
                cidx, data_cfg.min_contact_frac
            )
            if len(wins) == 0:
                continue

            low = make_low_res(wins, ratio=data_cfg.downsample_ratio)

            all_windows.append(wins)
            all_positions.append(pos)
            all_cell_ids.append(np.full(len(wins), cl_id, dtype=np.int32))
            all_low_res.append(low)

            # Sequence tokens (same for all cell lines of same chrom)
            win_seq = extract_window_seq_tokens(chrom_bin_tokens, bin_ranges)
            all_seq_tokens.append(win_seq)

            # Gene features (same for all cell lines)
            win_genes = extract_window_gene_features(chrom_gene_feats, bin_ranges)
            all_gene_feats.append(win_genes)

        print(f"compact={base_mat.shape[0]} bins, {num_cl} cell lines"
              f", seq={'yes' if has_seq else 'no'}"
              f", genes={'yes' if has_genes else 'no'}", flush=True)
        del base_mat
        gc.collect()

    if not all_windows:
        raise RuntimeError("No valid windows from any chromosome!")

    windows = np.concatenate(all_windows)
    positions = np.concatenate(all_positions)
    cell_ids = np.concatenate(all_cell_ids)
    low_res = np.concatenate(all_low_res)

    # Concatenate optional modalities
    seq_tokens = None
    if has_seq and all(x is not None for x in all_seq_tokens):
        seq_tokens = np.concatenate(all_seq_tokens)

    gene_feats = None
    if has_genes and all(x is not None for x in all_gene_feats):
        gene_feats = np.concatenate(all_gene_feats)

    print(f"  Total: {len(windows)} windows, {num_cl} cell lines"
          f", seq={seq_tokens is not None}, genes={gene_feats is not None}", flush=True)
    return HiCFoundationDataset(windows, positions, cell_ids, low_res,
                                seq_tokens, gene_feats, mlm_cfg)


def create_dataloaders(data_cfg: DataConfig, mlm_cfg: MLMConfig,
                       batch_size: int,
                       cytoband_path: Optional[str] = None
                       ) -> Tuple[DataLoader, DataLoader]:
    # Load gene annotations once
    gene_df = load_gene_annotations(data_cfg.gtf_path)
    if not gene_df.empty:
        print(f"  Loaded {len(gene_df)} gene annotations from {data_cfg.gtf_path}", flush=True)

    print("Building training set:", flush=True)
    train_ds = build_dataset(data_cfg, mlm_cfg, data_cfg.train_chroms,
                             cytoband_path, gene_df)
    print("Building validation set:", flush=True)
    val_ds = build_dataset(data_cfg, mlm_cfg, data_cfg.val_chroms,
                           cytoband_path, gene_df)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, drop_last=True,
        pin_memory=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=2,
        pin_memory=True, persistent_workers=True,
    )
    return train_loader, val_loader
