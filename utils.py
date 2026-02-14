"""
Hi-C Foundation Model - Utilities
===================================
Genomic utilities, DNA sequence handling, gene annotations,
cell-line simulation, multi-scale wavelet transforms, RDA downsampling.

scFoundation principles applied:
  - Continuous value → attention-weighted lookup embedding
  - Read-depth-aware (RDA) hierarchical Bayesian downsampling
  - Multi-scale wavelet decomposition (3 levels)
"""

import os
import urllib.request
import random
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict


VALID_CHROMS = [f'chr{i}' for i in range(1, 23)] + ['chrX']

# 6-mer vocabulary: AAAAAA=0, AAAAAC=1, ..., TTTTTT=4095, PAD=4096
_BASE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


# ---------------------------------------------------------------------------
# File / download helpers
# ---------------------------------------------------------------------------

def download_file(url: str, dest: str) -> str:
    os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
    if os.path.exists(dest):
        return dest
    print(f"  Downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved to {dest} ({os.path.getsize(dest) / 1024:.1f} KB)")
    return dest


# ---------------------------------------------------------------------------
# Cytoband / genomic region filtering
# ---------------------------------------------------------------------------

def load_cytobands(path: str) -> pd.DataFrame:
    cols = ['chrom', 'start', 'end', 'name', 'stain']
    if path.endswith('.gz'):
        return pd.read_csv(path, sep='\t', names=cols, compression='gzip')
    return pd.read_csv(path, sep='\t', names=cols)


def get_centromere_regions(cytoband_path: str) -> dict:
    df = load_cytobands(cytoband_path)
    acen = df[df['stain'] == 'acen']
    centromeres = {}
    for chrom in acen['chrom'].unique():
        sub = acen[acen['chrom'] == chrom]
        centromeres[chrom] = (int(sub['start'].min()), int(sub['end'].max()))
    return centromeres


def get_valid_bin_mask(bins_df: pd.DataFrame,
                       cytoband_path: Optional[str] = None) -> np.ndarray:
    n = len(bins_df)
    valid = np.ones(n, dtype=bool)
    if 'weight' in bins_df.columns:
        valid &= ~bins_df['weight'].isna().values
    if cytoband_path and os.path.exists(cytoband_path):
        centromeres = get_centromere_regions(cytoband_path)
        chrom = bins_df['chrom'].iloc[0]
        if chrom in centromeres:
            cen_start, cen_end = centromeres[chrom]
            starts = bins_df['start'].values
            ends = bins_df['end'].values
            overlaps = (starts < cen_end) & (ends > cen_start)
            valid &= ~overlaps
    return valid


def compact_matrix(matrix: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    idx = np.where(valid_mask)[0]
    return matrix[np.ix_(idx, idx)]


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def log1p_normalize(matrix: np.ndarray) -> np.ndarray:
    return np.log1p(matrix).astype(np.float32)


def quantile_clip(matrix: np.ndarray, q: float = 0.995) -> np.ndarray:
    nonzero = matrix[matrix > 0]
    if len(nonzero) == 0:
        return matrix
    threshold = np.quantile(nonzero, q)
    return np.clip(matrix, 0, threshold)


def scale_to_unit(matrix: np.ndarray) -> Tuple[np.ndarray, float]:
    mx = matrix.max()
    if mx > 0:
        return (matrix / mx).astype(np.float32), float(mx)
    return matrix.astype(np.float32), 1.0


def distance_matrix(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.float32)
    return np.abs(idx[:, None] - idx[None, :])


# ---------------------------------------------------------------------------
# DNA Sequence: genome loading + k-mer tokenization
# ---------------------------------------------------------------------------

def load_genome_fasta(genome_dir: str, chrom: str) -> Optional[str]:
    """Load a chromosome sequence from individual FASTA files."""
    patterns = [
        os.path.join(genome_dir, f'hg38_{chrom}.fa'),
        os.path.join(genome_dir, f'{chrom}.fa'),
        os.path.join(genome_dir, f'hg38_{chrom}.fasta'),
    ]
    for p in patterns:
        if os.path.exists(p):
            seq_lines = []
            with open(p, 'r') as f:
                for line in f:
                    if line.startswith('>'):
                        continue
                    seq_lines.append(line.strip().upper())
            return ''.join(seq_lines)
    return None


def _seq_to_numeric(seq: str) -> np.ndarray:
    """Convert DNA string to numeric array: A=0,C=1,G=2,T=3, other=255."""
    arr = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
    out = np.full(len(arr), 255, dtype=np.uint8)
    out[arr == ord('A')] = 0
    out[arr == ord('C')] = 1
    out[arr == ord('G')] = 2
    out[arr == ord('T')] = 3
    return out


def tokenize_sequence_fast(seq_numeric: np.ndarray, start: int, end: int,
                           kmer_size: int = 6, max_tokens: int = 128) -> np.ndarray:
    """Fast vectorized k-mer tokenization from pre-computed numeric array."""
    seg = seq_numeric[start:end]
    n = len(seg) - kmer_size + 1
    if n <= 0:
        return np.full(max_tokens, 4096, dtype=np.int32)

    # Sample positions evenly
    if n <= max_tokens:
        positions = np.arange(n)
    else:
        positions = np.linspace(0, n - 1, max_tokens, dtype=np.intp)

    tokens = np.full(max_tokens, 4096, dtype=np.int32)
    multipliers = 4 ** np.arange(kmer_size - 1, -1, -1, dtype=np.int32)

    for i, pos in enumerate(positions[:max_tokens]):
        kmer = seg[pos:pos + kmer_size]
        if np.any(kmer == 255):
            tokens[i] = 4096  # PAD for N
        else:
            tokens[i] = int(np.sum(kmer.astype(np.int32) * multipliers))

    return tokens


def extract_bin_sequences(genome_seq: str, bins_df: pd.DataFrame,
                          valid_mask: np.ndarray, kmer_size: int = 6,
                          max_tokens: int = 128) -> np.ndarray:
    """Extract k-mer token arrays for each valid bin (fast vectorized)."""
    valid_idx = np.where(valid_mask)[0]
    n_valid = len(valid_idx)
    all_tokens = np.full((n_valid, max_tokens), 4096, dtype=np.int32)

    # Pre-convert entire chromosome to numeric once
    seq_numeric = _seq_to_numeric(genome_seq)
    seq_len = len(seq_numeric)

    starts = bins_df['start'].values
    ends = bins_df['end'].values

    for i, bi in enumerate(valid_idx):
        s = int(starts[bi])
        e = min(int(ends[bi]), seq_len)
        if s >= seq_len or s >= e:
            continue
        all_tokens[i] = tokenize_sequence_fast(seq_numeric, s, e, kmer_size, max_tokens)

    return all_tokens


# ---------------------------------------------------------------------------
# Gene Annotations
# ---------------------------------------------------------------------------

def load_gene_annotations(gtf_path: str) -> pd.DataFrame:
    """Load gene annotations from GTF file (refGene format). Fast pandas-based."""
    if not os.path.exists(gtf_path):
        return pd.DataFrame()

    # Fast: read entire GTF with pandas, filter in vectorized ops
    col_names = ['chrom', 'source', 'feature', 'start', 'end', 'score', 'strand', 'frame', 'attributes']
    df = pd.read_csv(gtf_path, sep='\t', comment='#', header=None, names=col_names,
                      dtype={'chrom': str, 'start': int, 'end': int, 'strand': str},
                      usecols=[0, 1, 2, 3, 4, 5, 6, 7, 8], low_memory=False)
    df = df[df['feature'] == 'transcript'].copy()
    df['strand'] = df['strand'].map({'+': 1.0, '-': -1.0}).fillna(0.0)
    df['length'] = df['end'] - df['start']
    return df[['chrom', 'start', 'end', 'strand', 'length']].reset_index(drop=True)


def compute_gene_features(bins_df: pd.DataFrame, valid_mask: np.ndarray,
                          gene_df: pd.DataFrame, resolution: int) -> np.ndarray:
    """
    Compute per-bin gene features: [gene_count, gene_density, avg_length, strand_bias].
    Returns (n_valid, 4) float32 array.
    """
    valid_idx = np.where(valid_mask)[0]
    n_valid = len(valid_idx)
    features = np.zeros((n_valid, 4), dtype=np.float32)

    if gene_df.empty:
        return features

    chrom = bins_df['chrom'].iloc[0]
    chrom_genes = gene_df[gene_df['chrom'] == chrom]
    if chrom_genes.empty:
        return features

    starts = bins_df['start'].values
    ends = bins_df['end'].values

    gene_starts = chrom_genes['start'].values
    gene_ends = chrom_genes['end'].values
    gene_strands = chrom_genes['strand'].values
    gene_lengths = chrom_genes['length'].values

    for i, bi in enumerate(valid_idx):
        bs, be = starts[bi], ends[bi]
        # Find overlapping genes
        overlap = (gene_starts < be) & (gene_ends > bs)
        n_genes = overlap.sum()
        if n_genes == 0:
            continue
        features[i, 0] = n_genes                                    # gene count
        features[i, 1] = n_genes / (resolution / 1e6)              # genes per Mb
        features[i, 2] = gene_lengths[overlap].mean() / 1e6        # avg length (Mb)
        features[i, 3] = gene_strands[overlap].mean()              # strand bias [-1, 1]

    # Normalize each feature to [0, 1]
    for j in range(4):
        col = features[:, j]
        mn, mx = col.min(), col.max()
        if mx > mn:
            features[:, j] = (col - mn) / (mx - mn)

    return features


# ---------------------------------------------------------------------------
# Cell-line simulation
# ---------------------------------------------------------------------------

def simulate_cell_line(matrix: np.ndarray, cell_id: int,
                       seed: Optional[int] = None) -> np.ndarray:
    rng = np.random.RandomState(seed if seed is not None else cell_id * 7 + 13)
    n = matrix.shape[0]
    out = matrix.copy()

    decay_rate = 0.8 + cell_id * 0.15
    for d in range(1, n):
        scale = np.exp(-d / (n * decay_rate))
        band_scale = 0.7 + rng.rand() * 0.6
        diag_vals = np.diag(out, d) * band_scale * scale / max(scale, 1e-6)
        np.fill_diagonal(out[d:, :n-d], diag_vals)
        np.fill_diagonal(out[:n-d, d:], diag_vals)

    block_size = max(4, n // (8 + cell_id))
    for i in range(0, n - block_size, block_size):
        block_scale = 0.6 + rng.rand() * 0.8
        out[i:i+block_size, i:i+block_size] *= block_scale

    noise = rng.exponential(0.02 * (cell_id + 1), size=(n, n)).astype(np.float32)
    noise = (noise + noise.T) / 2.0
    out = out + noise
    out = (out + out.T) / 2.0
    out = np.clip(out, 0, None)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Read-Depth-Aware (RDA) downsampling — scFoundation principle
# ---------------------------------------------------------------------------

def rda_downsample(matrix: np.ndarray, rda_prob: float = 0.5,
                   beta_a: float = 2.0, beta_b: float = 2.0,
                   seed: Optional[int] = None) -> Tuple[np.ndarray, float, float]:
    """
    scFoundation-style hierarchical Bayesian downsampling.
    Returns: (downsampled_matrix, source_total_count, target_total_count)
    """
    rng = np.random.RandomState(seed)
    target_tc = float(matrix.sum())

    gamma = rng.binomial(1, rda_prob)
    if gamma == 0 or target_tc < 100:
        return matrix.copy(), target_tc, target_tc

    b = rng.beta(beta_a, beta_b)
    b = max(b, 0.05)  # minimum 5% retention

    upper = np.triu(matrix)
    int_upper = np.maximum(upper, 0).astype(np.int32)
    down_upper = rng.binomial(int_upper, b).astype(np.float32)
    down = down_upper + np.triu(down_upper, k=1).T
    source_tc = float(down.sum())

    return down, source_tc, target_tc


def downsample_matrix(matrix: np.ndarray, ratio: int = 16,
                      seed: Optional[int] = None) -> np.ndarray:
    rng = np.random.RandomState(seed)
    upper = np.triu(matrix)
    int_upper = np.maximum(upper, 0).astype(np.int32)
    prob = 1.0 / ratio
    down_upper = rng.binomial(int_upper, prob).astype(np.float32)
    down = down_upper + np.triu(down_upper, k=1).T
    return down


# ---------------------------------------------------------------------------
# Multi-Scale Learnable Wavelet Decomposition
# ---------------------------------------------------------------------------

class LearnableWaveletLayer(nn.Module):
    """Single-level learnable wavelet decomposition."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.low_filter = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                                     stride=2, padding=1, bias=False)
        self.high_filter = nn.Conv2d(in_channels, in_channels * 3, kernel_size=3,
                                      stride=2, padding=1, bias=False)
        self._init_wavelet_filters(in_channels)

    def _init_wavelet_filters(self, c):
        self.low_filter.weight.data = torch.zeros(c, c, 3, 3)
        for i in range(c):
            self.low_filter.weight.data[i, i] = torch.ones(3, 3) / 9.0

        h = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32)
        v = torch.tensor([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=torch.float32)
        d = torch.tensor([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=torch.float32)
        self.high_filter.weight.data = torch.zeros(c * 3, c, 3, 3)
        for i in range(c):
            self.high_filter.weight.data[i * 3 + 0, i] = h
            self.high_filter.weight.data[i * 3 + 1, i] = v
            self.high_filter.weight.data[i * 3 + 2, i] = d

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        low = self.low_filter(x)
        high = self.high_filter(x)
        return low, high


class MultiScaleWavelet(nn.Module):
    """
    Multi-scale wavelet decomposition (N levels).
    Each level halves spatial resolution and produces low + high freq features.
    """

    def __init__(self, num_scales: int = 3):
        super().__init__()
        self.num_scales = num_scales
        self.levels = nn.ModuleList()
        in_c = 1
        for _ in range(num_scales):
            self.levels.append(LearnableWaveletLayer(in_channels=in_c))
            in_c = in_c  # low output has same channels

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        """
        Args: x (B, 1, H, W)
        Returns: dict with 'lows' and 'highs' lists (one per scale)
        """
        lows, highs = [], []
        current = x
        for level in self.levels:
            low, high = level(current)
            lows.append(low)
            highs.append(high)
            current = low
        return {'lows': lows, 'highs': highs}


class MultiScaleWaveletReconstruct(nn.Module):
    """
    Reconstruct from multi-scale wavelet coefficients.
    Supports upscaling for 4K enhancement (upscale_factor > 1).
    """

    def __init__(self, num_scales: int = 3, base_channels: int = 32,
                 upscale_factor: int = 1):
        super().__init__()
        self.num_scales = num_scales
        self.upscale_factor = upscale_factor

        # Per-scale encoders
        self.low_encs = nn.ModuleList()
        self.high_encs = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.upsamplers = nn.ModuleList()

        for s in range(num_scales):
            self.low_encs.append(nn.Sequential(
                nn.Conv2d(1, base_channels, 3, padding=1),
                nn.GELU(),
            ))
            self.high_encs.append(nn.Sequential(
                nn.Conv2d(3, base_channels, 3, padding=1),
                nn.GELU(),
            ))
            in_fuse = base_channels * 2 + (base_channels if s < num_scales - 1 else 0)
            self.fusions.append(nn.Sequential(
                nn.Conv2d(in_fuse, base_channels, 1),
                nn.GELU(),
            ))
            self.upsamplers.append(nn.Sequential(
                nn.ConvTranspose2d(base_channels, base_channels, 4, stride=2, padding=1),
                nn.GELU(),
            ))

        # Final output (with optional extra upscaling for 4K)
        out_layers = [nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU()]
        if upscale_factor > 1:
            for _ in range(int(np.log2(upscale_factor))):
                out_layers.extend([
                    nn.ConvTranspose2d(base_channels, base_channels, 4, stride=2, padding=1),
                    nn.GELU(),
                ])
        out_layers.append(nn.Conv2d(base_channels, 1, 3, padding=1))
        self.output = nn.Sequential(*out_layers)

    def forward(self, lows: List[torch.Tensor],
                highs: List[torch.Tensor]) -> torch.Tensor:
        # Process from coarsest to finest
        prev = None
        for s in reversed(range(self.num_scales)):
            lf = self.low_encs[s](lows[s])
            hf = self.high_encs[s](highs[s])
            if prev is not None:
                # Resize prev to match current scale
                prev = F.interpolate(prev, size=lf.shape[2:], mode='bilinear',
                                     align_corners=False)
                cat = torch.cat([lf, hf, prev], dim=1)
            else:
                cat = torch.cat([lf, hf], dim=1)
            fused = self.fusions[s](cat)
            prev = self.upsamplers[s](fused)

        return self.output(prev)


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
