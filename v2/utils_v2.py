"""
Hi-C Foundation Model v2 - Enhanced Utilities
================================================
Rich biological knowledge space:
  - 12-dim gene features per bin (vs 4 in v1)
  - Per-gene element overlap: promoter, exon, intron, intergenic
  - TSS/TES distance features
  - Regulatory element density
  - GC content proxy from DNA sequence

All v1 utilities are imported and re-exported so v2 is self-contained.
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict

# Import everything from v1 utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    get_valid_bin_mask, compact_matrix,
    log1p_normalize, quantile_clip, scale_to_unit,
    distance_matrix, simulate_cell_line, downsample_matrix,
    load_genome_fasta, extract_bin_sequences, tokenize_sequence_fast,
    _seq_to_numeric, VALID_CHROMS, set_seed, download_file,
    rda_downsample, MultiScaleWavelet, MultiScaleWaveletReconstruct,
    LearnableWaveletLayer,
)


# ---------------------------------------------------------------------------
# Enhanced Gene Annotations (v2)
# ---------------------------------------------------------------------------

def load_gene_annotations_v2(gtf_path: str) -> pd.DataFrame:
    """
    Load gene annotations with rich feature extraction.
    Extracts: transcripts, exons, and computes promoter regions.
    Returns DataFrame with gene_id, gene_name, and element types.
    """
    if not os.path.exists(gtf_path):
        return pd.DataFrame()

    col_names = ['chrom', 'source', 'feature', 'start', 'end',
                 'score', 'strand', 'frame', 'attributes']
    df = pd.read_csv(gtf_path, sep='\t', comment='#', header=None,
                     names=col_names,
                     dtype={'chrom': str, 'start': int, 'end': int, 'strand': str},
                     usecols=[0, 1, 2, 3, 4, 5, 6, 7, 8], low_memory=False)

    # Extract gene_name from attributes
    def _extract_attr(attrs, key):
        for part in str(attrs).split(';'):
            part = part.strip()
            if part.startswith(f'{key} "'):
                return part.split('"')[1]
        return ''

    # Get transcripts for gene-level info
    transcripts = df[df['feature'] == 'transcript'].copy()
    transcripts['gene_name'] = transcripts['attributes'].apply(
        lambda x: _extract_attr(x, 'gene_id'))
    transcripts['strand_num'] = transcripts['strand'].map(
        {'+': 1.0, '-': -1.0}).fillna(0.0)
    transcripts['length'] = transcripts['end'] - transcripts['start']

    # Compute TSS and TES per transcript
    transcripts['tss'] = np.where(
        transcripts['strand'] == '+',
        transcripts['start'],
        transcripts['end'])
    transcripts['tes'] = np.where(
        transcripts['strand'] == '+',
        transcripts['end'],
        transcripts['start'])

    # Get exons for exon/intron classification
    exons = df[df['feature'] == 'exon'][['chrom', 'start', 'end']].copy()

    return transcripts, exons


def compute_gene_features_v2(bins_df: pd.DataFrame, valid_mask: np.ndarray,
                              gtf_path: str, resolution: int,
                              genome_seq: Optional[str] = None) -> np.ndarray:
    """
    Compute 12-dim per-bin gene features for biological knowledge space.

    Features (per bin):
      [0]  gene_count          — number of overlapping genes
      [1]  gene_density        — genes per Mb
      [2]  avg_gene_length     — average gene length (Mb)
      [3]  strand_bias         — mean strand direction [-1, 1]
      [4]  promoter_overlap    — fraction of bin overlapping promoter regions (TSS ± 2kb)
      [5]  exon_overlap        — fraction of bin overlapping exon regions
      [6]  intron_overlap      — fraction of bin that is intronic (gene - exon)
      [7]  intergenic          — fraction of bin that is intergenic (no gene)
      [8]  min_tss_distance    — distance to nearest TSS (normalized)
      [9]  min_tes_distance    — distance to nearest TES (normalized)
      [10] regulatory_density  — number of promoter regions within ±50kb
      [11] gc_content          — GC content of the bin's DNA (if genome available)

    Returns: (n_valid, 12) float32 array, each column normalized to [0, 1].
    """
    valid_idx = np.where(valid_mask)[0]
    n_valid = len(valid_idx)
    N_FEAT = 12
    features = np.zeros((n_valid, N_FEAT), dtype=np.float32)

    # Load annotations
    try:
        transcripts, exons = load_gene_annotations_v2(gtf_path)
    except Exception:
        return features

    if transcripts.empty:
        return features

    chrom = bins_df['chrom'].iloc[0]
    chrom_tx = transcripts[transcripts['chrom'] == chrom]
    chrom_exons = exons[exons['chrom'] == chrom]

    if chrom_tx.empty:
        return features

    starts = bins_df['start'].values
    ends = bins_df['end'].values

    # Pre-extract arrays for speed
    tx_starts = chrom_tx['start'].values
    tx_ends = chrom_tx['end'].values
    tx_strands = chrom_tx['strand_num'].values
    tx_lengths = chrom_tx['length'].values
    tx_tss = chrom_tx['tss'].values
    tx_tes = chrom_tx['tes'].values

    ex_starts = chrom_exons['start'].values if not chrom_exons.empty else np.array([])
    ex_ends = chrom_exons['end'].values if not chrom_exons.empty else np.array([])

    # Promoter regions: TSS ± 2kb
    promoter_radius = 2000
    prom_starts = tx_tss - promoter_radius
    prom_ends = tx_tss + promoter_radius

    # Regulatory search radius for density
    reg_radius = 50000

    # GC content: pre-compute if genome available
    gc_available = genome_seq is not None and len(genome_seq) > 0
    if gc_available:
        seq_upper = genome_seq.upper()

    for i, bi in enumerate(valid_idx):
        bs = int(starts[bi])
        be = int(ends[bi])
        bin_len = be - bs

        # [0] gene_count: overlapping genes
        gene_overlap = (tx_starts < be) & (tx_ends > bs)
        n_genes = gene_overlap.sum()
        features[i, 0] = n_genes

        # [1] gene_density: genes per Mb
        features[i, 1] = n_genes / (resolution / 1e6)

        if n_genes > 0:
            # [2] avg_gene_length (Mb)
            features[i, 2] = tx_lengths[gene_overlap].mean() / 1e6
            # [3] strand_bias [-1, 1]
            features[i, 3] = tx_strands[gene_overlap].mean()

        # [4] promoter_overlap: fraction of bin covered by promoter regions
        prom_overlap = (prom_starts < be) & (prom_ends > bs)
        if prom_overlap.any():
            overlap_bp = 0
            for ps, pe in zip(prom_starts[prom_overlap], prom_ends[prom_overlap]):
                o_start = max(bs, ps)
                o_end = min(be, pe)
                overlap_bp += max(0, o_end - o_start)
            features[i, 4] = min(1.0, overlap_bp / bin_len)

        # [5] exon_overlap: fraction of bin covered by exons
        if len(ex_starts) > 0:
            exon_overlap = (ex_starts < be) & (ex_ends > bs)
            if exon_overlap.any():
                exon_bp = 0
                for es, ee in zip(ex_starts[exon_overlap], ex_ends[exon_overlap]):
                    o_start = max(bs, es)
                    o_end = min(be, ee)
                    exon_bp += max(0, o_end - o_start)
                features[i, 5] = min(1.0, exon_bp / bin_len)

        # [6] intron_overlap: gene coverage minus exon coverage
        if n_genes > 0:
            gene_bp = 0
            for gs, ge in zip(tx_starts[gene_overlap], tx_ends[gene_overlap]):
                o_start = max(bs, gs)
                o_end = min(be, ge)
                gene_bp += max(0, o_end - o_start)
            gene_frac = min(1.0, gene_bp / bin_len)
            features[i, 6] = max(0.0, gene_frac - features[i, 5])

        # [7] intergenic: 1 - gene coverage fraction
        if n_genes > 0:
            gene_bp = 0
            for gs, ge in zip(tx_starts[gene_overlap], tx_ends[gene_overlap]):
                o_start = max(bs, gs)
                o_end = min(be, ge)
                gene_bp += max(0, o_end - o_start)
            features[i, 7] = max(0.0, 1.0 - min(1.0, gene_bp / bin_len))
        else:
            features[i, 7] = 1.0

        # [8] min_tss_distance: distance from bin center to nearest TSS
        bin_center = (bs + be) / 2.0
        if len(tx_tss) > 0:
            tss_dists = np.abs(tx_tss - bin_center)
            features[i, 8] = tss_dists.min()

        # [9] min_tes_distance: distance from bin center to nearest TES
        if len(tx_tes) > 0:
            tes_dists = np.abs(tx_tes - bin_center)
            features[i, 9] = tes_dists.min()

        # [10] regulatory_density: promoter count within ±50kb
        reg_overlap = (tx_tss > (bs - reg_radius)) & (tx_tss < (be + reg_radius))
        features[i, 10] = reg_overlap.sum()

        # [11] gc_content: GC fraction of bin DNA
        if gc_available:
            seg_start = max(0, bs)
            seg_end = min(len(seq_upper), be)
            if seg_end > seg_start:
                seg = seq_upper[seg_start:seg_end]
                gc = seg.count('G') + seg.count('C')
                total = len(seg) - seg.count('N')
                features[i, 11] = gc / max(total, 1)

    # Normalize each feature to [0, 1]
    for j in range(N_FEAT):
        col = features[:, j]
        mn, mx = col.min(), col.max()
        if mx > mn:
            features[:, j] = (col - mn) / (mx - mn)

    return features


def load_encode_ccres(ccre_path: str, chrom: str) -> Dict[str, np.ndarray]:
    """
    Load ENCODE SCREEN cCREs (candidate cis-Regulatory Elements).
    Returns dict with arrays of (start, end) for each element type:
      PLS  = Promoter-Like Signature
      pELS = proximal Enhancer-Like Signature
      dELS = distal Enhancer-Like Signature
      CTCF = CTCF-bound elements
      DNase = DNase-H3K4me3 (active chromatin)
    """
    result = {'PLS': [], 'pELS': [], 'dELS': [], 'CTCF': [], 'DNase': []}

    if not os.path.exists(ccre_path):
        return {k: np.zeros((0, 2), dtype=np.int64) for k in result}

    with open(ccre_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if parts[0] != chrom:
                continue
            s, e = int(parts[1]), int(parts[2])
            ctype = parts[5] if len(parts) > 5 else ''
            if 'PLS' in ctype and 'pELS' not in ctype:
                result['PLS'].append((s, e))
            if 'pELS' in ctype:
                result['pELS'].append((s, e))
            if 'dELS' in ctype:
                result['dELS'].append((s, e))
            if 'CTCF' in ctype:
                result['CTCF'].append((s, e))
            if 'DNase' in ctype:
                result['DNase'].append((s, e))

    return {k: np.array(v, dtype=np.int64).reshape(-1, 2) if v else np.zeros((0, 2), dtype=np.int64)
            for k, v in result.items()}


def compute_regulatory_labels(bins_df: pd.DataFrame, valid_mask: np.ndarray,
                               gtf_path: str, resolution: int,
                               ccre_path: str = '') -> np.ndarray:
    """
    Compute per-bin regulatory element labels using ENCODE cCREs + GTF.

    Labels (per bin, multi-label binary, 7 classes):
      [0] has_promoter     — PLS from ENCODE cCRE overlaps this bin
      [1] has_prox_enhancer — pELS (proximal enhancer-like) overlaps this bin
      [2] has_dist_enhancer — dELS (distal enhancer-like) overlaps this bin
      [3] has_ctcf         — CTCF-bound element overlaps this bin
      [4] has_exon         — exon from GTF overlaps this bin
      [5] has_intron       — intron (gene minus exon) overlaps this bin
      [6] is_intergenic    — no gene overlaps this bin

    Returns: (n_valid, 7) float32 array with binary labels.
    """
    valid_idx = np.where(valid_mask)[0]
    n_valid = len(valid_idx)
    N_CLASSES = 7
    labels = np.zeros((n_valid, N_CLASSES), dtype=np.float32)

    chrom = bins_df['chrom'].iloc[0]
    starts = bins_df['start'].values
    ends = bins_df['end'].values

    # Load ENCODE cCREs
    ccres = load_encode_ccres(ccre_path, chrom) if ccre_path else {}
    pls = ccres.get('PLS', np.zeros((0, 2), dtype=np.int64))
    pels = ccres.get('pELS', np.zeros((0, 2), dtype=np.int64))
    dels_ = ccres.get('dELS', np.zeros((0, 2), dtype=np.int64))
    ctcf = ccres.get('CTCF', np.zeros((0, 2), dtype=np.int64))

    # Load GTF for exon/intron/intergenic
    try:
        transcripts, exons = load_gene_annotations_v2(gtf_path)
    except Exception:
        transcripts = pd.DataFrame()
        exons = pd.DataFrame()

    chrom_tx = transcripts[transcripts['chrom'] == chrom] if not transcripts.empty else pd.DataFrame()
    chrom_exons = exons[exons['chrom'] == chrom] if not exons.empty else pd.DataFrame()

    tx_starts = chrom_tx['start'].values if not chrom_tx.empty else np.array([])
    tx_ends = chrom_tx['end'].values if not chrom_tx.empty else np.array([])
    ex_starts = chrom_exons['start'].values if not chrom_exons.empty else np.array([])
    ex_ends = chrom_exons['end'].values if not chrom_exons.empty else np.array([])

    # If no ENCODE data, fall back to GTF-based promoter detection
    use_gtf_promoters = len(pls) == 0
    if use_gtf_promoters and not chrom_tx.empty:
        tx_tss = chrom_tx['tss'].values
        prom_radius = 2000
        pls = np.column_stack([tx_tss - prom_radius, tx_tss + prom_radius])

    for i, bi in enumerate(valid_idx):
        bs = int(starts[bi])
        be = int(ends[bi])

        # [0] has_promoter (PLS)
        if len(pls) > 0:
            hit = (pls[:, 0] < be) & (pls[:, 1] > bs)
            labels[i, 0] = 1.0 if hit.any() else 0.0

        # [1] has_proximal_enhancer (pELS)
        if len(pels) > 0:
            hit = (pels[:, 0] < be) & (pels[:, 1] > bs)
            labels[i, 1] = 1.0 if hit.any() else 0.0

        # [2] has_distal_enhancer (dELS)
        if len(dels_) > 0:
            hit = (dels_[:, 0] < be) & (dels_[:, 1] > bs)
            labels[i, 2] = 1.0 if hit.any() else 0.0

        # [3] has_ctcf
        if len(ctcf) > 0:
            hit = (ctcf[:, 0] < be) & (ctcf[:, 1] > bs)
            labels[i, 3] = 1.0 if hit.any() else 0.0

        # [4] has_exon
        if len(ex_starts) > 0:
            hit = (ex_starts < be) & (ex_ends > bs)
            labels[i, 4] = 1.0 if hit.any() else 0.0

        # [5] has_intron
        gene_hit = (tx_starts < be) & (tx_ends > bs) if len(tx_starts) > 0 else np.array([])
        n_genes = gene_hit.sum() if len(gene_hit) > 0 else 0
        if n_genes > 0:
            gene_bp = sum(max(0, min(be, ge) - max(bs, gs))
                         for gs, ge in zip(tx_starts[gene_hit], tx_ends[gene_hit]))
            exon_bp = 0
            if len(ex_starts) > 0:
                ex_hit = (ex_starts < be) & (ex_ends > bs)
                exon_bp = sum(max(0, min(be, ee) - max(bs, es))
                             for es, ee in zip(ex_starts[ex_hit], ex_ends[ex_hit]))
            if gene_bp > exon_bp:
                labels[i, 5] = 1.0

        # [6] is_intergenic
        if n_genes == 0:
            labels[i, 6] = 1.0

    return labels
