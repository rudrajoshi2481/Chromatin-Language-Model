"""
Hi-C Foundation Model - Preprocessing Script
================================================
Reads all .mcool files from a dataset folder, auto-labels by filename,
performs gene annotation + DNA sequence tokenization + windowing,
and saves everything as .npz for fast GPU-server loading.

Usage:
    python preprocess.py \
        --data-dir ./dataset \
        --output-dir ./preprocessed \
        --genome-dir ./data \
        --gtf-path ./data/hg38_genes.gtf \
        --resolution 25000 \
        --window-size 64 \
        --stride 32 \
        --chroms chr1 chr2 chr3 ... chr22 chrX \
        --workers 8

Folder structure expected:
    dataset/
        K562.mcool
        GM12878.mcool
        IMR90.mcool
        ...

Output:
    preprocessed/
        K562_chr22.npz
        K562_chr21.npz
        GM12878_chr22.npz
        ...
        metadata.json   (cell line names, shapes, config)
"""

import os
import sys
import json
import glob
import argparse
import time
import numpy as np
from multiprocessing import Pool, cpu_count
from typing import List, Tuple, Optional, Dict
import traceback

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    get_valid_bin_mask, compact_matrix,
    log1p_normalize, quantile_clip, scale_to_unit,
    distance_matrix, downsample_matrix,
    load_genome_fasta, extract_bin_sequences,
    load_gene_annotations, compute_gene_features,
    VALID_CHROMS
)


def discover_mcool_files(data_dir: str) -> Dict[str, str]:
    """Scan directory for .mcool files. Returns {cell_name: path}."""
    patterns = [
        os.path.join(data_dir, '*.mcool'),
        os.path.join(data_dir, '**', '*.mcool'),
    ]
    found = {}
    for pat in patterns:
        for path in glob.glob(pat, recursive=True):
            name = os.path.splitext(os.path.basename(path))[0]
            # Clean up common suffixes
            for suffix in ['.hic', '_hic', '.cool', '_cool']:
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
            if name not in found:
                found[name] = os.path.abspath(path)
    return found


def load_chromosome_from_mcool(mcool_path: str, chrom: str, resolution: int,
                                cytoband_path: Optional[str] = None):
    """Load and normalize a chromosome contact matrix from mcool."""
    import cooler
    try:
        clr = cooler.Cooler(f"{mcool_path}::/resolutions/{resolution}")
    except Exception:
        # Try as a single-resolution .cool
        clr = cooler.Cooler(mcool_path)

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
                    min_contact_frac: float = 0.05):
    """Extract sliding windows from a contact matrix."""
    n = matrix.shape[0]
    windows, positions, bin_ranges = [], [], []
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        win = matrix[start:end, start:end]
        nnz_frac = (win > 0).sum() / win.size
        if nnz_frac < min_contact_frac:
            continue
        windows.append(win)
        positions.append([start, end])
        bin_ranges.append((start, end))
    if not windows:
        return None, None, []
    return np.stack(windows).astype(np.float32), np.array(positions, dtype=np.int32), bin_ranges


def make_low_res(windows: np.ndarray, ratio: int = 16) -> np.ndarray:
    """Create low-resolution versions of contact windows."""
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


def process_one_chrom(args):
    """Process a single (cell_line, chrom) pair. Designed for multiprocessing."""
    (cell_name, mcool_path, chrom, resolution, window_size, stride,
     min_contact_frac, downsample_ratio, genome_dir, gtf_path,
     kmer_size, seq_per_bin, cytoband_path, output_dir) = args

    tag = f"{cell_name}_{chrom}"
    out_path = os.path.join(output_dir, f"{tag}.npz")

    # Skip if already preprocessed
    if os.path.exists(out_path):
        sz = os.path.getsize(out_path) / 1024 / 1024
        print(f"  [SKIP] {tag} — already exists ({sz:.1f} MB)")
        return tag, out_path, 0

    try:
        t0 = time.time()

        # 1. Load contact matrix
        mat, n_valid, bins_df, valid_mask = load_chromosome_from_mcool(
            mcool_path, chrom, resolution, cytoband_path
        )
        if mat.shape[0] < window_size:
            print(f"  [SKIP] {tag} — too few bins ({mat.shape[0]} < {window_size})")
            return tag, None, 0

        # 2. Extract windows
        result = extract_windows(mat, window_size, stride, min_contact_frac)
        windows, positions, bin_ranges = result
        if windows is None or len(windows) == 0:
            print(f"  [SKIP] {tag} — no valid windows")
            return tag, None, 0

        # 3. Low-res versions
        low_res = make_low_res(windows, ratio=downsample_ratio)

        # 4. DNA sequence tokenization
        seq_tokens = None
        genome_seq = load_genome_fasta(genome_dir, chrom)
        if genome_seq is not None:
            seq_tokens = extract_bin_sequences(
                genome_seq, bins_df, valid_mask,
                kmer_size=kmer_size, max_tokens=seq_per_bin
            )
            # Extract per-window
            win_seq = []
            for s, e in bin_ranges:
                win_seq.append(seq_tokens[s:e])
            seq_tokens = np.stack(win_seq)
            del genome_seq

        # 5. Gene annotation features
        gene_features = None
        if gtf_path and os.path.exists(gtf_path):
            try:
                gene_df = load_gene_annotations(gtf_path)
                if not gene_df.empty:
                    chrom_gene_feats = compute_gene_features(
                        bins_df, valid_mask, gene_df, resolution
                    )
                    win_genes = []
                    for s, e in bin_ranges:
                        win_genes.append(chrom_gene_feats[s:e])
                    gene_features = np.stack(win_genes)
            except Exception as e:
                print(f"  [WARN] {tag} gene features failed: {e}")

        # 6. Save as .npz
        save_dict = {
            'windows': windows,             # (N, W, W) float32
            'positions': positions,          # (N, 2) int32
            'low_res': low_res,             # (N, W, W) float32
        }
        if seq_tokens is not None:
            save_dict['seq_tokens'] = seq_tokens    # (N, W, seq_per_bin) int32
        if gene_features is not None:
            save_dict['gene_features'] = gene_features  # (N, W, 4) float32

        os.makedirs(output_dir, exist_ok=True)
        np.savez_compressed(out_path, **save_dict)

        elapsed = time.time() - t0
        sz = os.path.getsize(out_path) / 1024 / 1024
        print(f"  [OK] {tag}: {len(windows)} windows, "
              f"{sz:.1f} MB, {elapsed:.1f}s"
              f" | seq={'yes' if seq_tokens is not None else 'no'}"
              f" | genes={'yes' if gene_features is not None else 'no'}")
        return tag, out_path, len(windows)

    except Exception as e:
        print(f"  [FAIL] {tag}: {e}")
        traceback.print_exc()
        return tag, None, 0


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess mcool files into .npz for fast training')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Directory containing .mcool files (one per cell line)')
    parser.add_argument('--output-dir', type=str, default='./preprocessed',
                        help='Output directory for .npz files')
    parser.add_argument('--genome-dir', type=str, default='./data',
                        help='Directory with hg38_chr*.fa genome files')
    parser.add_argument('--gtf-path', type=str, default='./data/hg38_genes.gtf',
                        help='Path to gene annotation GTF file')
    parser.add_argument('--cytoband-path', type=str, default='./data/cytoBand.txt.gz',
                        help='Path to cytoband file for filtering')
    parser.add_argument('--resolution', type=int, default=25000,
                        help='Hi-C resolution in bp (default: 25000)')
    parser.add_argument('--window-size', type=int, default=64,
                        help='Window size in bins (default: 64)')
    parser.add_argument('--stride', type=int, default=32,
                        help='Stride in bins (default: 32)')
    parser.add_argument('--min-contact-frac', type=float, default=0.05,
                        help='Minimum non-zero fraction per window')
    parser.add_argument('--downsample-ratio', type=int, default=16,
                        help='Downsample ratio for low-res (default: 16)')
    parser.add_argument('--kmer-size', type=int, default=6,
                        help='K-mer size for DNA tokenization (default: 6)')
    parser.add_argument('--seq-per-bin', type=int, default=256,
                        help='K-mer tokens per bin (default: 256)')
    parser.add_argument('--chroms', nargs='+',
                        default=[f'chr{i}' for i in range(1, 23)] + ['chrX'],
                        help='Chromosomes to process')
    parser.add_argument('--workers', type=int, default=0,
                        help='Number of parallel workers (0=sequential, default: 0)')
    args = parser.parse_args()

    print("=" * 60)
    print("Hi-C Foundation Model — Preprocessing")
    print("=" * 60)

    # Discover mcool files
    mcool_files = discover_mcool_files(args.data_dir)
    if not mcool_files:
        print(f"\nERROR: No .mcool files found in {args.data_dir}")
        print("Expected structure:")
        print("  dataset/")
        print("    K562.mcool")
        print("    GM12878.mcool")
        print("    ...")
        sys.exit(1)

    cell_names = sorted(mcool_files.keys())
    print(f"\nFound {len(cell_names)} cell lines:")
    for name in cell_names:
        print(f"  {name}: {mcool_files[name]}")

    print(f"\nChromosomes: {', '.join(args.chroms)}")
    print(f"Resolution: {args.resolution // 1000}kb")
    print(f"Window: {args.window_size} bins ({args.window_size * args.resolution / 1e6:.1f} Mb)")
    print(f"Stride: {args.stride} bins")
    print(f"Output: {args.output_dir}")

    cytoband = args.cytoband_path if os.path.exists(args.cytoband_path) else None

    # Build task list
    tasks = []
    for cell_name in cell_names:
        for chrom in args.chroms:
            tasks.append((
                cell_name, mcool_files[cell_name], chrom,
                args.resolution, args.window_size, args.stride,
                args.min_contact_frac, args.downsample_ratio,
                args.genome_dir, args.gtf_path,
                args.kmer_size, args.seq_per_bin,
                cytoband, args.output_dir,
            ))

    print(f"\nTotal tasks: {len(tasks)} ({len(cell_names)} cells × {len(args.chroms)} chroms)")
    print("-" * 60)

    t_start = time.time()
    results = []

    if args.workers > 0:
        n_workers = min(args.workers, cpu_count(), len(tasks))
        print(f"Using {n_workers} parallel workers\n")
        with Pool(n_workers) as pool:
            results = pool.map(process_one_chrom, tasks)
    else:
        print("Processing sequentially\n")
        for task in tasks:
            results.append(process_one_chrom(task))

    # Summarize
    total_windows = 0
    processed_files = {}
    for tag, path, n_wins in results:
        if path is not None:
            processed_files[tag] = path
            total_windows += n_wins

    elapsed = time.time() - t_start

    # Save metadata
    metadata = {
        'cell_lines': cell_names,
        'cell_line_to_id': {name: i for i, name in enumerate(cell_names)},
        'chroms': args.chroms,
        'resolution': args.resolution,
        'window_size': args.window_size,
        'stride': args.stride,
        'kmer_size': args.kmer_size,
        'seq_per_bin': args.seq_per_bin,
        'downsample_ratio': args.downsample_ratio,
        'total_windows': total_windows,
        'files': processed_files,
        'num_cell_lines': len(cell_names),
    }
    meta_path = os.path.join(args.output_dir, 'metadata.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Preprocessing complete!")
    print(f"  Cell lines: {len(cell_names)}")
    print(f"  Files: {len(processed_files)}")
    print(f"  Total windows: {total_windows}")
    print(f"  Time: {elapsed:.1f}s")
    print(f"  Metadata: {meta_path}")
    print(f"  Output: {args.output_dir}/")

    # Show total size
    total_size = sum(
        os.path.getsize(p) for p in processed_files.values()
        if os.path.exists(p)
    )
    print(f"  Total size: {total_size / 1024 / 1024:.1f} MB")
    print("=" * 60)


if __name__ == '__main__':
    main()
