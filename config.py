"""
Hi-C Foundation Model - Configuration
========================================
Multi-task foundation model for Hi-C contact matrices.
Inspired by scFoundation (xTrimoGene) principles:
  - Continuous value embedding with attention-based lookup table
  - Asymmetric encoder (visible only) / decoder (all positions)
  - Read-depth-aware (RDA) pretraining
  - Multi-scale learnable wavelet decomposition

Tasks:
  1. Masked Contact Modeling (MLM) — predict masked bins
  2. Contact Enhancement (low→high res via multi-scale wavelets, up to 4K)
  3. Cell-line clustering (VAE latent space)
  4. Cell-type classification
  5. Sequence → Contact prediction (DNA k-mers → contact row)
"""

from dataclasses import dataclass, field
from typing import List
import json
import os
import torch


CELL_LINES = ['K562', 'GM12878', 'IMR90', 'HMEC', 'HUVEC', 'HeLa', 'MCF7', 'HCT116']


@dataclass
class DataConfig:
    mcool_path: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/utils/01.mcool'
    resolution: int = 25000
    window_size: int = 64              # bins per window (64 * 25kb = 1.6Mb)
    stride: int = 32                   # 50% overlap
    train_chroms: List[str] = field(default_factory=lambda: ['chr22'])
    val_chroms: List[str] = field(default_factory=lambda: ['chr21'])
    min_contact_frac: float = 0.05
    cytoband_url: str = 'https://hgdownload.cse.ucsc.edu/goldenpath/hg38/database/cytoBand.txt.gz'
    cytoband_path: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data/cytoBand.txt.gz'
    num_cell_lines: int = 4
    downsample_ratio: int = 16
    # DNA sequence
    genome_dir: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data'
    kmer_size: int = 6                 # 6-mer tokenization
    seq_per_bin: int = 256             # k-mers sampled per bin (denser sampling)
    # Gene annotations
    gtf_path: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data/hg38_genes.gtf'
    # Read-depth-aware (scFoundation RDA)
    rda_prob: float = 0.5              # probability of downsampling
    rda_beta_a: float = 2.0            # Beta(a,b) for downsample rate
    rda_beta_b: float = 2.0
    # 4K enhancement
    enhance_upscale: int = 4           # upscale factor for enhancement (4x = 256×256 from 64×64)


@dataclass
class ModelConfig:
    d_model: int = 128
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.1
    max_bins: int = 64
    num_cell_lines: int = 4
    cell_embed_dim: int = 32
    latent_dim: int = 64
    # scFoundation-style value embedding
    value_embed_tokens: int = 100      # lookup table size (b in paper)
    # Wavelet
    use_wavelet: bool = True
    wavelet_channels: int = 4          # 1 low + 3 high
    wavelet_scales: int = 3            # multi-scale: 3 levels of decomposition
    # DNA sequence encoder
    use_seq: bool = True
    kmer_vocab_size: int = 4097        # 4^6 + 1 (pad)
    kmer_embed_dim: int = 64
    seq_conv_channels: int = 64
    # Gene annotation encoder
    use_genes: bool = True
    gene_feature_dim: int = 4          # [gene_count, gene_density, avg_length, strand_bias]
    gene_embed_dim: int = 32
    # Wavelet-enhanced DNA sequence encoder (Hyena-inspired long convolutions)
    use_wavelet_seq: bool = True       # apply learnable wavelet conv on DNA embeddings
    # Hybrid Conv2d refinement after MLP reconstruction head
    use_refine_head: bool = True       # small Conv2d stack to sharpen MLP output


@dataclass
class MLMConfig:
    mask_ratio: float = 0.30
    mask_value: float = 0.0
    replace_with_random: float = 0.10
    keep_original: float = 0.10


@dataclass
class TrainingConfig:
    num_epochs: int = 300
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 15
    log_every: int = 5
    save_every: int = 50
    eval_every: int = 25
    grad_clip: float = 1.0
    # Multi-task loss weights
    w_mlm: float = 3.0
    w_enhance: float = 0.5
    w_classify: float = 0.1
    w_latent: float = 0.05
    w_seq2contact: float = 1.0        # seq → contact prediction (higher weight for better learning)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mlm: MLMConfig = field(default_factory=MLMConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/experiments'
    seed: int = 42

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        d = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'mlm': self.mlm.__dict__,
            'training': self.training.__dict__,
            'output_dir': self.output_dir,
            'seed': self.seed,
        }
        with open(path, 'w') as f:
            json.dump(d, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'Config':
        with open(path) as f:
            d = json.load(f)
        cfg = cls()
        if 'data' in d: cfg.data = DataConfig(**d['data'])
        if 'model' in d: cfg.model = ModelConfig(**d['model'])
        if 'mlm' in d: cfg.mlm = MLMConfig(**d['mlm'])
        if 'training' in d: cfg.training = TrainingConfig(**d['training'])
        if 'output_dir' in d: cfg.output_dir = d['output_dir']
        if 'seed' in d: cfg.seed = d['seed']
        return cfg

    def get_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
