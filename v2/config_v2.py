"""
Hi-C Foundation Model v2 - Configuration
==========================================
Enhanced biological knowledge space:
  - Rich per-bin gene features (12 dims): promoter, exon, intron, intergenic,
    gene count, density, avg length, strand bias, TSS distance, TES distance,
    regulatory element count, GC content proxy
  - Cross-modal attention fusion (modalities attend to each other)
  - New task: regulatory element prediction (promoter/enhancer per bin)
  - Backward compatible: can load v1 weights for shared layers

All v1 tasks preserved:
  1. Masked Contact Modeling (MLM)
  2. Contact Enhancement (low→high res)
  3. Cell-line clustering (VAE latent)
  4. Cell-type classification
  5. Sequence → Contact prediction
  6. NEW: Regulatory element prediction (promoter/enhancer per bin)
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
    window_size: int = 64
    stride: int = 32
    train_chroms: List[str] = field(default_factory=lambda: ['chr22'])
    val_chroms: List[str] = field(default_factory=lambda: ['chr21'])
    min_contact_frac: float = 0.05
    cytoband_url: str = 'https://hgdownload.cse.ucsc.edu/goldenpath/hg38/database/cytoBand.txt.gz'
    cytoband_path: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data/cytoBand.txt.gz'
    num_cell_lines: int = 4
    downsample_ratio: int = 16
    # DNA sequence
    genome_dir: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data'
    kmer_size: int = 6
    seq_per_bin: int = 256
    # Gene annotations
    gtf_path: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data/hg38_genes.gtf'
    # RDA
    rda_prob: float = 0.5
    rda_beta_a: float = 2.0
    rda_beta_b: float = 2.0
    enhance_upscale: int = 4
    # v2: Rich gene features (12 dims instead of 4)
    gene_feature_dim: int = 12
    # v2: ENCODE cCRE path for real promoter/enhancer labels
    ccre_path: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/data/encode/GRCh38-cCREs.bed'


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
    value_embed_tokens: int = 100
    # Wavelet
    use_wavelet: bool = True
    wavelet_channels: int = 4
    wavelet_scales: int = 3
    # DNA sequence encoder
    use_seq: bool = True
    kmer_vocab_size: int = 4097
    kmer_embed_dim: int = 64
    seq_conv_channels: int = 64
    # Gene annotation encoder (v2: 12-dim input)
    use_genes: bool = True
    gene_feature_dim: int = 12
    gene_embed_dim: int = 64
    # Wavelet-enhanced DNA
    use_wavelet_seq: bool = True
    use_refine_head: bool = True
    # v2: Cross-modal attention fusion
    use_cross_modal_attention: bool = True
    cross_modal_heads: int = 4
    cross_modal_layers: int = 1
    # v2: Regulatory element prediction head
    use_regulatory_head: bool = True
    regulatory_classes: int = 7  # [promoter, prox_enhancer, dist_enhancer, ctcf, exon, intron, intergenic]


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
    w_seq2contact: float = 1.0
    # v2: regulatory element prediction weight
    w_regulatory: float = 0.5


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mlm: MLMConfig = field(default_factory=MLMConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str = '/Users/rudhrajoshi/Desktop/experiments/hic_deeplearnig/tmp/hic_language_model/experiments'
    seed: int = 42
    version: str = 'v2'

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        d = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'mlm': self.mlm.__dict__,
            'training': self.training.__dict__,
            'output_dir': self.output_dir,
            'seed': self.seed,
            'version': self.version,
        }
        with open(path, 'w') as f:
            json.dump(d, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'Config':
        with open(path) as f:
            d = json.load(f)
        cfg = cls()
        if 'data' in d:
            # Handle backward compat: v1 DataConfig doesn't have gene_feature_dim
            data_kwargs = {k: v for k, v in d['data'].items()
                          if k in DataConfig.__dataclass_fields__}
            cfg.data = DataConfig(**data_kwargs)
        if 'model' in d:
            model_kwargs = {k: v for k, v in d['model'].items()
                           if k in ModelConfig.__dataclass_fields__}
            cfg.model = ModelConfig(**model_kwargs)
        if 'mlm' in d: cfg.mlm = MLMConfig(**d['mlm'])
        if 'training' in d:
            train_kwargs = {k: v for k, v in d['training'].items()
                           if k in TrainingConfig.__dataclass_fields__}
            cfg.training = TrainingConfig(**train_kwargs)
        if 'output_dir' in d: cfg.output_dir = d['output_dir']
        if 'seed' in d: cfg.seed = d['seed']
        if 'version' in d: cfg.version = d['version']
        return cfg

    def get_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
