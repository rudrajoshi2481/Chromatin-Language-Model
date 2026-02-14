# 03 — Model Architecture: Multi-Modal Hi-C Foundation Model (v2)

## High-Level Architecture Diagram

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║              Hi-C MULTI-MODAL FOUNDATION MODEL (2,468,652 parameters)           ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                  ║
║  INPUTS (7 modalities)                                                           ║
║  ─────────────────────                                                           ║
║  ┌──────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────┐  ║
║  │Masked Contact│ │Cell-Line │ │Low-Res   │ │Distance  │ │DNA Seq Tokens    │  ║
║  │(B, 64, 64)  │ │ID (B,)   │ │(B,64,64) │ │(B,64,64) │ │(B, 64, 256)      │  ║
║  └──────┬───────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────────┬─────────┘  ║
║         │              │            │             │                │             ║
║  ┌──────────────┐ ┌──────────────┐                         ┌──────────────┐     ║
║  │Gene Features │ │RDA Total Cnt │                         │Seq Encoder   │     ║
║  │(B, 64, 4)   │ │(B,) src+tgt  │                         │6-mer Embed   │     ║
║  └──────┬───────┘ └──────┬───────┘                         │+ 1D CNN      │     ║
║         │                │                                  └──────┬───────┘     ║
║         ▼                ▼                                         ▼             ║
║  ┌─────────────────────────────────────────────────────────────────────────┐     ║
║  │  scFoundation   Cell      Multi-Scale   Seq        Gene     RDA        │     ║
║  │  Value Embed    Embed     Wavelet(×3)   Encoder    Encoder  Indicator  │     ║
║  │  + Pos Embed    + Proj    Pool→Proj     CNN→d      MLP→d    Embed→d    │     ║
║  │     (d)          (d)        (d)          (d)        (d)      (d)       │     ║
║  └─────────┬────────┬──────────┬────────────┬──────────┬────────┬────────┘     ║
║            └────────┴──────────┴────────────┴──────────┴────────┘              ║
║                                    │                                            ║
║                                    ▼                                            ║
║                    ┌──────────────────────────────┐                              ║
║                    │     FUSION LAYER              │                              ║
║                    │  Linear(6d → d) + GELU + LN   │                              ║
║                    └──────────────┬───────────────┘                              ║
║                                  │                                               ║
║                    ┌─────────────┴──────────────┐                                ║
║                    ▼                            ▼                                ║
║        ┌─────────────────────┐    ┌──────────────────────┐                      ║
║        │ ASYMMETRIC ENCODER  │    │ SEQ2CONTACT DECODER  │                      ║
║        │ (4 layers, 8 heads) │    │ (2 layers, cross-attn│                      ║
║        │ Visible bins only   │    │  pos queries → seq)  │                      ║
║        └──────────┬──────────┘    └──────────┬───────────┘                      ║
║                   ▼                          ▼                                   ║
║        ┌─────────────────────┐    ┌──────────────────────┐                      ║
║        │ DECODER             │    │ Pairwise Contact     │                      ║
║        │ (2 layers, 8 heads) │    │ Head (MLP→1)         │                      ║
║        │ All 64 positions    │    │ → seq2contact        │                      ║
║        └──────────┬──────────┘    │ (B, 64, 64)          │                      ║
║                   │               └──────────────────────┘                      ║
║         ┌────────┬┴────────┐                                                    ║
║         ▼        ▼         ▼                                                    ║
║  ┌───────────┐┌────────┐┌──────────────┐                                        ║
║  │LATENT     ││CONTACT ││ENHANCEMENT   │                                        ║
║  │BOTTLENECK ││HEAD    ││HEAD          │                                        ║
║  │Pool→μ,σ→z││Pairwise││Wavelet Recon │                                        ║
║  │(128→64)   ││MLP→W×W ││Low→High res  │                                        ║
║  └─────┬─────┘└────┬───┘└──────┬───────┘                                        ║
║        ▼           ▼           ▼                                                ║
║  ┌───────────┐┌────────┐┌──────────────┐                                        ║
║  │CLASSIFY   ││pred    ││enhanced      │                                        ║
║  │HEAD       ││contact ││(B, 64, 64)   │                                        ║
║  │MLP(64→4)  ││(B,64,64│└──────────────┘                                        ║
║  └───────────┘└────────┘                                                        ║
║                                                                                  ║
║  5 TASK OUTPUTS: pred_contact, enhanced, cell_logits, z/μ/σ, seq2contact        ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## Component-by-Component Breakdown

### 1. Continuous Value Embedding

```
Purpose: Convert a bin's contact profile (64 floats) into a dense embedding (128-dim)

  Input: row_i of contact matrix = [c_i0, c_i1, c_i2, ..., c_i63]
                                     64 continuous values

  ┌──────────────────────────────────────────────────────────┐
  │  [c_i0, c_i1, ..., c_i63]   (64-dim)                    │
  │           │                                               │
  │           ▼                                               │
  │     Linear(64 → 128)                                      │
  │           │                                               │
  │           ▼                                               │
  │        GELU activation                                    │
  │           │                                               │
  │           ▼                                               │
  │     Linear(128 → 128)                                     │
  │           │                                               │
  │           ▼                                               │
  │     bin_embedding  (128-dim)                              │
  └──────────────────────────────────────────────────────────┘

  Why MLP instead of lookup table?
  - Contact values are CONTINUOUS (0.0 to 1.0), not discrete IDs
  - An MLP can learn nonlinear transformations of the contact profile
  - Inspired by scFoundation (single-cell foundation model)

  Parameters: 64×128 + 128 + 128×128 + 128 = 24,832
```

### 2. Positional Embedding

```
Purpose: Tell the model WHERE each bin is in the window (position 0-63)

  ┌──────────────────────────────────────────────────────────┐
  │  nn.Embedding(64, 128)                                    │
  │                                                           │
  │  Position 0  → learned vector (128-dim)                   │
  │  Position 1  → learned vector (128-dim)                   │
  │  Position 2  → learned vector (128-dim)                   │
  │  ...                                                      │
  │  Position 63 → learned vector (128-dim)                   │
  │                                                           │
  │  Added to contact embedding: embed_i += pos_embed[i]      │
  └──────────────────────────────────────────────────────────┘

  Parameters: 64 × 128 = 8,192
```

### 3. Cell-Line Embedding

```
Purpose: Encode which cell line this sample comes from

  ┌──────────────────────────────────────────────────────────┐
  │  cell_id = 0 (K562)                                       │
  │      │                                                    │
  │      ▼                                                    │
  │  nn.Embedding(4, 32)  → 32-dim vector                    │
  │      │                                                    │
  │      ▼                                                    │
  │  nn.Linear(32, 128)   → 128-dim vector                   │
  │      │                                                    │
  │      ▼                                                    │
  │  Broadcast to all 64 bins (same cell embed for all bins)  │
  └──────────────────────────────────────────────────────────┘

  Cell line 0 (K562)    → [0.12, -0.34, 0.56, ...]  (128-dim)
  Cell line 1 (GM12878) → [0.78, 0.23, -0.45, ...]  (128-dim)
  Cell line 2 (IMR90)   → [-0.56, 0.89, 0.12, ...]  (128-dim)
  Cell line 3 (HMEC)    → [0.34, -0.67, 0.78, ...]  (128-dim)

  Parameters: 4×32 + 32×128 + 128 = 4,352
```

### 4. Learnable Wavelet Decomposition

```
Purpose: Extract multi-resolution features from the contact matrix
         Low-frequency = large-scale structure (compartments, TADs)
         High-frequency = fine details (loop peaks, boundaries)

  Input: contact matrix (B, 1, 64, 64) — treated as a 2D image

  ┌──────────────────────────────────────────────────────────────┐
  │                                                               │
  │  LOW-PASS FILTER (averaging):                                 │
  │  ┌─────────┐                                                  │
  │  │ 1/9 1/9 1/9 │                                              │
  │  │ 1/9 1/9 1/9 │  Conv2d(1→1, k=3, stride=2)                │
  │  │ 1/9 1/9 1/9 │  Output: (B, 1, 32, 32) — blurred/smooth   │
  │  └─────────┘                                                  │
  │                                                               │
  │  HIGH-PASS FILTERS (3 edge detectors):                        │
  │  ┌─────────┐  ┌─────────┐  ┌─────────┐                      │
  │  │-1 -1 -1 │  │-1  0  1 │  │ 1  0 -1 │                      │
  │  │ 0  0  0 │  │-1  0  1 │  │ 0  0  0 │                      │
  │  │ 1  1  1 │  │-1  0  1 │  │-1  0  1 │                      │
  │  └─────────┘  └─────────┘  └─────────┘                      │
  │  Horizontal    Vertical     Diagonal                          │
  │  edges         edges        edges                             │
  │  Conv2d(1→3, k=3, stride=2)                                  │
  │  Output: (B, 3, 32, 32) — edge/detail features               │
  │                                                               │
  │  Concatenate: (B, 4, 32, 32)                                  │
  │  Global average pool: (B, 4)                                  │
  │  Project: Linear(4→128) + GELU → (B, 128)                    │
  │  Broadcast to all 64 bins                                     │
  │                                                               │
  │  NOTE: Filters are INITIALIZED as Haar wavelets but are       │
  │  LEARNABLE — they adapt during training to capture the        │
  │  most useful frequency decomposition for Hi-C data.           │
  └──────────────────────────────────────────────────────────────┘

  Parameters: 1×1×3×3 + 1×3×3×3 + 4×128 + 128 = 666
```

### 5. Fusion Layer

```
Purpose: Combine all three input streams into a single token embedding

  For each bin i:
  ┌──────────────────────────────────────────────────────────┐
  │                                                           │
  │  contact_embed[i] + pos_embed[i]  →  (128-dim)          │
  │  cell_embed (broadcast)            →  (128-dim)          │
  │  wavelet_embed (broadcast)         →  (128-dim)          │
  │                                                           │
  │  Concatenate: (384-dim)                                   │
  │       │                                                   │
  │       ▼                                                   │
  │  Linear(384 → 128) + GELU + LayerNorm                    │
  │       │                                                   │
  │       ▼                                                   │
  │  fused_token[i]  (128-dim)                               │
  │                                                           │
  └──────────────────────────────────────────────────────────┘

  Parameters: 384×128 + 128 + LayerNorm(128) = 49,536
```

### 6. Asymmetric Encoder (The Key Innovation)

```
Purpose: Process ONLY the unmasked (visible) bins — like scFoundation

  Why asymmetric?
  ┌──────────────────────────────────────────────────────────────┐
  │ Standard BERT: processes ALL tokens (including [MASK])        │
  │ Our model:     processes ONLY visible tokens                  │
  │                                                               │
  │ Benefit: The encoder never sees corrupted/masked data.        │
  │ It builds a CLEAN representation from visible bins only.      │
  │ This is more efficient and produces better representations.   │
  └──────────────────────────────────────────────────────────────┘

  With 30% masking: 64 bins → ~45 visible bins enter the encoder

  ┌──────────────────────────────────────────────────────────────┐
  │  All 64 fused tokens:                                         │
  │  [t0, t1, t2, t3, t4, t5, t6, ..., t63]                     │
  │   ✓   ✓   ✗   ✓   ✗   ✓   ✓        ✓                       │
  │                                                               │
  │  Gather visible only:                                         │
  │  [t0, t1, t3, t5, t6, ..., t63]  (~45 tokens)               │
  │                                                               │
  │  4-layer Transformer Encoder:                                 │
  │  ┌─────────────────────────────────────────────┐             │
  │  │ Layer 1: MultiHeadAttn(8 heads) + FFN(512)  │             │
  │  │ Layer 2: MultiHeadAttn(8 heads) + FFN(512)  │             │
  │  │ Layer 3: MultiHeadAttn(8 heads) + FFN(512)  │             │
  │  │ Layer 4: MultiHeadAttn(8 heads) + FFN(512)  │             │
  │  └─────────────────────────────────────────────┘             │
  │                                                               │
  │  Output: ~45 encoded visible-bin embeddings (128-dim each)   │
  └──────────────────────────────────────────────────────────────┘

  Parameters per encoder layer:
    Self-attention: 4 × (128×128) = 65,536
    FFN: 128×512 + 512×128 = 131,072
    LayerNorms: 2 × 256 = 512
    Total per layer: ~197,120
    Total 4 layers: ~788,480
```

### 7. Decoder (Reconstruct All Positions)

```
Purpose: Reconstruct ALL 64 bin embeddings using encoder output + [MASK] tokens

  ┌──────────────────────────────────────────────────────────────┐
  │  Build decoder input (all 64 positions):                      │
  │                                                               │
  │  Position:  0    1    2    3    4    5    6   ...  63         │
  │  Source:   enc  enc  MASK enc  MASK enc  enc  ... enc        │
  │                  ▲    ▲                                       │
  │                  │    └── learnable [MASK] token + pos_embed  │
  │                  └────── encoder output for visible bin       │
  │                                                               │
  │  2-layer Transformer Decoder:                                 │
  │  ┌─────────────────────────────────────────────────────────┐ │
  │  │ Layer 1:                                                 │ │
  │  │   Self-attention (all 64 positions attend to each other) │ │
  │  │   Cross-attention (attend to encoder's ~45 outputs)      │ │
  │  │   FFN(512)                                               │ │
  │  │                                                          │ │
  │  │ Layer 2:                                                 │ │
  │  │   Self-attention + Cross-attention + FFN(512)            │ │
  │  └─────────────────────────────────────────────────────────┘ │
  │                                                               │
  │  Output: 64 decoded bin embeddings (128-dim each)            │
  │  + LayerNorm                                                  │
  └──────────────────────────────────────────────────────────────┘

  Parameters per decoder layer:
    Self-attention: 4 × (128×128) = 65,536
    Cross-attention: 4 × (128×128) = 65,536
    FFN: 128×512 + 512×128 = 131,072
    LayerNorms: 3 × 256 = 768
    Total per layer: ~262,912
    Total 2 layers: ~525,824
```

### 8. Latent Bottleneck (VAE-Style)

```
Purpose: Compress the full window into a single latent vector for clustering

  ┌──────────────────────────────────────────────────────────────┐
  │  64 decoded bin embeddings (B, 64, 128)                       │
  │       │                                                       │
  │       ▼                                                       │
  │  Mean pool over bins: (B, 128)                                │
  │       │                                                       │
  │       ├──────────────────┐                                    │
  │       ▼                  ▼                                    │
  │  Linear(128→64)    Linear(128→64)                             │
  │       │                  │                                    │
  │       ▼                  ▼                                    │
  │      μ (mean)        log σ² (log variance)                    │
  │       │                  │                                    │
  │       └────────┬─────────┘                                    │
  │                ▼                                              │
  │  Reparameterization trick:                                    │
  │    z = μ + ε × exp(0.5 × log σ²)                             │
  │    where ε ~ N(0, 1)                                          │
  │                │                                              │
  │                ▼                                              │
  │         z (64-dim latent vector)                              │
  │                                                               │
  │  At inference: z = μ (no sampling)                            │
  │                                                               │
  │  This z is used for:                                          │
  │    - Cell-type classification (z → classify_head → logits)    │
  │    - Clustering visualization (z → t-SNE → 2D plot)           │
  │    - KL divergence regularization (push toward N(0,1))        │
  └──────────────────────────────────────────────────────────────┘

  Parameters: 2 × (128×64 + 64) + 64×128 + 128 = 24,640
```

### 9a. Contact Reconstruction Head (MLM Task)

```
Purpose: Predict the full 64×64 contact matrix from bin embeddings

  ┌──────────────────────────────────────────────────────────────┐
  │  For every pair of bins (i, j):                               │
  │                                                               │
  │  z_i (128-dim)  ──┐                                          │
  │                    ├── concatenate → (256-dim)                │
  │  z_j (128-dim)  ──┘                                          │
  │                    │                                          │
  │                    ▼                                          │
  │              Linear(256 → 128) + GELU                        │
  │                    │                                          │
  │                    ▼                                          │
  │              Linear(128 → 1)                                  │
  │                    │                                          │
  │                    ▼                                          │
  │              contact(i, j) = scalar                           │
  │                                                               │
  │  Symmetrize: out = (out + out.T) / 2                         │
  │  Non-negative: out = softplus(out)                            │
  │                                                               │
  │  Output: (B, 64, 64) predicted contact matrix                │
  └──────────────────────────────────────────────────────────────┘

  Parameters: 256×128 + 128 + 128×1 + 1 = 33,025
```

### 9b. Enhancement Head (Wavelet Reconstruction)

```
Purpose: Reconstruct high-res contacts from low-res wavelet decomposition

  ┌──────────────────────────────────────────────────────────────┐
  │  Low-res contact (B, 1, 64, 64)                               │
  │       │                                                       │
  │       ▼                                                       │
  │  LearnableWaveletLayer                                        │
  │       │                                                       │
  │       ├── low_freq  (B, 1, 32, 32)                           │
  │       └── high_freq (B, 3, 32, 32)                           │
  │            │              │                                   │
  │            ▼              ▼                                   │
  │    Low Encoder       High Encoder                             │
  │    Conv(1→64)+GELU   Conv(3→64)+GELU                         │
  │    Conv(64→64)+GELU  Conv(64→64)+GELU                        │
  │            │              │                                   │
  │            └──────┬───────┘                                   │
  │                   ▼                                           │
  │            Concatenate (B, 128, 32, 32)                       │
  │                   │                                           │
  │                   ▼                                           │
  │            Fusion Conv(128→64, k=1) + GELU                   │
  │                   │                                           │
  │                   ▼                                           │
  │            ConvTranspose2d(64→32, k=4, stride=2) — upsample  │
  │                   │                                           │
  │                   ▼                                           │
  │            Conv(32→1, k=3) — final output                    │
  │                   │                                           │
  │                   ▼                                           │
  │            softplus + symmetrize                               │
  │                   │                                           │
  │                   ▼                                           │
  │            Enhanced contact (B, 64, 64)                       │
  └──────────────────────────────────────────────────────────────┘

  Parameters: ~115,000
```

### 9c. Cell-Type Classification Head

```
Purpose: Predict which cell line the sample belongs to

  ┌──────────────────────────────────────────────────────────────┐
  │  z (64-dim latent vector)                                     │
  │       │                                                       │
  │       ▼                                                       │
  │  Linear(64 → 64) + GELU                                      │
  │       │                                                       │
  │       ▼                                                       │
  │  Linear(64 → 4)                                               │
  │       │                                                       │
  │       ▼                                                       │
  │  cell_logits (4-dim) → softmax → probabilities               │
  │                                                               │
  │  [0.95, 0.02, 0.02, 0.01] → predicted: K562                 │
  └──────────────────────────────────────────────────────────────┘

  Parameters: 64×64 + 64 + 64×4 + 4 = 4,420
```

---

## Multi-Task Loss Function (5 losses)

```
Total Loss = w_mlm × L_mlm + w_enhance × L_enhance + w_classify × L_classify
           + w_latent × L_kl + w_seq2contact × L_s2c

  ┌──────────────────────────────────────────────────────────────────────┐
  │ Loss Component  │ Weight │ Formula                    │ Purpose     │
  ├─────────────────┼────────┼────────────────────────────┼─────────────┤
  │ L_mlm           │  3.0   │ MSE on masked positions    │ Reconstruct │
  │ L_enhance       │  0.5   │ MSE(enhanced, original)    │ Enhance res │
  │ L_classify      │  0.1   │ CrossEntropy(logits, id)   │ Cell type   │
  │ L_kl            │  0.05  │ KL(q(z|x) || N(0,1))      │ Regularize  │
  │ L_s2c           │  1.0   │ MSE(seq2contact, original) │ DNA → Hi-C  │
  └──────────────────────────────────────────────────────────────────────┘

  Key findings:
  - w_mlm=3.0 critical — lower values cause MLM Pearson to plateau at 0.3
  - w_seq2contact=1.0 needed for strong seq→contact learning
  - Cross-attention decoder for seq2contact improved r from 0.504 to 0.860
```

---

## Parameter Count Breakdown (2,468,652 total)

```
┌──────────────────────────────────────────────────────────────┐
│ Component                    │ Parameters  │ % of Total      │
├──────────────────────────────┼─────────────┼─────────────────┤
│ scFoundation Value Embedding │    24,832   │     1.0%        │
│ Positional Embedding         │     8,192   │     0.3%        │
│ Cell-Line Embedding + Proj   │     4,352   │     0.2%        │
│ Multi-Scale Wavelet (×3)     │     2,000   │     0.1%        │
│ DNA Sequence Encoder (CNN)   │   ~80,000   │     3.2%        │
│ Gene Annotation Encoder      │     1,200   │     0.0%        │
│ RDA Indicator Embedding      │       256   │     0.0%        │
│ Fusion Layer (6d → d)        │    98,560   │     4.0%        │
│ Encoder (4 layers)           │   788,480   │    31.9%        │
│ Decoder (2 layers)           │   525,824   │    21.3%        │
│ Seq2Contact Decoder (2 lay)  │   525,824   │    21.3%        │
│ Latent Bottleneck            │    24,640   │     1.0%        │
│ Contact Head (pairwise)      │    33,025   │     1.3%        │
│ Seq2Contact Head (pairwise)  │    33,025   │     1.3%        │
│ Enhancement Head (wavelet)   │   ~115,000  │     4.7%        │
│ Classification Head          │     4,420   │     0.2%        │
│ [MASK] token                 │       128   │     0.0%        │
│ LayerNorms, biases           │   ~18,000   │     0.7%        │
├──────────────────────────────┼─────────────┼─────────────────┤
│ TOTAL                        │ 2,468,652   │   100.0%        │
└──────────────────────────────┴─────────────┴─────────────────┘

The encoder + decoders dominate (~75%) — this is where the model
learns deep representations of genomic bin interactions and
sequence-to-structure mappings.
```
