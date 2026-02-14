# 01 — Tokenization: How Hi-C Contact Matrices Become Tokens

## Overview

This model does **NOT** tokenize DNA sequences or gene names into discrete tokens like
a text-based language model (GPT/BERT). Instead, it treats **genomic bins** as tokens
and **contact frequency rows** as continuous token embeddings.

Think of it this way:

```
Text LLM:    "The cat sat" → ["The", "cat", "sat"] → [token_382, token_91, token_455]
Hi-C Model:  chr22 matrix  → [bin_0, bin_1, ..., bin_63] → [contact_row_0, contact_row_1, ...]
```

Each "token" is a **25kb genomic region** (a bin), and its "meaning" is defined by
**how frequently it contacts every other bin** in 3D space.

---

## Step-by-Step Tokenization Pipeline

### Step 1: The Raw Data — What is a .mcool File?

The input is a `.mcool` (multi-resolution cooler) file containing Hi-C contact matrices
at multiple resolutions. Our file `01.mcool` contains:

```
01.mcool
├── resolutions/
│   ├── 1000      (1kb bins — very high res, huge matrices)
│   ├── 5000      (5kb bins)
│   ├── 10000     (10kb bins)
│   ├── 25000     (25kb bins — OUR DEFAULT)  ◄━━━ We use this
│   ├── 50000     (50kb bins)
│   └── 100000    (100kb bins — low res)
```

At 25kb resolution, chromosome 22 (~50Mb) has approximately **2,000 bins**.
The contact matrix is a **2000 × 2000 symmetric matrix** where entry (i,j) counts
how many times bin_i and bin_j were found in proximity during the Hi-C experiment.

```
Raw Contact Matrix for chr22 (conceptual):

         bin_0  bin_1  bin_2  bin_3  bin_4  ...  bin_1999
bin_0  [ 1523    892    234     45     12   ...      0   ]
bin_1  [  892   2341    987    321     89   ...      1   ]
bin_2  [  234    987   1876    654    234   ...      0   ]
bin_3  [   45    321    654   2102    876   ...      2   ]
bin_4  [   12     89    234    876   1945   ...      0   ]
  :         :      :      :      :      :   ...      :
bin_1999[   0      1      0      2      0   ...    987   ]

Key properties:
  - SYMMETRIC: entry(i,j) == entry(j,i)
  - DIAGONAL-DOMINANT: nearby bins contact more (distance decay)
  - SPARSE: distant bins rarely contact each other
  - BLOCK STRUCTURE: TADs (topologically associating domains) form squares
```

### Step 2: Bin Filtering — Remove Bad Bins

Not all bins are usable. We remove:
- **Centromere bins**: repetitive DNA, no meaningful contacts
- **NaN-weight bins**: unmappable regions (too repetitive for alignment)

```
Before filtering (chr22, 25kb):
  ┌─────────────────────────────────────────────────────────┐
  │ bin_0 bin_1 ... bin_500 ████████████ bin_700 ... bin_1999│
  │                         ^^^^^^^^^^^^                     │
  │                         CENTROMERE                        │
  │                         (removed)                         │
  └─────────────────────────────────────────────────────────┘

After filtering (compacted):
  ┌───────────────────────────────────────────────┐
  │ bin_0 bin_1 ... bin_500 bin_700 ... bin_1999   │
  │                                                │
  │ Total: ~1,248 valid bins (from ~2,000 original)│
  └───────────────────────────────────────────────┘

Code: utils.py → get_valid_bin_mask() → compact_matrix()
```

### Step 3: Windowing — Extract Fixed-Size Chunks

The full chromosome matrix is too large to process at once. We slide a
**64×64 window** along the diagonal with 50% overlap (stride=32):

```
Full chromosome contact matrix (1248 × 1248 after compaction):

  ┌──────────────────────────────────────────────────────────────┐
  │╔══════════╗                                                  │
  │║ Window 0 ║                                                  │
  │║ 64 × 64  ║                                                  │
  │╚══════════╝                                                  │
  │    ╔══════════╗                                              │
  │    ║ Window 1 ║  ← 50% overlap (stride=32)                  │
  │    ║ 64 × 64  ║                                              │
  │    ╚══════════╝                                              │
  │        ╔══════════╗                                          │
  │        ║ Window 2 ║                                          │
  │        ║ 64 × 64  ║                                          │
  │        ╚══════════╝                                          │
  │            ·                                                  │
  │              ·                                                │
  │                ·                                              │
  │                              ╔══════════╗                    │
  │                              ║Window 37 ║                    │
  │                              ║ 64 × 64  ║                    │
  │                              ╚══════════╝                    │
  └──────────────────────────────────────────────────────────────┘

  Each window = 64 bins × 25kb/bin = 1.6 Megabases of genome
  chr22 yields ~38 windows per cell line
  With 4 cell lines: 38 × 4 = ~152 windows total

  Code: data.py → extract_windows()
```

### Step 4: The Actual "Tokenization" — Bins as Tokens

**THIS IS THE KEY INSIGHT.** Each 64×64 window is treated like a "sentence" of 64 tokens.

```
One 64×64 contact window:

         bin_0  bin_1  bin_2  ...  bin_63
bin_0  [ 0.92   0.71   0.34  ...  0.01  ]  ← Token 0's "meaning" (contact profile)
bin_1  [ 0.71   0.88   0.67  ...  0.02  ]  ← Token 1's "meaning"
bin_2  [ 0.34   0.67   0.95  ...  0.03  ]  ← Token 2's "meaning"
  :       :      :      :    ...    :
bin_63 [ 0.01   0.02   0.03  ...  0.78  ]  ← Token 63's "meaning"

╔═══════════════════════════════════════════════════════════════╗
║  TOKEN = one genomic bin (25kb region)                        ║
║  TOKEN VALUE = its row in the contact matrix (64 floats)      ║
║  VOCABULARY = continuous (not discrete like text)             ║
║  SENTENCE = one 64-bin window (64 tokens)                     ║
╚═══════════════════════════════════════════════════════════════╝
```

### Step 5: Continuous Value Embedding

Unlike text models that look up discrete token IDs in an embedding table,
we project the **continuous 64-dimensional contact row** through an MLP:

```
Text BERT:
  token_id=382 → EmbeddingTable[382] → vector of size 128

Hi-C Foundation Model:
  contact_row=[0.92, 0.71, 0.34, ..., 0.01] → MLP(64→128→128) → vector of size 128

  ┌─────────────────────────────────────────────────────────────┐
  │  ContinuousValueEmbedding                                    │
  │                                                              │
  │  Input: contact_row (64 floats)                              │
  │    │                                                         │
  │    ▼                                                         │
  │  Linear(64 → 128) + GELU activation                         │
  │    │                                                         │
  │    ▼                                                         │
  │  Linear(128 → 128)                                           │
  │    │                                                         │
  │    ▼                                                         │
  │  Output: bin_embedding (128 floats)                          │
  │                                                              │
  │  Code: model.py → ContinuousValueEmbedding                  │
  └─────────────────────────────────────────────────────────────┘
```

### Step 6: Additional Token Metadata

Each token (bin) gets three additional pieces of information fused in:

```
For each bin i in the window:

  ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
  │ Contact Embedding│   │ Position Embed  │   │ Cell-Line Embed │
  │ MLP(row_i)       │ + │ PosEmbed[i]     │ + │ CellEmbed[cl_id]│
  │ (128-dim)        │   │ (128-dim)       │   │ (128-dim)       │
  └────────┬────────┘   └────────┬────────┘   └────────┬────────┘
           │                      │                      │
           └──────────┬───────────┘                      │
                      │                                  │
                      ▼                                  │
              ┌───────────────┐                          │
              │ contact + pos │                          │
              │  (128-dim)    │                          │
              └───────┬───────┘                          │
                      │                                  │
                      │    ┌─────────────────┐           │
                      │    │ Wavelet Features │           │
                      │    │ (128-dim global) │           │
                      │    └────────┬────────┘           │
                      │             │                    │
                      ▼             ▼                    ▼
              ┌─────────────────────────────────────────────┐
              │         FUSION LAYER                         │
              │  Linear(128×3 → 128) + GELU + LayerNorm     │
              │                                              │
              │  Output: fused_token_embedding (128-dim)     │
              └─────────────────────────────────────────────┘

  Code: model.py → HiCFoundationModel.forward() steps 1-4
```

---

## Comparison: Text LLM vs Hi-C Foundation Model Tokenization

```
┌──────────────────┬──────────────────────┬──────────────────────────┐
│ Concept           │ Text LLM (BERT)      │ Hi-C Foundation Model    │
├──────────────────┼──────────────────────┼──────────────────────────┤
│ Raw input         │ "The cat sat on mat" │ 1248×1248 contact matrix │
│ Token unit        │ Word/subword         │ 25kb genomic bin         │
│ Token value       │ Discrete ID (int)    │ Continuous row (64 float)│
│ Vocabulary size   │ 30,000 words         │ Infinite (continuous)    │
│ Sentence          │ ~512 tokens          │ 64 bins (1.6Mb window)   │
│ Embedding method  │ Lookup table         │ MLP projection           │
│ Position encoding │ Learned pos embed    │ Learned pos embed        │
│ Extra metadata    │ Segment ID           │ Cell-line ID + wavelet   │
│ Masking strategy  │ 15% tokens masked    │ 30% bins masked          │
│ Mask granularity  │ Replace token        │ Zero entire row+column   │
│ Output            │ Predict masked word  │ Predict contact values   │
└──────────────────┴──────────────────────┴──────────────────────────┘
```

---

## What About DNA Sequences and Genes?

**Current state**: The model does NOT use raw DNA sequences or gene annotations
as input. It works purely on **contact frequency patterns**.

**Why this still works**: Contact patterns encode the 3D genome structure, which
is a downstream consequence of DNA sequence + epigenetics + gene activity.
The model learns these patterns implicitly.

**Future extension** (not yet implemented):
```
DNA Sequence Input (planned):
  "ATCGATCG..." → k-mer tokenizer → [ATG, TGA, GAT, ...] → SeqEncoder → seq_embedding
  
Gene Annotation Input (planned):
  [gene_start, gene_end, strand, type] → GeneEncoder → gene_embedding

These would be additional modalities fused into the token embedding.
```

---

## Concrete Numbers for Our Training Run

```
Data file:        01.mcool (1.2 GB)
Resolution:       25,000 bp (25kb)
Window size:      64 bins = 1,600,000 bp = 1.6 Mb
Stride:           32 bins (50% overlap)
Cell lines:       4 (K562 original + 3 simulated)

chr22 (training):  ~38 windows × 4 cell lines = 152 windows
chr21 (training):  ~39 windows × 4 cell lines = 156 windows
Total training:    308 windows (308 "sentences" of 64 "tokens" each)

chr22 (validation): 152 windows

Each token = 64 continuous values (one row of the contact matrix)
Each token embedding = 128 dimensions (after MLP projection)
Total tokens per batch = 8 windows × 64 bins = 512 tokens
```
