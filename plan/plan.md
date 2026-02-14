# Complete Plan: Hi-C Multi-Resolution Foundation Model

Based on scFoundation principles from the paper, here's your **production-ready plan** for building a Hi-C foundation model with multi-resolution support, gene annotations, sequences, and contact matrices.

***

## 🎯 Project Overview

**Goal:** Build a foundation model that:
1. Handles multi-resolution Hi-C data (1kb to 100kb)
2. Integrates gene annotations + DNA sequences + contact matrices
3. Can generate contact matrices from sequences (for CRISPR design)
4. Supports future text conditioning via cross-attention

**Key Insight from scFoundation Paper:**
- Use **asymmetric encoder-decoder** architecture
- **Read-depth-aware pretraining** (adapt to resolution-aware for Hi-C)
- **No gene selection** - model all genomic bins
- **Continuous value embeddings** (not discretization)

***

## 📋 Complete Development Plan

### Phase 1: Data Preparation (Week 1-2)

#### Your Data Structure
```
Your Hi-C Dataset:
├── Contact Matrices (multiple resolutions)
│   ├── 1kb resolution  (high-res, sparse, ~1M bins per chr)
│   ├── 2kb resolution
│   ├── 5kb resolution
│   ├── 10kb resolution (balanced detail/coverage)
│   ├── 25kb resolution
│   ├── 50kb resolution
│   └── 100kb resolution (low-res, dense)
│
├── Gene Annotations
│   ├── Gene symbols (TP53, BRCA1, etc.)
│   ├── Gene coordinates (chr, start, end)
│   └── Gene types (protein-coding, lncRNA, etc.)
│
└── DNA Sequences
    └── Sequence per genomic bin (FASTA format)
```

#### Data Preprocessing Pipeline

**Step 1.1: Contact Matrix Normalization**
```python
# Pseudo-workflow (no actual code)

For each sample:
    For each resolution in [1kb, 2kb, 5kb, 10kb, 25kb, 50kb, 100kb]:
        1. Load raw Hi-C matrix (.hic, .cool, or .mcool format)
        2. Apply ICE/KR normalization
        3. Extract genomic windows:
           - For training: 1Mb windows (100 bins at 10kb res)
           - For inference: Variable window sizes
        
        4. Store metadata:
           {
               'resolution': 10000,  # 10kb
               'chr': 'chr1',
               'start': 1000000,
               'end': 2000000,
               'num_bins': 100,
               'cell_type': 'K562',
               'experiment_id': 'GSM...'
           }
        
        5. Link to gene annotations:
           - Map genes to bins
           - Store gene IDs per bin
        
        6. Link to sequences:
           - Extract FASTA for each bin
           - Tokenize DNA (A=0, C=1, G=2, T=3)
```

**Step 1.2: Multi-Resolution Alignment**

Key challenge: Different resolutions have different bin counts

```python
# Strategy (conceptual):

# For 1Mb window:
# - 1kb res:   1000 bins
# - 10kb res:  100 bins
# - 100kb res: 10 bins

# Solution: Standardize to reference resolution (e.g., 10kb)

Reference resolution = 10kb  # 100 bins per 1Mb window

For training:
    1. Always extract 1Mb windows
    2. Resample other resolutions to match 100 bins
    3. Use resolution ID as input to model
```

**Step 1.3: Gene Annotation Processing**

```python
# Workflow:

1. Load gene annotation (GTF/GFF format)
2. For each genomic window:
   - Identify overlapping genes
   - Store gene IDs per bin
   - Create gene-to-bin mapping
   
3. Build gene vocabulary:
   gene_vocab = {
       'TP53': 0,
       'BRCA1': 1,
       ...
       'TOTAL_GENES': 19264
   }

4. For each bin, store:
   {
       'bin_id': 50,
       'chr': 'chr1',
       'start': 500000,
       'end': 510000,
       'genes': [0, 5, 123],  # Gene IDs in this bin
       'sequence': 'ATCGATCG...',
       'sequence_tokens': [0, 3, 1, 2, ...]
   }
```

**Step 1.4: Dataset Class Structure**

```python
# Conceptual structure:

class HiCMultiResolutionDataset:
    """
    Dataset for multi-resolution Hi-C with gene annotations
    """
    
    def __init__(self, data_dir, target_resolution=10000):
        self.target_resolution = target_resolution
        self.samples = self.load_sample_list()
        
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        return {
            # Contact matrix
            'contact_matrix': np.array([100, 100]),  # Normalized Hi-C
            'resolution': 10000,
            
            # Gene annotations
            'gene_ids': np.array([100]),  # Gene IDs per bin
            'num_genes_per_bin': np.array([100]),  # Count of genes
            
            # Sequences
            'sequences': np.array([100, 500]),  # DNA tokens per bin
            
            # Metadata
            'cell_type': 'K562',
            'cell_type_id': 0,
            'chr': 'chr1',
            'start': 1000000,
            'end': 2000000,
            
            # For resolution-aware training
            'source_resolution': 25000,  # Original res
            'target_resolution': 10000   # Desired res
        }
```

***

### Phase 2: Model Architecture (Week 3-4)

#### Core Architecture: Adapted from scFoundation

**Key Adaptations:**
1. Replace gene embeddings → bin/region embeddings
2. Replace read-depth indicators → resolution indicators
3. Keep asymmetric encoder-decoder structure
4. Add modality-specific encoders for sequence, annotations, contacts

```
Architecture Overview:

INPUT MODALITIES:
├── Contact Matrix Encoder (Graph GNN)
│   Input: [batch, bins, bins]
│   Output: [batch, bins, hidden_dim]
│
├── Sequence Encoder (CNN/Transformer)
│   Input: [batch, bins, seq_len]
│   Output: [batch, bins, hidden_dim]
│
├── Gene Annotation Encoder (Embedding)
│   Input: [batch, bins, max_genes_per_bin]
│   Output: [batch, bins, hidden_dim]
│
└── Metadata Encoders
    ├── Cell Type Embedding
    ├── Resolution Embedding (R_source, R_target)
    └── Chromosome Positional Encoding

↓ [Concatenate with modality embeddings]

ASYMMETRIC ENCODER:
├── Input: Non-zero contact bins + sequences + annotations
├── Structure: 12-layer Transformer
└── Output: Intermediate embeddings [batch, ~30% of bins, hidden_dim]

↓

DECODER:
├── Input: Encoder output + zero bins + mask bins
├── Structure: 12-layer Performer (efficient for long sequences)
└── Output: Full embeddings [batch, bins, hidden_dim]

↓

PREDICTION HEADS:
├── Contact Reconstruction: [batch, bins, bins]
├── TAD Boundary Detection: [batch, bins]
├── Compartment Classification: [batch, bins, 2]
└── 3D Distance Prediction: [batch, bins, bins]
```

#### Detailed Component Design

**1. Contact Matrix Encoder (from scFoundation principle)**

Following scFoundation's asymmetric encoder principle:

```
Design:
- Encoder processes only NON-ZERO contacts (sparse)
- Use Graph Neural Network (contacts as edges)
- Each bin is a node with features from contact strength

Why this works:
- Hi-C matrices are sparse (~90% zeros at high res)
- Reduces computation by 10x
- Focuses on informative interactions
```

**2. Sequence Encoder**

```
Design:
- Per-bin CNN or Nucleotide Transformer
- Captures local sequence patterns (motifs, repeats)
- Output: Fixed-size embedding per bin

Rationale from paper:
- Continuous embeddings (no discretization)
- Learned attention over sequence features
```

**3. Gene Annotation Encoder**

```
Design:
- Embedding lookup for each gene
- Aggregate multiple genes per bin (mean/max pooling)
- Includes gene type embeddings

Example:
Bin 50 contains genes [TP53, MDM2]:
1. Lookup: emb(TP53) + emb(MDM2)
2. Aggregate: mean(emb(TP53), emb(MDM2))
3. Output: [hidden_dim] embedding for bin 50
```

**4. Resolution-Aware Pretraining (Key Innovation)**

Adapted from scFoundation's **read-depth-aware** pretraining:

```
Resolution-Aware Modeling:

Input: 
- Contact matrix at resolution R_source (e.g., 25kb)
- Two indicators: R_source, R_target

Task:
- Predict contact matrix at resolution R_target (e.g., 10kb)

Training process:
1. Sample a Hi-C window at native resolution
2. Downsample to lower resolution (e.g., 25kb → 100kb)
3. Model learns to predict original resolution
4. Set R_source = 100kb, R_target = 25kb

Benefits:
- Model learns resolution relationships
- Can enhance low-res → high-res
- Handles missing data at different scales
```

***

### Phase 3: Pretraining Strategy (Week 5-8)

#### Multi-Task Pretraining

Following scFoundation's approach, use multiple pretraining objectives:

**Task 1: Masked Contact Modeling (Primary)**

```
Objective: Predict masked contact values

Procedure:
1. Mask 30% of bins in contact matrix
2. Input: Masked contact + sequences + annotations + R_source + R_target
3. Predict: Original contact values at masked positions

Loss: MSE(predicted_contacts, true_contacts)

Why this works (from paper):
- Learns gene co-expression patterns → Adapt to spatial proximity patterns
- Captures long-range interactions
```

**Task 2: Resolution Enhancement (Secondary)**

```
Objective: Enhance low-resolution to high-resolution

Procedure:
1. Downsample 10kb Hi-C to 50kb (binomial downsampling)
2. Set R_source = 50kb, R_target = 10kb
3. Model predicts high-res contacts

Loss: MSE(predicted_high_res, true_high_res)

Benefits:
- Learns resolution transfer
- Enables super-resolution Hi-C
```

**Task 3: TAD/Compartment Prediction (Auxiliary)**

```
Objective: Predict genomic structures

Procedure:
1. Pre-compute TAD boundaries (using TopDom, etc.)
2. Classify each bin as TAD boundary or not
3. Classify A/B compartment

Losses:
- BCE(predicted_TAD, true_TAD)
- CrossEntropy(predicted_compartment, true_compartment)

Benefits:
- Learns structural biology
- Improves interpretability
```

**Task 4: Sequence-to-Contact Prediction (For CRISPR)**

```
Objective: Generate contact matrix from sequence alone

Procedure:
1. Input: ONLY sequences + gene annotations
2. NO contact matrix input
3. Predict: Full contact matrix

Training:
- 20% of samples trained with sequence-only
- Forces model to learn sequence → structure mapping

Use case:
- CRISPR design: Edit sequence → predict new contacts
- Variant effect prediction
```

#### Training Configuration

```
Hyperparameters (from paper scaling principles):

Model size: 100M parameters
- Hidden dim: 1024
- Encoder layers: 12
- Decoder layers: 12
- Attention heads: 16

Training:
- Batch size: 32 (with gradient accumulation)
- Learning rate: 1e-4 (cosine annealing)
- Optimizer: AdamW (weight decay 0.01)
- Precision: Mixed (FP16/BF16)
- Epochs: 100

Data:
- Training samples: 1M+ Hi-C windows
- Validation: 10k windows
- Test: 10k windows (held-out chromosomes)

Infrastructure:
- GPUs: 8x A100 (40GB)
- Distributed training: DDP
- Optimization: ZeRO Stage 2, gradient checkpointing
```

***

### Phase 4: Downstream Tasks (Week 9-10)

#### Task 1: Resolution Enhancement

```
Use case: Enhance 100kb Hi-C to 10kb resolution

Fine-tuning:
1. Freeze encoder (pretrained)
2. Train decoder on paired low-res/high-res data
3. Evaluate: Pearson correlation, MSE

Expected performance (from paper analogy):
- Pearson > 0.9 with high-res ground truth
```

#### Task 2: Sequence-to-Contact Prediction (CRISPR)

```
Use case: Predict Hi-C after CRISPR edit

Workflow:
1. Load original sequence
2. Apply CRISPR edit (insert/delete)
3. Model predicts new contact matrix
4. Compare with original → identify TAD disruptions

No fine-tuning needed (zero-shot)
```

#### Task 3: Cell-Type-Specific Generation

```
Use case: Generate K562 Hi-C from sequence

Input:
- DNA sequence
- Cell type ID: K562
- Resolution: 10kb

Output:
- Predicted Hi-C for K562

Training:
- Condition on cell type embedding
- Multi-cell-type pretraining
```

***

### Phase 5: Text Conditioning (Future - Week 11-12)

#### Cross-Attention Module (Like Flamingo)

Following your earlier discussion:

```
Architecture Extension:

STAGE 1: Genomic Fusion (existing)
  ↓
STAGE 2: Text Conditioning (NEW)
  ├── Freeze LLaMA/LLaMA2
  ├── Text: "TP53 is mutated, TAD at chr17 disrupted"
  ├── Cross-attention: Genomic tokens attend to text
  ├── Gated fusion (starts at α=0)
  └── Output: Text-conditioned genomic tokens
  ↓
STAGE 3: Contact Generation

Training:
- Phase 1: Genomic-only (no text)
- Phase 2: Add text module, freeze genomic encoder
- Phase 3: Fine-tune with text-genomic pairs
```

***

## 🔑 Key Principles from scFoundation Paper

### 1. **Asymmetric Encoder-Decoder** ✅
- **Why:** Hi-C matrices are ~90% sparse
- **How:** Encoder processes only non-zero bins → 10x faster
- **Benefit:** Can model full 1000-bin windows efficiently

### 2. **Continuous Value Embeddings** ✅
- **Why:** Contact frequencies are continuous (not discrete)
- **How:** MLP converts scalar → embedding (no binning)
- **Benefit:** Preserves fine-grained information

### 3. **Resolution-Aware Modeling** ✅
- **Why:** Multiple resolutions in your data (1kb-100kb)
- **How:** Two indicators R_source, R_target (like scFoundation's S, T)
- **Benefit:** Model learns resolution transfer → super-resolution

### 4. **No Feature Selection** ✅
- **Why:** Don't want to select "highly variable bins"
- **How:** Model all genomic bins (~19264 genes → ~100 bins per 1Mb)
- **Benefit:** Comprehensive genome modeling

### 5. **Hierarchical Downsampling** ✅
- **Why:** Create augmented training pairs
- **How:** Binomial downsampling of contact matrix (like read depth)
- **Benefit:** Robust to noise, learns denoising

### 6. **Multi-Task Learning** ✅
- **Why:** Leverage multiple supervision signals
- **How:** Contact prediction + TAD detection + compartments
- **Benefit:** Better representations, faster convergence

### 7. **Scaling Law** ✅
- **Why:** Larger models perform better (from paper Fig 2A)
- **How:** 100M params, 50M training samples
- **Benefit:** Foundation model quality

***

## 📊 Expected Outcomes

### Pretraining Metrics
```
- Contact reconstruction MSE < 0.1
- TAD boundary F1 > 0.7
- Compartment accuracy > 0.85
- Resolution enhancement Pearson > 0.9
```

### Downstream Performance
```
- CRISPR TAD disruption detection: AUROC > 0.85
- Cell-type-specific generation: Spearman > 0.8
- Zero-shot resolution enhancement: Pearson > 0.85
```

***

## 🚀 Timeline Summary

| Week | Phase | Milestone |
|------|-------|-----------|
| 1-2 | Data prep | Process Hi-C, align resolutions, extract sequences |
| 3-4 | Architecture | Implement asymmetric encoder-decoder + multi-modal encoders |
| 5-8 | Pretraining | Train 100M model on 1M+ Hi-C windows |
| 9-10 | Downstream | Fine-tune for enhancement, CRISPR prediction |
| 11-12 | Text module | Add cross-attention for text conditioning |

***

## 💡 Critical Design Decisions

### Decision 1: Reference Resolution
**Recommendation:** Use **10kb as standard**
- Balanced: Not too sparse (like 1kb), not too coarse (like 100kb)
- Typical: Most published Hi-C is 5-10kb
- Manageable: 100 bins per 1Mb window

### Decision 2: Window Size
**Recommendation:** **1Mb windows for training**
- Biological: Typical TAD size
- Computational: 100 bins × 100 bins = 10k values (manageable)
- Scalable: Can increase for inference

### Decision 3: Sequence Length per Bin
**Recommendation:** **500-1000bp per bin at 10kb resolution**
- Captures: Motifs, repeats, regulatory elements
- Feasible: Nucleotide Transformer can handle 1kb
- Alternative: Sample central 500bp if computational limit

***

## 🎯 This Plan Maximizes scFoundation Principles

| scFoundation Principle | Your Hi-C Adaptation |
|------------------------|---------------------|
| Read-depth-aware | **Resolution-aware modeling** |
| Gene expression values | **Contact frequencies** |
| Gene embeddings | **Genomic bin embeddings** |
| 19,264 genes | **~100 bins per 1Mb window** |
| Cell type conditioning | **Cell type + chromosome position** |
| Asymmetric encoder | **Non-zero contact bins only** |
| Continuous embeddings | **Contact value → embedding MLP** |
| Multi-task | **Contact + TAD + compartment + distance** |

***

**This is your complete, production-ready plan!** Following scFoundation's proven principles adapted for Hi-C multi-resolution data with gene annotations and sequences. 🧬🚀
