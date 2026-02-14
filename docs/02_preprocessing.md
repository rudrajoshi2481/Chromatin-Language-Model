# 02 — Preprocessing: From Raw .mcool to Model-Ready Tensors

## The Complete Data Pipeline

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  01.mcool    │───▶│ Load & Filter │───▶│  Normalize   │───▶│  Window      │
│  (1.2 GB)    │    │  Chromosome   │    │  & Scale     │    │  Extraction  │
└─────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                  │
                   ┌──────────────┐    ┌──────────────┐           │
                   │  Multi-Cell  │◀───│  Cell-Line   │◀──────────┘
                   │  Dataset     │    │  Simulation  │
                   └──────┬───────┘    └──────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
   ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
   │ MLM Masking  │ │ Low-Res     │ │ Cell-Line   │
   │ (on-the-fly) │ │ Downsampling│ │ ID Labeling │
   └─────────────┘ └─────────────┘ └─────────────┘
          │               │               │
          ▼               ▼               ▼
   ┌─────────────────────────────────────────────┐
   │           Model-Ready Batch Tensor           │
   │  masked_contact:  (B, 64, 64)  float32      │
   │  original_contact:(B, 64, 64)  float32      │
   │  low_res_contact: (B, 64, 64)  float32      │
   │  mask_labels:     (B, 64)      float32      │
   │  cell_line_id:    (B,)         int64        │
   │  distance:        (B, 64, 64)  float32      │
   │  position:        (B, 3)       int64        │
   └─────────────────────────────────────────────┘
```

---

## Step 1: Loading from .mcool

The `.mcool` file is a multi-resolution HDF5 container managed by the `cooler` library.

```python
# Code: data.py → load_chromosome()
clr = cooler.Cooler("./utils/01.mcool::/resolutions/25000")
raw = clr.matrix(balance=False).fetch("chr22")   # → numpy array (2044 × 2044)
bins_df = clr.bins().fetch("chr22")               # → DataFrame with bin metadata
```

```
What cooler.matrix(balance=False).fetch("chr22") returns:

  A raw integer count matrix:
  ┌──────────────────────────────────────────────────────┐
  │         bin0    bin1    bin2    bin3   ...   bin2043  │
  │ bin0  [ 15234   8921    2341     451  ...       0  ] │
  │ bin1  [  8921  23412    9876    3210  ...       1  ] │
  │ bin2  [  2341   9876   18765    6543  ...       0  ] │
  │ bin3  [   451   3210    6543   21023  ...       2  ] │
  │  :        :       :       :       :   ...       :    │
  │ bin2043[   0      1       0       2   ...    9876  ] │
  └──────────────────────────────────────────────────────┘
  
  Shape: (2044, 2044) for chr22 at 25kb resolution
  dtype: int32 (raw ligation counts)
  
  What bins_df looks like:
  ┌────────┬───────────┬───────────┬─────────┐
  │ chrom  │   start   │    end    │ weight  │
  ├────────┼───────────┼───────────┼─────────┤
  │ chr22  │         0 │    25000  │  NaN    │  ← unmappable (will be removed)
  │ chr22  │    25000  │    50000  │  NaN    │  ← unmappable
  │ chr22  │    50000  │    75000  │  1.023  │  ← valid
  │ chr22  │    75000  │   100000  │  0.987  │  ← valid
  │  ...   │    ...    │    ...    │  ...    │
  │ chr22  │ 50775000  │ 50800000  │  0.945  │  ← valid
  └────────┴───────────┴───────────┴─────────┘
  
  balance=False means we get RAW counts (not ICE-normalized).
  We do our own normalization pipeline.
```

---

## Step 2: Bin Filtering (Centromere + NaN Removal)

```python
# Code: utils.py → get_valid_bin_mask()
valid_mask = get_valid_bin_mask(bins_df, cytoband_path)
mat = compact_matrix(raw, valid_mask)
```

```
Filtering process:

  Original bins for chr22 (2044 bins):
  ┌─────────────────────────────────────────────────────────────────┐
  │ NaN NaN ✓  ✓  ✓  ✓  ✓  ... ████████████████ ... ✓  ✓  ✓  NaN │
  │ ▲▲▲                        ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲                ▲▲▲│
  │ unmappable                  CENTROMERE                  unmappable│
  │ (weight=NaN)                (acen stain)               (weight=NaN)│
  └─────────────────────────────────────────────────────────────────┘

  Step 2a: Mark NaN-weight bins as invalid
    valid &= ~bins_df['weight'].isna()

  Step 2b: Mark centromere-overlapping bins as invalid
    Download cytoBand.txt.gz from UCSC
    Find rows where stain == 'acen' (acrocentric centromere)
    Mark any bin overlapping [cen_start, cen_end] as invalid

  Result: ~1,248 valid bins out of ~2,044 original

  Compaction: remove invalid rows AND columns from the matrix
  ┌───────────────────────────────────────┐
  │ 1248 × 1248 compact symmetric matrix  │
  │ (only valid genomic bins remain)       │
  └───────────────────────────────────────┘
```

---

## Step 3: Normalization Pipeline

Three sequential normalization steps convert raw counts to model-friendly [0, 1] values:

```python
# Code: data.py → load_chromosome()
mat = (mat + mat.T) / 2.0        # 3a. Symmetrize
mat = quantile_clip(mat, q=0.995) # 3b. Clip outliers
mat = log1p_normalize(mat)        # 3c. Log transform
mat, scale = scale_to_unit(mat)   # 3d. Scale to [0, 1]
```

```
Step 3a: Symmetrize
  ┌─────────────────────────────────────────────────────────┐
  │ mat = (mat + mat.T) / 2.0                                │
  │                                                          │
  │ Hi-C matrices should be symmetric (contact i↔j = j↔i)   │
  │ but numerical artifacts can break this. Force symmetry.  │
  └─────────────────────────────────────────────────────────┘

Step 3b: Quantile Clipping (q=0.995)
  ┌─────────────────────────────────────────────────────────┐
  │ Problem: A few entries have extreme values (PCR dupes,   │
  │ mapping artifacts). These dominate the scale.            │
  │                                                          │
  │ Before clipping:                                         │
  │   Values: [0, 0, 1, 3, 5, 12, 45, 89, 234, 99999]     │
  │                                              ▲▲▲▲▲       │
  │                                              outlier     │
  │                                                          │
  │ Find 99.5th percentile threshold (e.g., 500)            │
  │ Clip: values > 500 become 500                            │
  │                                                          │
  │ After clipping:                                          │
  │   Values: [0, 0, 1, 3, 5, 12, 45, 89, 234, 500]       │
  └─────────────────────────────────────────────────────────┘

Step 3c: Log1p Transform
  ┌─────────────────────────────────────────────────────────┐
  │ mat = log(1 + mat)                                       │
  │                                                          │
  │ Hi-C counts span many orders of magnitude.               │
  │ Log transform compresses the dynamic range:              │
  │                                                          │
  │   Raw:    [0,   1,    10,    100,    1000,   10000]     │
  │   Log1p:  [0, 0.69, 2.40,  4.62,   6.91,   9.21]      │
  │                                                          │
  │ This makes the distribution more Gaussian-like,          │
  │ which neural networks learn from much more easily.       │
  └─────────────────────────────────────────────────────────┘

Step 3d: Scale to [0, 1]
  ┌─────────────────────────────────────────────────────────┐
  │ mat = mat / mat.max()                                    │
  │                                                          │
  │ Divide by the maximum value so all entries are in [0,1]. │
  │ This is important because:                               │
  │   - The model uses softplus activation (outputs > 0)     │
  │   - MSE loss works better with bounded values            │
  │   - Different chromosomes have different count depths     │
  │                                                          │
  │ Final matrix: all values in [0.0, 1.0]                   │
  │   0.0 = no contact                                       │
  │   1.0 = maximum contact in this chromosome               │
  └─────────────────────────────────────────────────────────┘

Complete normalization example for one entry:
  Raw count:     15234
  After clip:    15234 (below threshold)
  After log1p:   log(1 + 15234) = 9.63
  After scale:   9.63 / 9.63 = 1.0 (if this was the max)
```

---

## Step 4: Window Extraction

```python
# Code: data.py → extract_windows()
wins, pos = extract_windows(mat, window_size=64, stride=32, ...)
```

```
Sliding window along the diagonal:

  Full 1248×1248 matrix:
  ┌────────────────────────────────────────────────────────────┐
  │▓▓▓▓▓▓▓▓░░░░░░░░                                          │
  │▓▓▓▓▓▓▓▓░░░░░░░░                                          │
  │▓▓▓▓▓▓▓▓░░░░░░░░                                          │
  │▓▓▓▓▓▓▓▓░░░░░░░░                                          │
  │░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░                                  │
  │░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░                                  │
  │░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░                                  │
  │░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░                                  │
  │        ░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░                          │
  │        ░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░                          │
  │                         ·                                  │
  │                           ·                                │
  │                             ·                              │
  │                                        ▓▓▓▓▓▓▓▓           │
  │                                        ▓▓▓▓▓▓▓▓           │
  └────────────────────────────────────────────────────────────┘

  ▓ = window center (64×64 block on diagonal)
  ░ = overlap region with adjacent window

  Window 0:  bins [0:64]    → 64×64 submatrix
  Window 1:  bins [32:96]   → 64×64 submatrix (50% overlap with Window 0)
  Window 2:  bins [64:128]  → 64×64 submatrix
  ...
  Window 37: bins [1184:1248] → 64×64 submatrix

  Quality filter: skip windows where < 5% of entries are nonzero
  (these are near-empty regions with no useful signal)

  Result: ~38 valid windows per cell line for chr22
```

---

## Step 5: Cell-Line Simulation

Since we only have ONE .mcool file (one cell line), we simulate additional
cell lines by systematically perturbing the contact matrix:

```python
# Code: utils.py → simulate_cell_line()
mat_cl1 = simulate_cell_line(base_mat, cell_id=1)
mat_cl2 = simulate_cell_line(base_mat, cell_id=2)
mat_cl3 = simulate_cell_line(base_mat, cell_id=3)
```

```
Cell-line simulation strategy:

  Cell Line 0 (K562):     Original data (unmodified)
  Cell Line 1 (GM12878):  Perturbation set 1
  Cell Line 2 (IMR90):    Perturbation set 2
  Cell Line 3 (HMEC):     Perturbation set 3

  Three types of perturbation per cell line:

  1. DISTANCE-DEPENDENT SCALING
     ┌─────────────────────────────────────────────────────┐
     │ Different cell types have different contact decay    │
     │ rates. Some cells have more long-range contacts.     │
     │                                                      │
     │ For each diagonal d=1..N:                            │
     │   scale = exp(-d / (N × decay_rate))                │
     │   decay_rate varies per cell_id (0.8 to 1.25)       │
     │   band_scale = random(0.7, 1.3)                     │
     │   diagonal_d *= band_scale × scale                  │
     │                                                      │
     │ Effect: Cell 1 has faster decay, Cell 3 has slower   │
     └─────────────────────────────────────────────────────┘

  2. TAD BLOCK PERTURBATION
     ┌─────────────────────────────────────────────────────┐
     │ TADs (topologically associating domains) differ      │
     │ between cell types. Some TADs are stronger/weaker.   │
     │                                                      │
     │ For each block of size N/(8+cell_id):               │
     │   block *= random(0.6, 1.4)                         │
     │                                                      │
     │ ┌──────┐                    ┌──────┐                │
     │ │██████│                    │▓▓▓▓▓▓│                │
     │ │██████│  ← strong TAD      │▓▓▓▓▓▓│ ← weakened    │
     │ │██████│                    │▓▓▓▓▓▓│                │
     │ └──────┘                    └──────┘                │
     │  Original                    Simulated              │
     └─────────────────────────────────────────────────────┘

  3. CELL-SPECIFIC NOISE
     ┌─────────────────────────────────────────────────────┐
     │ Add symmetric exponential noise:                     │
     │   noise ~ Exponential(0.02 × (cell_id + 1))        │
     │   noise = (noise + noise.T) / 2  (keep symmetric)  │
     │   mat += noise                                       │
     │                                                      │
     │ Higher cell_id = more noise (simulates lower         │
     │ sequencing quality or biological variability)        │
     └─────────────────────────────────────────────────────┘
```

---

## Step 6: Low-Resolution Pair Generation (for Enhancement Task)

For each high-res window, we create a matching low-res version by downsampling:

```python
# Code: data.py → make_low_res()
low_res = make_low_res(windows, ratio=16)
```

```
Downsampling process (simulates low sequencing depth):

  High-res window (original):
  ┌──────────────────────────────────┐
  │ 0.92  0.71  0.34  0.12  0.05    │  Rich detail, smooth gradients
  │ 0.71  0.88  0.67  0.45  0.23    │  TAD boundaries clearly visible
  │ 0.34  0.67  0.95  0.78  0.56    │
  │ 0.12  0.45  0.78  0.91  0.67    │
  │ 0.05  0.23  0.56  0.67  0.82    │
  └──────────────────────────────────┘

  Step 1: Convert back to approximate counts
    counts = expm1(window × 10)

  Step 2: Binomial downsampling (keep each contact with prob 1/16)
    for each count c: new_count ~ Binomial(c, p=1/16)

  Step 3: Re-normalize (log1p + scale)

  Low-res window (downsampled):
  ┌──────────────────────────────────┐
  │ 0.85  0.52  0.00  0.00  0.00    │  Noisy, many zeros
  │ 0.52  0.79  0.41  0.00  0.00    │  Lost fine structure
  │ 0.00  0.41  0.88  0.63  0.00    │  TAD boundaries blurred
  │ 0.00  0.00  0.63  0.76  0.48    │
  │ 0.00  0.00  0.00  0.48  0.71    │
  └──────────────────────────────────┘

  The enhancement task: learn to go from LOW-RES → HIGH-RES
  This is like super-resolution for Hi-C contact maps.
```

---

## Step 7: BERT-Style Masking (On-the-Fly)

Applied dynamically during training (each epoch sees different masks):

```python
# Code: data.py → HiCFoundationDataset.__getitem__()
```

```
Masking strategy (30% of bins masked):

  Original 64×64 window:
  ┌────────────────────────────────────────────┐
  │ row_0:  [0.92, 0.71, 0.34, 0.12, ...]     │
  │ row_1:  [0.71, 0.88, 0.67, 0.45, ...]     │
  │ row_2:  [0.34, 0.67, 0.95, 0.78, ...]     │  ← SELECTED FOR MASKING
  │ row_3:  [0.12, 0.45, 0.78, 0.91, ...]     │
  │ row_4:  [0.05, 0.23, 0.56, 0.67, ...]     │  ← SELECTED FOR MASKING
  │ ...                                         │
  └────────────────────────────────────────────┘

  Step 1: Randomly select 30% of bins (19 out of 64)
  Step 2: For each selected bin, apply one of three strategies:

  ┌─────────────────────────────────────────────────────────┐
  │ Strategy          │ Probability │ Action                 │
  ├───────────────────┼─────────────┼────────────────────────┤
  │ ZERO OUT          │    80%      │ Set row AND column     │
  │                   │             │ to all zeros           │
  │                   │             │                        │
  │ RANDOM REPLACE    │    10%      │ Fill row AND column    │
  │                   │             │ with random [0, 0.5]   │
  │                   │             │                        │
  │ KEEP ORIGINAL     │    10%      │ Leave unchanged        │
  │                   │             │ (model must still      │
  │                   │             │  predict it)           │
  └─────────────────────────────────────────────────────────┘

  Why zero BOTH row AND column?
  ┌──────────────────────────────────────────────────────────┐
  │ Because the contact matrix is symmetric!                  │
  │ If bin 2 is masked, we must hide ALL information about    │
  │ bin 2's contacts — both its row (who it contacts) and     │
  │ its column (who contacts it).                             │
  │                                                           │
  │       bin0  bin1  bin2  bin3  bin4                        │
  │ bin0 [0.92  0.71  0.00  0.12  0.05]                     │
  │ bin1 [0.71  0.88  0.00  0.45  0.23]                     │
  │ bin2 [0.00  0.00  0.00  0.00  0.00]  ← entire row zero  │
  │ bin3 [0.12  0.45  0.00  0.91  0.67]     ▲                │
  │ bin4 [0.05  0.23  0.00  0.67  0.82]     │                │
  │                    ▲                     │                │
  │                    └─── entire column zero                │
  └──────────────────────────────────────────────────────────┘

  The model's job: predict the ORIGINAL values at masked positions.
  This is exactly like BERT predicting [MASK] tokens, but for
  continuous contact values instead of discrete words.
```

---

## Step 8: Distance Matrix Generation

Each window gets a genomic distance matrix encoding how far apart bins are:

```python
# Code: utils.py → distance_matrix()
dist = distance_matrix(64)  # → 64×64 float matrix
```

```
Distance matrix for a 64-bin window:

       bin0  bin1  bin2  bin3  ...  bin63
bin0 [  0     1     2     3   ...   63  ]
bin1 [  1     0     1     2   ...   62  ]
bin2 [  2     1     0     1   ...   61  ]
bin3 [  3     2     1     0   ...   60  ]
 :      :     :     :     :   ...    :
bin63[ 63    62    61    60   ...    0  ]

dist[i][j] = |i - j|

This encodes the GENOMIC DISTANCE between bins.
Nearby bins (small distance) tend to have high contact frequency.
This is the "distance decay" pattern fundamental to Hi-C data.

The model uses this via DistanceEncoding (learned embedding per distance).
```

---

## Step 9: Final Batch Assembly

The DataLoader collates individual samples into batches:

```
One training batch (batch_size=8):

  ┌─────────────────────────────────────────────────────────────┐
  │ masked_contact:   (8, 64, 64)  ← 8 windows, masked input   │
  │ original_contact: (8, 64, 64)  ← 8 windows, ground truth   │
  │ low_res_contact:  (8, 64, 64)  ← 8 windows, downsampled    │
  │ mask_labels:      (8, 64)      ← which bins are masked      │
  │ cell_line_id:     (8,)         ← [0, 2, 1, 3, 0, 1, 2, 3] │
  │ distance:         (8, 64, 64)  ← genomic distance matrices  │
  │ position:         (8, 3)       ← [chrom_idx, start, end]    │
  └─────────────────────────────────────────────────────────────┘

  Memory per batch:
    8 × 64 × 64 × 4 bytes × 3 matrices = 393 KB (contact data)
    8 × 64 × 4 bytes = 2 KB (mask labels)
    Total: ~400 KB per batch (very lightweight)

  Training set: 308 windows / 8 per batch = 38 batches per epoch
  Validation:   152 windows / 8 per batch = 19 batches per epoch
```

---

## Complete Pipeline Timing (Measured)

```
┌──────────────────────────────────────────────────────────────┐
│ Step                              │ Time        │ Output     │
├───────────────────────────────────┼─────────────┼────────────┤
│ Load chr22 from .mcool            │ ~2 sec      │ 2044×2044  │
│ Filter + compact bins             │ ~0.1 sec    │ 1248×1248  │
│ Normalize (clip+log+scale)        │ ~0.1 sec    │ 1248×1248  │
│ Extract windows (stride=32)       │ ~0.1 sec    │ 38 windows │
│ Simulate 3 extra cell lines       │ ~3 sec      │ ×4 = 152  │
│ Generate low-res pairs            │ ~1 sec      │ 152 pairs  │
│ Total for chr22 (4 cell lines)    │ ~6 sec      │ 152 windows│
│ Total for chr22+chr21 (training)  │ ~12 sec     │ 308 windows│
└──────────────────────────────────────────────────────────────┘
```
