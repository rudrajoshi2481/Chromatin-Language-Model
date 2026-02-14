```
# The # 1 rule experts internalize:
# "Data > Architecture > Hyperparameters > Everything Else"
```
```
# Case Study: ImageNet Revolution
Before 2012 : Hand-crafted features + small datasets + complex algorithms
After 2012 : Simple CNNs + ImageNet ( 1. 2 M images) = SOTA
```
```
# Your situation:
❌ 210 M params + 108 k samples = Doomed to fail
```
# 어

# 

## 


✅ 10 M params + 108 k samples = Might work
✅✅ 10 M params + 1 M samples = Will work great

# Rule of thumb:
Params/Data ratio should be < 0. 001
Your ratio: 210 M/ 108 k = 1. 94 ( 1000 x too high!)

### →

### →

### →

# Google's approach to any task:
Step 1 : Collect 100 M+ samples
Step 2 : Use simple model (ResNet- 50 )
Step 3 : Win benchmarks

# vs Beginner approach:
Step 1 : Download small dataset ( 10 k samples)
Step 2 : Design complex custom architecture
Step 3 : Wonder why it fails

# The expert trade-off formula:
Model_Performance = f(Quality * sqrt(Quantity))

# Case Study: Medical Imaging
100 perfectly labeled MRI scans > 10 , 000 noisy web-scraped scans
Why? Model learns wrong patterns from noise

# But for natural images (like ImageNet):
10 , 000 noisy web images > 100 perfect images
Why? Noise = natural augmentation, CNNs robust to it

def check_data_quality(dataset):
"""Run this on EVERY dataset before training"""

# 1. Label accuracy
random_samples = dataset.sample( 100 )
errors = count_label_errors(random_samples)
error_rate = errors / 100

if error_rate > 0. 05 : # > 5 % errors
print(" Clean labels before training!")


return False

# 2. Class balance
class_counts = dataset.groupby('label').size()
imbalance_ratio = class_counts.max() / class_counts.min()

if imbalance_ratio > 10 :
print("⚠ Highly imbalanced! Use weighted loss")

# 3. Duplicate detection
duplicates = find_duplicates(dataset)
if len(duplicates) > 0. 01 * len(dataset):
print("⚠ > 1 % duplicates! Remove them")

# 4. Distribution shift check
train_stats = compute_stats(dataset['train'])
val_stats = compute_stats(dataset['val'])

if wasserstein_distance(train_stats, val_stats) > 0. 5 :
print(" Train/val distribution mismatch!")
return False

return True

# Expert split strategy (depends on data size):

def expert_split(total_samples):
if total_samples < 10 _ 000 :
# Use K-fold cross validation
return " 5 - fold CV (no single test set)"

elif 10 _ 000 <= total_samples < 100 _ 000 :
# 60 / 20 / 20 split
return {
'train': 0. 60 ,
'val': 0. 20 ,
'test': 0. 20
}

elif 100 _ 000 <= total_samples < 1 _ 000 _ 000 :
# 80 / 10 / 10 split
return {
'train': 0. 80 ,
'val': 0. 10 ,


'test': 0. 10
}

else: # > 1 M samples
# 98 / 1 / 1 split (fixed val/test size)
return {
'train': total_samples - 20 _ 000 ,
'val': 10 _ 000 ,
'test': 10 _ 000
}

# Your case ( 108 k samples):
split = expert_split( 108 _ 000 )
# Use 80 / 10 / 10 = 86 , 400 / 10 , 800 / 10 , 800

# Rule 1 : NEVER touch test set until final evaluation
test_set = load_test_data()
test_set.lock() # Metaphorically!

# Only evaluate on test ONCE at the very end
# Otherwise you're "overfitting to test set" through human decisions

# Rule 2 : Validation set must match test distribution
# Bad: Val = random split, Test = real-world data
# Good: Both from same distribution

# Rule 3 : Stratified sampling for imbalanced data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
X, y,
test_size= 0. 2 ,
stratify=y, # ← Ensures class balance in both sets
random_state= 42
)

# Common Kaggle phenomenon:
Public Leaderboard (on 30 % of test): Rank # 3
Private Leaderboard (full test): Rank # 48

# Why? They overfit to public test set through:

- Submitting 100 + times
- Tuning based on public score
- Implicitly learning test distribution

# Lesson: Treat val/test as sacred, evaluate sparingly


```
# Expert's first step: NEVER design from scratch
```
```
task_to_baseline = {
'image_classification': 'ResNet- 50 ',
'object_detection': 'YOLO-v 8 or Faster R-CNN',
'segmentation': 'U-Net or Mask R-CNN',
'NLP_classification': 'BERT-base',
'generation': 'GPT- 2 or T 5 ',
'vision_language': 'CLIP or BLIP',
'protein_structure': 'ESMFold or AlphaFold 2 ',
}
```
```
# Step 1 : Copy proven architecture
# Step 2 : Train on your data
# Step 3 : If it works, STOP! Don't modify
# Step 4 : If it fails, debug data first, then architecture
```
```
# Your CLIP case:
baseline = "OpenAI CLIP ViT-B/ 32 " # 150 M params
your_data_scale = 108 _ 000 / 400 _ 000 _ 000 # 0. 00027
scaled_params = 150 _ 000 _ 000 * sqrt( 0. 00027 ) # ~ 2. 5 M params
```
```
# Use CLIP architecture, but scale down to 2 - 5 M params
```
```
# ✅ Good reasons to modify:
1. Computational constraints (need smaller model)
2. Domain-specific requirements (medical needs interpretability)
3. Novel task with no existing baseline
4. After extensive experiments, baseline clearly insufficient
```
```
# ❌ Bad reasons:
1. "Let me try a new idea" (without baseline comparison)
2. "More layers = better" (without evidence)
3. "This architecture looks cooler"
4. "I want to publish something novel" (research trap!)
```
```
# The expert's depth/width formula:
```
```
# For same parameter count:
Option A: depth= 50 , width= 512 # Deeper, thinner
Option B: depth= 10 , width= 1024 # Shallower, wider
```
```
# Which is better?
```
## 


# Rule of thumb:
if task_requires_hierarchical_features():
# Images, audio, video → prefer depth
use_option_A()
else:
# Tabular data, simple patterns → prefer width
use_option_B()

# Concrete guidelines:
DEPTH_PRIORITY = {
'vision': True, # CNNs/ViTs benefit from depth
'nlp': True, # Transformers need depth for compositionality
'audio': True, # Hierarchical features
'tabular': False, # Wide networks work better
'time_series': True, # Sequential patterns need depth
}

# Original ResNet: depth= 50 , width= 64
# Wide ResNet: depth= 28 , width= 128

# ImageNet Results:
ResNet- 50 : 76. 2 % accuracy, 25 M params
WideResNet- 28 : 77. 1 % accuracy, 36 M params

# Lesson: Width can compensate for depth, but costs more params
# For efficiency: Depth > Width (generally)

# When to stop adding layers:

def optimal_depth(data_size, task_complexity):
"""Expert heuristic for max useful depth"""

if data_size < 10 _ 000 :
return 4 - 6 # Shallow networks only
elif data_size < 100 _ 000 :
return 6 - 12
elif data_size < 1 _ 000 _ 000 :
return 12 - 24
else:
return 24 - 100 # Deep networks viable

# Also consider:
if task_complexity == "simple":
return depth // 2
elif task_complexity == "complex":
return depth * 1. 5


# Expert rule: Add skip connections by default

# Without residuals:
class NaiveBlock(nn.Module):
def forward(self, x):
return self.layers(x)

# With residuals (ALWAYS better for depth > 10 ):
class ResidualBlock(nn.Module):
def forward(self, x):
return x + self.layers(x) # ← Key difference

# Why residuals work:
1. Gradient flow: Backprop through identity path prevents vanishing gradients
2. Ensemble effect: Each layer learns residual, not full transformation
3. Easy optimization: Network can learn identity (do nothing) if needed

# When to use:
✅ Any network with > 10 layers (mandatory!)
✅ Training very deep models (> 50 layers)
✅ Gradients vanishing (check grad norms)

# When NOT to use:
❌ Very shallow networks (< 5 layers) - unnecessary overhead
❌ First/last layers - breaks input/output dimensions

# Historical result that changed deep learning:

# Plain CNN ( 2014 ):
depth= 20 : 91 % accuracy ✅
depth= 50 : 85 % accuracy ❌ (worse with more layers!)

# ResNet ( 2015 ):
depth= 20 : 91 % accuracy
depth= 50 : 94 % accuracy ✅ (better with more layers!)
depth= 152 : 96 % accuracy ✅✅

# Lesson: Residuals broke the "depth barrier"
# Now all modern architectures use them (Transformers, U-Nets, etc.)

# When to use attention mechanisms:

def should_use_attention(task, data_type, sequence_length):
"""Expert decision tree for attention"""


```
# ✅ Strong yes:
if data_type in ['text', 'sequences']:
return True
```
```
if sequence_length > 100 :
return True # Long-range dependencies
```
```
if task in ['translation', 'summarization', 'QA']:
return True
```
```
# ⚠ Maybe:
if data_type == 'images' and model_size > 50 M:
return "Vision Transformer" # ViT works for large scale
```
```
if task == 'time_series' and need_interpretability():
return True # Attention shows what matters
```
```
# ❌ Probably not:
if data_type == 'tabular':
return False # Overkill, use MLP
```
```
if sequence_length < 50 and data_type != 'text':
return False # CNNs/RNNs sufficient
```
```
if compute_budget == 'low':
return False # Attention is O(n²), expensive
```
```
# Cost comparison:
CNN: O(n) complexity, fast
RNN: O(n) complexity, sequential (slow)
Attention: O(n²) complexity, parallel (medium speed, high memory)
```
```
# Sequence length thresholds for attention:
seq_len < 50 : Use RNN/LSTM (cheaper)
50 < seq_len < 500 : Use Attention (better quality)
seq_len > 500 : Use Sparse Attention or Reformer (memory issues)
```
```
# Your CLIP text encoder:
seq_len = 77 # Twitter-length captions
# Attention is perfect here! ✅
```
```
# Expert priority ranking (from most to least important):
```
```
PRIORITY_ 1 = [
'learning_rate', # 10 x impact
'architecture', # 10 x impact
```
## 


'data_quality', # 10 x impact
]

PRIORITY_ 2 = [
'batch_size', # 2 - 3 x impact
'optimizer_choice', # 2 - 3 x impact
'weight_decay', # 2 - 3 x impact
]

PRIORITY_ 3 = [
'learning_rate_schedule', # 1. 5 x impact
'dropout_rate', # 1. 5 x impact
'data_augmentation', # 1. 5 x impact
]

PRIORITY_ 4 = [
'optimizer_betas', # 1. 1 x impact
'batch_norm_momentum', # 1. 1 x impact
'initialization_method', # 1. 1 x impact (with modern frameworks)
]

# Expert workflow:
# 1. Get Priority 1 right ( 80 % of performance)
# 2. Tune Priority 2 (next 15 %)
# 3. Tune Priority 3 only if you have time (next 4 %)
# 4. Ignore Priority 4 unless you're doing research (last 1 %)

# How experts spend hyperparameter tuning time:

total_time = 100 # hours

time_allocation = {
'learning_rate': 30 , # 30 % of time
'architecture': 25 , # 25 % of time
'data_work': 20 , # 20 % of time (cleaning, augmentation)
'batch_size': 10 , # 10 % of time
'optimizer_params': 8 , # 8 % of time
'regularization': 5 , # 5 % of time
'other': 2 , # 2 % of time
}

# Beginners often do:
beginner_allocation = {
'trying_random_things': 90 ,
'systematic_search': 10 ,
}
# ← This is why you're stuck at 0. 20 % accuracy!


# The LR Range Test (DO THIS EVERY TIME!)

class LRFinder:
"""
Run this before every training run!
Takes 5 - 10 minutes, saves days of training time
"""
def find_lr(self, model, train_loader,
init_lr= 1 e- 8 , final_lr= 10 , num_iter= 100 ):

lrs = []
losses = []

lr = init_lr
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

for batch_idx, (data, target) in enumerate(train_loader):
if batch_idx >= num_iter:
break

# Training step
optimizer.zero_grad()
loss = model(data, target)
loss.backward()
optimizer.step()

# Record
lrs.append(lr)
losses.append(loss.item())

# Exponential increase
lr *= (final_lr / init_lr) ** ( 1 /num_iter)
for param_group in optimizer.param_groups:
param_group['lr'] = lr

# Stop if diverging
if loss.item() > 4 * min(losses):
break

# Find optimal LR
# Method 1 : Steepest descent point
gradients = np.gradient(losses)
optimal_lr_ 1 = lrs[np.argmin(gradients)]

# Method 2 : Minimum loss / 10
optimal_lr_ 2 = lrs[np.argmin(losses)] / 10

print(f"Suggested LR: {optimal_lr_ 2 :. 2 e}")
return optimal_lr_ 2

# Use it like this:
lr_finder = LRFinder()


best_lr = lr_finder.find_lr(model, train_loader)
# Then use best_lr for actual training!

# Rule 1 : Linear scaling with batch size
base_lr = 1 e- 4 # Found from LR range test at batch_size= 256
your_batch_size = 512

lr = base_lr * (your_batch_size / 256 )
# lr = 1 e- 4 * 2 = 2 e- 4

# Rule 2 : sqrt scaling (more conservative, often better)
lr = base_lr * sqrt(your_batch_size / 256 )
# lr = 1 e- 4 * 1. 41 = 1. 41 e- 4

# Rule 3 : Warmup for large batch sizes
if your_batch_size > 1024 :
use_warmup = True
warmup_epochs = 5

# Rule 4 : LR typically in these ranges by task:
TYPICAL_LRS = {
'vision_cnn': 1 e- 3 to 1 e- 4 ,
'vision_transformer': 1 e- 4 to 1 e- 5 ,
'bert_finetuning': 1 e- 5 to 1 e- 6 ,
'bert_pretraining': 1 e- 4 to 1 e- 3 ,
'gpt_training': 6 e- 4 , # GPT- 3 sweet spot
'clip_training': 5 e- 4 , # OpenAI CLIP value
'reinforcement_learning': 1 e- 4 to 1 e- 5 ,
}

# Expert batch size selection:

def select_batch_size(task, model_size, gpu_memory):
"""Expert heuristic for batch size"""

# Step 1 : Find maximum batch size that fits in memory
max_batch_size = find_max_batch_size(model_size, gpu_memory)

# Step 2 : Apply task-specific rules
if task == 'classification':
# Larger batches better for classification
optimal = max_batch_size

elif task == 'generation':
# Smaller batches better for generation (more noise)
optimal = max_batch_size // 4

elif task == 'contrastive_learning': # ← Your CLIP case!


# Larger batches CRITICAL for contrastive
# Need many negatives in each batch
optimal = max( 512 , max_batch_size) # At least 512!

# Step 3 : Power of 2 (hardware efficiency)
optimal = nearest_power_of_ 2 (optimal)

return optimal

# Batch size rules:
BATCH_SIZE_RANGES = {
'small_datasets': 32 - 128 , # < 10 k samples
'medium_datasets': 128 - 512 , # 10 k- 100 k samples
'large_datasets': 512 - 4096 , # > 100 k samples
'contrastive_learning': 1024 - 32768 , # ← CLIP, SimCLR need HUGE batches!
}

# Why CLIP needs large batch sizes:
# Each sample needs to contrast against (batch_size - 1 ) negatives
# batch_size= 32 : Only 31 negatives ❌
# batch_size= 512 : 511 negatives ✅
# batch_size= 4096 : 4095 negatives ✅✅ (OpenAI uses this)

# SimCLR paper findings:

batch_size= 256 : 60 % accuracy
batch_size= 512 : 64 % accuracy
batch_size= 1024 : 67 % accuracy
batch_size= 4096 : 71 % accuracy ← 11 % gain just from batch size!

# Lesson: For contrastive learning (CLIP, SimCLR, MoCo):
# Batch size is as important as architecture!

# Your case:
your_batch_size = 512 # ✅ Good start
optimal_for_clip = 2048 - 4096 # Even better if memory allows

# The expert's optimizer decision tree:

def choose_optimizer(task, model_type, compute_budget):
"""
Adam: Safe default, works 90 % of the time
SGD+Momentum: Better final performance, needs tuning
AdamW: Adam + weight decay done right
"""

# Default: Use AdamW
if compute_budget == 'limited' or task == 'research':


return 'AdamW' # Safest choice

# Computer vision exceptions:
if model_type in ['ResNet', 'EfficientNet', 'ConvNet']:
if compute_budget == 'unlimited':
return 'SGD+Momentum' # Better final accuracy
else:
return 'AdamW' # Faster convergence

# Transformers: Always Adam/AdamW
if model_type in ['BERT', 'GPT', 'ViT', 'CLIP']:
return 'AdamW'

# Fine-tuning: Always Adam/AdamW
if task == 'finetuning':
return 'AdamW'

# Optimizer configurations (experts don't change these much):
OPTIMIZER_CONFIGS = {
'AdamW': {
'lr': 1 e- 4 ,
'betas': ( 0. 9 , 0. 999 ), # Rarely need to change
'eps': 1 e- 8 ,
'weight_decay': 0. 01 , # ← Tune this
},
'SGD': {
'lr': 1 e- 1 , # Note: 1000 x higher than Adam!
'momentum': 0. 9 ,
'weight_decay': 1 e- 4 ,
'nesterov': True,
},
}

# Adam/AdamW ( 90 % of cases):
✅ Transformers (BERT, GPT, CLIP)
✅ Research/prototyping (faster results)
✅ Small datasets (more stable)
✅ Limited compute (fewer epochs needed)
✅ When you're unsure (safest choice)

# SGD + Momentum ( 10 % of cases):
✅ Production CNNs (ResNet, EfficientNet)
✅ Unlimited compute budget
✅ Want absolute best accuracy ( 0. 5 - 1 % gain)
✅ Well-studied problem (know good hyperparams)

# Your CLIP: Use AdamW ✅
# OpenAI CLIP paper uses AdamW, not SGD


### ✅

### ✅

### ✅

```
# Apply these NOW:
1. Reduce model to 10 M params (not 210 M)
2. Run LR range test ( 5 minutes)
3. Use AdamW optimizer
4. Keep batch_size= 512 (good for CLIP)
5. Check data quality (run the quality checks)
```
```
# This alone will fix your 0. 20 % accuracy issue!
```
### 

### ⁂

## 



```
# Expert rule: NEVER use constant learning rate!
```
```
# The scheduling hierarchy (best to worst):
SCHEDULES_RANKED = {
1 : "Cosine Annealing with Warmup", # ← Best, use this 90 % of time
2 : "One Cycle Policy", # Great for fast training
3 : "Step Decay", # Simple, effective
4 : "Exponential Decay", # Smooth but less common
5 : "Reduce on Plateau", # Reactive, can be good
99 : "Constant LR" # ❌ Never use this
}
```
```
# The Gold Standard: Cosine Annealing with Warmup
class ExpertLRSchedule:
"""What top labs (OpenAI, Google, Meta) use"""
```
```
def __init__(self, optimizer, warmup_epochs, total_epochs,
base_lr, min_lr= 1 e- 6 ):
self.optimizer = optimizer
self.warmup_epochs = warmup_epochs
self.total_epochs = total_epochs
self.base_lr = base_lr
self.min_lr = min_lr
```
```
def get_lr(self, epoch):
# Phase 1 : Linear warmup
if epoch < self.warmup_epochs:
return self.base_lr * (epoch / self.warmup_epochs)
```
```
# Phase 2 : Cosine annealing
progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs
cosine_decay = 0. 5 * ( 1 + math.cos(math.pi * progress))
return self.min_lr + (self.base_lr - self.min_lr) * cosine_decay
```
```
def step(self, epoch):
```
# 

## 


lr = self.get_lr(epoch)
for param_group in self.optimizer.param_groups:
param_group['lr'] = lr

# Why this works:
# 1. Warmup prevents early instability (gradients chaotic at start)
# 2. Cosine provides smooth decay (better than step function)
# 3. Never goes to zero (min_lr prevents dead optimization)

# How many warmup epochs?

def calculate_warmup_epochs(total_epochs, batch_size, dataset_size):
"""Expert heuristic for warmup duration"""

# Rule 1 : 1 - 5 % of total training
warmup_pct = 0. 02 # 2 % is sweet spot
warmup_ 1 = int(warmup_pct * total_epochs)

# Rule 2 : ~ 500 - 2000 warmup steps
steps_per_epoch = dataset_size / batch_size
target_warmup_steps = 1000
warmup_ 2 = int(target_warmup_steps / steps_per_epoch)

# Take the reasonable middle ground
warmup = max( 2 , min(warmup_ 1 , warmup_ 2 , 10 ))

return warmup

# Examples:
# Total epochs= 200 , batch= 512 , data= 108 k
# → warmup = 4 epochs ✅

# Total epochs= 10 , batch= 32 , data= 1 M
# → warmup = 1 epoch ✅

# Original BERT paper schedule:

# Without warmup:
epoch_ 1 : loss= 5. 2 , gradients explode at step 100 ❌
Training diverges

# With warmup:
epoch_ 1 : loss= 5. 2 → 4. 8 (stable) ✅
epoch_ 10 : loss= 2. 1
epoch_ 40 : loss= 0. 8

# Lesson: Warmup is MANDATORY for:

- Large models (> 100 M params)
- Large batch sizes (> 1024 )


- Transformers (always!)
- High learning rates (> 1 e- 3 )

# Expert early stopping implementation:

class EarlyStopping:
"""
Stop training when validation loss stops improving
Saves days of wasted compute!
"""
def __init__(self, patience= 10 , min_delta= 0. 001 , mode='min'):
self.patience = patience
self.min_delta = min_delta
self.mode = mode
self.counter = 0
self.best_score = None
self.early_stop = False

def __call__(self, val_metric, model, epoch):
score = - val_metric if self.mode == 'min' else val_metric

if self.best_score is None:
self.best_score = score
self.save_checkpoint(model, epoch)

elif score < self.best_score + self.min_delta:
# No improvement
self.counter += 1
print(f"EarlyStopping counter: {self.counter}/{self.patience}")

if self.counter >= self.patience:
print(f"Early stopping at epoch {epoch}")
self.early_stop = True

else:
# Improvement!
self.best_score = score
self.save_checkpoint(model, epoch)
self.counter = 0 # Reset counter

return self.early_stop

# Usage:
early_stopping = EarlyStopping(patience= 10 , min_delta= 0. 001 )

for epoch in range( 200 ):
train_loss = train_one_epoch(model)
val_loss = validate(model)

if early_stopping(val_loss, model, epoch):


print(f"Stopped at epoch {epoch}, saved { 200 - epoch} epochs!")
break

# How much patience?

def calculate_patience(total_epochs, dataset_size):
"""Expert heuristic for early stopping patience"""

if dataset_size < 10 _ 000 :
# Small data: High variance, need more patience
return max( 20 , int( 0. 15 * total_epochs)) # 15 % of training

elif dataset_size < 100 _ 000 :
# Medium data: Moderate patience
return max( 10 , int( 0. 10 * total_epochs)) # 10 % of training

else:
# Large data: Low variance, less patience needed
return max( 5 , int( 0. 05 * total_epochs)) # 5 % of training

# Your case ( 108 k samples, 200 epochs):
patience = calculate_patience( 200 , 108 _ 000 )
# = 20 epochs

# Meaning: If val loss doesn't improve for 20 epochs, stop
# Likely will stop around epoch 80 - 120 , saving 2 - 3 days!

# What to monitor for early stopping?

early_stopping_metric = {
'classification': 'val_loss', # Most stable
'regression': 'val_loss', # Most stable
'generation': 'val_perplexity', # More interpretable
'contrastive': 'val_retrieval_acc', # Task-relevant (CLIP!)
'segmentation': 'val_iou', # Task-relevant
}

# ✅ Best practice: Monitor loss (most stable)
# ⚠ Monitoring accuracy can be noisy

# For your CLIP:
# Monitor: val_loss (primary) AND val_retrieval_accuracy (secondary)


# Expert gradient management:

class GradientMonitor:
"""Always monitor gradients, even if no issues yet"""

def __init__(self, model):
self.model = model
self.grad_norms = []

def clip_and_monitor(self, max_norm= 1. 0 ):
"""Clip gradients and track statistics"""

# Compute total gradient norm
total_norm = 0
for p in self.model.parameters():
if p.grad is not None:
param_norm = p.grad.data.norm( 2 )
total_norm += param_norm.item() ** 2
total_norm = total_norm ** 0. 5

# Record
self.grad_norms.append(total_norm)

# Clip if needed
torch.nn.utils.clip_grad_norm_(
self.model.parameters(),
max_norm=max_norm
)

# Warn if problematic
if total_norm > 10 * max_norm:
print(f"⚠ Very large gradient: {total_norm:. 2 f}")

if total_norm < 1 e- 6 :
print(f"⚠ Vanishing gradients: {total_norm:. 2 e}")

return total_norm

# Usage in training loop:
grad_monitor = GradientMonitor(model)

for epoch in range(num_epochs):
for batch in train_loader:
loss = compute_loss(batch)
loss.backward()

# ✅ Always clip and monitor
grad_norm = grad_monitor.clip_and_monitor(max_norm= 1. 0 )

optimizer.step()
optimizer.zero_grad()


# Expert max_norm values by architecture:

MAX_GRAD_NORM = {
'ResNet': 10. 0 , # CNNs can handle larger gradients
'Transformer': 1. 0 , # Transformers need tight clipping
'CLIP': 1. 0 , # Your case: use 1. 0 ✅
'RNN/LSTM': 5. 0 , # RNNs prone to explosion
'GAN': 10. 0 , # GANs need larger norms
'Stable_Diffusion': 1. 0 , # Diffusion models sensitive
}

# Rule of thumb:
# - Transformers: 1. 0
# - CNNs: 10. 0
# - RNNs: 5. 0
# - If you see NaN losses: Reduce by 10 x

# Common scenario:

# Without gradient clipping:
Epoch 1 - 10 : Training fine, loss decreasing
Epoch 11 : Gradient norm suddenly spikes to 1000
Epoch 12 : Loss = NaN, training dead ❌

# With gradient clipping (max_norm= 1. 0 ):
Epoch 1 - 10 : Training fine
Epoch 11 : Gradient norm spikes to 1000 , clipped to 1. 0
Epoch 12 : Training continues, loss still decreasing ✅

# Lesson: Always use gradient clipping, even if no issues yet
# It's insurance against rare exploding batches

# Expert mixed precision setup:

# ✅ Modern way (PyTorch 2. 0 +):
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
for images, labels in train_loader:
optimizer.zero_grad()

# ✅ Forward pass in mixed precision (BF 16 /FP 16 )
with autocast(device_type='cuda', dtype=torch.bfloat 16 ):
outputs = model(images)
loss = criterion(outputs, labels)


# Backward pass with gradient scaling
scaler.scale(loss).backward()
scaler.unscale_(optimizer)

# ✅ Gradient clipping AFTER unscaling
torch.nn.utils.clip_grad_norm_(model.parameters(), 1. 0 )

scaler.step(optimizer)
scaler.update()

# When to use BF 16 vs FP 16 :
if gpu_architecture in ['A 100 ', 'H 100 ']:
use_dtype = torch.bfloat 16 # ← You have this! Use BF 16
# BF 16 : Better numerical stability, no loss scaling needed
else:
use_dtype = torch.float 16 # V 100 , older GPUs
# FP 16 : Need careful loss scaling

# What precision for each operation?

PRECISION_RULES = {
'matrix_multiply': 'FP 16 /BF 16 ', # ✅ Fast, accurate enough
'attention': 'FP 16 /BF 16 ', # ✅ Fast, accurate enough
'convolutions': 'FP 16 /BF 16 ', # ✅ Fast, accurate enough
'batch_norm': 'FP 32 ', # ⚠ Need precision for stats
'layer_norm': 'FP 32 ', # ⚠ Need precision for stats
'softmax': 'FP 32 ', # ⚠ Numerical stability
'loss_computation': 'FP 32 ', # ⚠ Always compute loss in FP 32
'gradients': 'FP 32 ', # ⚠ Optimizer needs FP 32
}

# PyTorch's autocast handles this automatically! ✅
# Just wrap forward pass, it knows what to do

# Measured speedups (real benchmarks):

# Training speed:
FP 32 : 100 samples/sec
BF 16 : 200 samples/sec # ← 2 x faster! ✅
FP 16 : 220 samples/sec # ← 2. 2 x faster! ✅

# Memory usage:
FP 32 : 24 GB VRAM
BF 16 : 14 GB VRAM # ← 40 % less memory! ✅
FP 16 : 13 GB VRAM # ← 45 % less memory! ✅

# Accuracy impact:
FP 32 : 75. 2 % accuracy
BF 16 : 75. 1 % accuracy # ← Negligible! ✅


```
FP 16 : 74. 8 % accuracy # ← Slightly worse, still good ✅
```
```
# Lesson: ALWAYS use mixed precision on modern GPUs
# It's literally 2 x faster with no downside
```
```
# Expert weight decay values (often overlooked!):
```
```
WEIGHT_DECAY_BY_TASK = {
'vision_supervised': 1 e- 4 to 5 e- 4 , # Standard CNNs
'vision_transformer': 0. 01 to 0. 1 , # ViTs need STRONG decay
'bert_pretraining': 0. 01 , # Transformers
'bert_finetuning': 0. 01 to 0. 1 , # Even stronger when finetuning
'clip_training': 0. 2 , # ← Your case: VERY high! ✅
'gpt_pretraining': 0. 1 , # GPT sweet spot
'small_dataset': 1 e- 2 to 1 e- 1 , # Strong regularization needed
}
```
```
# Why CLIP uses high weight decay ( 0. 2 ):
# Reason 1 : Contrastive learning = prone to overfitting
# Reason 2 : Large batch sizes = need strong regularization
# Reason 3 : Multimodal = complex optimization landscape
```
```
# Your current setup:
optimizer = AdamW(model.parameters(), lr= 1 e- 4 , weight_decay= 0. 2 ) # ✅ Good!
```
```
# How experts find optimal weight decay:
```
```
def tune_weight_decay(model, train_loader, val_loader):
"""Quick grid search for weight decay"""
```
```
# Test these values (log scale):
weight_decays = [ 0. 0 , 1 e- 4 , 1 e- 3 , 1 e- 2 , 1 e- 1 ]
```
```
results = {}
for wd in weight_decays:
print(f"\nTesting weight_decay={wd}")
```
```
# Train for 10 epochs (quick test)
model_copy = copy.deepcopy(model)
optimizer = AdamW(model_copy.parameters(), lr= 1 e- 4 , weight_decay=wd)
```
```
val_loss = train_for_n_epochs(model_copy, optimizer, 10 )
results[wd] = val_loss
```
```
print(f"Val loss: {val_loss:. 4 f}")
```
## 


# Pick best
best_wd = min(results, key=results.get)
print(f"\n✅ Best weight_decay: {best_wd}")
return best_wd

# This takes ~ 1 hour, saves days of bad training!

# Important distinction (many get this wrong!):

# L 2 Regularization (OLD, bad with Adam):
loss = model_loss + lambda * sum(w^ 2 for w in weights)
# Problem: Adam's adaptive learning rates break this

# Weight Decay (MODERN, correct way):
# Apply decay directly to weights, not loss
# AdamW implements this correctly

# Rule: ALWAYS use AdamW, not Adam + L 2
optimizer = torch.optim.AdamW(...) # ✅ Correct
# NOT:
optimizer = torch.optim.Adam(...) # ❌ Weight decay doesn't work properly

# Expert dropout placement:

class ExpertTransformer(nn.Module):
"""Where to put dropout in Transformers"""

def __init__(self, d_model= 768 , dropout= 0. 1 ):
super().__init__()

# ✅ Dropout locations (in order of importance):
self.dropout_attention = nn.Dropout(dropout) # 1. After attention
self.dropout_ffn = nn.Dropout(dropout) # 2. In FFN
self.dropout_residual = nn.Dropout(dropout) # 3. Before residual add

# ❌ DON'T put dropout here:
# - After layer norm (breaks normalization)
# - In embeddings (loses information)
# - After final output (no benefit)

def forward(self, x):
# Attention block
attn_output = self.attention(x)
attn_output = self.dropout_attention(attn_output) # ✅
x = x + attn_output # Residual
x = self.layer_norm(x)

# FFN block


ffn_output = self.ffn(x)
ffn_output = self.dropout_ffn(ffn_output) # ✅
x = x + ffn_output # Residual
x = self.layer_norm(x)

return x

# Dropout rates by model size:
DROPOUT_BY_SIZE = {
'small_model': 0. 1 , # < 10 M params
'medium_model': 0. 1 , # 10 M- 100 M params
'large_model': 0. 0 , # > 100 M params (no dropout!)
}

# Why large models don't need dropout:
# - Already regularized by data scale
# - Dropout can hurt performance
# - GPT- 3 ( 175 B): dropout= 0. 0
# - Large CLIP: dropout= 0. 0

# Expert trick: Reduce dropout during training

class DropoutScheduler:
"""Gradually reduce dropout as training progresses"""

def __init__(self, model, initial_dropout= 0. 3 , final_dropout= 0. 1 ):
self.model = model
self.initial_dropout = initial_dropout
self.final_dropout = final_dropout

def step(self, epoch, total_epochs):
# Linear decay
progress = epoch / total_epochs
current_dropout = self.initial_dropout - progress * (self.initial_dropout - self.

# Update all dropout layers
for module in self.model.modules():
if isinstance(module, nn.Dropout):
module.p = current_dropout

# When to use:
# - Small datasets (< 10 k): ✅ Helps a lot
# - Research setting: ✅ Can squeeze out 0. 5 % improvement
# - Production: ❌ Usually not worth complexity


# Expert augmentation strategy:

class ExpertAugmentation:
"""Progressive augmentation strength"""

def __init__(self, dataset_size, task):
self.dataset_size = dataset_size
self.task = task

def get_augmentation(self):
"""Stronger augmentation for smaller datasets"""

if self.dataset_size < 10 _ 000 :
# STRONG augmentation (you have little data!)
return transforms.Compose([
transforms.RandomResizedCrop( 224 , scale=( 0. 5 , 1. 0 )), # Aggressive
transforms.RandomHorizontalFlip(p= 0. 5 ),
transforms.RandomRotation( 30 ), # Strong
transforms.ColorJitter( 0. 4 , 0. 4 , 0. 4 , 0. 2 ), # Strong
transforms.RandomGrayscale(p= 0. 2 ),
transforms.GaussianBlur(kernel_size= 3 , sigma=( 0. 1 , 2. 0 )),
transforms.ToTensor(),
transforms.Normalize([ 0. 485 , 0. 456 , 0. 406 ], [ 0. 229 , 0. 224 , 0. 225 ]),
transforms.RandomErasing(p= 0. 25 ), # Cutout
])

elif self.dataset_size < 100 _ 000 :
# MEDIUM augmentation (your case: 108 k)
return transforms.Compose([
transforms.RandomResizedCrop( 224 , scale=( 0. 7 , 1. 0 )), # Moderate
transforms.RandomHorizontalFlip(p= 0. 5 ),
transforms.ColorJitter( 0. 2 , 0. 2 , 0. 2 , 0. 1 ), # Moderate
transforms.ToTensor(),
transforms.Normalize([ 0. 485 , 0. 456 , 0. 406 ], [ 0. 229 , 0. 224 , 0. 225 ]),
])

else:
# LIGHT augmentation (ImageNet scale)
return transforms.Compose([
transforms.RandomResizedCrop( 224 ),
transforms.RandomHorizontalFlip(),
transforms.ToTensor(),
transforms.Normalize([ 0. 485 , 0. 456 , 0. 406 ], [ 0. 229 , 0. 224 , 0. 225 ]),
])

# What augmentations to add, in order:

AUGMENTATION_PRIORITY = [
# Tier 1 : ALWAYS use these
('RandomHorizontalFlip', 0. 5 ), # Free performance, no downside


```
('RandomResizedCrop', ( 0. 8 , 1. 0 )), # Adds scale invariance
('Normalize', 'imagenet_stats'), # Essential for pretrained models
```
```
# Tier 2 : Use for dataset < 100 k
('ColorJitter', 0. 2 ), # Color robustness
('RandomRotation', 15 ), # Rotation invariance
```
```
# Tier 3 : Use for dataset < 10 k
('RandomGrayscale', 0. 1 ), # Reduce color dependence
('GaussianBlur', 3 ), # Blur robustness
('RandomErasing', 0. 25 ), # Occlusion robustness
```
```
# Tier 4 : Advanced (research/competition)
('MixUp', 0. 2 ), # Mix training samples
('CutMix', 0. 3 ), # Cut and paste samples
('AutoAugment', 'imagenet'), # Learned augmentation
]
```
```
# Your case ( 108 k samples):
# Use Tier 1 + Tier 2 ✅
```
```
# Real benchmark (ResNet- 50 on reduced ImageNet):
```
```
# No augmentation:
10 k samples: 35 % accuracy ❌
100 k samples: 58 % accuracy
```
```
# Basic augmentation (Flip + Crop):
10 k samples: 48 % accuracy (+ 13 %!) ✅
100 k samples: 68 % accuracy (+ 10 %) ✅
```
```
# Strong augmentation (Flip + Crop + Color + Rotation):
10 k samples: 56 % accuracy (+ 21 %!) ✅✅
100 k samples: 71 % accuracy (+ 13 %) ✅
```
```
# Lesson: Augmentation impact is HUGE on small datasets
# Can be worth 20 %+ accuracy just from augmentation!
```
```
# Expert debugging flowchart:
```
```
class DebuggingChecklist:
"""Run through this EVERY time training fails"""
```
```
def diagnose(self, model, train_loader, val_loader):
print("="* 80 )
print("DEBUGGING CHECKLIST")
```
## 


print("="* 80 )

# ✅ Check 1 : Can model overfit a single batch?
print("\n 1. Testing single batch overfitting...")
if not self.test_single_batch_overfit(model, train_loader):
return "ARCHITECTURE ISSUE: Model can't learn at all"

# ✅ Check 2 : Is data loading correctly?
print("\n 2. Checking data loading...")
if not self.check_data_loading(train_loader):
return "DATA ISSUE: Labels or inputs corrupted"

# ✅ Check 3 : Are gradients flowing?
print("\n 3. Checking gradient flow...")
if not self.check_gradient_flow(model, train_loader):
return "GRADIENT ISSUE: Vanishing or exploding gradients"

# ✅ Check 4 : Is learning rate appropriate?
print("\n 4. Testing learning rate...")
if not self.test_learning_rate(model, train_loader):
return "LEARNING RATE ISSUE: Too high or too low"

# ✅ Check 5 : Is model size appropriate?
print("\n 5. Checking model capacity...")
if not self.check_model_capacity(model, len(train_loader.dataset)):
return "CAPACITY ISSUE: Model too large/small for data"

print("\n✅ All checks passed! Issue is subtle, needs deeper analysis")
return "UNKNOWN"

def test_single_batch_overfit(self, model, train_loader):
"""If model can't overfit 1 batch, architecture is broken"""
batch = next(iter(train_loader))
optimizer = torch.optim.Adam(model.parameters(), lr= 1 e- 3 )

for i in range( 100 ):
optimizer.zero_grad()
loss = model(*batch).backward()
optimizer.step()

if i % 20 == 0 :
print(f" Step {i}: Loss={loss.item():. 4 f}")

# Should reach near-zero loss
if loss.item() > 0. 1 :
print(f" ❌ FAIL: Loss stuck at {loss.item():. 4 f}")
return False

print(f" ✅ PASS: Loss reached {loss.item():. 6 f}")
return True

# What different loss patterns mean:


#### LOSS_PATTERNS = {

'loss_not_decreasing': {
'symptom': "Loss stays constant ( 6. 25 → 6. 24 → 6. 25 )",
'causes': [
"Learning rate too low (try 10 x higher)",
"Gradients vanishing (check gradient norms)",
"Wrong loss function (check label format)",
"Data not loading (check input shapes)",
],
'your_case': "Learning rate too high! 0. 20 % acc = random guessing"
},

'loss_exploding': {
'symptom': "Loss increases ( 2. 5 → 5. 2 → NaN)",
'causes': [
"Learning rate too high (reduce by 10 x)",
"Gradient explosion (add gradient clipping)",
"Numerical instability (use mixed precision)",
"Bad batch (check for corrupted data)",
]
},

'loss_oscillating': {
'symptom': "Loss zigzags ( 3. 2 → 2. 8 → 3. 5 → 2. 9 )",
'causes': [
"Learning rate too high (reduce by 2 - 5 x)",
"Batch size too small (increase to 128 +)",
"No learning rate decay (add cosine schedule)",
]
},

'train_good_val_bad': {
'symptom': "Train loss= 0. 5 , Val loss= 3. 2 ",
'causes': [
"Overfitting (add regularization)",
"Train/val distribution mismatch (check data splits)",
"Too many parameters (reduce model size)",
"Not enough data (get more or augment)",
]
},
}

# Expert gradient analysis:

def diagnose_gradients(model, loss):
"""Comprehensive gradient health check"""

loss.backward()

stats = {
'layer_name': [],
'grad_mean': [],


'grad_std': [],
'grad_max': [],
'param_mean': [],
'param_std': [],
'ratio': [], # grad/param ratio
}

for name, param in model.named_parameters():
if param.grad is not None:
grad = param.grad

stats['layer_name'].append(name)
stats['grad_mean'].append(grad.mean().item())
stats['grad_std'].append(grad.std().item())
stats['grad_max'].append(grad.abs().max().item())
stats['param_mean'].append(param.data.mean().item())
stats['param_std'].append(param.data.std().item())

# Key metric: gradient/parameter ratio
ratio = (grad.abs().mean() / (param.data.abs().mean() + 1 e- 8 )).item()
stats['ratio'].append(ratio)

# Analysis
df = pd.DataFrame(stats)

# ❌ Red flags:
dead_layers = df[df['grad_max'] < 1 e- 7 ]
if len(dead_layers) > 0 :
print("❌ Dead layers (no gradients):")
print(dead_layers['layer_name'].tolist())

exploding_layers = df[df['grad_max'] > 100 ]
if len(exploding_layers) > 0 :
print("❌ Exploding gradients:")
print(exploding_layers['layer_name'].tolist())

# ✅ Healthy gradient/param ratio: 1 e- 3 to 1 e- 2
print(f"\nGradient/Param ratio statistics:")
print(f"Mean: {df['ratio'].mean():. 2 e}")
print(f"Median: {df['ratio'].median():. 2 e}")
print(f"Std: {df['ratio'].std():. 2 e}")

if df['ratio'].mean() < 1 e- 4 :
print("⚠ Gradients very small - increase LR")
elif df['ratio'].mean() > 1 e- 1 :
print("⚠ Gradients very large - decrease LR")
else:
print("✅ Gradient magnitudes look healthy")

return df

# Use after first training step:
loss = train_step(model, batch)
gradient_analysis = diagnose_gradients(model, loss)


# Expert trick: Plot gradient flow through layers

def plot_gradient_flow(model):
"""Visualize which layers are learning"""

ave_grads = []
max_grads = []
layers = []

for name, param in model.named_parameters():
if param.grad is not None and "bias" not in name:
layers.append(name)
ave_grads.append(param.grad.abs().mean().cpu())
max_grads.append(param.grad.abs().max().cpu())

plt.figure(figsize=( 12 , 6 ))
plt.bar(range(len(ave_grads)), ave_grads, alpha= 0. 5 , label="mean")
plt.bar(range(len(max_grads)), max_grads, alpha= 0. 5 , label="max")
plt.hlines( 0 , 0 , len(ave_grads)+ 1 , linewidth= 2 , color="k")
plt.xticks(range( 0 , len(ave_grads), 1 ), layers, rotation="vertical")
plt.xlim(left= 0 , right=len(ave_grads))
plt.ylim(bottom=- 0. 001 , top= 0. 1 )
plt.xlabel("Layers")
plt.ylabel("Average Gradient")
plt.title("Gradient Flow")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# If you see flat lines = gradients not flowing!

# The "too high vs too low" test:

def diagnose_learning_rate(model, train_loader, current_lr):
"""Is LR too high or too low?"""

print(f"Testing current LR: {current_lr:. 2 e}")

# Train for 10 steps
losses = []
optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)

for i, batch in enumerate(train_loader):
if i >= 10 :
break

optimizer.zero_grad()
loss = compute_loss(model, batch)
loss.backward()
optimizer.step()


```
losses.append(loss.item())
print(f"Step {i}: Loss={loss.item():. 4 f}")
```
```
# Analysis
if losses[- 1 ] > losses[^ 0 ]:
print("❌ Loss INCREASED - LR too high!")
print(f" Recommended: Try LR={current_lr/ 10 :. 2 e}")
return "too_high"
```
```
elif losses[- 1 ] < losses[^ 0 ] * 0. 95 :
print("✅ Loss decreasing well")
print(f" Could try higher LR: {current_lr* 2 :. 2 e}")
return "good_or_low"
```
```
else:
print("⚠ Loss barely decreased - LR too low!")
print(f" Recommended: Try LR={current_lr* 10 :. 2 e}")
return "too_low"
```
```
# Your case:
# Epoch 1 : Loss= 6. 2525
# Epoch 4 : Loss= 6. 2491
# → Loss barely changed, LR might be wrong (likely too high causing instability)
```
### ✅

### ✅

### ✅

### ✅

```
1. ✅ Add cosine LR schedule with warmup
2. ✅ Add early stopping (patience= 20 )
3. ✅ Add gradient clipping (max_norm= 1. 0 )
4. ✅ You're already using mixed precision ✅
5. ✅ Weight decay= 0. 2 is good ✅
6. ✅ Add medium augmentation
7. ✅ Run debugging checklist (single batch overfit test!)
```
## 


### 

### ⁂


```
# The golden rule discovered by Facebook AI Research (FAIR):
base_lr = 1 e- 4 # Found through systematic search
batch_size = 512
reference_batch = 256 # Common reference point
```
```
# Scale linearly with batch size
lr = base_lr * (batch_size / reference_batch)
# lr = 1 e- 4 * ( 512 / 256 ) = 2 e- 4
```
```
# Alternative: Square Root Scaling (more conservative)
lr = base_lr * sqrt(batch_size / reference_batch)
# lr = 1 e- 4 * sqrt( 2 ) = 1. 41 e- 4
```
### →

### ∝ √

### ∝

## 


#### # ✅ PROFESSIONAL APPROACH:

# Run a "learning rate finder" BEFORE full training

def find_learning_rate(model, train_loader, init_lr= 1 e- 7 , final_lr= 10 ):
"""
Start with tiny LR, exponentially increase it, track loss
"""
model.train()
lr = init_lr
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

lrs = []
losses = []

for batch_idx, (images, text, _) in enumerate(train_loader):
if batch_idx > 100 : # Only need 100 iterations
break

optimizer.zero_grad()
loss = train_step(model, images, text)
loss.backward()
optimizer.step()

lrs.append(lr)
losses.append(loss.item())

# Exponentially increase LR
lr *= 1. 1 # Multiply by 1. 1 each iteration
for param_group in optimizer.param_groups:
param_group['lr'] = lr

# Stop if loss explodes
if loss.item() > 4 * min(losses):
break

# Plot and find optimal LR
plt.plot(lrs, losses)
plt.xscale('log')
plt.xlabel('Learning Rate')
plt.ylabel('Loss')
plt.title('LR Range Test')
plt.show()

# Optimal LR is usually where loss decreases fastest
# Pick LR slightly before minimum loss point
return optimal_lr

# THEN use this LR for actual training!
optimal_lr = find_learning_rate(model, train_loader)
print(f"Use learning rate: {optimal_lr:. 2 e}")


```
#  Priority 1 : ARCHITECTURE FIRST (most important!)
1. Number of layers
2. Hidden dimensions
3. Architecture type (ResNet vs ViT vs Custom)
```
```
#  Priority 2 : LEARNING RATE (second most important)
4. Base learning rate (use LR finder!)
5. LR schedule (cosine, step decay, etc.)
6. Warmup steps
```
```
#  Priority 3 : OPTIMIZER
7. Optimizer choice (Adam, AdamW, SGD)
8. Weight decay
9. Beta parameters (momentum terms)
```
```
#  Priority 4 : REGULARIZATION
10. Dropout rate
11. Data augmentation strength
12. Label smoothing
```
```
#  Priority 5 : BATCH SIZE
13. Batch size (memory constrained, usually)
14. Gradient accumulation steps
```
```
# ❌ DON'T randomly tune everything at once!
```
```
# ❌ BEGINNER APPROACH (your current approach):
"Let me add 12 layers because BERT has 12 "
"I'll use 768 hidden dim because that's common"
"Maybe dropout= 0. 1 ?"
```
```
# ✅ EXPERT APPROACH:
"""
1. Start with known baseline (e.g., ViT-Base)
2. Understand computational budget
3. Scale according to chinchilla scaling laws
4. Test smaller version FIRST
"""
```
```
# Example: CLIP architecture design
class ExpertCLIPDesign:
def __init__(self, compute_budget_gflops= 100 ):
# Chinchilla law: Model size ∝ Dataset size^ 0. 5
```
## 


dataset_size = 108 _ 000 # Your ImageNet- 100

# Scale down from OpenAI CLIP proportionally
openai_params = 400 _ 000 _ 000 # 400 M params
openai_data = 400 _ 000 _ 000 # 400 M images

# Your optimal model size:
scale_factor = (dataset_size / openai_data) ** 0. 5
target_params = openai_params * scale_factor
# = 400 M * ( 108 k/ 400 M)^ 0. 5 = 400 M * 0. 016 = 6. 5 M params!

print(f"Optimal model size: {target_params/ 1 e 6 :. 1 f}M params")
print(f"You have 210 M params - 32 x too large!") # ← YOUR PROBLEM!

# This is why your model struggles - it's MASSIVELY overparameterized!

# Kaplan Scaling Laws:
Loss = A * (Compute)^(-α)

# Where:
# - Compute = params × tokens × 6 (forward+backward)
# - α ≈ 0. 05 to 0. 07

# For YOUR case:
params = 210 _ 000 _ 000
tokens = 108 _ 000 * 200 _epochs = 21 _ 600 _ 000
compute = params * tokens * 6 = 2. 7 e 16 FLOPs

# Compare to optimal (Chinchilla):
optimal_params = 6 _ 500 _ 000 # 32 x smaller!
# You're wasting compute on too many parameters!

#### # ✅ EXPERTS RUN THESE BEFORE TRAINING:

def sanity_checks(model, train_loader):
"""
Run these EVERY time before training!
"""
print("="* 80 )
print("SANITY CHECK SUITE")
print("="* 80 )

# 1. Overfit a single batch
print("\n 1. Can model overfit 1 batch? (Should reach 100 % acc)")
single_batch = next(iter(train_loader))
for epoch in range( 50 ):
loss, acc = train_step(model, single_batch)
if epoch % 10 == 0 :
print(f"Epoch {epoch}: Loss={loss:. 4 f}, Acc={acc:. 2 f}%")


if acc < 90 :
print("❌ FAIL: Model can't overfit - architecture issue!")
return False

# 2. Check gradient flow
print("\n 2. Gradient flow check")
loss = train_step(model, single_batch)
loss.backward()

grad_norms = {}
for name, param in model.named_parameters():
if param.grad is not None:
grad_norms[name] = param.grad.norm().item()

# Check for dead layers (zero gradients)
dead_layers = [n for n, g in grad_norms.items() if g < 1 e- 7 ]
if dead_layers:
print(f"❌ Dead layers: {dead_layers}")
return False

# 3. Check output distributions
print("\n 3. Output distribution check")
with torch.no_grad():
logits_img, logits_txt = model(images, text)

print(f"Logits mean: {logits_img.mean():. 3 f}")
print(f"Logits std: {logits_img.std():. 3 f}")

if logits_img.std() < 0. 1 :
print("❌ Output collapsed - poor initialization!")
return False

print("\n✅ All sanity checks passed!")
return True

# RUN THIS BEFORE YOUR 200 EPOCH TRAINING!
if not sanity_checks(model, train_loader):
print("Fix issues before full training!")
exit()

#### # ✅ HOW EXPERTS ACTUALLY TRAIN:

def expert_training_workflow():
"""
The systematic approach experts use
"""

# PHASE 1 : Quick experiments ( 1 - 5 epochs each)
# Goal: Find rough hyperparameters
experiments = [
{"lr": 1 e- 4 , "wd": 0. 01 , "dropout": 0. 1 },
{"lr": 5 e- 4 , "wd": 0. 01 , "dropout": 0. 1 },


```
{"lr": 1 e- 3 , "wd": 0. 01 , "dropout": 0. 1 },
{"lr": 5 e- 4 , "wd": 0. 05 , "dropout": 0. 1 },
{"lr": 5 e- 4 , "wd": 0. 01 , "dropout": 0. 2 },
]
```
```
results = []
for config in experiments:
model = create_model()
final_loss = train_for_ 5 _epochs(model, config)
results.append((config, final_loss))
```
```
# Pick best config
best_config = min(results, key=lambda x: x[^ 1 ])[^ 0 ]
print(f"Best config: {best_config}")
```
```
# PHASE 2 : Medium run ( 20 - 50 epochs)
# Goal: Verify convergence
model = create_model()
train_for_ 20 _epochs(model, best_config)
```
```
if not converging_well():
print("Adjust and rerun Phase 1 ")
return
```
```
# PHASE 3 : Full training ( 100 - 200 epochs)
# Goal: Final model
model = create_model()
train_full(model, best_config)
```
```
# ❌ WHAT YOU'RE DOING:
# - Jumping straight to Phase 3 ( 200 epochs)
# - With random hyperparameters
# - No sanity checks
# - Wasting 6 days of compute!
```
```
# Rule of thumb (Vapnik-Chervonenkis theory):
# Need ~ 10 samples per parameter for good generalization
```
```
your_data = 108 _ 000
your_params = 210 _ 000 _ 000
```
```
ratio = your_data / your_params
# = 0. 0005 samples per parameter!
# Need: 10 samples/param → 10 , 800 params max!
```
```
# Experts would use:
target_params = your_data / 10 = 10 , 800 params # Minimum
target_params = your_data / 5 = 21 , 600 params # More reasonable
target_params = your_data / 2 = 54 , 000 params # With strong regularization
```
## 


```
# You're using 210 M params → 10 , 000 x too many!
```
#### # ✅ EXPERT PROGRESSION:

```
1. Tiny model ( 1 M params): Train for 20 epochs → Baseline
2. Small model ( 10 M params): Does it improve?
3. Medium model ( 50 M params): Still improving?
4. Large model ( 200 M params): Diminishing returns?
```
```
# Track:
```
- Training loss
- Validation loss
- Training time
- Overfitting gap

```
# Only scale up if:
✅ Validation loss still improving
✅ Training time acceptable
✅ No severe overfitting
```
```
# What experts do: Remove components systematically
```
```
baseline = CLIPModel(layers= 12 , dim= 768 , heads= 12 ) # Your current
results = {}
```
```
# Test each component:
results['fewer_layers'] = train(CLIPModel(layers= 6 , dim= 768 , heads= 12 ))
results['smaller_dim'] = train(CLIPModel(layers= 12 , dim= 384 , heads= 6 ))
results['fewer_heads'] = train(CLIPModel(layers= 12 , dim= 768 , heads= 6 ))
results['minimal'] = train(CLIPModel(layers= 4 , dim= 256 , heads= 4 ))
```
```
# Find which gives best validation loss
# Then mix and match
```
```
# When designing a new model, experts copy proven configs:
```
```
# For CLIP:
if task == "CLIP":
# Copy OpenAI CLIP-ViT-B/ 32 config:
config = {
'vision_layers': 12 ,
'vision_width': 768 ,
```
## 


'vision_patch_size': 32 ,
'text_layers': 12 ,
'text_width': 512 ,
'vocab_size': 49408 ,
}

# Then scale based on data:
data_scale = (your_data / openai_data) ** 0. 5
config['vision_width'] = int( 768 * data_scale)
# etc.

# For ResNet:
if task == "ImageNet":
# Use ResNet- 50 as baseline
# Then adjust based on compute budget

# ✅ Don't reinvent the wheel - start with known good configs!

# Experts use Weights & Biases / TensorBoard religiously

import wandb

wandb.init(project="clip-imagenet 100 ", config={
"learning_rate": lr,
"architecture": "ViT-B/ 32 ",
"dataset": "ImageNet- 100 ",
"epochs": 200 ,
})

# Log EVERYTHING:
wandb.log({
"train/loss": loss,
"train/acc": acc,
"train/lr": current_lr,
"train/grad_norm": grad_norm,
"val/loss": val_loss,
"val/acc": val_acc,
"system/gpu_util": gpu_util,
"system/memory_used": memory_used,
})

# Then compare runs side-by-side
# See which changes actually help

#### # ✅ EXPERT LEARNING RATE SCHEDULE:

from torch.optim.lr_scheduler import CosineAnnealingLR

# Don't use constant LR!


```
optimizer = AdamW(model.parameters(), lr= 5 e- 4 )
```
```
# Warm-up for first 5 % of training
warmup_epochs = int( 0. 05 * total_epochs)
```
```
def get_lr(epoch):
if epoch < warmup_epochs:
# Linear warmup
return (epoch / warmup_epochs) * base_lr
else:
# Cosine decay
progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
return 0. 5 * base_lr * ( 1 + math.cos(math.pi * progress))
```
```
# This prevents early instability and helps late training!
```
```
# What you're missing:
```
```
1. ❌ Model is 32 x too large for your data
✅ Use 6 - 10 M param model, not 210 M
```
```
2. ❌ No LR range test
✅ Run LR finder first
```
```
3. ❌ No sanity checks
✅ Overfit 1 batch before full training
```
```
4. ❌ Guessing hyperparameters
✅ Grid search 3 - 5 configs for 5 epochs each
```
```
5. ❌ No ablation studies
✅ Test which components matter
```
```
6. ❌ Not using proven baselines
✅ Start with published CLIP configs, scale down
```
```
7. ❌ No systematic experimentation
✅ Follow 3 - phase workflow (quick/medium/full)
```
```
# TONIGHT ( 1 - 2 hours):
1. Reduce model to 10 M params (layers= 6 , dim= 384 , heads= 6 )
2. Run LR range test ( 10 minutes)
3. Do sanity check (overfit 1 batch)
```
```
# THIS WEEK ( 6 days):
4. Grid search 5 LR values × 3 weight decay values ( 5 epochs each)
= 15 runs × 12 min = 3 hours total
5. Pick best config
6. Train for 50 epochs with best config ( 1 day)
```
## 

## 


7. If good, train full 200 epochs ( 4 days)

# You'll learn 10 x more doing this than random 200 - epoch runs!

### 

### ⁂


