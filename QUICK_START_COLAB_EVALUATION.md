# Quick Start: Running Evaluation Harness on Colab

## The Simplest Path: HF Hub → Colab → Evaluation

Since your models are already on HuggingFace Hub, running evaluations is straightforward!

## Step-by-Step: First Evaluation

### 1. Open New Colab Notebook
```
File → New Notebook
```

### 2. Setup (Run This First Cell)

```python
# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install -q transformers torch datasets scikit-learn pandas numpy huggingface-hub wandb

# Login to HF
from huggingface_hub import login
from google.colab import userdata

try:
    token = userdata.get('HF_TOKEN')
    login(token=token)
    print("✓ Logged in to HuggingFace")
except:
    print("⚠️  No HF_TOKEN in secrets. Running interactive login...")
    login()
```

### 3. Clone Evaluation Harness

```python
# Clone official repo
!git clone https://github.com/BabyLM/evaluation-pipeline-2025.git
%cd evaluation-pipeline-2025

print("✓ Evaluation harness ready")
```

### 4. Download Evaluation Data

```python
# Option A: From Drive (if you already have it)
!cp -r /content/drive/MyDrive/BabyLM/evaluation_data ./

# Option B: Download from OSF (one-time, ~1GB)
!pip install osfclient
# ... download from osf.io/ryjfm

print("✓ Data downloaded")
```

### 5. Run Your First Evaluation!

```python
# Run fast evaluation on your HF model
!./eval_zero_shot_fast.sh \
    "your-org/babylm-energy-diffusion-10m" \  # Your HF repo
    "chck_10M" \                               # Checkpoint to test
    "causal"                                  # Architecture type
```

**That's it!** Results will be in `results/your-org/babylm-energy-diffusion-10m/chck_10M/`

## Understanding the Command

```bash
./eval_zero_shot_fast.sh \
    <model_path>     # HuggingFace Hub path (private or public)
    <revision_name>  # Branch/checkpoint name (chck_10M, main, etc.)
    <architecture>   # causal, mlm, mntp, enc_dec_mask, enc_dec_prefix
```

### Architecture Types

For your energy-based diffusion model, you need to determine which:

- **`causal`**: Autoregressive generation (GPT-style)
- **`mlm`**: Masked language modeling (BERT-style)
- **`mntp`**: Mixed training (GPT-BERT style)
- **`enc_dec_mask`**: Encoder-decoder with masking
- **`enc_dec_prefix`**: Encoder-decoder with prefix

**Your model is likely:** Start with `causal` if it generates next tokens, or check your training script.

## Private Model Evaluation

If your model is **private**, just add token:

```python
import os

# Set token for private repo
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')

# Run evaluation
!./eval_zero_shot_fast.sh \
    "your-org/babylm-energy-diffusion-10m-private" \
    "chck_10M" \
    "causal"
```

The harness will automatically use the token from environment.

## Evaluation Options

### Fast Evaluation (For Testing)

```bash
# Fast, small dataset
./eval_zero_shot_fast.sh <model> <checkpoint> <architecture>
```

**Time:** 15-30 minutes
**Purpose:** Quick testing during development

### Full Evaluation (For Submission)

```bash
# Complete evaluation dataset
./eval_zero_shot.sh <model> <architecture>
```

**Time:** 1-3 hours
**Purpose:** Final submission results

### Fine-Tuning Evaluation

```bash
# Fine-tune on GLUE tasks
./eval_finetuning.sh <model> <lr> <batch_size> <epochs> <seed>
```

**Time:** 2-6 hours
**Purpose:** Downstream task performance

## Complete Workflow Example

### Day 1: Train Model
```python
# Student 1 trains model
# Saves checkpoints to HF Hub: chck_1M, chck_2M, ..., chck_10M
```

### Day 2: Evaluate Model
```python
# Student 2 evaluates from HF Hub

# Fast test
!./eval_zero_shot_fast.sh \
    "your-org/babylm-energy-diffusion-10m" \
    "chck_10M" \
    "causal"

# Check results
!cat results/your-org/babylm-energy-diffusion-10m/chck_10M/zero_shot/causal/blimp/best_temperature_report.txt

# If results look good, run full evaluation
!./eval_zero_shot.sh \
    "your-org/babylm-energy-diffusion-10m" \
    "causal"

# Run fine-tuning evaluations
!./eval_finetuning.sh \
    "your-org/babylm-energy-diffusion-10m"
```

### Day 3: Submit Results
```bash
# Collate results for submission
bash collate_preds.sh \
    babylm-energy-diffusion-10m \
    causal \
    strict-small

# Submit JSON file to leaderboard
```

## Common Issues & Fixes

### Issue 1: "Model not found" or "Private repository"

```python
# Fix: Ensure you're authenticated
from huggingface_hub import login, whoami

login()  # Authenticate
whoami()  # Should show your username

# If repo is private, ensure token is set
import os
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
```

### Issue 2: "Architecture not compatible"

The harness tries to load models as specific types. Your energy diffusion model might not fit standard types.

**Solution:** You'll need to create a custom HF wrapper (see below).

### Issue 3: "Out of memory"

```bash
# Reduce batch sizes in the scripts
# Edit eval_zero_shot_fast.sh
# Change: --batch_size 64
# To:     --batch_size 16
```

### Issue 4: "Evaluation data not found"

```python
# Ensure data is in correct location
!ls -la evaluation_data/fast_eval/

# Should show: blimp_fast, ewok_fast, etc.
```

## Your Energy Diffusion Model: Custom Integration

Since your model isn't a standard AutoModelForCausalLM, you'll need a wrapper.

### Quick Test: Does Your Model Work?

```python
from transformers import AutoModel, AutoTokenizer
import torch

# Try loading your model
model = AutoModel.from_pretrained(
    "your-org/babylm-energy-diffusion-10m",
    revision="chck_10M"
)

# Test that forward pass works
tokenizer = AutoTokenizer.from_pretrained("your-org/babylm-energy-diffusion-10m")
inputs = tokenizer("Hello world", return_tensors="pt")
outputs = model(**inputs)

# Check output format
print("Output type:", type(outputs))
print("Has logits:", hasattr(outputs, 'logits'))
print("Logits shape:", outputs.logits.shape)

# If this works, evaluation should work!
```

If the above fails, you need to create a custom wrapper (I can help with this).

## Summary

**To run evaluation:**
1. ✅ Model on HF Hub (private OK)
2. ✅ Clone evaluation harness
3. ✅ Download evaluation data
4. ✅ Run: `./eval_zero_shot_fast.sh <model> <checkpoint> <arch>`

**That's it!** Results appear in `results/` directory.

The harness automatically:
- Downloads your model from HF
- Uses your authentication
- Runs all tasks
- Saves results locally

**Next steps:**
- Run fast evaluation first (30 min)
- Check results look reasonable
- Run full evaluation for submission
- Fine-tune if needed

Let me know what your architecture type is or if you need help creating the wrapper!

