# BabyLM Evaluation Guide: Running Your HF Model Through the Evaluation Pipeline

This guide walks you through evaluating your existing HuggingFace model + tokenizer with the BabyLM evaluation harness.

## Prerequisites

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Evaluation Data
You need to download the evaluation data from OSF:

1. Go to https://osf.io/ryjfm/ and download the `evaluation_data` folder
2. Place it in the root directory of this repository
3. Extract it (you should have `evaluation_data/full_eval` and `evaluation_data/fast_eval`)

### 3. Download Additional Data

For **EWoK** task:
- Go to https://huggingface.co/datasets/ewok-core/ewok-core-1.0
- Request access (it's usually immediate)
- Run: `huggingface-cli login` and enter your token
- Run: `python -m evaluation_pipeline.ewok.dl_and_filter`

For **fast EWoK**:
- Use the password: `BabyLM2025` to unzip `ewok_fast.zip`

For **DevBench** (if doing multimodal):
```bash
./evaluation_pipeline/devbench/download_data.sh
```

## Step-by-Step Evaluation Process

### Step 1: Ensure Your Model is HF-Compatible

Your model needs to be loadable via HuggingFace's `AutoModel` classes. The evaluation supports:

#### For Zero-Shot Evaluations:
- `AutoModelForCausalLM` (for causal models)
- `AutoModelForMaskedLM` (for MLM/MNTP models)
- `AutoModelForSeq2SeqLM` (for encoder-decoder models)

#### For Fine-tuning:
- `AutoModel` (base model used with custom classifier)

**Key Requirements:**
1. Your model should have a `config.json` with standard HF fields
2. Your tokenizer should be compatible with AutoTokenizer or AutoProcessor
3. Model outputs should follow HF conventions (see Gotchas below)

### Step 2: Determine Your Model Architecture

The evaluation uses different backends:
- `causal` - For causal models (GPT-style)
- `mlm` - For masked language models (BERT-style)
- `mntp` - For MLM with shifted prediction (like GPT-BERT)
- `enc_dec_mask` - Encoder-decoder with mask-based evaluation
- `enc_dec_prefix` - Encoder-decoder with prefix evaluation

Choose the one that matches your training objective.

### Step 3: Run Fast Evaluation on Checkpoints

For development and intermediate submissions, run fast evaluations:

```bash
./eval_zero_shot_fast.sh <model_path> <revision_name> <architecture> [eval_dir]
```

Example:
```bash
./eval_zero_shot_fast.sh /path/to/your/model chck_10M causal
```

### Step 4: Run Full Evaluation on Final Model

#### Zero-Shot Tasks
```bash
./eval_zero_shot.sh <model_path> <architecture> [eval_dir]
```

This evaluates on:
- BLiMP (linguistic phenomena)
- BLiMP Supplement
- EWoK (commonsense reasoning)
- Entity Tracking
- WUG tasks (morphological generalization)
- COMPS (conceptual property knowledge)
- Reading time tasks (eye-tracking, self-paced reading)

#### Fine-tuning Tasks
```bash
./eval_finetuning.sh <model_path> [lr] [batch_size] [max_epochs] [seed]
```

This fine-tunes and evaluates on:
- BoolQ
- MultiRC
- MNLI
- RTE
- WSC
- MRPC
- QQP

### Step 5: Run AoA Evaluation (Optional)

Age of Acquisition evaluation tracks learning curves:
```bash
./eval_aoa.sh <model_path> <architecture> <track> [cdi_data_path] [output_dir]
```

### Step 6: Collate Results for Submission

```bash
bash collate_preds.sh <model_name> <backend> <track>
```

This creates a submission file in JSON format.

## Critical Gotchas

### 1. Model Output Format

Your model's forward pass must return outputs compatible with the evaluation code. The harness expects:

**For Causal/MLM Models:**
```python
# Output should have .logits attribute
outputs.logits  # Shape: [batch, seq_len, vocab_size]
```

**For Encoder-Only (Fine-tuning):**
```python
# Output should have .last_hidden_state
outputs.last_hidden_state  # Shape: [batch, seq_len, hidden_size]
```

See `evaluation_pipeline/utils.py` line 23-49 for the extraction logic.

**Common Issues:**
- If your model returns a tuple instead of a ModelOutput object, ensure `outputs[0]` are the logits/embeddings
- The evaluation harness checks for specific attribute names in order: `logits`, `last_hidden_state`, `hidden_states`

### 2. Tokenizer Compatibility

The code uses `AutoProcessor` for fine-tuning (line 85 in `trainer.py`). This may cause issues if your tokenizer doesn't have a processor.

**Workaround:** If using a custom tokenizer:
1. Ensure your tokenizer inherits from `PreTrainedTokenizer`
2. Include `tokenizer_config.json` in your model repo
3. Or modify line 85 in `evaluation_pipeline/finetune/trainer.py` to use `AutoTokenizer` instead

### 3. Special Tokens (Encoder-Decoder)

For encoder-decoder models, you need to define:
- `decoder_start_token_id` in your config.json
- `CLS`, `BOS`, `EOS`, `MASK` tokens if using prefix/mask evaluation styles

### 4. Padding Side Matters

For fine-tuning, the default is `right` padding (line 58 in `run.py`). For causal models, you typically want `left` padding to preserve the last token for classification.

**Common Fix:** Add `--padding_side left` when running fine-tuning for causal models.

### 5. Take Final Token for Classification

For causal models, you may need to use the final (non-padded) token for classification. The default uses the first token (`CLS`-style).

**Common Fix:** Add `--take_final` flag for causal models.

### 6. Batch Sizing

- Zero-shot evaluations: default batch size is 64
- Fine-tuning: default is 32, but some tasks use 16
- Large models may need smaller batches to fit in memory

Adjust in the shell scripts or pass as arguments.

### 7. Temperature Search

The zero-shot evaluations do temperature search (default: 1.0 to find optimal temperature). This finds the best scaling for logits. Results are saved at the optimal temperature.

### 8. Checkpoint Naming Convention

The pipeline expects checkpoint branches named like:
- `chck_1M`, `chck_2M`, ... `chck_10M` (every 1M words for first 10M)
- `chck_10M`, `chck_20M`, ... `chck_100M` (every 10M words up to 100M)
- `chck_100M`, `chck_200M`, ... `chck_1000M` (every 100M words up to 1B, for non-strict-small tracks)

If your naming differs, edit:
- Line 16-17 in `collate_preds.py`
- The for-loops in `eval_zero_shot_fast_all_revisions.sh`

### 9. Results Directory Structure

Results are saved under:
```
results/
├── <model_name>/
│   ├── main/          # Final model evaluations
│   │   ├── finetune/
│   │   └── zero_shot/
│   └── chck_XM/       # Checkpoint evaluations
```

Make sure this directory is writable.

### 10. Colab-Specific Issues

When running in Google Colab:

**Memory:**
- Start with smaller batch sizes (8-16 for fine-tuning, 32 for zero-shot)
- Enable mixed precision if your model supports it
- Close other processes

**Paths:**
- Mount your drive: `from google.colab import drive; drive.mount('/content/drive')`
- Download evaluation_data to your Colab runtime or mount it from Drive
- Set output dirs to Drive paths to persist results

**CUDA:**
- Colab may use older CUDA versions; ensure PyTorch compatibility
- Use `.half()` for smaller models if needed

**Example Colab workflow:**
```python
# 1. Clone repo and install
!git clone <repo-url>
%cd evaluation-pipeline-2025
!pip install -r requirements.txt

# 2. Download data (or mount from Drive)
# 3. Run evaluations with adjusted batch sizes
# 4. Save results to Drive
```

### 11. Output Format for Submissions

Your results must match this exact format:
```json
{
  "glue": {
    "boolq": {
      "predictions": [
        {"id": "boolq_0", "pred": 0},
        {"id": "boolq_1", "pred": 1}
      ]
    }
  },
  "zero_shot": {
    "blimp": {...}
  }
}
```

The collation script handles this, but verify your predictions are saved correctly.

## Running on Colab - Quick Start

```python
# 1. Setup
!pip install transformers torch datasets scikit-learn pandas numpy
!git clone https://github.com/BabyLM/evaluation-pipeline-2025.git
%cd evaluation-pipeline-2025

# 2. Download evaluation data to /content
# (You'll need to do this manually or via gdown/requests)

# 3. Login to HF
from huggingface_hub import login
login()

# 4. Run evaluations with reduced batch sizes
MODEL_PATH = "your-username/your-model"
ARCHITECTURE = "causal"  # or "mlm", "mntp", etc.

# Fast evaluation (smaller dataset)
!bash eval_zero_shot_fast.sh $MODEL_PATH main $ARCHITECTURE evaluation_data/fast_eval

# Full evaluation (when ready for submission)
!bash eval_zero_shot.sh $MODEL_PATH $ARCHITECTURE

# Fine-tuning
!bash eval_finetuning.sh $MODEL_PATH 3e-5 16 10 42

# 5. Save results to Drive
from google.colab import drive
drive.mount('/content/drive')
!cp -r results /content/drive/MyDrive/babylm-results/
```

## Testing Your Model First

Before running full evaluations, test with a small subset:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("your-model")
tokenizer = AutoTokenizer.from_pretrained("your-model")

# Test that outputs are in correct format
inputs = tokenizer("Hello world", return_tensors="pt")
outputs = model(**inputs)

# Should have .logits attribute
assert hasattr(outputs, 'logits')
print("✓ Model output format OK")
```

## Need Help?

- Open an issue on GitHub
- Join the #evaluation channel on [BabyLM Slack](https://join.slack.com/t/babylmchallenge/shared_invite/zt-2gqgqaumu-5ebxxADuT561aT_ooKbT1Q)
- Check existing issues for similar problems

