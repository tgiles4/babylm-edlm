# HuggingFace Hub Privacy & Security Guide

## Security Model: Private vs Public Repositories

### Private Repositories

**How to create:**
```python
from huggingface_hub import create_repo

# Create private repository
create_repo(
    "your-org/babylm-energy-diffusion-10m",
    repo_type="model",
    private=True  # 👈 This makes it private
)
```

**Access control:**
- Only you (and collaborators you add) can access
- Requires authentication to download
- Not discoverable by others
- Perfect for research in progress

**Cost:**
- **Free for individuals** (including students)
- **Free for academic research**
- Organizations (non-profit): Free
- Companies: $9/month Pro (100GB storage)

### Public Repositories

```python
# Make public instead
create_repo(
    "your-org/babylm-energy-diffusion-10m",
    repo_type="model",
    private=False  # Public (default)
)
```

**When to use:**
- Final submissions (required by BabyLM)
- Open-source research
- You want others to use your models

**Important:** BabyLM requires public final submissions, but you can keep intermediate checkpoints private!

## Setting Up Private Repositories

### Step 1: Create Private Repo

```python
from huggingface_hub import create_repo, login

login()  # Authenticate with your HF token

# Create private repository for your model
create_repo(
    "your-org/babylm-energy-diffusion-10m-private",
    repo_type="model",
    private=True,
    exist_ok=True  # Don't error if already exists
)

print("✓ Private repository created")
```

### Step 2: Add Collaborators

```python
from huggingface_hub import add_member

# Add your partner as collaborator
add_member(
    repo_id="your-org/babylm-energy-diffusion-10m-private",
    username="partner-username",
    role="write"  # Can upload/download
)

# Or use the web UI:
# https://huggingface.co/your-org/babylm-energy-diffusion-10m-private/settings
```

### Step 3: Authentication in Colab

```python
# In Colab - Store your token securely
from google.colab import userdata
from huggingface_hub import login

# Get token from Colab secrets (set up in UI)
HF_TOKEN = userdata.get('HF_TOKEN')
login(token=HF_TOKEN)

# Or interactive login (one-time)
login()
```

**Setting up Colab Secrets:**

1. Click the 🔒 key icon in Colab sidebar
2. Click "+ Add Secret"
3. Name: `HF_TOKEN`
4. Value: Your HF API token from https://huggingface.co/settings/tokens
5. Mark as "Notebook access" or "User access"

### Step 4: Downloading from Private Repos

```python
from transformers import AutoModelForCausalLM

# Download from private repo
model = AutoModelForCausalLM.from_pretrained(
    "your-org/babylm-energy-diffusion-10m-private",
    revision="chck_50M",
    token=HF_TOKEN  # Required for private repos
)

print("✓ Model downloaded")
```

## Handling Multiple Checkpoints

### HF Hub Uses Git Branches for Checkpoints

**Concept:**
- Main branch = final model
- Each checkpoint = separate branch
- Similar to Git, but for model files

```python
from huggingface_hub import upload_folder, create_branch, list_repo_refs

# List all checkpoints
refs = list_repo_refs("your-org/babylm-energy-diffusion-10m-private")
branches = [ref.name for ref in refs.branches]
print("Checkpoints:", branches)
# Output: ['main', 'chck_1M', 'chck_2M', ..., 'chck_100M']

# Download specific checkpoint
model = AutoModelForCausalLM.from_pretrained(
    "your-org/babylm-energy-diffusion-10m-private",
    revision="chck_50M"  # Different checkpoint
)

# Upload new checkpoint
create_branch(
    repo_id="your-org/babylm-energy-diffusion-10m-private",
    branch="chck_51M",
    exist_ok=False
)

upload_folder(
    folder_path="/content/checkpoint_51M",
    repo_id="your-org/babylm-energy-diffusion-10m-private",
    revision="chck_51M"  # Upload to this branch
)
```

### Storage Limits & Costs

**Free Tier:**
- 100GB storage
- Unlimited bandwidth (downloads)
- ~20 checkpoints @ 5GB each = 100GB
- Easily enough for BabyLM

**If you exceed:**
- Delete old checkpoints: `huggingface-cli repo delete --revision chck_1M`
- Or upgrade to Pro ($9/month) for 100GB
- Or create multiple repos (split by range)

### Checkpoint Naming Best Practices

```python
# Recommended naming for BabyLM
CHECKPOINTS = [
    "chck_1M",    # First 1M words
    "chck_2M",    # First 2M words
    "chck_10M",   # First 10M words
    "chck_20M",   # First 20M words
    # ... every 10M up to 100M
    "chck_100M",  # Final for 10M track
]

# For strict track (1B words):
CHECKPOINTS_STRICT = [
    "chck_1M", "chck_2M", ..., "chck_10M",  # Every 1M
    "chck_20M", ..., "chck_100M",           # Every 10M
    "chck_200M", ..., "chck_1000M"           # Every 100M
]
```

## Security Best Practices

### 1. **Keep Work Private Until Ready**

```python
# During development - use private repo
TRAINING_REPO = "your-org/babylm-energy-diffusion-10m-private"
model.save_pretrained(TRAINING_REPO)  # Private

# For final submission - make public
# (BabyLM will provide repo name to upload to)
SUBMISSION_REPO = "your-org/babylm-energy-diffusion-10m"  # Public
```

### 2. **Use Organization Accounts**

Create an org for your team:

1. Go to https://huggingface.co/organizations/new
2. Create organization (e.g., "babylm-team-students")
3. Add both students as members
4. Repos belong to org (shared access)

**Benefit:** Easier collaboration, unified billing

### 3. **Rotate Tokens Regularly**

```bash
# Generate new token
# https://huggingface.co/settings/tokens

# Revoke old token if compromised
# https://huggingface.co/settings/tokens
```

### 4. **Don't Commit Tokens to Git**

```python
# ✅ GOOD: Store in Colab secrets
from google.colab import userdata
token = userdata.get('HF_TOKEN')

# ❌ BAD: Hardcode in script
token = "hf_xxx..."  # NEVER DO THIS
```

## Running Evaluation from Colab with HF Hub Models

### Quick Start: Evaluation in Colab

```python
# 1. Setup
from google.colab import drive, userdata
drive.mount('/content/drive')

# 2. Login
from huggingface_hub import login
login(token=userdata.get('HF_TOKEN'))

# 3. Clone evaluation repo
!git clone https://github.com/BabyLM/evaluation-pipeline-2025.git
%cd evaluation-pipeline-2025

# 4. Install dependencies
!pip install -r requirements.txt

# 5. Run evaluation!
!./eval_zero_shot_fast.sh \
    your-org/babylm-energy-diffusion-10m-private \
    main \
    causal
```

### Using Your Models from HF Hub

The evaluation harness **automatically works with HF Hub**:

```bash
# Model is on HF Hub, just pass the path
./eval_zero_shot_fast.sh \
    "your-org/babylm-energy-diffusion-10m-private" \  # HF Hub path
    "chck_10M" \      # Branch/checkpoint
    "causal"          # Architecture type
```

**How it works:**
1. Harness calls `AutoModel.from_pretrained(YOUR_HF_PATH)`
2. Transforms downloads from HF Hub automatically
3. Uses your authentication token
4. Evaluates and saves results

### Evaluation Workflow

```python
# Step 1: Download checkpoint (if testing locally)
model = AutoModelForCausalLM.from_pretrained(
    "your-org/babylm-energy-diffusion-10m-private",
    revision="chck_10M",
    token=HF_TOKEN
)

# Step 2: Run evaluation harness
# The harness loads models via HF paths, so just pass the path!
import subprocess

result = subprocess.run([
    "bash", "eval_zero_shot_fast.sh",
    "your-org/babylm-energy-diffusion-10m-private",
    "chck_10M",
    "causal"
])

# Results saved to: results/your-org/babylm-energy-diffusion-10m-private/chck_10M/
```

### Downloading Results from Colab

```python
# Results are saved locally in Colab
# Transfer to Drive
!cp -r results /content/drive/MyDrive/BabyLM/results/

# Or download via Colab file browser
# Right-click on results/ folder → Download
```

## Privacy vs Public Requirements

### What Can Stay Private?

**Private:**
- ✅ Intermediate checkpoints during training
- ✅ Debugging/experimental branches
- ✅ Models before submission
- ✅ Student collaboration repos

**Must Be Public:**
- ❌ Final submission (BabyLM requirement)
- ❌ Published papers (reproducibility)
- ❌ Competition submissions (leaderboard)

### Migration Strategy

```python
# When ready to submit, copy to public repo
from huggingface_hub import create_repo, upload_folder, snapshot_download

# Create public submission repo
create_repo(
    "BabyLM-community/babylm-energy-diffusion-10m-final",
    private=False  # Public for submission
)

# Download from private
snapshot_download(
    repo_id="your-org/babylm-energy-diffusion-10m-private",
    revision="main"  # Final checkpoint
)

# Upload to public
upload_folder(
    folder_path="downloaded_model",
    repo_id="BabyLM-community/babylm-energy-diffusion-10m-final"
)
```

## Cost Breakdown

### Free Tier is Usually Sufficient

For 10M track:
- 10-20 checkpoints
- ~500MB each = 10GB total
- ✅ Well within 100GB free limit

For strict track:
- 20-30 checkpoints
- ~5GB each = 100-150GB total
- ⚠️  May exceed free tier
- 💡 Solution: Delete old checkpoints after eval

### When You Might Need Pro

```python
# If you hit storage limits:
from huggingface_hub import delete_branch

# Delete old checkpoints
delete_branch(
    repo_id="your-org/babylm-energy-diffusion-10m",
    branch="chck_1M"  # No longer needed
)

# Or upgrade to Pro ($9/month) for 100GB
```

## Authentication in Colab

### Option 1: Notebook Secrets (Recommended)

```python
from google.colab import userdata

# In notebook
token = userdata.get('HF_TOKEN')

from huggingface_hub import login
login(token=token)
```

**Setup:**
1. Click 🔒 icon in Colab sidebar
2. Add secret: `HF_TOKEN`
3. Paste your token from https://huggingface.co/settings/tokens

### Option 2: Interactive Login

```python
from huggingface_hub import login

# One-time setup
login()  # Opens browser, enter credentials

# Token saved for future sessions
```

### Option 3: Environment Variable

```python
import os
os.environ['HF_TOKEN'] = "hf_xxx..."

from huggingface_hub import login
login()
```

## Quick Reference: Security Checklist

- [ ] Create private HF repo for development
- [ ] Add partner as collaborator
- [ ] Store HF token in Colab secrets (not code)
- [ ] Use org account for shared repos
- [ ] Only publish final model (BabyLM requirement)
- [ ] Rotate tokens if shared outside team
- [ ] Monitor storage usage
- [ ] Delete old checkpoints to stay within limits

## Common Gotchas

### Gotcha 1: Missing Token for Private Repo
```python
# Error: Repository not found
# Fix: Add token parameter
model = AutoModel.from_pretrained(
    "your-org/private-model",
    token=HF_TOKEN  # Required!
)
```

### Gotcha 2: Collaborator Can't Access
```python
# Fix: Make sure they accepted invitation
# Check: https://huggingface.co/settings/organizations
```

### Gotcha 3: Out of Storage
```python
# Check usage
from huggingface_hub import whoami
info = whoami()
print(f"Used: {info['used_storage']} / {info['available_storage']}")

# Clean up
delete_branch("your-org/model", "chck_1M")  # Remove old checkpoint
```

## Summary

**Security:**
- ✅ Private repos are free and fully secure
- ✅ Only collaborators can access
- ✅ Tokens never stored in code
- ✅ Organization accounts for team access

**Storage:**
- ✅ 100GB free for ~20 checkpoints
- ✅ Each checkpoint is a separate branch
- ✅ Easy to delete old ones
- ✅ Upgrade to Pro if needed ($9/month)

**Colab Integration:**
- ✅ Just pass HF Hub path to evaluation harness
- ✅ Automatic download/authentication
- ✅ No need to sync files manually
- ✅ Results saved locally

**Bottom Line:** Keep work private during development, make public for submission. HF Hub handles everything seamlessly!

