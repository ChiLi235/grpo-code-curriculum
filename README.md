# GRPO Code Curriculum

Trains Qwen2.5-Coder-3B-Instruct with GRPO reinforcement learning across three conditions to compare fixed-benchmark RL versus self-generated curriculum RL for code generation.

## Objective

**Research question:** Does self-generated curriculum RL produce comparable or better coding ability than fixed-benchmark RL at 3B model scale?

| Condition | Training Data | Reward |
|---|---|---|
| A | MBPP benchmark (fixed) | Binary |
| B | Self-generated problems | Binary |
| C | Self-generated problems | Shaped |

All conditions evaluated on MBPP sanitized test split (257 problems). Metric: pass@1.

## EC2 Setup

**Instance:** `g4dn.xlarge` (T4 16GB VRAM, 32GB RAM)  
**AMI:** Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)  
**Storage:** 100GB gp3 EBS root + NVMe ephemeral at `/opt/dlami/nvme`

```bash
# Move HuggingFace cache and checkpoints to NVMe to avoid root disk full
mv ~/.cache/huggingface /opt/dlami/nvme/huggingface
ln -s /opt/dlami/nvme/huggingface ~/.cache/huggingface

mkdir -p /opt/dlami/nvme/checkpoints
ln -s /opt/dlami/nvme/checkpoints ~/checkpoints
```

**Environment:**

```bash
pip install trl>=0.12.0 torch>=2.0.0 transformers>=4.45.0 \
    accelerate>=0.21.0 datasets>=2.14.0 peft wandb boto3
```

**Required env vars:**

```bash
export S3_BUCKET=your-bucket-name      # for checkpoint uploads
export WANDB_API_KEY=your-key
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Usage

```bash
# Phase 1 — baseline
python baseline_eval/run_baseline.py

# Phase 2 — Condition A
python training/train_condA.py

# Phase 3 — Condition B (generate pool first)
python training/generate_problems.py --output_file ./problems/pool.json
python training/train_condB.py --pool_file ./problems/pool.json

# Phase 4 — Condition C
python training/train_condC.py --pool_file ./problems/pool.json --max_steps 100

# Evaluate a checkpoint
python training/eval_checkpoint.py --checkpoint ./checkpoints/condA/final
```
