"""
Phase 2 — Condition A: Fixed Benchmark (MBPP) + Binary Reward + GRPO

Training loop:
  1. Sample a problem from MBPP train split
  2. Generate N=8 candidate solutions (GRPO rollouts)
  3. Execute each in a subprocess sandbox
  4. Binary reward: 1.0 if all tests pass, 0.0 otherwise
  5. GRPO advantage + policy gradient update
  6. Evaluate on MBPP test split every 50 steps
  7. Checkpoint to S3 every 50 steps

Usage:
    python train_condA.py
    python train_condA.py --resume_from_checkpoint s3://bucket/condA/checkpoint-200
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import boto3
import torch
import wandb
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
S3_BUCKET = os.environ.get("S3_BUCKET", "")


# ---------------------------------------------------------------------------
# Code execution
# ---------------------------------------------------------------------------

def run_code(code: str, timeout: int = 10) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp = f.name
    try:
        res = subprocess.run(
            [sys.executable, tmp],
            capture_output=True, text=True, timeout=timeout,
        )
        return res.returncode == 0, res.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "TimeoutError"
    finally:
        os.unlink(tmp)


def extract_code(text: str) -> str:
    md = re.search(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
    if md:
        return md.group(1).strip()
    for i, line in enumerate(text.splitlines()):
        if line.startswith(("def ", "from ", "import ", "class ")):
            return "\n".join(text.splitlines()[i:])
    return text.strip()


def get_signature(code: str) -> str:
    for line in code.splitlines():
        if line.startswith("def "):
            return line.rstrip(": ") + ":"
    return ""


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def build_prompt(problem_text: str, signature: str) -> str:
    return (
        f"Write a Python function to solve:\n\n{problem_text}\n\n"
        f"Use exactly this function signature:\n{signature}\n\n"
        f"Output only the complete, runnable function."
    )


def load_mbpp_splits():
    train_ds = load_dataset("google-research-datasets/mbpp", "full")["train"]
    test_ds  = load_dataset("google-research-datasets/mbpp", "sanitized")["test"]
    return train_ds, test_ds


def prepare_train_dataset(train_ds, tokenizer):
    rows = []
    for prob in train_ds:
        sig = get_signature(prob.get("code", ""))
        if not sig:
            continue
        messages = [{"role": "user", "content": build_prompt(prob["text"], sig)}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append({
            "prompt":       prompt,
            "test_list":    prob["test_list"],
            "test_imports": prob.get("test_imports", []),
            "task_id":      prob["task_id"],
        })
    from datasets import Dataset
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# Reward function
# ---------------------------------------------------------------------------

def binary_reward(completions, prompts, test_list, test_imports, **kwargs):
    rewards = []
    for completion, tests, imports in zip(completions, test_list, test_imports):
        code = extract_code(completion)
        import_str = "\n".join(imports) if imports else ""
        test_str   = "\n".join(tests)
        full_code  = (import_str + "\n\n" if import_str else "") + code + "\n\n" + test_str
        ok, _      = run_code(full_code)
        rewards.append(1.0 if ok else 0.0)
    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    return [0.1 if re.search(r"```(?:python)?\n.*?```", c, re.DOTALL) else 0.0
            for c in completions]


# ---------------------------------------------------------------------------
# Evaluation on held-out MBPP test split
# ---------------------------------------------------------------------------

def evaluate_mbpp(model, tokenizer, test_ds, n_problems: int = 100) -> float:
    """Quick eval on first n_problems of MBPP test. Returns pass@1."""
    model.eval()
    passed = 0
    subset = list(test_ds)[:n_problems]

    for prob in subset:
        sig = get_signature(prob.get("code", ""))
        prompt_text = build_prompt(prob["prompt"], sig)
        messages = [{"role": "user", "content": prompt_text}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw  = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        code = extract_code(raw)

        imports   = prob.get("test_imports", [])
        import_str = "\n".join(imports) if imports else ""
        test_str   = "\n".join(prob["test_list"])
        full_code  = (import_str + "\n\n" if import_str else "") + code + "\n\n" + test_str
        ok, _      = run_code(full_code)
        passed    += int(ok)

    model.train()
    return passed / n_problems


# ---------------------------------------------------------------------------
# S3 checkpoint
# ---------------------------------------------------------------------------

def save_checkpoint_to_s3(local_dir: str, step: int, bucket: str):
    if not bucket:
        print("  [checkpoint] S3_BUCKET not set, skipping S3 upload")
        return
    s3 = boto3.client("s3")
    prefix = f"condA/checkpoint-{step}"
    for path in Path(local_dir).rglob("*"):
        if path.is_file():
            key = f"{prefix}/{path.relative_to(local_dir)}"
            s3.upload_file(str(path), bucket, key)
    print(f"  [checkpoint] Uploaded to s3://{bucket}/{prefix}")


# ---------------------------------------------------------------------------
# Custom callback for eval + S3 checkpointing
# ---------------------------------------------------------------------------

from transformers import TrainerCallback

class EvalAndCheckpointCallback(TrainerCallback):
    def __init__(self, model, tokenizer, test_ds, output_dir, eval_every=100, s3_bucket=""):
        self.model       = model
        self.tokenizer   = tokenizer
        self.test_ds     = test_ds
        self.output_dir  = output_dir
        self.eval_every  = eval_every
        self.s3_bucket   = s3_bucket

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.eval_every != 0:
            return

        step = state.global_step
        print(f"\n[step {step}] Running MBPP eval ...")
        pass_rate = evaluate_mbpp(self.model, self.tokenizer, self.test_ds)
        print(f"[step {step}] MBPP pass@1 = {pass_rate:.4f}")
        wandb.log({"eval/mbpp_pass@1": pass_rate, "train/step": step})

        ckpt_dir = os.path.join(self.output_dir, f"checkpoint-{step}")
        self.model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        save_checkpoint_to_s3(ckpt_dir, step, self.s3_bucket)

        # Delete local checkpoint after uploading to S3 to free disk space
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id",     default=MODEL_ID)
    parser.add_argument("--output_dir",   default="./checkpoints/condA")
    parser.add_argument("--num_rollouts", type=int,   default=4)
    parser.add_argument("--lr",           type=float, default=1e-5)
    parser.add_argument("--beta",          type=float, default=0.04)
    parser.add_argument("--max_steps",    type=int,   default=500)
    parser.add_argument("--eval_every",   type=int,   default=100)
    parser.add_argument("--wandb_project",default="llm-rl-coding-agent")
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    wandb.init(
        project=args.wandb_project,
        name="condA-grpo",
        config=vars(args),
        tags=["phase2", "condA", "binary-reward", "fixed-benchmark"],
    )

    print("Loading model ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print("Loading MBPP ...")
    train_ds_raw, test_ds = load_mbpp_splits()
    train_dataset = prepare_train_dataset(train_ds_raw, tokenizer)
    print(f"  Train problems: {len(train_dataset)}")
    print(f"  Test  problems: {len(test_ds)}")

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_rollouts,
        learning_rate=args.lr,
        beta=args.beta,
        max_completion_length=512,
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        temperature=0.8,
        logging_steps=10,
        save_steps=args.eval_every,
        report_to="wandb",
    )

    callback = EvalAndCheckpointCallback(
        model=model,           # placeholder — updated below after trainer wraps it
        tokenizer=tokenizer,
        test_ds=test_ds,
        output_dir=args.output_dir,
        eval_every=args.eval_every,
        s3_bucket=S3_BUCKET,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[binary_reward, format_reward],
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[callback],
    )
    callback.model = trainer.model  # use the PEFT-wrapped model, not the raw one

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Final evaluation
    print("\nFinal MBPP evaluation ...")
    final_pass = evaluate_mbpp(model, tokenizer, test_ds, n_problems=len(list(test_ds)))
    print(f"Final MBPP pass@1 = {final_pass:.4f}")
    wandb.log({"eval/final_mbpp_pass@1": final_pass})

    # Save final model
    final_dir = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    save_checkpoint_to_s3(final_dir, "final", S3_BUCKET)

    wandb.finish()


if __name__ == "__main__":
    main()
