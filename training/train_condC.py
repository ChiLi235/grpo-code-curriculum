"""
Phase 4 — Condition C: Self-Generated Curriculum + Shaped Reward + GRPO

Identical to Condition B except the reward function gives partial credit:

    reward = 0.0                           # code crashes / syntax error
           + 0.2                           # code runs without crashing
           + 0.3 * (tests_passed / total)  # partial credit per test
           + 0.5                           # bonus if ALL tests pass
    # max = 1.0

Requires the same pre-generated problem pool as Condition B:
    python generate_problems.py --output_file ./problems/pool.json

Then run training:
    python train_condC.py --pool_file ./problems/pool.json
    python train_condC.py --pool_file ./problems/pool.json --resume_from_checkpoint ./checkpoints/condC/checkpoint-200
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import boto3
import torch
import wandb
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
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


def run_single_test(code: str, test: str, timeout: int = 10) -> bool:
    """Run code + one assertion. Returns True if it passes."""
    return run_code(code + "\n\n" + test, timeout=timeout)[0]


def extract_code(text: str) -> str:
    md = re.search(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
    if md:
        return md.group(1).strip()
    for i, line in enumerate(text.splitlines()):
        if line.startswith(("def ", "from ", "import ", "class ")):
            return "\n".join(text.splitlines()[i:])
    return text.strip()


# ---------------------------------------------------------------------------
# Shaped reward
# ---------------------------------------------------------------------------

def shaped_reward(completions, prompts, test_cases, **kwargs) -> list[float]:
    """
    Shaped reward with partial credit per test case.

    Breakdown:
      0.0   — code crashes (SyntaxError, NameError, etc.)
      0.2   — code runs without crashing
      +0.3 * (tests_passed / total_tests)  — partial credit
      +0.5  — bonus for passing ALL tests (total = 1.0)

    Logs reward_hacking_rate to wandb: fraction of rollouts that
    "run without crashing" but pass zero tests (classic shaped-reward hack).
    """
    rewards        = []
    runs_ok_count  = 0
    full_pass_count = 0
    zero_test_runs  = 0   # ran without crash but 0 tests pass → reward hacking signal

    for completion, tests in zip(completions, test_cases):
        code = extract_code(completion)

        # Step 1: does the code run at all?
        runs_ok, _ = run_code(code + "\n\npass", timeout=5)
        if not runs_ok:
            rewards.append(0.0)
            continue

        runs_ok_count += 1

        # Step 2: how many individual tests pass?
        passed = sum(run_single_test(code, t) for t in tests)
        total  = len(tests)

        if passed == total:
            rewards.append(1.0)
            full_pass_count += 1
        else:
            partial = 0.2 + 0.3 * (passed / total)
            rewards.append(partial)
            if passed == 0:
                zero_test_runs += 1

    # Log reward hacking signal every batch
    n = len(completions)
    wandb.log({
        "reward/mean":              sum(rewards) / n,
        "reward/full_pass_rate":    full_pass_count / n,
        "reward/runs_ok_rate":      runs_ok_count / n,
        "reward/zero_test_run_rate": zero_test_runs / n,
    }, commit=False)

    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    return [0.1 if re.search(r"```(?:python)?\n.*?```", c, re.DOTALL) else 0.0
            for c in completions]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_pool(pool_file: str) -> list[dict]:
    with open(pool_file) as f:
        pool = json.load(f)
    print(f"Loaded {len(pool)} problems from {pool_file}")
    return pool


def pool_to_dataset(pool: list[dict], tokenizer) -> Dataset:
    rows = []
    for prob in pool:
        messages = [{"role": "user", "content": (
            f"Write a Python function to solve:\n\n{prob['description']}\n\n"
            f"Use exactly this function signature:\n{prob['function_signature']}\n\n"
            f"Output only the complete, runnable function."
        )}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append({
            "prompt":     prompt,
            "test_cases": prob["test_cases"],
            "topic":      prob["topic"],
        })
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# Evaluation on MBPP test split
# ---------------------------------------------------------------------------

def get_signature(code: str) -> str:
    for line in code.splitlines():
        if line.startswith("def "):
            return line.rstrip(": ") + ":"
    return ""


def evaluate_mbpp(model, tokenizer, test_ds, n_problems: int = 100) -> float:
    model.eval()
    passed = 0
    for prob in list(test_ds)[:n_problems]:
        sig  = get_signature(prob.get("code", ""))
        msgs = [{"role": "user", "content": (
            f"Write a Python function to solve:\n\n{prob['prompt']}\n\n"
            f"Use exactly this signature:\n{sig}\n\nOutput only the complete function."
        )}]
        text      = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs    = tokenizer(text, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        raw        = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        code       = extract_code(raw)
        imports    = prob.get("test_imports", [])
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

def save_checkpoint_to_s3(local_dir: str, step, bucket: str):
    if not bucket:
        print("  [checkpoint] S3_BUCKET not set, skipping")
        return
    s3     = boto3.client("s3")
    prefix = f"condC/checkpoint-{step}"
    for path in Path(local_dir).rglob("*"):
        if path.is_file():
            s3.upload_file(str(path), bucket, f"{prefix}/{path.relative_to(local_dir)}")
    print(f"  [checkpoint] s3://{bucket}/{prefix}")


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------

class EvalAndCheckpointCallback(TrainerCallback):
    def __init__(self, model, tokenizer, test_ds, output_dir, eval_every=100, s3_bucket=""):
        self.model      = model
        self.tokenizer  = tokenizer
        self.test_ds    = test_ds
        self.output_dir = output_dir
        self.eval_every = eval_every
        self.s3_bucket  = s3_bucket

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.eval_every != 0:
            return
        step = state.global_step
        print(f"\n[step {step}] Running MBPP eval ...")
        pass_rate = evaluate_mbpp(self.model, self.tokenizer, self.test_ds, n_problems=len(self.test_ds))
        print(f"[step {step}] MBPP pass@1 = {pass_rate:.4f}")
        wandb.log({"eval/mbpp_pass@1": pass_rate, "train/step": step})

        ckpt_dir = os.path.join(self.output_dir, f"checkpoint-{step}")
        self.model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        save_checkpoint_to_s3(ckpt_dir, step, self.s3_bucket)
        shutil.rmtree(ckpt_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id",     default=MODEL_ID)
    parser.add_argument("--pool_file",    required=True,
                        help="Path to pool.json from generate_problems.py")
    parser.add_argument("--output_dir",   default="./checkpoints/condC")
    parser.add_argument("--num_rollouts", type=int,   default=4)
    parser.add_argument("--lr",           type=float, default=1e-5)
    parser.add_argument("--beta",         type=float, default=0.04)
    parser.add_argument("--max_steps",    type=int,   default=500)
    parser.add_argument("--eval_every",   type=int,   default=100)
    parser.add_argument("--wandb_project",default="llm-rl-coding-agent")
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    wandb.init(
        project=args.wandb_project,
        name="condC-grpo",
        config=vars(args),
        tags=["phase4", "condC", "shaped-reward", "self-generated"],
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

    from datasets import load_dataset
    test_ds = load_dataset("google-research-datasets/mbpp", "sanitized")["test"]
    print(f"MBPP test split: {len(test_ds)} problems")

    pool          = load_pool(args.pool_file)
    train_dataset = pool_to_dataset(pool, tokenizer)
    print(f"Training on {len(train_dataset)} self-generated problems")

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
        model=model,
        tokenizer=tokenizer,
        test_ds=test_ds,
        output_dir=args.output_dir,
        eval_every=args.eval_every,
        s3_bucket=S3_BUCKET,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[shaped_reward, format_reward],
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[callback],
    )
    callback.model = trainer.model

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print("\nFinal MBPP evaluation ...")
    final_pass = evaluate_mbpp(model, tokenizer, test_ds, n_problems=len(list(test_ds)))
    print(f"Final MBPP pass@1 = {final_pass:.4f}")
    wandb.log({"eval/final_mbpp_pass@1": final_pass})

    final_dir = os.path.join(args.output_dir, "final")
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    save_checkpoint_to_s3(final_dir, "final", S3_BUCKET)
    shutil.rmtree(final_dir, ignore_errors=True)
    wandb.finish()


if __name__ == "__main__":
    main()
