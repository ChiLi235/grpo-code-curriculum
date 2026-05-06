"""
Phase 1: Baseline evaluation of Qwen2.5-Coder-3B-Instruct on HumanEval and MBPP.

Metrics:
  - HumanEval pass@1 (greedy, temperature=0)
  - HumanEval pass@10 (sampling, temperature=0.8)
  - MBPP pass@1 (greedy)

All results are logged to wandb and saved as JSON/JSONL in --output_dir.

Usage:
    python run_baseline.py
    python run_baseline.py --output_dir ./results --n_sampling 10
    python run_baseline.py --skip_mbpp       # HumanEval only
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import wandb
from datasets import load_dataset
from math import comb

from human_eval.data import read_problems
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(model_id: str):
    print(f"Loading {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"Model on GPU. VRAM used: {allocated:.1f} GB")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert Python programmer. "
    "When asked to complete a function, output the COMPLETE function "
    "including the def line, docstring, and implementation."
)


def generate_completions(
    model,
    tokenizer,
    prompt: str,
    n: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
) -> list[str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Complete this Python function:\n\n```python\n{prompt}\n```",
        },
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    completions = []
    for _ in range(n):
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
                top_p=0.95 if temperature > 0 else None,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        completions.append(raw)

    return completions


def extract_complete_function(generated: str) -> str:
    """
    Extract the complete Python function from model output.
    Strips markdown fences; falls back to returning the raw text.
    """
    text = generated.strip()
    md_match = re.search(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
    if md_match:
        return md_match.group(1).strip()
    # No markdown — find the first def/import line and take from there
    for i, line in enumerate(text.splitlines()):
        if line.startswith(("def ", "from ", "import ", "class ")):
            return "\n".join(text.splitlines()[i:])
    return text


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator. n=total samples, c=correct, k=k."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


# ---------------------------------------------------------------------------
# HumanEval
# ---------------------------------------------------------------------------

def run_humaneval(model, tokenizer, output_dir: str, n_sampling: int = 10) -> dict:
    """
    Evaluate on HumanEval by extracting the complete function and running
    it directly against each problem's test suite. Avoids the prompt+completion
    concatenation approach which breaks with instruction-tuned models.
    """
    problems = read_problems()
    n = len(problems)
    print(f"\n{'='*50}")
    print(f"HumanEval  ({n} problems)")
    print(f"{'='*50}")
    os.makedirs(output_dir, exist_ok=True)

    # pass@1 — greedy
    print("pass@1  greedy decoding ...")
    greedy_results, t0 = [], time.time()
    for i, (task_id, prob) in enumerate(problems.items()):
        raw = generate_completions(model, tokenizer, prob["prompt"], n=1, temperature=0.0)[0]
        code = extract_complete_function(raw)
        test_code = code + "\n\n" + prob["test"]
        ok, err = _run_code_subprocess(test_code)
        greedy_results.append({"task_id": task_id, "code": code, "passed": ok, "error": err})
        if (i + 1) % 25 == 0:
            passing = sum(r["passed"] for r in greedy_results)
            print(f"  {i+1}/{n}  pass so far: {passing/(i+1):.4f}  ({time.time()-t0:.0f}s)")

    greedy_pass1 = sum(r["passed"] for r in greedy_results) / n
    print(f"  greedy pass@1 = {greedy_pass1:.4f}")

    greedy_file = os.path.join(output_dir, "humaneval_greedy.json")
    with open(greedy_file, "w") as f:
        json.dump(greedy_results, f, indent=2)

    return {
        "humaneval/greedy_pass@1": greedy_pass1,
        "_humaneval_greedy_file": greedy_file,
    }


# ---------------------------------------------------------------------------
# MBPP
# ---------------------------------------------------------------------------

def _run_code_subprocess(code: str, timeout: int = 10) -> tuple[bool, str]:
    """Execute code in an isolated subprocess. Returns (passed, error_msg)."""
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
        return False, "TimeoutError: execution exceeded limit"
    finally:
        os.unlink(tmp)


def _extract_code_block(text: str) -> str:
    """Pull code from markdown fences, or return raw text."""
    md = re.search(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
    if md:
        return md.group(1).strip()
    return text.strip()


def run_mbpp(model, tokenizer, output_dir: str) -> dict:
    dataset = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    n = len(dataset)
    print(f"\n{'='*50}")
    print(f"MBPP  ({n} problems, sanitized test split)")
    print(f"{'='*50}")
    os.makedirs(output_dir, exist_ok=True)

    def _get_signature(code: str) -> str:
        for line in code.splitlines():
            if line.startswith("def "):
                return line.rstrip(": ") + ":"
        return ""

    results, passed, t0 = [], 0, time.time()
    for i, prob in enumerate(dataset):
        sig = _get_signature(prob.get("code", ""))
        prompt = (
            f"Write a Python function to solve:\n\n{prob['prompt']}\n\n"
            f"Use exactly this function signature:\n{sig}\n\n"
            f"Output only the complete, runnable function."
        )
        raw = generate_completions(model, tokenizer, prompt, n=1, temperature=0.0)[0]
        code = _extract_code_block(raw)
        imports = "\n".join(prob.get("test_imports", []))
        test_code = (imports + "\n\n" if imports else "") + code + "\n\n" + "\n".join(prob["test_list"])
        ok, err = _run_code_subprocess(test_code, timeout=10)
        passed += int(ok)
        results.append({
            "task_id": prob["task_id"],
            "prompt": prob["prompt"],
            "generated_code": code,
            "test_list": prob["test_list"],
            "passed": ok,
            "error": err,
        })
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n}  pass so far: {passed/(i+1):.4f}  ({time.time()-t0:.0f}s)")

    pass_rate = passed / n
    print(f"  MBPP pass@1 = {pass_rate:.4f}  ({passed}/{n})")

    out_file = os.path.join(output_dir, "mbpp_results.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    return {
        "mbpp/pass@1": pass_rate,
        "mbpp/passed": passed,
        "mbpp/total": n,
        "_mbpp_results_file": out_file,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./results")
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--n_sampling", type=int, default=10,
                        help="Number of samples per problem for pass@10")
    parser.add_argument("--skip_humaneval", action="store_true")
    parser.add_argument("--skip_mbpp", action="store_true")
    parser.add_argument("--wandb_project", default="llm-rl-coding-agent")
    parser.add_argument("--wandb_run_name", default="phase1-baseline")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    run = wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config={
            "model_id": args.model_id,
            "phase": 1,
            "n_sampling": args.n_sampling,
        },
        tags=["phase1", "baseline"],
    )

    model, tokenizer = load_model_and_tokenizer(args.model_id)
    metrics = {}

    if not args.skip_humaneval:
        he = run_humaneval(model, tokenizer, args.output_dir)
        metrics.update(he)

    if not args.skip_mbpp:
        mb = run_mbpp(model, tokenizer, args.output_dir)
        metrics.update(mb)

    # Save summary (skip internal _keys)
    summary = {k: v for k, v in metrics.items() if not k.startswith("_")}
    summary_path = os.path.join(args.output_dir, "baseline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    wandb.log(summary)

    artifact = wandb.Artifact("baseline-results", type="evaluation")
    for p in Path(args.output_dir).glob("*"):
        if p.is_file():
            artifact.add_file(str(p))
    run.log_artifact(artifact)

    print(f"\n{'='*50}")
    print("FINAL BASELINE SUMMARY")
    print(f"{'='*50}")
    for k, v in summary.items():
        print(f"  {k:<40} {v:.4f}" if isinstance(v, float) else f"  {k:<40} {v}")
    print(f"\nResults saved → {args.output_dir}")
    print(f"wandb run    → {run.url}")

    run.finish()


if __name__ == "__main__":
    main()
