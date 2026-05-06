"""
Phase 1: Failure taxonomy for HumanEval and MBPP baseline results.

Run this AFTER run_baseline.py. It re-executes each failed solution,
captures the exception, and classifies it into:

  syntax_error       — SyntaxError / IndentationError
  name_error         — undefined variable / function
  type_error         — wrong type passed to operation
  attribute_error    — method doesn't exist on object
  import_error       — missing module
  value_error        — bad value passed to stdlib function
  timeout            — execution exceeded time limit
  edge_case_failure  — AssertionError on empty/None/zero/boundary input
  wrong_output       — AssertionError on normal input (logic error)
  other_runtime      — any other exception

Usage:
    python analyze_failures.py --results_dir ./results
    python analyze_failures.py --results_dir ./results --n_inspect 20
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import wandb
from human_eval.data import read_problems

# Tokens in the failing input / error message that suggest an edge case
EDGE_TOKENS = ["empty", "[]", "{}", "()", "''", '""', "None", "null", ", 0", "(0", "[0"]

EXCEPTION_MAP = {
    "SyntaxError":      "syntax_error",
    "IndentationError": "syntax_error",
    "NameError":        "name_error",
    "TypeError":        "type_error",
    "AttributeError":   "attribute_error",
    "ImportError":      "import_error",
    "ModuleNotFoundError": "import_error",
    "ValueError":       "value_error",
    "TimeoutError":     "timeout",
    "AssertionError":   "wrong_output",  # refined below
}


def classify(error_msg: str, context: str = "") -> str:
    for exc, cat in EXCEPTION_MAP.items():
        if exc in error_msg:
            if cat == "wrong_output" and any(t in error_msg or t in context for t in EDGE_TOKENS):
                return "edge_case_failure"
            return cat
    if error_msg:
        return "other_runtime"
    return "unknown"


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
        return False, "TimeoutError: execution exceeded limit"
    finally:
        os.unlink(tmp)


# ---------------------------------------------------------------------------
# HumanEval
# ---------------------------------------------------------------------------

def analyze_humaneval(results_dir: str, n_inspect: int) -> dict:
    greedy_file = os.path.join(results_dir, "humaneval_greedy.jsonl")
    if not os.path.exists(greedy_file):
        print(f"[skip] {greedy_file} not found")
        return {}

    problems = read_problems()

    completions = {}
    with open(greedy_file) as f:
        for line in f:
            s = json.loads(line)
            completions[s["task_id"]] = s["completion"]

    failures = []
    for task_id, prob in problems.items():
        code = prob["prompt"] + "\n" + completions.get(task_id, "") + "\n\n" + prob["test"]
        ok, err = run_code(code)
        if not ok:
            cat = classify(err, prob["prompt"])
            failures.append({
                "task_id": task_id,
                "category": cat,
                "error": err[:400],
                "completion_preview": completions.get(task_id, "")[:200],
            })

    counts = Counter(f["category"] for f in failures)
    total = len(problems)

    print(f"\n{'='*55}")
    print(f"HumanEval failure taxonomy  ({len(failures)}/{total} failed)")
    print(f"{'='*55}")
    for cat, n in counts.most_common():
        print(f"  {cat:<25}  {n:3d}  ({n/total*100:.1f}%)")

    print(f"\n--- Inspecting first {min(n_inspect, len(failures))} failures ---")
    for f in failures[:n_inspect]:
        print(f"\n  [{f['task_id']}]  {f['category']}")
        print(f"  error  : {f['error'][:120]}")
        print(f"  code   : {f['completion_preview'][:100]}")

    return {"humaneval_failures": failures, "humaneval_counts": dict(counts)}


# ---------------------------------------------------------------------------
# MBPP
# ---------------------------------------------------------------------------

def analyze_mbpp(results_dir: str, n_inspect: int) -> dict:
    results_file = os.path.join(results_dir, "mbpp_results.json")
    if not os.path.exists(results_file):
        print(f"[skip] {results_file} not found")
        return {}

    with open(results_file) as f:
        results = json.load(f)

    failures = [r for r in results if not r["passed"]]
    total = len(results)

    categorized = []
    for r in failures:
        cat = classify(r.get("error", ""), r["prompt"])
        categorized.append({**r, "category": cat})

    counts = Counter(r["category"] for r in categorized)

    print(f"\n{'='*55}")
    print(f"MBPP failure taxonomy  ({len(failures)}/{total} failed)")
    print(f"{'='*55}")
    for cat, n in counts.most_common():
        print(f"  {cat:<25}  {n:3d}  ({n/total*100:.1f}%)")

    print(f"\n--- Inspecting first {min(n_inspect, len(categorized))} failures ---")
    for r in categorized[:n_inspect]:
        print(f"\n  [task {r['task_id']}]  {r['category']}")
        print(f"  problem: {r['prompt'][:100]}")
        print(f"  error  : {r.get('error','')[:120]}")

    return {"mbpp_failures": categorized, "mbpp_counts": dict(counts)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--n_inspect", type=int, default=30)
    parser.add_argument("--wandb_project", default="llm-rl-coding-agent")
    args = parser.parse_args()

    he = analyze_humaneval(args.results_dir, args.n_inspect)
    mb = analyze_mbpp(args.results_dir, args.n_inspect)

    report = {
        "humaneval_taxonomy": he.get("humaneval_counts", {}),
        "mbpp_taxonomy": mb.get("mbpp_counts", {}),
    }
    report_path = os.path.join(args.results_dir, "failure_taxonomy.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nTaxonomy report → {report_path}")

    run = wandb.init(
        project=args.wandb_project,
        name="phase1-failure-analysis",
        tags=["phase1", "failure-analysis"],
    )
    for bench, key in [("humaneval", "humaneval_counts"), ("mbpp", "mbpp_counts")]:
        analysis = he if bench == "humaneval" else mb
        counts = analysis.get(key, {})
        total = sum(counts.values()) or 1
        for cat, n in counts.items():
            wandb.log({f"{bench}_failures/{cat}_rate": n / total})

    artifact = wandb.Artifact("failure-taxonomy", type="analysis")
    artifact.add_file(report_path)
    run.log_artifact(artifact)
    run.finish()


if __name__ == "__main__":
    main()
