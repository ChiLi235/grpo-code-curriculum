"""
Generate and filter a self-curated problem pool for Condition B/C training.

Run this ONCE before training. Saves the pool to a JSON file that
train_condB.py and train_condC.py load at startup.

Usage:
    python generate_problems.py --output_file ./problems/pool.json
    python generate_problems.py --n_generate 300 --pool_size 100
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

TOPICS = [
    "Hash Maps",
    "Graph Traversal (BFS/DFS)",
    "Dynamic Programming",
    "String Manipulation",
    "Binary Search",
    "Sliding Window",
    "Two Pointers",
    "Recursion & Backtracking",
    "Linked Lists",
    "Stacks & Queues",
    "Tree Traversal",
    "Heaps & Priority Queues",
    "Greedy Algorithms",
    "Interval Merging",
    "Matrix / 2D Array Operations",
    "Bit Manipulation",
    "Prefix Sums",
    "Sorting & Partitioning",
    "Math & Number Theory",
    "Frequency Counting",
    "Divide & Conquer",
    "Memoization",
    "Set Operations",
    "Two Sum Variants",
    "Array Manipulation",
]

GENERATOR_SYSTEM = (
    "You are an expert programming problem designer. "
    "Output only valid JSON with no extra text."
)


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


# ---------------------------------------------------------------------------
# Problem generation
# ---------------------------------------------------------------------------

def build_generator_prompt(topic: str) -> str:
    return f"""Generate a Python coding problem about {topic}.

Requirements:
- Medium difficulty (solvable in 5-15 lines)
- Must specifically require {topic} to solve efficiently
- Include exactly 5 test cases as Python assertion strings covering edge cases

Output this exact JSON format:
{{
  "topic": "{topic}",
  "description": "...",
  "function_signature": "def solve_...(...) -> ...:",
  "test_cases": [
    "assert solve_...(input1) == expected1",
    "assert solve_...(input2) == expected2",
    "assert solve_...(input3) == expected3",
    "assert solve_...(input4) == expected4",
    "assert solve_...(input5) == expected5"
  ]
}}"""


def generate_problem(model, tokenizer, topic: str, max_attempts: int = 3) -> dict | None:
    """Generate one coding problem for the given topic. Returns None if parsing fails."""
    messages = [
        {"role": "system", "content": GENERATOR_SYSTEM},
        {"role": "user",   "content": build_generator_prompt(topic)},
    ]
    text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    for _ in range(max_attempts):
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)

        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            continue
        try:
            prob = json.loads(json_match.group())
            assert "description"        in prob
            assert "function_signature" in prob
            assert "test_cases"         in prob and len(prob["test_cases"]) >= 3
            prob["topic"] = topic
            return prob
        except (json.JSONDecodeError, AssertionError, KeyError):
            continue

    return None


# ---------------------------------------------------------------------------
# Difficulty filter
# ---------------------------------------------------------------------------

def check_pass_rate(problem: dict, model, tokenizer, n: int = 5) -> float:
    """Generate n solutions and return the fraction that pass all tests."""
    messages = [{"role": "user", "content": (
        f"Write a Python function to solve:\n\n{problem['description']}\n\n"
        f"Use exactly this signature:\n{problem['function_signature']}\n\n"
        f"Output only the complete function."
    )}]
    text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    passed = 0
    for _ in range(n):
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=256, do_sample=True,
                temperature=0.8, pad_token_id=tokenizer.eos_token_id,
            )
        raw  = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        code = extract_code(raw)
        ok, _ = run_code(code + "\n\n" + "\n".join(problem["test_cases"]))
        passed += int(ok)

    return passed / n


# ---------------------------------------------------------------------------
# Topic collapse check
# ---------------------------------------------------------------------------

def print_topic_distribution(problems: list[dict]):
    counts = Counter(p["topic"] for p in problems)
    total  = len(problems)
    print(f"\nTopic distribution ({total} problems):")
    for topic, count in counts.most_common():
        pct  = count / total * 100
        flag = "  ⚠ COLLAPSE" if pct > 15 else ""
        print(f"  {topic:<42} {count:3d}  ({pct:.1f}%){flag}")


# ---------------------------------------------------------------------------
# Pool builder
# ---------------------------------------------------------------------------

def build_pool(model, tokenizer, n_generate: int, target_size: int) -> list[dict]:
    topic_counts    = Counter({t: 0 for t in TOPICS})
    pool            = []
    discarded_easy  = 0
    discarded_hard  = 0
    discarded_parse = 0
    t0              = __import__("time").time()

    for i in range(n_generate):
        if len(pool) >= target_size:
            break

        # Inverse-frequency weighted sampling — keeps topic distribution balanced
        weights = [1.0 / (topic_counts[t] + 1) for t in TOPICS]
        topic   = random.choices(TOPICS, weights=weights, k=1)[0]

        prob = generate_problem(model, tokenizer, topic)
        if prob is None:
            discarded_parse += 1
        else:
            pass_rate = check_pass_rate(prob, model, tokenizer, n=5)
            prob["initial_pass_rate"] = round(pass_rate, 3)

            if pass_rate > 0.80:
                discarded_easy += 1
            elif pass_rate < 0.40:
                discarded_hard += 1
            else:
                pool.append(prob)
                topic_counts[topic] += 1

        if (i + 1) % 10 == 0:
            elapsed = __import__("time").time() - t0
            print(f"  [{i+1:3d}/{n_generate}]  pool: {len(pool):3d}  "
                  f"too_easy: {discarded_easy}  too_hard: {discarded_hard}  "
                  f"parse_fail: {discarded_parse}  ({elapsed:.0f}s)")

    return pool


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id",    default=MODEL_ID)
    parser.add_argument("--output_file", default="./problems/pool.json")
    parser.add_argument("--n_generate",  type=int, default=200,
                        help="Max generation attempts")
    parser.add_argument("--pool_size",   type=int, default=80,
                        help="Target number of problems in final pool")
    parser.add_argument("--n_difficulty_samples", type=int, default=10,
                        help="Solutions generated per problem for difficulty check")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    print(f"Loading {args.model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    print(f"\nBuilding pool: {args.n_generate} attempts → target {args.pool_size} problems")
    pool = build_pool(model, tokenizer, args.n_generate, args.pool_size)

    if len(pool) < 10:
        print(f"\n⚠ Pool only has {len(pool)} problems — try increasing --n_generate")
    else:
        print(f"\n✓ Pool complete: {len(pool)} problems")

    print_topic_distribution(pool)

    with open(args.output_file, "w") as f:
        json.dump(pool, f, indent=2)
    print(f"\nSaved to {args.output_file}")

    # Summary stats
    pass_rates = [p["initial_pass_rate"] for p in pool]
    if pass_rates:
        print(f"\nDifficulty stats:")
        print(f"  mean pass rate : {sum(pass_rates)/len(pass_rates):.3f}")
        print(f"  min  pass rate : {min(pass_rates):.3f}")
        print(f"  max  pass rate : {max(pass_rates):.3f}")


if __name__ == "__main__":
    main()
