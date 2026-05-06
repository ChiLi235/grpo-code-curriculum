"""
Evaluate a saved checkpoint against MBPP sanitized test split.

Usage:
    python eval_checkpoint.py --checkpoint ./checkpoints/condA/final
    python eval_checkpoint.py --checkpoint ./checkpoints/condA/final --n_problems 100
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# Utilities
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
# Checkpoint loading
# ---------------------------------------------------------------------------

def _load_weights(checkpoint_path: str) -> dict:
    """Load state dict from checkpoint directory, handling shards."""
    index_file = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        from safetensors.torch import load_file
        with open(index_file) as f:
            shard_files = set(json.load(f)["weight_map"].values())
        sd = {}
        for shard in shard_files:
            sd.update(load_file(os.path.join(checkpoint_path, shard)))
        return sd

    for fname in ["model.safetensors", "pytorch_model.bin"]:
        fpath = os.path.join(checkpoint_path, fname)
        if os.path.exists(fpath):
            if fpath.endswith(".safetensors"):
                from safetensors.torch import load_file
                return load_file(fpath)
            return torch.load(fpath, map_location="cpu", weights_only=True)

    raise FileNotFoundError(f"No weight file found in {checkpoint_path}")


def load_model(checkpoint_path: str):
    """
    Load a trained checkpoint. Handles two formats:
      1. PEFT adapter save (has adapter_config.json) — saved by the callback via trainer.model
      2. Full model save with LoRA baked in — saved by the final model.save_pretrained()
    """
    print(f"Loading base model ...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    if os.path.exists(os.path.join(checkpoint_path, "adapter_config.json")):
        print("PEFT adapter checkpoint detected — loading adapters ...")
        from peft import PeftModel
        return PeftModel.from_pretrained(base, checkpoint_path)

    print("Full model checkpoint with LoRA baked in — applying LoRA config + loading weights ...")
    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=LORA_TARGET_MODULES,
    )
    get_peft_model(base, lora_cfg)  # modifies base in-place to give it LoRA layers

    sd = _load_weights(checkpoint_path)
    missing, unexpected = base.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"  {len(unexpected)} unexpected keys ignored")
    if missing:
        print(f"  WARNING: {len(missing)} keys missing — checkpoint may be incomplete")
    return base


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_mbpp(model, tokenizer, test_ds, n_problems: int = 100) -> float:
    model.eval()
    passed = 0
    subset = list(test_ds)[:n_problems]
    for i, prob in enumerate(subset):
        sig = get_signature(prob.get("code", ""))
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
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(subset)}] accuracy so far: {passed/(i+1):.4f}")
    return passed / len(subset)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to saved checkpoint directory")
    parser.add_argument("--n_problems", type=int, default=None)
    args = parser.parse_args()

    print(f"Checkpoint: {args.checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(args.checkpoint)

    print("\nLoading MBPP sanitized test split ...")
    test_ds = load_dataset("google-research-datasets/mbpp", "sanitized")["test"]
    print(f"  {len(test_ds)} problems total, evaluating first {args.n_problems}\n")

    n = args.n_problems or len(test_ds)
    pass_rate = evaluate_mbpp(model, tokenizer, test_ds, n_problems=n)
    print(f"\nMBPP pass@1 = {pass_rate:.4f}  ({int(pass_rate * n)}/{n})")


if __name__ == "__main__":
    main()
