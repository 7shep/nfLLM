"""Merge the trained LoRA adapter into the base model and save bf16 safetensors for `ollama create`.

Usage: python train/merge_lora.py [--adapter models/lora-qwen3b] [--out models/merged-qwen3b]
Runs on CPU (needs ~8 GB RAM); the GPU is not used.
"""
import argparse
import os
import shutil

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--base", default=os.path.join(ROOT, "models", "qwen2.5-3b-instruct"))
p.add_argument("--adapter", default=os.path.join(ROOT, "models", "lora-qwen3b"))
p.add_argument("--out", default=os.path.join(ROOT, "models", "merged-qwen3b"))
args = p.parse_args()

model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.save_pretrained(args.out, safe_serialization=True)
AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
# transformers 5 nests rope_theta under rope_parameters; Ollama's importer reads only the top-level
# key and silently falls back to the wrong value (garbage output). The architecture is unchanged,
# so ship the base model's config.
shutil.copy(os.path.join(args.base, "config.json"), os.path.join(args.out, "config.json"))
print("merged model saved to", args.out)
