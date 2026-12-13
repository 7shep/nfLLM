"""QLoRA fine-tune of Qwen2.5-3B-Instruct on the football play-calling SFT chats.

    .venv\\Scripts\\python train/train_qlora.py                      # 2 epochs
    .venv\\Scripts\\python train/train_qlora.py --max-steps 8 --limit-val 8 --out models/lora-smoke

Reads data/sft/train.jsonl and data/sft/val.jsonl, renders each chat with the Qwen chat
template (tools included), and trains only on assistant tokens. Writes the LoRA adapter
and tokenizer to --out. Loads the base model from models/qwen2.5-3b-instruct only (no network).
"""
import os

os.environ["USE_HUB_KERNELS"] = "NO"  # must be set before transformers is imported
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # less fragmentation on 8 GB

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "qwen2.5-3b-instruct")
DATA_DIR = os.path.join(ROOT, "data", "sft")
DEFAULT_OUT = os.path.join(ROOT, "models", "lora-qwen3b")

MAX_LEN = 3072
GRAD_ACCUM = 16
LR = 2e-4
WARMUP_RATIO = 0.03
EVAL_EVERY = 50
SEED = 42
IGNORE = -100

ASSISTANT_HEADER = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"


def load_jsonl(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def assistant_char_spans(text):
    """(start, end) character spans of each assistant turn's body, excluding the header
    and including the closing <|im_end|>."""
    spans, pos = [], 0
    while True:
        h = text.find(ASSISTANT_HEADER, pos)
        if h < 0:
            return spans
        start = h + len(ASSISTANT_HEADER)
        end = text.find(IM_END, start)
        if end < 0:
            raise ValueError("assistant turn without <|im_end|>")
        end += len(IM_END)
        spans.append((start, end))
        pos = end


def build_example(tokenizer, chat, max_len=MAX_LEN):
    """Render one chat and mask every token except assistant bodies (+ <|im_end|>).

    Returns {"input_ids": [...], "labels": [...]} of equal length. Truncates to max_len as a
    guard (the data never reaches it).
    """
    text = tokenizer.apply_chat_template(chat["messages"], tools=chat["tools"], tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = assistant_char_spans(text)
    input_ids, labels = [], []
    j = 0
    for tok_id, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]):
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        trained = j < len(spans) and spans[j][0] <= s and e <= spans[j][1]
        input_ids.append(tok_id)
        labels.append(tok_id if trained else IGNORE)
    return {"input_ids": input_ids[:max_len], "labels": labels[:max_len]}


def collate(batch, pad_id):
    import torch

    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def trained_positions(labels):
    """Bool mask (B, L): True at position i when token i+1 is trained. Logits are computed
    only there, so the 152k-vocab logits cover ~assistant tokens instead of the whole chat."""
    import torch

    keep = torch.zeros_like(labels, dtype=torch.bool)
    keep[:, :-1] = labels[:, 1:] != IGNORE
    return keep


def make_trainer_class():
    import torch.nn.functional as F
    from transformers import Trainer

    class AssistantOnlyTrainer(Trainer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = False  # we return a per-chat mean; Trainer divides by GRAD_ACCUM

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            keep = trained_positions(labels)
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        logits_to_keep=keep)
            targets = labels[:, 1:][keep[:, :-1]]
            loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), targets)
            return (loss, out) if return_outputs else loss

    return AssistantOnlyTrainer


def make_callbacks():
    from transformers import TrainerCallback

    class Monitor(TrainerCallback):
        def __init__(self):
            self.losses, self.step_secs, self._t0 = [], [], None

        def on_step_begin(self, args, state, control, **kw):
            import torch

            torch.cuda.synchronize()
            self._t0 = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            import torch

            torch.cuda.synchronize()
            self.step_secs.append(time.perf_counter() - self._t0)
            if state.global_step % EVAL_EVERY == 0:
                torch.cuda.empty_cache()  # free training scratch before the eval pass

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs:
                self.losses.append(float(logs["loss"]))
                print(f"step {state.global_step} train_loss {logs['loss']:.4f}", flush=True)
            if "eval_loss" in logs:
                print(f"step {state.global_step} eval_loss {logs['eval_loss']:.4f}", flush=True)

    return Monitor()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=None, help="overrides --epochs (smoke runs)")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--limit-val", type=int, default=None, help="use only the first N val chats")
    args = p.parse_args(argv)

    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments

    torch.manual_seed(SEED)
    sys.stdout.reconfigure(encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    train_rows = load_jsonl("train.jsonl")
    val_rows = load_jsonl("val.jsonl")
    if args.limit_val is not None:
        val_rows = val_rows[: args.limit_val]
    train_ds = [build_example(tok, r) for r in train_rows]
    val_ds = [build_example(tok, r) for r in val_rows]
    print(f"train chats {len(train_ds)}, val chats {len(val_ds)}, "
          f"max tokens {max(len(x['input_ids']) for x in train_ds + val_ds)}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0},
        local_files_only=True, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    print(f"gradient checkpointing active: {bool(getattr(model, 'is_gradient_checkpointing', False))}")

    steps_per_epoch = math.ceil(len(train_ds) / GRAD_ACCUM)
    total_steps = args.max_steps if args.max_steps else steps_per_epoch * args.epochs
    targs = TrainingArguments(
        output_dir=os.path.join(ROOT, "models", "_trainer_tmp"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=math.ceil(WARMUP_RATIO * total_steps),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=EVAL_EVERY,
        save_strategy="steps",
        save_steps=EVAL_EVERY,
        save_total_limit=3,  # LoRA checkpoints are small; keep the last 3 so a crash loses little
        bf16=True,
        gradient_checkpointing=False,  # enabled by prepare_model_for_kbit_training above
        optim="paged_adamw_8bit",
        seed=SEED,
        data_seed=SEED,
        report_to="none",
        prediction_loss_only=True,  # eval keeps no logits
        remove_unused_columns=False,
        disable_tqdm=True,
    )
    monitor = make_callbacks()
    trainer = make_trainer_class()(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=lambda b: collate(b, tok.pad_token_id),
        callbacks=[monitor],
    )
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    torch.cuda.empty_cache()
    final = trainer.evaluate()
    print(f"final eval_loss {final['eval_loss']:.4f}")

    losses = monitor.losses
    if not losses or not all(math.isfinite(x) for x in losses):
        raise SystemExit(f"non-finite or missing train loss: {losses}")
    print(f"train_loss first step {losses[0]:.4f}, last step {losses[-1]:.4f}")

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter and tokenizer to {args.out}")

    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    reserved_gib = torch.cuda.max_memory_reserved() / 2**30
    # The first step includes CUDA warm-up, so skip it when there is more than one step.
    timed = monitor.step_secs[1:] or monitor.step_secs
    sec_per_step = sum(timed) / len(timed)
    full_steps = math.ceil(len(train_rows) / GRAD_ACCUM) * 2
    print(f"peak VRAM allocated {peak_gib:.2f} GiB, reserved {reserved_gib:.2f} GiB")
    print(f"sec per optimizer step {sec_per_step:.2f} (over {len(timed)} steps)")
    print(f"estimated full 2-epoch time {sec_per_step * full_steps / 60:.1f} min "
          f"({full_steps} steps = ceil({len(train_rows)}/{GRAD_ACCUM})*2)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
