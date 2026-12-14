---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-generation
tags: [qwen2.5, lora, qlora, tool-calling, function-calling, nfl, football, ollama]
---

# nfLLM: football-qwen3b v1.0

**Built with Qwen.** A QLoRA fine-tune of
[Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) that turns
plain-English NFL game situations into exact tool calls for a win-probability play
recommender, then answers from the tool output. It is meant to be used through the
[nfLLM harness](https://github.com/7shep/football-lm), which supplies the system prompt and the
two tools (`recommend_play`, `win_probability`). Used alone, it has no football knowledge
worth trusting.

## Files

| File | What it is |
|---|---|
| `nfllm-v1.0-lora-adapter.zip` | LoRA adapter (r=16, 120 MB) plus tokenizer and chat template |
| `train/Modelfile` (in the repo) | Ollama Modelfile with the Qwen2.5 tool-calling template |

Served build: the adapter merged into bf16 weights and imported to Ollama as Q8_0
(`football-qwen3b-q8`, 3.3 GB). See the repo README for the two commands that rebuild it.

## Training

- Data: 1,900 training chats and 100 validation chats, all synthetic, from `train/make_sft.py`.
  Every chat runs the real recommender (`fb.py`), so the tool results in the data are real model output.
  The chats cover phrasing variants, goal-to-go, half/game wording, timeouts, missing-info
  questions (correct answer: ask, no tool call), assumed score/clock, and tool errors followed by a fixed retry.
- Method: QLoRA (4-bit NF4 base), LoRA r=16, alpha 32, dropout 0.05 on q/k/v/o and gate/up/down
  projections, 29.9M trainable parameters (0.96%). Loss on assistant tokens only.
- Schedule: 2 epochs (238 optimizer steps), lr 2e-4 cosine, 3% warmup, gradient accumulation 16,
  max length 3,072 tokens, seed 42.
- Hardware: one RTX 3050 laptop GPU with 8 GB (6.0 GiB peak allocated).
- Final validation loss: 0.0192.

## Evaluation

The repo has 72 generated cases plus 24 real-phrasing cases. Temperature 0, `num_ctx` 8192. Each model and set was run once.

| Metric | v1.0 Q8_0 | qwen2.5:3b (base) | qwen3:8b |
|---|---|---|---|
| Exact match, all 7 args (main) | **90.3%** | 75.8% | 80.6% |
| Exact match, all 7 args (real) | **85.7%** | 38.1% | 76.2% |
| Abstains when info is missing (main) | **100%** | 30% | 50% |
| Answer grounded in tool output (real) | **100%** | 42.9% | 81.0% |

The v1.0 Q8_0 column was run after a tool-side change (defaults and fix hints), so part of
its lead comes from the tools. Full tables and caveats are in the README.

## Limits

- It handles one domain only: it fills the nfLLM tool schema and writes short answers from the tool output.
- Q4_K_M export loses most of the gain (exact match 77% main / 33% real). Use Q8_0 or f16.
- It fails on yard lines over 50 ("own 57") and often abstains on real missing-info questions (1 of 3).
- On follow-up turns it can drop earlier game context (quarter, clock, score).
- The recommendations are only as good as the ranker behind the tools. See "Known limits" in the README.

## License

The weights are a derivative of Qwen2.5-3B-Instruct and fall under the **Qwen RESEARCH
LICENSE AGREEMENT** (non-commercial use only); see `LICENSE-QWEN` and `NOTICE`. The code in the
repository is MIT.

Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.
