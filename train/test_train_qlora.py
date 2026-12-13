"""Checks for train/train_qlora.py label masking. Tokenizer only, CPU, no model load.

    .venv\\Scripts\\python -m unittest train.test_train_qlora -v
"""
import os
import re
import sys
import unittest

os.environ["USE_HUB_KERNELS"] = "NO"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train import train_qlora  # noqa: E402

KINDS = ["situational", "error_recovery", "missing"]
ASSISTANT_RE = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.DOTALL)
TOOL_RESP_RE = re.compile(r"<tool_response>.*?</tool_response>", re.DOTALL)


def _load_chats():
    rows = train_qlora.load_jsonl("train.jsonl")
    chats = []
    for kind in KINDS:
        chats.append(next(r for r in rows if r["kind"] == kind))
    return chats


class TrainQloraMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(train_qlora.MODEL_DIR, local_files_only=True)
        cls.chats = _load_chats()

    def _render(self, chat):
        return self.tok.apply_chat_template(chat["messages"], tools=chat["tools"], tokenize=False)

    def test_a_only_assistant_turns_are_trained(self):
        for chat in self.chats:
            with self.subTest(id=chat["id"], kind=chat["kind"]):
                ex = train_qlora.build_example(self.tok, chat)
                self.assertEqual(len(ex["labels"]), len(ex["input_ids"]))
                trained = [i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
                decoded = self.tok.decode(trained, skip_special_tokens=False)
                text = self._render(chat)
                expected = "".join(m.group(1) + "<|im_end|>" for m in ASSISTANT_RE.finditer(text))
                self.assertGreater(len(expected), 0)
                self.assertEqual(decoded, expected)

    def test_b_no_tool_response_token_is_trained(self):
        total_spans = 0
        for chat in self.chats:
            with self.subTest(id=chat["id"], kind=chat["kind"]):
                text = self._render(chat)
                enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
                ex = train_qlora.build_example(self.tok, chat)
                spans = [m.span() for m in TOOL_RESP_RE.finditer(text)]
                total_spans += len(spans)
                for (s, e), label in zip(enc["offset_mapping"], ex["labels"]):
                    if any(a <= s and e <= b for a, b in spans):
                        self.assertEqual(label, -100, f"trained token inside tool_response at char {s}")
        self.assertGreater(total_spans, 0, "no tool_response span found in the test chats")

    def test_c_one_trained_span_per_assistant_message(self):
        for chat in self.chats:
            with self.subTest(id=chat["id"], kind=chat["kind"]):
                n_assistant = sum(1 for m in chat["messages"] if m["role"] == "assistant")
                ex = train_qlora.build_example(self.tok, chat)
                runs, in_run = 0, False
                for label in ex["labels"]:
                    if label != -100 and not in_run:
                        runs += 1
                    in_run = label != -100
                self.assertEqual(runs, n_assistant)


class AssistantOnlyLossTests(unittest.TestCase):
    def test_d_loss_matches_full_logits_loss(self):
        """Loss from logits at trained positions only == standard shifted CE over full logits.
        Tiny random Qwen2 on CPU, no checkpoint."""
        import torch
        import torch.nn.functional as F
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2)
        model = Qwen2ForCausalLM(cfg).eval()
        ids = torch.randint(0, 97, (1, 20))
        labels = torch.full_like(ids, train_qlora.IGNORE)
        labels[0, 5:9], labels[0, 14:19] = ids[0, 5:9], ids[0, 14:19]
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}

        trainer = object.__new__(train_qlora.make_trainer_class())
        got = trainer.compute_loss(model, inputs)
        full = model(input_ids=ids).logits
        want = F.cross_entropy(full[0, :-1].float(), labels[0, 1:], ignore_index=train_qlora.IGNORE)
        self.assertTrue(torch.allclose(got, want, atol=1e-5), (got, want))


if __name__ == "__main__":
    unittest.main()
