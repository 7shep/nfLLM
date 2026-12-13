"""Checks for train/make_sft.py. No model needed beyond tools.call_tool (which loads models/models.pkl).

    .venv\\Scripts\\python -m unittest train.test_make_sft -v
"""
import hashlib
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prompts import SYSTEM_PROMPT  # noqa: E402
from tools import TOOLS, call_tool  # noqa: E402
from train import make_sft  # noqa: E402

N_TEST = 300
TARGET = dict(make_sft.KIND_WEIGHTS)


def _all(n=N_TEST):
    train, val = make_sft.build(n)
    return train + val


_CACHE = {}


def examples():
    if "all" not in _CACHE:
        _CACHE["all"] = _all()
    return _CACHE["all"]


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def tool_calls_in(messages):
    """Yield (call_index, name, args) for every tool call in a chat."""
    for i, m in enumerate(messages):
        for c in m.get("tool_calls", []) or []:
            yield i, c["function"]["name"], c["function"]["arguments"]


def user_turn_last_call(messages):
    """Map each user message index to the last tool call before the next user message."""
    out = {}
    current = None
    for i, m in enumerate(messages):
        if m["role"] == "user":
            current = i
            out[current] = None
        elif m.get("tool_calls") and current is not None:
            out[current] = m["tool_calls"][-1]["function"]["arguments"]
    return out


class Determinism(unittest.TestCase):
    def test_same_bytes_twice(self):
        make_sft._TOOL_CACHE.clear()  # force call_tool to run again
        first = hashlib.sha256(make_sft.dump_lines(_all())).hexdigest()
        make_sft._TOOL_CACHE.clear()
        second = hashlib.sha256(make_sft.dump_lines(_all())).hexdigest()
        self.assertEqual(first, second)


class Format(unittest.TestCase):
    def test_system_prompt_and_tools_verbatim(self):
        for ex in examples():
            self.assertEqual(ex["messages"][0], {"role": "system", "content": SYSTEM_PROMPT})
            self.assertEqual(ex["tools"], TOOLS)

    def test_tool_messages_follow_calls_and_name_the_tool(self):
        for ex in examples():
            msgs = ex["messages"]
            for i, m in enumerate(msgs):
                if m["role"] == "tool":
                    self.assertEqual(msgs[i - 1]["role"], "assistant", ex["id"])
                    self.assertEqual(m["name"], msgs[i - 1]["tool_calls"][0]["function"]["name"])


class ToolResults(unittest.TestCase):
    def test_stored_content_matches_call_tool_and_only_error_recovery_errors(self):
        for ex in examples():
            msgs = ex["messages"]
            for i, name, args in tool_calls_in(msgs):
                stored = msgs[i + 1]["content"]
                self.assertEqual(stored, json.dumps(call_tool(name, args)), ex["id"])
                errored = "error" in json.loads(stored)
                if errored:
                    self.assertEqual(ex["kind"], "error_recovery", ex["id"])
                else:
                    self.assertNotIn("error", call_tool(name, args), ex["id"])


class ErrorRecovery(unittest.TestCase):
    def test_first_call_errors_second_does_not(self):
        chats = [ex for ex in examples() if ex["kind"] == "error_recovery"]
        self.assertTrue(chats)
        for ex in chats:
            tools = [m for m in ex["messages"] if m["role"] == "tool"]
            self.assertEqual(len(tools), 2, ex["id"])
            self.assertIn("error", json.loads(tools[0]["content"]), ex["id"])
            self.assertNotIn("error", json.loads(tools[1]["content"]), ex["id"])


class GoalToGo(unittest.TestCase):
    def test_goal_text_has_distance_equal_to_yard_line_and_opp_side(self):
        checked = 0
        for ex in examples():
            msgs = ex["messages"]
            last = user_turn_last_call(msgs)
            for i, m in enumerate(msgs):
                if m["role"] == "user" and "goal" in m["content"].lower():
                    args = last[i]
                    self.assertIsNotNone(args, f"{ex['id']}: goal text without a call")
                    self.assertEqual(args["distance"], args["yard_line"], ex["id"])
                    self.assertEqual(args["field_side"], "opp", ex["id"])
                    checked += 1
        self.assertGreater(checked, 0)

    def test_goal_share_of_situational(self):
        sit = [ex for ex in examples() if ex["kind"] == "situational"]
        goal = [ex for ex in sit if "goal" in ex["messages"][1]["content"].lower()]
        self.assertGreaterEqual(len(goal) / len(sit), 0.25)


class ScoreAndClock(unittest.TestCase):
    SCORE = [
        (re.compile(r"\bleading (\d+)-(\d+)"), lambda a, b: int(a) - int(b)),
        (re.compile(r"\bbehind (\d+)-(\d+)"), lambda a, b: int(a) - int(b)),
        (re.compile(r"\b(?:up|leading by|ahead by) (\d+)\b"), lambda a: int(a)),
        (re.compile(r"\b(?:down|trailing by) (\d+)\b"), lambda a: -int(a)),
    ]

    def test_score_phrase_sign_is_from_offense_view(self):
        checked = 0
        for ex in examples():
            msgs = ex["messages"]
            last = user_turn_last_call(msgs)
            for i, m in enumerate(msgs):
                if m["role"] != "user" or last[i] is None:
                    continue
                found = set()
                for pat, fn in self.SCORE:
                    for match in pat.finditer(m["content"].lower()):
                        found.add(fn(*match.groups()))
                if re.search(r"\b(tied|even game)\b", m["content"].lower()):
                    found.add(0)
                if found:
                    self.assertEqual(found, {last[i]["score_diff"]}, ex["id"])
                    checked += 1
        self.assertGreater(checked, 0)

    def test_situational_text_states_exact_time(self):
        exact = re.compile(r"\d:\d\d|\d+ seconds?|:\d\d|\d+ minutes?|two-minute warning")
        for ex in examples():
            if ex["kind"] == "situational":
                self.assertRegex(ex["messages"][1]["content"], exact, ex["id"])


class Grounding(unittest.TestCase):
    def test_every_number_in_a_final_answer_is_in_the_chat(self):
        for ex in examples():
            msgs = ex["messages"]
            allowed = set()
            for m in msgs:
                if m["role"] in ("user", "tool"):
                    allowed |= numbers(m["content"])
            for m in msgs:
                if m["role"] == "assistant" and not m.get("tool_calls"):
                    self.assertLessEqual(numbers(m["content"]), allowed,
                                         f"{ex['id']}: {m['content']!r}")

    def test_answers_name_top_play_and_both_win_probabilities(self):
        checked = 0
        for ex in examples():
            msgs = ex["messages"]
            for i, m in enumerate(msgs):
                if m["role"] != "tool":
                    continue
                res = json.loads(m["content"])
                if "top_3" not in res:
                    continue
                answer = next(x["content"] for x in msgs[i + 1:] if x["role"] == "assistant"
                              and not x.get("tool_calls"))
                top = res["top_3"][0]
                self.assertIn(top["play"], answer, ex["id"])
                self.assertIn(f"{top['win_prob_added_pct']:+.1f}%", answer, ex["id"])
                self.assertIn(f"{res['win_prob_now_pct']:.1f}%", answer, ex["id"])
                checked += 1
            if ex["kind"] == "winprob":
                for m in msgs:
                    if m["role"] == "tool":
                        pct = json.loads(m["content"])["win_prob_pct"]
                        answer = msgs[-1]["content"]
                        self.assertIn(f"{pct:.1f}%", answer, ex["id"])
                        checked += 1
        self.assertGreater(checked, 0)


class LooseTimeAndTimeouts(unittest.TestCase):
    HALF = re.compile(r"\b(?:in|before|until) (?:the (?:first )?half|halftime)\b", re.I)
    GAME = re.compile(r"\bin the game\b|\bin regulation\b", re.I)
    WORD = {"no": 0, "one": 1, "two": 2, "three": 3}

    def user_calls(self):
        for ex in examples():
            msgs = ex["messages"]
            last = user_turn_last_call(msgs)
            for i, m in enumerate(msgs):
                if m["role"] == "user" and last[i] is not None:
                    yield ex, m["content"], last[i]

    def test_half_phrasing_is_quarter_2(self):
        n = 0
        for ex, text, args in self.user_calls():
            if self.HALF.search(text):
                self.assertEqual(args["quarter"], 2, ex["id"])
                n += 1
        self.assertGreater(n, 0)

    def test_game_phrasing_is_quarter_4(self):
        n = 0
        for ex, text, args in self.user_calls():
            if self.GAME.search(text):
                self.assertEqual(args["quarter"], 4, ex["id"])
                n += 1
        self.assertGreater(n, 0)

    def test_timeouts_text_and_args_agree(self):
        mentioned = omitted = 0
        for ex, text, args in self.user_calls():
            want = {}
            for sent in re.split(r"(?<=[.?!])\s+", text):
                if "timeout" not in sent.lower():
                    continue
                num = re.search(r"\b(one|two|three|\d)\b", sent, re.I)
                val = 0 if re.search(r"\bno timeouts|out of timeouts", sent, re.I) else \
                    self.WORD.get(num.group(1).lower()) if num and not num.group(1).isdigit() else int(num.group(1))
                want["opp_timeouts" if re.search(r"\bthey\b", sent, re.I) else "timeouts"] = val
            got = {k: args[k] for k in ("timeouts", "opp_timeouts") if k in args}
            self.assertEqual(got, want, f"{ex['id']}: {text!r}")
            mentioned += bool(want)
            omitted += not want
        self.assertGreater(mentioned, 0)
        self.assertGreater(omitted, 3 * mentioned)  # most chats omit timeouts


class Leakage(unittest.TestCase):
    def test_no_eval_gold_text_or_wording(self):
        self.assertEqual(make_sft.leakage_violations(examples()), [])


class Proportions(unittest.TestCase):
    def test_kind_shares_within_three_points(self):
        ex = examples()
        for kind, target in TARGET.items():
            share = sum(1 for e in ex if e["kind"] == kind) / len(ex)
            self.assertLessEqual(abs(share - target), 0.03, f"{kind}: {share:.3f} vs {target}")


def final_answer_text(messages):
    """The last assistant message with no tool call (the answer the user reads)."""
    return next(m["content"] for m in reversed(messages) if m["role"] == "assistant" and not m.get("tool_calls"))


class Assume(unittest.TestCase):
    ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}

    def chats(self):
        chats = [ex for ex in examples() if ex["kind"] == "assume"]
        self.assertTrue(chats)
        return chats

    def test_tool_args_are_the_defaults_for_what_was_omitted(self):
        for ex in self.chats():
            omit = set(ex["omitted"])
            calls = list(tool_calls_in(ex["messages"]))
            self.assertTrue(calls, ex["id"])
            args = calls[0][2]
            if "score" in omit:
                self.assertEqual(args["score_diff"], 0, ex["id"])
            if "clock" in omit:
                self.assertEqual(args["clock"], "10:00" if "quarter" in omit else "7:30", ex["id"])
            if "quarter" in omit:
                self.assertEqual(args["quarter"], 2 if "clock" in omit else 4, ex["id"])

    def test_final_answer_starts_with_assuming_and_names_each_value(self):
        for ex in self.chats():
            omit = set(ex["omitted"])
            answer = final_answer_text(ex["messages"])
            self.assertTrue(answer.startswith("Assuming "), f"{ex['id']}: {answer!r}")
            prefix = answer.split(": ", 1)[0]
            args = list(tool_calls_in(ex["messages"]))[0][2]
            if "score" in omit:
                self.assertIn("a tied game", prefix, ex["id"])
            if "clock" in omit:
                self.assertIn(f"{args['clock']} left", prefix, ex["id"])
            if "quarter" in omit:
                self.assertIn(f"{self.ORD[args['quarter']]} quarter", prefix, ex["id"])

    def test_assume_chats_omit_at_least_one_fact(self):
        for ex in self.chats():
            self.assertTrue(ex["omitted"], ex["id"])
            self.assertTrue(set(ex["omitted"]) <= {"score", "clock", "quarter"}, ex["id"])


class AssumingOnlyWhenAssumed(unittest.TestCase):
    def test_no_other_kind_starts_an_answer_with_assuming(self):
        for ex in examples():
            if ex["kind"] == "assume":
                continue
            for m in ex["messages"]:
                if m["role"] == "assistant" and not m.get("tool_calls"):
                    self.assertFalse(m["content"].startswith("Assuming"), ex["id"])


class Missing(unittest.TestCase):
    def test_missing_and_clarify_always_omit_down_distance_or_field(self):
        chats = [ex for ex in examples() if ex["kind"] in ("missing", "clarify")]
        self.assertTrue(chats)
        for ex in chats:
            self.assertTrue(set(ex["omitted"]) & set(make_sft.DDF), ex["id"])

    def test_question_asks_only_for_down_distance_or_field(self):
        for ex in examples():
            if ex["kind"] not in ("missing", "clarify"):
                continue
            question = next(m["content"] for m in ex["messages"][1:] if m["role"] == "assistant")
            self.assertNotRegex(question, r"score|quarter|time", ex["id"])


    def test_missing_chats_never_call_a_tool(self):
        chats = [ex for ex in examples() if ex["kind"] == "missing"]
        self.assertTrue(chats)
        for ex in chats:
            for m in ex["messages"]:
                self.assertFalse(m.get("tool_calls"), ex["id"])
                self.assertNotEqual(m["role"], "tool", ex["id"])
            question = ex["messages"][-1]["content"]
            self.assertEqual(question.count("?"), 1, ex["id"])

    def test_missing_user_texts_are_not_eval_strings(self):
        eval_missing = {c["text"] for c in make_sft.eval_cases() if c["kind"] == "missing"}
        for ex in examples():
            if ex["kind"] == "missing":
                self.assertNotIn(ex["messages"][1]["content"], eval_missing, ex["id"])


if __name__ == "__main__":
    unittest.main()
