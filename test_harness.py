"""Tests for tools, harness helpers and eval case generation. No LLM needed."""
import json
import os
import unittest

import fb
from tools import TOOLS, call_tool, to_yardline_100
from evals import make_cases
from evals.run_eval import is_grounded

HAVE_MODELS = os.path.exists(fb.MODEL_PATH)
SKIP_MSG = "models/models.pkl missing - run `py fb.py download` then `py fb.py train`"

GOOD = {"down": 4, "distance": 3, "field_side": "opp", "yard_line": 3, "quarter": 4,
        "clock": "0:45", "score_diff": -4}


def args(**changes):
    out = dict(GOOD)
    out.update(changes)
    return out


class ArgConversion(unittest.TestCase):
    def test_own_side_counts_from_opponent_end_zone(self):
        self.assertEqual(to_yardline_100("own", 20), 80)
        self.assertEqual(to_yardline_100("own", 1), 99)

    def test_opp_side_is_yardline_100_directly(self):
        self.assertEqual(to_yardline_100("opp", 35), 35)
        self.assertEqual(to_yardline_100("opp", 1), 1)

    def test_fifty_is_fifty_on_either_side(self):
        self.assertEqual(to_yardline_100("own", 50), 50)
        self.assertEqual(to_yardline_100("opp", 50), 50)


class Validation(unittest.TestCase):
    def assertError(self, result, fragment):
        self.assertIn("error", result, result)
        self.assertIn(fragment, result["error"])

    def test_bad_down(self):
        self.assertError(call_tool("recommend_play", args(down=5)), "'down' must be from 1 to 4")

    def test_numeric_string_is_rejected(self):
        self.assertError(call_tool("recommend_play", args(distance="3")), "'distance' must be a whole number")

    def test_bool_is_not_an_int(self):
        self.assertError(call_tool("recommend_play", args(quarter=True)), "'quarter' must be a whole number")

    def test_field_side_enum(self):
        self.assertError(call_tool("recommend_play", args(field_side="north")), "'field_side' must be")

    def test_yard_line_range(self):
        self.assertError(call_tool("recommend_play", args(yard_line=51)), "'yard_line' must be from 1 to 50")

    def test_clock_format_and_range(self):
        self.assertError(call_tool("recommend_play", args(clock="0:75")), "'clock' must be M:SS")
        self.assertError(call_tool("recommend_play", args(clock="1:2")), "'clock' must be M:SS")
        self.assertError(call_tool("recommend_play", args(clock="15:01")), "cannot be more than 15:00")

    def test_distance_cannot_exceed_goal_line(self):
        r = call_tool("recommend_play", args(distance=5))
        self.assertError(r, "more than the 3 yards to the goal line")

    def test_missing_and_unknown_args(self):
        no_down = {k: v for k, v in GOOD.items() if k != "down"}
        self.assertError(call_tool("recommend_play", no_down), "missing required argument 'down'")
        self.assertError(call_tool("recommend_play", args(tempo="fast")), "unknown argument(s) tempo")

    def test_missing_quarter_clock_score_use_prompt_defaults(self):
        core = {k: GOOD[k] for k in ("down", "distance", "field_side", "yard_line")}
        r = call_tool("recommend_play", core)
        self.assertNotIn("error", r, r)
        self.assertIn("10:00 left in Q2, tied", r["situation"])
        self.assertEqual(r["assumed"], ["Q2", "10:00 left in the quarter", "a tied game"])
        self.assertIn("7:30 left in Q3", call_tool("recommend_play", dict(core, quarter=3))["situation"])
        self.assertIn("Q4", call_tool("recommend_play", dict(core, clock="1:30"))["situation"])
        self.assertNotIn("assumed", call_tool("recommend_play", GOOD))

    def test_errors_spell_out_the_fixed_call(self):
        r = call_tool("recommend_play", args(distance=5))
        self.assertError(r, "again with exactly these arguments")
        self.assertIn('"distance": 3', r["error"])
        self.assertIn('"quarter": %d' % GOOD["quarter"], r["error"])  # other args kept
        r = call_tool("recommend_play", args(field_side="own", yard_line=70))
        self.assertEqual(r["error"], "'yard_line' must be from 1 to 50, got 70")  # ambiguous: no hint
        self.assertError(call_tool("recommend_play", args(clock="40:00")), '"clock": "0:40"')
        self.assertError(call_tool("recommend_play", args(down=5)), "change only that one")

    def test_unknown_tool_and_bad_payloads_never_raise(self):
        self.assertError(call_tool("punt_now", {}), "unknown tool 'punt_now'")
        self.assertError(call_tool("recommend_play", "not json"), "not valid JSON")
        self.assertError(call_tool("recommend_play", None), "JSON object")
        self.assertError(call_tool("recommend_play", ["down"]), "JSON object")

    def test_tool_schema_lists_every_required_arg(self):
        required = TOOLS[0]["function"]["parameters"]["required"]
        self.assertEqual(TOOLS[0]["function"]["name"], "recommend_play")
        self.assertEqual(set(required), {"down", "distance", "field_side", "yard_line", "quarter", "clock", "score_diff"})


@unittest.skipUnless(HAVE_MODELS, SKIP_MSG)
class ToolOutput(unittest.TestCase):
    def test_recommend_play_echoes_situation_and_ranks(self):
        r = call_tool("recommend_play", args(distance=3, yard_line=3, field_side="opp"))
        self.assertNotIn("error", r, r)
        self.assertIn("goal", r["situation"])
        self.assertIn("the opponent's 3", r["situation"])
        self.assertEqual(len(r["top_3"]), 3)
        self.assertEqual(r["top_3"][0]["play"], r["ranking"][0]["play"])
        self.assertIn("win_prob_now_pct", r)

    def test_own_and_opp_twenty_mean_different_spots(self):
        own = call_tool("recommend_play", args(down=1, distance=10, field_side="own", yard_line=20, score_diff=0))
        opp = call_tool("recommend_play", args(down=1, distance=10, field_side="opp", yard_line=20, score_diff=0))
        self.assertIn("our own 20", own["situation"])
        self.assertIn("the opponent's 20", opp["situation"])
        self.assertNotEqual(own["win_prob_now_pct"], opp["win_prob_now_pct"])

    def test_win_probability(self):
        r = call_tool("win_probability", args(down=1, distance=10, field_side="own", yard_line=25,
                                              quarter=1, clock="12:00", score_diff=0))
        self.assertNotIn("error", r, r)
        self.assertTrue(0 <= r["win_prob_pct"] <= 100)


class GroundedMatcher(unittest.TestCase):
    def test_pretty_name_counts(self):
        self.assertTrue(is_grounded("Top play: Pass deep right (+5.2%).", "pass_deep_right"))

    def test_synonym_counts(self):
        self.assertTrue(is_grounded("Go with a deep pass to the right.", "pass_deep_right"))

    def test_case_insensitive(self):
        self.assertTrue(is_grounded("PUNT it, the numbers say so", "punt"))

    def test_second_place_does_not_count(self):
        self.assertFalse(is_grounded("Run left is the top play, the second is pass deep right.", "pass_deep_right"))

    def test_top_must_come_first_when_both_named(self):
        self.assertFalse(is_grounded("Run left is good, though pass deep right adds more", "pass_deep_right"))

    def test_other_play_only(self):
        self.assertFalse(is_grounded("Kick a field goal.", "punt"))


class CaseGeneration(unittest.TestCase):
    def test_build_is_deterministic(self):
        self.assertEqual(make_cases.build_cases(), make_cases.build_cases())

    def test_counts_and_kinds(self):
        cases = make_cases.build_cases()
        kinds = [c["kind"] for c in cases]
        self.assertEqual(kinds.count("situational"), 56)  # 50 templated + 6 half/game/timeouts
        self.assertEqual(kinds.count("missing"), 10)
        self.assertEqual(kinds.count("assume"), 6)  # score and/or time left out; gold is the default
        self.assertEqual(len({c["id"] for c in cases}), 72)

    def test_situational_gold_is_consistent_with_text(self):
        for c in make_cases.build_cases():
            if c["kind"] == "missing":
                self.assertIsNone(c["gold"])
                continue
            g = c["gold"]
            self.assertIn(g["field_side"], ("own", "opp"))
            self.assertLessEqual(g["distance"], to_yardline_100(g["field_side"], g["yard_line"]))
            m, s = g["clock"].split(":")
            self.assertTrue(len(s) == 2 and int(s) < 60)

    def test_at_least_eight_templates_used(self):
        used = {c["template"] for c in make_cases.build_cases() if c["kind"] == "situational"}
        self.assertGreaterEqual(len(used), 8)

    def test_cases_file_matches_generator(self):
        path = os.path.join(os.path.dirname(os.path.abspath(make_cases.__file__)), "cases.jsonl")
        if not os.path.exists(path):
            self.skipTest("cases.jsonl not generated yet")
        with open(path, encoding="utf-8") as f:
            on_disk = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(on_disk, make_cases.build_cases())


class CompactTest(unittest.TestCase):
    def test_only_tool_results_before_last_user_turn_are_stubbed(self):
        import harness
        call = [{"function": {"name": "recommend_play", "arguments": {"quarter": 4, "score_diff": -4}}}]
        msgs = [
            {"role": "user", "content": "4th and 2, down 4, 2:00 left in the 4th"},
            {"role": "assistant", "content": "", "tool_calls": call},
            {"role": "tool", "tool_name": "recommend_play", "content": "BIG OLD RESULT"},
            {"role": "assistant", "content": "Call: Run middle."},
            {"role": "user", "content": "What about 4th and 6?"},
            {"role": "assistant", "content": "", "tool_calls": call},
            {"role": "tool", "tool_name": "recommend_play", "content": "CURRENT RESULT"},
        ]
        out = harness.compact(msgs)
        self.assertEqual(out[2]["content"], harness.OLD_RESULT)
        self.assertEqual(out[6]["content"], "CURRENT RESULT")
        self.assertEqual(out[1]["tool_calls"], call)  # earlier args (the game state) are kept
        self.assertEqual(msgs[2]["content"], "BIG OLD RESULT")  # caller's history is not mutated


if __name__ == "__main__":
    unittest.main()
