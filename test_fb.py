import os
import unittest

import fb

HAVE_MODELS = os.path.exists(fb.MODEL_PATH)
SKIP_MSG = "models/models.pkl missing - run `py fb.py download` then `py fb.py train`"


def is_run_or_pass(action):
    return action.startswith(("run_", "pass_"))


@unittest.skipUnless(HAVE_MODELS, SKIP_MSG)
class RecommendScenarios(unittest.TestCase):
    def ranked(self, *args, **kwargs):
        return fb.recommend(fb.make_state(*args, **kwargs))

    def test_a_4th_and_1_midfield_not_punt(self):
        recs = self.ranked(4, 1, 40, "7:00", 2, 0)
        self.assertTrue(is_run_or_pass(recs[0]["action"]), recs)

    def test_b_4th_and_10_own_20_punts(self):
        recs = self.ranked(4, 10, 80, "10:00", 1, 0)
        self.assertEqual(recs[0]["action"], "punt", recs)

    def test_c_4th_and_goal_3_run_or_pass_beats_fg(self):
        recs = self.ranked(4, 3, 3, "0:45", 4, -4)
        self.assertTrue(is_run_or_pass(recs[0]["action"]), recs)
        best_rp = next(r["wp_added"] for r in recs if is_run_or_pass(r["action"]))
        fg = next(r["wp_added"] for r in recs if r["action"] == "field_goal")
        self.assertLess(fg, best_rp, recs)

    def test_d_4th_and_5_short_trailing_fg(self):
        recs = self.ranked(4, 5, 15, "0:05", 4, -2)
        self.assertEqual(recs[0]["action"], "field_goal", recs)

    def test_e_grid_only_legal_actions(self):
        for down in (1, 2, 3, 4):
            for yl in (5, 30, 50, 80):
                recs = self.ranked(down, min(10, yl), yl, "8:00", 2, 0)
                self.assertTrue(recs, (down, yl))
                for r in recs:
                    if r["action"] == "punt":
                        self.assertTrue(down == 4 and yl > 35, (down, yl, r))
                    if r["action"] == "field_goal":
                        self.assertTrue(down == 4 and yl <= 45, (down, yl, r))

    def test_f_first_and_10_midfield_tied_is_near_even(self):
        p = fb.wp(fb.make_state(1, 10, 75, "15:00", 1, 0))
        self.assertTrue(0.4 < p < 0.6, p)

    def test_g_down_seven_late_own_25_is_unlikely(self):
        p = fb.wp(fb.make_state(1, 10, 75, "0:30", 4, -7))
        self.assertLess(p, 0.1, p)

    def test_i_4th_and_goal_from_3_has_no_deep_pass(self):
        recs = self.ranked(4, 3, 3, "0:45", 4, -4)
        self.assertFalse([r for r in recs if r["action"].startswith("pass_deep")], recs)

    def test_k_goal_line_distance_changes_the_call(self):
        # 4th & goal, down 3, 5:00 in Q4: at the 1 you run it; at the 4 a pass leads and the FG stays in the mix
        # (top 5: with the 2025 touchback at the 35 a tying FG hands the opponent better field position).
        at1 = self.ranked(4, 1, 1, "5:00", 4, -3)
        self.assertTrue(at1[0]["action"].startswith("run_"), at1[:3])
        at4 = [r["action"] for r in self.ranked(4, 4, 4, "5:00", 4, -3)]
        self.assertTrue(at4[0].startswith("pass_"), at4[:3])
        self.assertIn("field_goal", at4[:5])


@unittest.skipUnless(HAVE_MODELS, SKIP_MSG)
class Timeouts(unittest.TestCase):
    def test_no_timeouts_lowers_wp_late_when_trailing(self):
        # Q4 0:40, down 3 at midfield: the clock is the trailing offense's enemy, timeouts stop it.
        p0 = fb.wp(fb.make_state(1, 10, 50, "0:40", 4, -3, timeouts=0))
        p3 = fb.wp(fb.make_state(1, 10, 50, "0:40", 4, -3, timeouts=3))
        self.assertLess(p0, p3, (p0, p3))


@unittest.skipUnless(HAVE_MODELS, SKIP_MSG)
class RecommendShape(unittest.TestCase):
    def test_sorted_best_first_with_keys(self):
        recs = fb.recommend(fb.make_state(1, 10, 25, "12:00", 1, 0))
        self.assertEqual(set(recs[0]), {"action", "wp_added", "p_success"})
        wpas = [r["wp_added"] for r in recs]
        self.assertEqual(wpas, sorted(wpas, reverse=True))
        for r in recs:
            if r["action"] == "punt":
                self.assertIsNone(r["p_success"])
            else:
                self.assertTrue(0 <= r["p_success"] <= 1, r)


class NextStates(unittest.TestCase):
    """Transition and legality logic only; needs no trained models."""

    def test_j_no_deep_pass_inside_the_5(self):
        self.assertTrue(fb.legal("pass_deep_left", fb.make_state(2, 5, 5, "10:00", 2, 0)))
        self.assertFalse(fb.legal("pass_deep_left", fb.make_state(2, 4, 4, "10:00", 2, 0)))

    def test_h_gain_at_least_to_go_gives_first_down(self):
        s = fb.make_state(2, 10, 50, "10:00", 2, 0)
        n = fb.next_after_gain(s, 12)
        self.assertEqual((n["down"], n["ydstogo"], n["yardline_100"]), (1, 10, 38))
        self.assertFalse(n["opp_ball"])

    def test_h_fourth_down_failure_flips_possession(self):
        s = fb.make_state(4, 5, 50, "10:00", 2, 0)
        n = fb.next_after_gain(s, 2)
        self.assertTrue(n["opp_ball"])
        self.assertEqual((n["down"], n["ydstogo"], n["yardline_100"]), (1, 10, 52))
        self.assertEqual(n["score_differential"], 0)

    def test_h_touchdown_adds_seven_and_flips(self):
        s = fb.make_state(1, 10, 8, "10:00", 2, 0)
        n = fb.next_after_gain(s, 10)  # 8 yards from the end zone, gains 10
        self.assertTrue(n["opp_ball"])
        self.assertEqual(n["score_differential"], 7)
        self.assertEqual((n["down"], n["ydstogo"], n["yardline_100"]), (1, 10, fb.KICKOFF_SPOT))

    def test_h_clock_runs_30_seconds_on_run_pass(self):
        s = fb.make_state(1, 10, 50, "15:00", 1, 0)
        n = fb.next_after_gain(s, 5)
        self.assertEqual(n["game_seconds_remaining"], 3600 - 30)
        self.assertEqual(n["qtr"], 1)


if not HAVE_MODELS:
    print(f"\nSKIPPING model tests: {SKIP_MSG}")


if __name__ == "__main__":
    unittest.main()
