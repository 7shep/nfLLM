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
        self.assertTrue(is_run_or_pass(recs[0][0]), recs)

    def test_b_4th_and_10_own_20_punts(self):
        recs = self.ranked(4, 10, 80, "10:00", 1, 0)
        self.assertEqual(recs[0][0], "punt", recs)

    def test_c_4th_and_goal_3_run_or_pass_beats_fg(self):
        recs = self.ranked(4, 3, 3, "0:45", 4, -4)
        self.assertTrue(is_run_or_pass(recs[0][0]), recs)
        best_rp = next(w for a, w, _ in recs if is_run_or_pass(a))
        fg = next(w for a, w, _ in recs if a == "field_goal")
        self.assertLess(fg, best_rp, recs)

    def test_d_4th_and_5_short_trailing_fg(self):
        recs = self.ranked(4, 5, 15, "0:05", 4, -2)
        self.assertEqual(recs[0][0], "field_goal", recs)

    def test_e_grid_only_legal_actions(self):
        for down in (1, 2, 3, 4):
            for yl in (5, 30, 50, 80):
                recs = self.ranked(down, min(10, yl), yl, "8:00", 2, 0)
                self.assertTrue(recs, (down, yl))
                for action, _, _ in recs:
                    if action == "punt":
                        self.assertTrue(down == 4 and yl > 35, (down, yl, action))
                    if action == "field_goal":
                        self.assertTrue(down == 4 and yl <= 45, (down, yl, action))


@unittest.skipUnless(HAVE_MODELS, SKIP_MSG)
class RecommendShape(unittest.TestCase):
    def test_sorted_best_first_with_triples(self):
        recs = fb.recommend(fb.make_state(1, 10, 25, "12:00", 1, 0))
        self.assertEqual(len(recs[0]), 3)
        wpas = [w for _, w, _ in recs]
        self.assertEqual(wpas, sorted(wpas, reverse=True))


if not HAVE_MODELS:
    print(f"\nSKIPPING all tests: {SKIP_MSG}")


if __name__ == "__main__":
    unittest.main()
