import unittest
from unittest.mock import patch

from vpevolve.evaluator.objective import ORDER
from vpevolve.paths import location
from vpevolve.vpe_harness.actions import executed_changes
from vpevolve.vpe_harness.search import search_board


class TrialViewTest(unittest.TestCase):
    def test_corner_length_comparison(self):
        deck = (location("data") / "cases/poly_01/R0.svrf").read_text()
        for corners in ("convex", "convex convex"):
            with self.subTest(corners=corners):
                before = deck.replace("convex convex length > ", corners + " length > ")
                after = before.replace("length > 0.050", "length < 0.050")
                (change,) = executed_changes(before, after)["control_changes"]
                first = change["before"]["occurrences"][0]
                self.assertEqual(first["corner"], corners.split())
                self.assertEqual(first["length"][0], ">")
                self.assertEqual(change["after"]["occurrences"][0]["length"][0], "<")
                self.assertTrue(change["changed_fields"])

    def test_qualifier_and_value_are_independent(self):
        deck = (location("data") / "cases/poly_01/R0.svrf").read_text()
        old = "fragment_max 0.060 -minlen 0.200"
        for new, fields in (
            ("fragment_max 0.06", ["minlen"]),
            ("fragment_max 0.040 -minlen 0.20", ["value"]),
            ("fragment_max 0.040", ["minlen", "value"]),
        ):
            child = deck.replace(old, new, 1)
            (change,) = executed_changes(deck, child)["control_changes"]
            self.assertEqual(change["changed_fields"], fields)
            self.assertEqual(change["scope"], "denseopc_options METAL_OPTS")
            self.assertEqual(change["before"]["minlen"], "0.200")
            if "-minlen" not in new:
                self.assertIsNone(change["after"]["minlen"])

    @patch("vpevolve.vpe_harness.search.feasible_tradeoffs", return_value=[])
    def test_measurement_and_selection_are_separate(self, _):
        def trial(n, after, feasible, retained):
            return {
                "id": f"trial-{n}",
                "measurement_valid": after is not None,
                "before": dict(zip(ORDER, [12, 10, 1, 0.007])),
                "after": dict(zip(ORDER, after)) if after else None,
                "parent_recipe": {"sha256": "parent"},
                "child_recipe": {"sha256": "child"},
                "executed_changes": {"changed_controls": ["fragment_min"]},
                "decision": {
                    "assessment": {"feasible": feasible},
                    "retained": retained,
                },
            }

        evidence = {
            "trial-10": trial(10, None, False, False),
            "trial-8": trial(8, [12, 9, 1, 0.007], True, True),
            "trial-4": trial(4, [11, 9, 2, 0.007], False, False),
        }
        board = search_board(evidence, {"recipe_sha256": "parent"})
        self.assertNotIn("two_consecutive_feasible_global_low_gain", board)
        self.assertNotIn("productive_trials", board)
        self.assertNotIn("non_improving_trials", board)
        rejected, kept, invalid = board["trials"]
        self.assertEqual(rejected["max_gain_nm"], 1)
        self.assertFalse(rejected["feasible"])
        self.assertFalse(rejected["retained"])
        self.assertTrue(kept["retained"])
        self.assertEqual(kept["max_gain_nm"], 0)
        self.assertEqual(kept["top10_gain_nm"], 1)
        self.assertIsNone(invalid["max_gain_nm"])
