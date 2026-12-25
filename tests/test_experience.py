import json
import tempfile
import unittest
from pathlib import Path

from vpevolve.evaluator.kernels.common import reference
from vpevolve.evaluator.objective import ORDER
from vpevolve.paths import location
from vpevolve.skill_bank.context import visible_context
from vpevolve.skill_bank.reflection import REFLECTION_FIELDS, checked_reflection
from vpevolve.skill_bank.store import SkillBank
from vpevolve.vpe_harness.actions import editable, mask_motion
from vpevolve.skill_bank.experiment_guidance import (
    edit_context,
    experiment_options,
    link_suggestion,
)


def option(action):
    return dict(
        action=action,
        expected_local="lower",
        expected_global="stable",
        falsification="increased",
    )


def judgment(n):
    return dict(
        id=f"j{n}",
        version=n,
        statement=f"judgment {n}",
        conditions="same layer",
        intervention="change movement",
        effects="observed",
        hypotheses="unknown",
        unknowns="cause",
        supports=[f"trial-{n}"],
        counterexamples=[],
        intervention_keys=["max_iter_movement"],
        next_experiments=[option("test")],
    )


def record(n, parent):
    return dict(
        id=f"trial-{n}",
        context={"case": {"target_layer": [n, 0]}},
        parent_recipe=parent,
        child_recipe=parent,
        status="measured",
        measurement_valid=True,
        before={ORDER[0]: 12.0},
        after={ORDER[0]: 11.0},
        decision={"retained": True},
        actual_diff="- max_iter_movement 0.002\n+ max_iter_movement 0.003\n",
    )


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        deck = location("data") / "cases/poly_01/R0.svrf"
        self.parent = reference(deck)
        self.judgments = [judgment(i) for i in range(1, 7)]
        self.evidence = {f"trial-{i}": record(i, self.parent) for i in range(1, 7)}

    def visible(self, budget):
        return visible_context(
            self.judgments,
            self.evidence,
            case={"target_layer": [1, 0]},
            current={"metrics": {ORDER[0]: 11.2}},
            recipe=self.parent,
            stage=None,
            model={
                "context_window": budget * 2 + 512,
                "max_tokens": 512,
                "context_margin": 0,
            },
            count_tokens=len,
        )

    def test_context_budget_prefers_applicable_old_judgment(self):
        full = self.visible(50000)
        self.assertTrue(all("verified_observations" in j for j in full))
        budget = len(json.dumps(full)) // 2
        small = self.visible(budget)
        self.assertLessEqual(len(json.dumps(small)), budget)
        self.assertEqual(small[0]["id"], "j1")
        self.assertIn("verified_observations", small[0])
        self.assertTrue(any("on_demand" in j for j in small))
        self.assertCountEqual([j["id"] for j in full], [j["id"] for j in small])

    def test_multi_add_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = SkillBank(Path(directory))
            op = dict(type="ADD", targets=[], judgments=self.judgments[:2])
            patch = {"base_version": 0, "operations": [op]}
            with self.assertRaises(ValueError):
                bank.apply(patch, {"trial-1": self.evidence["trial-1"]})
            self.assertEqual(bank.visible(), [])
            self.assertFalse(list(bank.root.glob("revision-*")))
            bank.apply(patch, self.evidence, suggestion_parent=self.parent["sha256"])
            self.assertEqual(len(bank.visible()), 2)
            self.assertEqual(bank.data["version"], 1)
            self.assertEqual(len(patch["operations"]), 1)

    def test_large_relevant_observation_keeps_measured_examples(self):
        self.evidence["trial-1"]["spatial"] = {
            "fixed_focus_responses": [
                {"gauge_id": str(i), "absolute_epe_gain_nm": 1.0} for i in range(400)
            ]
        }
        items = self.visible(4200)
        self.assertLessEqual(len(json.dumps(items)), 4200)
        first = items[0]
        self.assertEqual(first["id"], "j1")
        self.assertIn("on_demand", first)
        self.assertNotIn("verified_observations", first)
        sample = first["measured_examples"][0]
        self.assertEqual(sample["id"], "trial-1")
        self.assertEqual((sample["max_before_nm"], sample["max_after_nm"]), (12, 11))
        self.assertEqual(sample["first_tracked_gauge"][0]["gauge_id"], "0")
        self.assertEqual(
            len(self.evidence["trial-1"]["spatial"]["fixed_focus_responses"]), 400
        )

    def test_over_limit_add_does_not_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = SkillBank(directory)
            op = dict(type="ADD", targets=[], judgments=[judgment(1)] * 9)
            with self.assertRaisesRegex(ValueError, "eight"):
                bank.apply({"base_version": 0, "operations": [op]}, self.evidence)
            self.assertEqual(bank.visible(), [])

    def test_suggestion_identity_and_actual_execution(self):
        lines = editable(Path(self.parent["path"]).read_text())["lines"]
        target = next(r["id"] for r in lines if r["command"] == "max_iter_movement")
        editor = edit_context(self.parent)
        self.assertEqual(editor["retained_recipe"], self.parent["sha256"])
        self.assertEqual(editor["targets"][target][1].split()[0], "max_iter_movement")
        self.assertEqual(editor["active_rules"], [])
        edit = {
            "operations": [
                {
                    "target": target,
                    "action": "replace",
                    "lines": ["max_iter_movement 0.006"],
                }
            ],
            "local_actions": [],
        }
        pair = self.judgments[:2]
        for j in pair:
            j["suggestion_parent_sha256"] = self.parent["sha256"]
            j["next_experiments"] = [option(j["id"]) | {"edit": edit}]
        pending, review = experiment_options(pair, self.evidence, self.parent, {})
        self.assertEqual((len(pending), len(review)), (1, 0))
        self.assertEqual(len(pending[0]["other_predictions"]), 1)
        sid = pending[0]["suggestion_id"]
        proposal = {"decision": {"selected_suggestion_id": sid}}
        key = pending[0]["planned_recipe_key"]
        self.assertIsNotNone(key)
        self.assertEqual(
            link_suggestion(proposal, key, pending)["match"], "as_proposed"
        )
        link = link_suggestion(proposal, "other", pending)
        self.assertEqual(link["match"], "modified")
        trial = self.evidence["trial-1"]
        trial.update(suggestion_use=link, child_semantic_key="other")
        self.assertTrue(experiment_options(pair, self.evidence, self.parent, {})[0])
        trial.update(child_semantic_key=key, measurement_valid=False)
        self.assertTrue(experiment_options(pair, self.evidence, self.parent, {})[0])
        trial.update(measurement_valid=True, decision={"retained": False})
        self.assertFalse(experiment_options(pair, self.evidence, self.parent, {})[0])
        pending, review = experiment_options(pair, self.evidence, {"sha256": "new"}, {})
        self.assertFalse(pending)
        self.assertEqual(len(review), 2)

    def test_free_text_is_not_execution(self):
        pair = self.judgments[:2]
        for j in pair:
            j["suggestion_parent_sha256"] = self.parent["sha256"]
            j["next_experiments"][0]["expected_local"] = j["id"]
        pending, _ = experiment_options(pair, self.evidence, self.parent, {})
        self.assertEqual(len(pending), 1)
        sid = pending[0]["suggestion_id"]
        proposal = {"decision": {"selected_suggestion_id": sid}}
        link = link_suggestion(proposal, "actual", pending)
        self.assertEqual(link["match"], "unconfirmed")
        self.evidence["trial-1"]["suggestion_use"] = link
        self.assertTrue(experiment_options(pair, self.evidence, self.parent, {})[0])

    def test_motion_is_signed_and_relative_to_parent(self):
        rule = {"scope": "same", "delta_nm": -1}
        changes = {
            "local_rules_before": [rule],
            "local_rules_after": [rule | {"delta_nm": -2}],
        }
        fragments = [{"fragment": "a", "realized_delta_nm": -1.99}]
        rows = mask_motion(
            changes, {"actions": [{"action": 0, "fragments": fragments}]}, []
        )
        self.assertEqual(rows[0]["requested_increment_nm"], -1)
        self.assertEqual(rows[0]["requested_total_nm"], -2)
        self.assertEqual(rows[0]["realized_fragments"], fragments)

    def test_reflection_structure(self):
        body = json.dumps({k: "observed" for k in REFLECTION_FIELDS})
        self.assertEqual(checked_reflection("```json\n" + body + "\n```"), body)
        self.assertEqual(
            checked_reflection(
                body.replace('"error_identification"', 'error_identification"')
            ),
            body,
        )
        for bad in ["", "partial", "{}", body[:-1]]:
            with self.assertRaises(ValueError):
                checked_reflection(bad)
