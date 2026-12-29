import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vpevolve.evaluator.kernels.common import reference, write
from vpevolve.evaluator.kernels.operations import apply_operations, catalog
from vpevolve.evaluator.kernels.recipe_validation import validate_recipe
from vpevolve.evaluator.kernels.spatial_rules import strip
from vpevolve.evaluator.objective import HARD, ORDER, decide
from vpevolve.evaluator.physical import execute
from vpevolve.manual import process_manual
from vpevolve.paths import location
from vpevolve.runner import run
from vpevolve.skill_bank.reflection import (
    REFLECTION_FIELDS,
    checked_reflection,
    reflection_prompt,
)
from vpevolve.skill_bank.revision import curator_prompt
from vpevolve.skill_bank.store import SkillBank
from vpevolve.skill_bank.validation import (
    failure_stage,
    intervention_keys,
    validate_revision,
)
from vpevolve.vpe_harness.actions import (
    compile_candidate,
    editable,
    executed_changes,
    rule_id,
)
from vpevolve.vpe_harness.actor import instructions
from vpevolve.vpe_harness.observation import (
    evidence_summary,
    main_geometry,
    spatial_response,
)
from vpevolve.vpe_harness.state import Budget
from vpevolve.vpe_harness.tools import ROLE_TOOLS, ToolDispatcher
from vpevolve.vpe_harness.trial import submit_trial


class HarnessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.deck = location("data") / "cases/poly_01/R0.svrf"
        self.recipe = reference(self.deck)
        self.metrics = dict(zip(ORDER, (10.0, 9.0, 2.0, 0.006)))
        self.metrics.update(dict.fromkeys(HARD, 0))
        self.result = {
            "recipe_sha256": self.recipe["sha256"],
            "measurement_valid": True,
            "hard_feasible": True,
            "metrics": self.metrics,
            "hotspots": [
                {"gauge_id": str(i), "magnitude_epe_nm": 10 - i} for i in range(6)
            ],
        }
        write(self.root / "trials/R0/response.json", self.result)
        self.budget = Budget(
            self.root / "ledger.json",
            {"candidates": 10, "opc_calls": 12, "model_calls": 180, "pattern_jobs": 10},
        )
        self.bank = SkillBank(self.root / "memory")
        self.state = dict(
            round=1,
            current=self.result,
            recipe=self.recipe,
            patterns={},
            evidence={},
            R0=self.metrics,
        )
        self.tools = ToolDispatcher(
            root=self.root,
            case={"case": {"target_layer": [9, 0]}, "initial_recipe": self.recipe},
            protocol=dict(
                quality_ratio=1.02,
                success_delta_nm=0.1,
            ),
            state=self.state,
            bank=self.bank,
            budget=self.budget,
            save=self.fail,
            evaluate=self.fail,
            models={role: {} for role in ROLE_TOOLS},
            count_tokens=self.fail,
        )

    def test_roles_expose_only_available_records(self):
        for role in ROLE_TOOLS:
            self.tools.phase = role
            items = {t["name"]: t for t in self.tools.available()}
            self.assertFalse(
                {"query_trials", "read_judgment", "query_experience"} & items.keys()
            )
            self.assertEqual("run_trial" in items, role == "actor")
            self.assertEqual("update_experience" in items, role == "curator")
            self.assertEqual(
                items["read_evidence"]["parameters"]["properties"]["trial_id"]["enum"],
                ["R0"],
            )
        self.state["evidence"]["trial-1"] = {"id": "trial-1"}
        self.bank.data["judgments"] = [
            {"id": "active"},
            {"id": "old", "superseded": True},
        ]
        active = {t["name"]: t for t in self.tools.available()}
        self.assertIn("query_trials", active)
        self.assertIn("query_experience", active)
        self.assertEqual(
            active["read_judgment"]["parameters"]["properties"]["judgment_id"]["enum"],
            ["active"],
        )
        self.assertEqual(
            active["read_evidence"]["parameters"]["properties"]["trial_id"]["enum"],
            ["R0", "trial-1"],
        )
        with self.assertRaisesRegex(ValueError, "active"):
            self.tools.dispatch("read_judgment", {"judgment_id": "old"})

    def test_read_only_baseline(self):
        initial_counts = self.budget.counts()
        self.state["current"] = dict(
            self.result, hotspots=[], metrics={**self.metrics, ORDER[0]: 7}
        )

        def query(section, **kwargs):
            return self.tools.dispatch(
                "read_evidence", dict(trial_id="R0", section=section, **kwargs)
            )

        result = query("summary")
        self.assertEqual(result["metrics"], self.metrics)
        self.assertNotIn("after", result)
        page = query("spatial", offset=2, limit=2)
        self.assertEqual([r["gauge_id"] for r in page["hotspots"]], ["2", "3"])
        self.assertNotIn("fixed_focus_responses", page)
        self.assertEqual(query("compiled_rules")["total"], 0)
        self.assertIsNone(query("proposal")["proposal"])
        with self.assertRaisesRegex(ValueError, "Invalid evidence page"):
            query("spatial", limit=0)
        with self.assertRaisesRegex(ValueError, "Available evidence"):
            self.tools.dispatch("read_evidence", {"trial_id": "trial-1"})
        self.assertEqual(self.budget.counts(), initial_counts)
        self.assertEqual(self.state["evidence"], {})
        self.assertEqual(self.bank.data["version"], 0)

    def test_calibrate_once_without_a_model(self):
        output = self.root / "baseline"
        spec = {
            "case": {"initial_recipe": self.recipe, "contract": {}},
            "models": {},
            "budget": self.budget.data["limits"],
            "protocol": {"quality_ratio": 1.02, "calibration_repeat": False},
        }
        with (
            patch("vpevolve.runner.location", return_value=self.root),
            patch(
                "vpevolve.vpevolve.physical.backend",
                side_effect=lambda _, response: write(response, self.result),
            ) as backend,
        ):
            first = run(spec, output, baseline_only=True)
            second = run(spec, output, baseline_only=True)
        self.assertEqual(first["status"], "baseline_measured")
        self.assertEqual(first["initial"], self.metrics)
        self.assertEqual(first["new_opc_calls"], 1)
        self.assertEqual(second["new_opc_calls"], 0)
        self.assertEqual(first["new_model_calls"], 0)
        backend.assert_called_once()
        self.assertFalse((output / "model").exists())
        self.assertFalse((output / "REPORT.json").exists())
        self.assertEqual(SkillBank(output / "memory").visible(), [])
        self.assertEqual(json.loads((output / "state.json").read_text())["round"], 0)

    def test_state_identity_and_success_scope(self):
        with self.assertRaisesRegex(ValueError, "inspect_state"):
            self.tools.dispatch("inspect_state", {"offset": 0})
        result = self.tools.dispatch("inspect_state", {})
        self.assertNotIn("success_delta_nm", result["acceptance"])
        self.assertEqual(
            result["run_success"]["minimum_max_epe_reduction_from_R0_nm"], 0.1
        )
        other = Path(shutil.copyfile(self.deck, self.root / "copied.svrf"))
        self.state["recipe"] = reference(other)
        self.assertEqual(
            self.tools.dispatch("inspect_state", {})["unchanged_state"],
            result["state_id"],
        )
        improved = dict(self.result, metrics={**self.metrics, ORDER[0]: 9.999})
        self.assertTrue(decide(self.result, improved, self.metrics, 1.02)["retained"])
        improved["metrics"][ORDER[2]] = 2.041
        self.assertFalse(decide(self.result, improved, self.metrics, 1.02)["retained"])

    def _local_measurements(self):
        geometry = self.root / "geometry.json"
        gauge = dict(
            gauge_id="edge:0.1000000000",
            edge_id="edge",
            x_um=0.1,
            y_um=0.0,
            normal=[0, 1],
            signed_epe_nm=-20,
        )
        write(geometry, {"hotspot": gauge})
        asset = self.root / "asset.json"
        write(asset, {"target_edge_id": "edge", "evidence_refs": [reference(geometry)]})
        rule = dict(
            asset_ref=reference(asset), focus_um=[0.1, 0], normal=[0, 1], delta_nm=1
        )
        frozen = self.root / "gauges.json"
        write(frozen, {"edges": [{"edge_id": "edge"}]})

        def measurement(value):
            file = self.root / f"values-{value}.npz"
            np.savez(file, edge_index=[0], offset_um=[0.1], signed_epe_nm=[value])
            normal = dict(
                frozen_gauges=reference(frozen), all_gauge_values=reference(file)
            )
            return dict(
                measurement_valid=True,
                gauges_ref=reference(frozen),
                artifacts={"normal": normal},
                hotspots=[
                    dict(
                        gauge_id=f"other-{i}",
                        edge_id=f"other-{i}",
                        signed_epe_nm=30 - i,
                    )
                    for i in range(10)
                ],
            )

        return rule, measurement(-8), measurement(-6)

    def test_edited_target_is_measured_outside_both_top_tens(self):
        rule, parent, child = self._local_measurements()
        for before, after in (
            ([], [rule]),
            ([rule], [dict(rule, delta_nm=2)]),
            ([rule], []),
        ):
            changes = dict(local_rules_before=before, local_rules_after=after)
            spatial = spatial_response(parent, child, changes)
            fixed = spatial["fixed_focus_responses"]
            self.assertEqual(len(fixed), 11)
            self.assertEqual(fixed[-1]["edited_local_rule_id"], rule_id(rule))
            self.assertEqual(fixed[-1]["before_signed_epe_nm"], -8.0)
            self.assertEqual(fixed[-1]["after_signed_epe_nm"], -6.0)
            self.assertEqual(fixed[-1]["absolute_epe_gain_nm"], 2.0)
            self.assertEqual(len(spatial["new_hotspot_responses"]), 10)
            self.assertEqual(len(parent["hotspots"]), 10)
            self.assertEqual(
                evidence_summary({"spatial": spatial})["spatial"][
                    "fixed_focus_responses"
                ],
                fixed,
            )

    def test_only_add_missing_targets_of_changed_rules(self):
        rule, parent, child = self._local_measurements()
        changes = dict(local_rules_before=[rule], local_rules_after=[rule])
        self.assertEqual(
            spatial_response(parent, child, changes), spatial_response(parent, child)
        )
        parent["hotspots"][0] = dict(
            gauge_id="edge:0.1000000000", edge_id="edge", signed_epe_nm=-8.0
        )
        changes["local_rules_after"] = []
        self.assertEqual(
            spatial_response(parent, child, changes), spatial_response(parent, child)
        )
        rule["focus_um"] = [0.2, 0.0]
        with self.assertRaisesRegex(ValueError, "source gauge"):
            spatial_response(parent, child, changes)

    def test_gain_is_compared_only_across_connected_single_rule_edits(self):
        rule, parent, child = self._local_measurements()
        parent["recipe_sha256"] = "retained"
        before = dict(
            rule_id=rule_id(rule),
            requested_increment_nm=1,
            parent_requested_nm=0,
            requested_total_nm=1,
        )
        previous = dict(
            id="trial-3",
            measurement_valid=True,
            decision=dict(retained=True),
            child_recipe=dict(sha256="retained"),
            executed_changes=dict(mask_motion=[before]),
            spatial=dict(
                fixed_focus_responses=[
                    dict(
                        gauge_id="edge:0.1000000000",
                        before_signed_epe_nm=-9.5,
                        after_signed_epe_nm=-8.0,
                        absolute_epe_gain_nm=1.5,
                    )
                ]
            ),
        )
        changes = dict(
            local_rules_before=[rule],
            local_rules_after=[dict(rule, delta_nm=2)],
            mask_motion=[dict(before, parent_requested_nm=1, requested_total_nm=2)],
        )

        def compare(prior, current):
            spatial = spatial_response(parent, child, current, {"trial-3": prior})
            return spatial["fixed_focus_responses"][-1].get("consecutive_local_edits")

        pair = compare(previous, changes)
        self.assertEqual(pair["requested_totals_nm"], [0, 1, 2])
        self.assertEqual(pair["signed_epe_nm"], [-9.5, -8.0, -6.0])
        self.assertEqual(pair["previous_step_gain_nm"], 1.5)
        self.assertEqual(pair["current_step_gain_nm"], 2.0)
        self.assertEqual(pair["combined_gain_nm"], 3.5)
        for other in (
            dict(previous, decision=dict(retained=False)),
            dict(previous, measurement_valid=False),
            dict(previous, child_recipe=dict(sha256="other")),
            dict(
                previous,
                executed_changes=dict(mask_motion=[dict(before, rule_id="other")]),
            ),
            dict(
                previous,
                executed_changes=dict(mask_motion=[before], global_diff="feedback"),
            ),
            dict(previous, spatial=dict(fixed_focus_responses=[])),
        ):
            self.assertIsNone(compare(other, changes))
        self.assertIsNone(compare(previous, dict(changes, global_diff="feedback")))
        self.assertIsNone(compare(previous, dict(changes, feedback_rules_after=[])))

    def test_combined_iteration_and_local_edit(self):
        deck = self.deck.read_text()
        line = next(
            x
            for x in reversed(editable(deck)["lines"])
            if x["command"] == "OPC_ITERATION"
        )
        geometry = self.root / "geometry.json"
        macro = self.root / "macro.svrf"
        macro.write_text("")
        write(geometry, {"target_layer": 9})
        asset = self.root / "asset.json"
        write(
            asset,
            dict(
                schema="validated-native-pattern/v1",
                validated=True,
                fixture_audit={"pass": True},
                source_match_audit={"pass": True},
                evidence_refs=[reference(geometry)],
                macro_ref=reference(macro),
                library_ref=reference(macro),
                arguments=[
                    "in_target",
                    "options_string",
                    "out_Marker",
                    "out_match_count",
                ],
                macro_name="unit_pattern",
                remote_macro_path=str(macro.resolve()),
                marker_scope="full",
            ),
        )
        rule = dict(
            asset_ref=reference(asset),
            edge_bbox_um=[0, 0, 1, 0],
            focus_um=[0.1, 0],
            normal=[0, 1],
            reach_um=0.08,
            delta_nm=-1,
        )
        proposal = dict(
            parent_sha256=self.recipe["sha256"],
            diagnosis="test",
            expected="test",
            falsification="test",
            operations=[
                dict(action="replace", target=line["id"], lines=["OPC_ITERATION 3"])
            ],
            local_rules=[rule],
        )
        child = compile_candidate(deck, proposal)
        plain, rules = strip(child)
        self.assertEqual(rules, [rule])
        self.assertIn("OPC_ITERATION 3", plain)
        self.assertEqual(
            intervention_keys({"executed_changes": executed_changes(deck, child)}),
            ["OPC_ITERATION", "local_displacement"],
        )
        with self.assertRaisesRegex(ValueError, "fixed_model_target_evaluator"):
            validate_recipe(deck.replace("feedback_mode 1", "feedback_mode 2"), deck)

    def test_no_joint_claim_from_independent_trials(self):
        def sample(diff, valid=True):
            return {"measurement_valid": valid, "actual_diff": diff}

        a = "+  OPC_ITERATION 3\n"
        b = "+  feedback -0.4\n"
        evidence = {"trial-1": sample(a), "trial-2": sample(b)}
        judgment = dict(
            intervention_keys=["OPC_ITERATION", "feedback"],
            next_experiments=[],
            supports=["trial-1", "trial-2"],
            counterexamples=[],
        )
        operation = dict(type="ADD", targets=[], judgments=[judgment])
        with self.assertRaisesRegex(ValueError, "together"):
            validate_revision(operation, [], evidence)
        evidence["trial-3"] = sample(a + b, False)
        judgment["supports"].append("trial-3")
        with self.assertRaisesRegex(ValueError, "together"):
            validate_revision(operation, [], evidence)
        evidence["trial-3"] = sample(a + b)
        self.assertEqual(validate_revision(operation, [], evidence), [])

    def test_numeric_spelling_is_not_an_intervention(self):
        initial = self.deck.read_text()
        edited = initial.replace("jog_freeze 0.010", "jog_freeze 0.01").replace(
            "OPC_ITERATION 2\n", "OPC_ITERATION 3\n"
        )
        changes = executed_changes(initial, edited)
        self.assertIn("jog_freeze", changes["global_diff"])
        self.assertEqual(
            intervention_keys({"executed_changes": changes}), ["OPC_ITERATION"]
        )

    def test_fragment_options_and_main_scope(self):
        initial = self.deck.read_text()
        main = {
            row["command"]: row["id"]
            for row in catalog(initial)
            if "/" not in row["scope"]
        }
        for command in ("fragment_max", "fragment_min"):
            with self.assertRaisesRegex(ValueError, "required_command_missing"):
                apply_operations(
                    initial, [dict(target=main[command], action="delete", lines=[])]
                )
        for old, new in [
            ("-minlen 0.200", "-minlen ..5"),
            ("-minlen 0.200", "-minlen 0.100 -minlen 0.200"),
            ("length > 0.050", "length > 0.0.5"),
        ]:
            with self.assertRaisesRegex(ValueError, "fragment_"):
                validate_recipe(initial.replace(old, new), initial)
        validate_recipe(initial.replace(" -minlen 0.200", ""), initial)
        validate_recipe(
            initial.replace("-minlen 0.200", "-minlen .100 -rem 0.01"), initial
        )

    def test_failed_opc_exposes_only_reported_control_constraints(self):
        header = "ERROR: inside options block private_block\n"
        relation = '"fragment_max" must be larger than "fragment_min".'
        detail = "fragment_max must be larger than fragment_min"
        for name, log, expected in (
            ("constraint", header + "\t" + relation + "\n/private/path", detail),
            ("unknown", header + relation.replace("fragment_max", "private_id"), ""),
            ("warning", "WARN: " + header + relation, ""),
            ("extra", header + relation + " /private/path", ""),
        ):
            with self.subTest(name=name):
                command = [
                    sys.executable,
                    "-c",
                    "import sys; print(sys.argv[1]); sys.exit(4)",
                    log,
                ]
                with self.assertRaises(RuntimeError) as error:
                    execute(command, self.root / name, "opc")
                message = "native_command_failed:opc"
                self.assertEqual(
                    str(error.exception), message + (":" + expected if expected else "")
                )

    def test_fragment_length_filter_must_exceed_maximum(self):
        initial = self.deck.read_text()
        original = "fragment_max 0.060 -minlen 0.200"
        for options in ("-minlen .05", "-rem 0.01 -minlen 0.049"):
            with self.subTest(options=options):
                child = initial.replace(original, f"fragment_max 0.050 {options}")
                with self.assertRaisesRegex(ValueError, "-minlen must be greater"):
                    validate_recipe(child, initial)
        for options in ("", " -minlen 0.051", " -rem 0.01 -minlen .1"):
            with self.subTest(options=options):
                child = initial.replace(original, f"fragment_max 0.050{options}")
                validate_recipe(child, initial)

    def test_roles_share_the_full_process_manual(self):
        trial = {"id": "trial-1", "proposal": {"expected": "Lower Max EPE"}}
        manual = process_manual()
        self.assertIn("fragment_max", manual)
        self.assertIn("max_iter_movement", manual)
        for text in (
            instructions(),
            reflection_prompt(trial, []),
            curator_prompt("Measured improvement", 0, {trial["id"]: trial}, []),
        ):
            self.assertEqual(text.count(manual), 1)
        for term in (
            "update_experience",
            "next_experiments",
            "bullet_tags",
            "Skill Bank",
        ):
            self.assertNotIn(term, manual)

    def test_operation_target_is_a_current_line_id(self):
        tools = {item["name"]: item for item in ROLE_TOOLS["actor"]}
        proposal = tools["compile_candidate"]["parameters"]["properties"]["proposal"]
        operations = proposal["properties"]["operations"]
        target = operations["items"]["properties"]["target"]
        self.assertEqual(target["type"], "string")
        self.assertIn("inspect_state.lines[].id", target["description"])
        self.assertNotIn("recipe ID", target["description"])
        deck = self.deck.read_text()
        current = editable(deck)
        line = next(r for r in current["lines"] if r["command"] == "OPC_ITERATION")
        operation = dict(action="replace", target=line["id"], lines=["OPC_ITERATION 4"])
        self.assertIn("OPC_ITERATION 4", apply_operations(deck, [operation]))
        for wrong_id in (current["parent_sha256"], line["command"]):
            with self.assertRaisesRegex(ValueError, "unknown_or_protected_target"):
                apply_operations(deck, [dict(operation, target=wrong_id)])

    def test_failed_measurement_instructions_follow_role_permissions(self):
        for status in ("evaluation_failed", "measured"):
            trial = {
                "id": "trial-1",
                "status": status,
                "measurement_valid": False,
                "proposal": {"expected": "Lower Max EPE"},
                "error": {"type": "missing_measurement"},
            }
            reflection = reflection_prompt(trial, [])
            revision = curator_prompt("", 0, {trial["id"]: trial}, [])
            for text in (reflection, revision):
                self.assertIn("missing_measurement", text)
                self.assertIn('"physical_effect": "unknown"', text)
            for term in ("ADD", "empty operations list", "update_experience"):
                self.assertNotIn(term, reflection)
                self.assertIn(term, revision)

    def test_geometry_uses_main_controls_and_all_iteration_blocks(self):
        base = self.deck.read_text()
        edges = [{"target_edge_length_um": n} for n in (0.135, 0.2, 0.27)]
        geometry = main_geometry(catalog(base), edges)
        self.assertEqual(geometry["main_nm"]["fragment_max"], 60)
        self.assertEqual(geometry["iteration_blocks"], [5, 1, 1, 1, 2])
        self.assertEqual(geometry["steps"], 10)
        self.assertEqual(geometry["travel_ceiling_nm"], 50)
        self.assertEqual(geometry["step_over_min_piece"], 0.2)
        self.assertEqual(geometry["shorter_than_minlen"], 1)
        self.assertEqual(geometry["minlen_nm"], 200)
        self.assertEqual(geometry["visible_edge_lengths_nm"], [135, 200, 270])
        self.assertEqual(
            main_geometry(catalog(base), edges[1:])["shorter_than_minlen"], 0
        )
        fields = {
            "main_nm",
            "iteration_blocks",
            "steps",
            "step_over_min_piece",
            "travel_ceiling_nm",
            "interpretation",
        }
        threshold_fields = {
            "minlen_nm",
            "visible_edge_lengths_nm",
            "shorter_than_minlen",
        }
        self.assertEqual(set(geometry), fields | threshold_fields)
        changed = base.replace(" -minlen 0.200", "").replace(
            "OPC_ITERATION 5", "OPC_ITERATION 4"
        )
        updated = main_geometry(catalog(changed), edges)
        self.assertEqual(updated["travel_ceiling_nm"], 45)
        self.assertEqual(set(updated), fields)

    def test_numeric_trial_order_after_reload(self):
        self.state["evidence"] = {
            f"trial-{i}": {"id": f"trial-{i}"} for i in [1, 10, 2, 9]
        }
        self.assertEqual(
            [e["id"] for e in self.tools._ordered_trials()],
            ["trial-1", "trial-2", "trial-9", "trial-10"],
        )

    def test_invalid_measurement_preserves_diagnostics_only(self):
        e = {
            "id": "trial-1",
            "status": "measured",
            "measurement_valid": False,
            "after": self.metrics,
            "spatial": {"new_hotspots": self.result["hotspots"]},
            "error": {"gauge_diagnostics": {"nearest_tie_count": 1}},
        }
        self.state["evidence"][e["id"]] = e
        summary = evidence_summary(e)
        self.assertIsNone(summary["after"])
        self.assertEqual(summary["spatial"]["new_hotspots"], [])
        self.assertEqual(failure_stage(e)["measurement"], "invalid")
        spatial = self.tools.dispatch(
            "read_evidence", {"trial_id": e["id"], "section": "spatial"}
        )
        self.assertEqual(spatial["hotspots"], [])
        self.assertEqual(spatial["error"], e["error"])
        self.assertEqual(e["after"], self.metrics)

    def test_scoring_failure_has_no_physical_response(self):
        target = self.root / "child.svrf"
        target.write_text(
            self.deck.read_text().replace("jog_freeze 0.010", "jog_freeze 0.009")
        )
        self.state["seen"] = []
        candidate = {
            "recipe": reference(target),
            "proposal": {"parent_sha256": self.recipe["sha256"]},
            "semantic_key": "new",
        }

        def unavailable(name, recipe, kind):
            folder = self.root / "trials" / name
            write(folder / "request.json", {"recipe": recipe})
            write(folder / "opc-result.json", {"returncode": 0})
            raise ValueError("nonunique_target_contour_feature_mapping:1:[1,2]")

        summary = submit_trial(
            candidate,
            root=self.root,
            state=self.state,
            case={"case": {}, "contract": {}},
            quality_ratio=1.02,
            budget=self.budget,
            evaluate=unavailable,
            save=lambda: None,
        )
        self.assertIs(summary["measurement_valid"], False)
        self.assertIsNone(summary["after"])
        self.assertEqual(self.state["recipe"], self.recipe)
        self.assertEqual(self.budget.counts()["candidates"], 1)
        entry = self.state["evidence"]["trial-1"]
        self.assertEqual(failure_stage(entry)["measurement"], "scoring_failed")
        self.assertEqual(failure_stage(entry)["execution"], "succeeded")
        spatial = self.tools.dispatch(
            "read_evidence", {"trial_id": "trial-1", "section": "spatial"}
        )
        self.assertEqual(spatial["error"], entry["error"])
        self.assertFalse(spatial["hotspots"])

    def test_reflection_is_read_only(self):
        fields = {k: "observed" for k in REFLECTION_FIELDS}
        fields["bullet_tags"] = []
        obj = json.dumps(fields)
        for suffix in [', "patch": {"partial"', ', "unexpected": "ignore"}']:
            self.assertEqual(json.loads(checked_reflection(obj[:-1] + suffix)), fields)
        for text in [
            obj[:-1],
            obj.replace('"reasoning": "observed"', '"reasoning": []'),
            obj.replace('"key_insight":', '"reasoning":'),
            obj[:-5] + ' "patch": {}',
        ]:
            with self.assertRaises(ValueError):
                checked_reflection(text)
