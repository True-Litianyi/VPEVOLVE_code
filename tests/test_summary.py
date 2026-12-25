import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summarize = runpy.run_path(str(ROOT / "scripts/summarize.py"))["summarize"]


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def batch(path, cases, process="model"):
    status = {}
    for case in cases:
        name = case["case_id"]
        folder = path / "runs" / name
        (folder / "memory").mkdir(parents=True)
        write(folder / "memory/initial.json", [])
        refs = {
            "target": {"sha256": case["layout_sha256"]},
            "model_0": {"sha256": process},
        }
        spec = json.loads((ROOT / "configs/run.json").read_text())
        prepared = path / "inputs" / name
        prepared.mkdir(parents=True)
        write(prepared / "site.json", {"calibre": {"model_root": "data/private"}})
        template = (ROOT / "data/cases" / name / "R0.svrf").read_text()
        recipe = template.replace("@LITHO_MODEL_ROOT@", str(ROOT / "data/private"))
        (prepared / "R0.svrf").write_text(recipe)
        refs["recipe"] = {"sha256": hashlib.sha256(recipe.encode()).hexdigest()}
        spec["case"] = {
            "case": case,
            "initial_recipe": refs["recipe"],
            "contract": {
                "input_refs": refs,
                "target_layer": case["target_layer"][0],
                "mrc_profile_nm": 20,
            },
        }
        write(folder / "manifest.json", spec)
        ids = [f"trial-{i}" for i in range(1, 11)]
        entries = {key: {"kind": "candidates", "status": "complete"} for key in ids}
        for key in ["R0", *ids, "endpoint-repeat"]:
            entries[f"physical/{key}"] = {
                "kind": "opc_calls",
                "status": "failed" if key == "trial-1" else "complete",
            }
        write(folder / "ledger.json", {"entries": entries})
        metrics = {
            "edge_normal_max_epe_nm": 10.0,
            "edge_normal_mean_epe_nm": 1.0,
            "pv_band_area_per_target_edge_um": 0.004,
            "mrc_total_result_count": 0,
            "sraf_printability_violation_count": 0,
        }
        status[name] = {
            "initial": metrics,
            "final": metrics
            | {"edge_normal_max_epe_nm": 4 if case["domain"] == "poly" else 8},
            "status": "complete",
            "terminal_repeat": "passed",
            "success": True,
            "trial_ids": ids,
            "candidate_outcomes": {"measurement_valid": 9},
            "cost": {
                "opc_calls": 12,
                "candidates": 10,
                "model_calls": 0,
                "pattern_jobs": 0,
            },
        }
        write(folder / "REPORT.json", status[name])
    write(path / "STATUS.json", status)
    return status


class TestSummary(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.a, self.b = (Path(directory.name) / x for x in ("a", "b"))
        self.cases = json.loads((ROOT / "data/cases.json").read_text())["cases"]

    def test_two_batches_and_failed_measurements(self):
        batch(self.a, self.cases[:8])
        batch(self.b, self.cases[8:])
        result = summarize([self.a, self.b])
        self.assertEqual(result["mean_final_max_epe_nm"], 6)
        self.assertEqual(result["layers"]["poly"]["final"]["mean_max_epe_nm"], 4)
        self.assertEqual(result["layers"]["metal"]["initial"]["pvb_1e-3_um"], 4)
        self.assertEqual(result["valid_candidate_measurements"], 180)
        self.assertEqual(result["opc_calls_excluding_r0"], 220)
        self.assertEqual(result["missing"], [])

    def test_incomplete_duplicate_and_mixed_runs(self):
        batch(self.a, self.cases[:1])
        batch(self.b, self.cases[1:2], "other")
        self.assertEqual(len(summarize([self.a], partial=True)["missing"]), 19)
        with self.assertRaisesRegex(ValueError, "Missing"):
            summarize([self.a])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize([self.a, self.a], partial=True)
        with self.assertRaisesRegex(ValueError, "Different"):
            summarize([self.a, self.b], partial=True)

    def test_protocol_mismatch(self):
        name = next(iter(batch(self.a, self.cases[:1])))
        folder = self.a / "runs" / name
        manifest = folder / "manifest.json"
        original = manifest.read_text()
        for fields, value in [
            (("case", "contract", "mrc_profile_nm"), 30),
            (("case", "contract", "target_layer"), 77),
            (("case", "initial_recipe", "sha256"), "other"),
            (("protocol", "repeat_tolerance"), 1),
            (("budget", "model_calls"), 999),
        ]:
            with self.subTest(fields=fields):
                spec = json.loads(original)
                item = spec
                for key in fields[:-1]:
                    item = item[key]
                item[fields[-1]] = value
                write(manifest, spec)
                with self.assertRaises(ValueError):
                    summarize([self.a], partial=True)
        manifest.write_text(original)
        ledger = json.loads((folder / "ledger.json").read_text())
        ledger["entries"]["trial-1"]["status"] = "intent"
        write(folder / "ledger.json", ledger)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            summarize([self.a], partial=True)

    def test_invalid_endpoint_and_call_mismatch(self):
        status = batch(self.a, self.cases[:1])
        name = next(iter(status))
        folder = self.a / "runs" / name
        report = status[name]
        for field, value, error in [
            ("terminal_repeat", "failed", "endpoint"),
            (
                "final",
                report["final"] | {"edge_normal_mean_epe_nm": 1.021},
                "quality cap",
            ),
            ("cost", report["cost"] | {"model_calls": 1}, "ledger"),
        ]:
            with self.subTest(field=field):
                bad = report | {field: value}
                write(folder / "REPORT.json", bad)
                write(self.a / "STATUS.json", {name: bad})
                with self.assertRaisesRegex(ValueError, error):
                    summarize([self.a], partial=True)
