import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
MAX = "edge_normal_max_epe_nm"
MEAN = "edge_normal_mean_epe_nm"
PVB = "pv_band_area_per_target_edge_um"
VIOLATIONS = ("mrc_total_result_count", "sraf_printability_violation_count")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs(case, spec, folder):
    name = case["case_id"]
    contract = spec["case"]["contract"]
    inputs = contract["input_refs"]
    if (
        spec["case"]["case"]["case_id"] != name
        or inputs["target"]["sha256"] != case["layout_sha256"]
        or spec["case"]["case"]["target_layer"] != case["target_layer"]
        or contract["target_layer"] != case["target_layer"][0]
    ):
        raise ValueError(f"Layout mismatch for {name}")
    template = (ROOT / "data/cases" / name / "R0.svrf").read_text()
    prepared = (folder / "R0.svrf").read_text()
    model_root = read(folder / "site.json")["calibre"]["model_root"]
    if (
        prepared
        != template.replace("@LITHO_MODEL_ROOT@", str((ROOT / model_root).resolve()))
        or spec["case"]["initial_recipe"] != inputs["recipe"]
        or hashlib.sha256(prepared.encode()).hexdigest() != inputs["recipe"]["sha256"]
    ):
        raise ValueError(f"Initial recipe mismatch for {name}")


def check_report(case, report, entries):
    if report["status"] != "complete" or report["terminal_repeat"] != "passed":
        raise ValueError(f"{case} has no confirmed endpoint")
    cost = report["cost"]
    if (
        cost["candidates"] != 10
        or cost["opc_calls"] != 12
        or report["trial_ids"] != [f"trial-{n}" for n in range(1, 11)]
    ):
        raise ValueError(f"{case} requires R0, ten trials and a final repeat")
    counts = Counter(v["kind"] for v in entries.values())
    if any(entry["status"] not in ("complete", "failed") for entry in entries.values()):
        raise ValueError(f"{case} has an unfinished ledger entry")
    if counts != Counter(cost) or any(
        entries[f"physical/{name}"]["status"] != "complete"
        for name in ("R0", "endpoint-repeat")
    ):
        raise ValueError(f"{case} has an inconsistent run ledger")
    initial, final = report["initial"], report["final"]
    for values in (initial, final):
        for key in (MAX, MEAN, PVB, *VIOLATIONS):
            value = values[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{case} has an invalid {key}")
        if any(values[key] != 0 for key in VIOLATIONS):
            raise ValueError(f"{case} has MRC or SRAF violations")
    if any(final[key] > initial[key] * 1.02 for key in (MEAN, PVB)):
        raise ValueError(f"{case} exceeds a quality cap")
    if report["success"] is not (initial[MAX] - final[MAX] >= 0.1):
        raise ValueError(f"{case} has an inconsistent success flag")


def collect(paths, partial):
    if not paths:
        raise ValueError("Provide at least one batch")
    cases = {c["case_id"]: c for c in read(ROOT / "data/cases.json")["cases"]}
    standard_budget = {
        "candidates": 10,
        "model_calls": 180,
        "opc_calls": 12,
        "pattern_jobs": 10,
    }
    reports = {}
    profile = None
    for path in paths:
        status = read(path / "STATUS.json")
        folders = {d.name: d for d in (path / "runs").iterdir() if d.is_dir()}
        if not folders or set(folders) != set(status):
            raise ValueError(f"Unfinished or missing runs under {path}")
        for name, directory in sorted(folders.items()):
            if name in reports:
                raise ValueError(f"Duplicate window {name}")
            if name not in cases:
                raise ValueError(f"Unknown window {name}")
            spec = read(directory / "manifest.json")
            inputs = spec["case"]["contract"]["input_refs"]
            check_inputs(cases[name], spec, path / "inputs" / name)
            process = {
                k: v["sha256"] for k, v in inputs.items() if k.startswith("model_")
            }
            protocol = spec["protocol"]
            if (
                not process
                or spec["case"]["contract"]["mrc_profile_nm"] != 20
                or spec["budget"] != standard_budget
                or protocol["repeat_tolerance"] != 1e-9
                or not protocol["require_full_candidate_budget"]
                or protocol["quality_ratio"] != 1.02
                or protocol["success_delta_nm"] != 0.1
                or protocol["calibration_repeat"]
                or not protocol["terminal_repeat"]
            ):
                raise ValueError(
                    f"{name} requires the standard ten-trial evaluation protocol"
                )
            current = ({k: v for k, v in spec.items() if k != "case"}, process)
            if profile is not None and current != profile:
                raise ValueError(
                    f"Different code, settings or process model for {name}"
                )
            profile = current
            report = read(directory / "REPORT.json")
            if status[name] != report:
                raise ValueError(f"Inconsistent status for {name}")
            if read(directory / "memory/initial.json") != []:
                raise ValueError(f"{name} did not start with an empty Skill Bank")
            check_report(name, report, read(directory / "ledger.json")["entries"])
            if any(report["cost"][k] > limit for k, limit in standard_budget.items()):
                raise ValueError(f"{name} exceeds the experiment budget")
            reports[name] = report
    missing = sorted(cases.keys() - reports.keys())
    if missing and not partial:
        raise ValueError("Missing windows: " + ", ".join(missing))
    return cases, reports, missing


def metrics(rows, stage):
    values = [r[stage] for r in rows]
    return {
        "mean_max_epe_nm": fmean(v[MAX] for v in values),
        "mean_epe_nm": fmean(v[MEAN] for v in values),
        "pvb_1e-3_um": 1000 * fmean(v[PVB] for v in values),
    }


def summarize(paths, partial=False):
    cases, reports, missing = collect(paths, partial)
    layers = {}
    for layer in ["poly", "metal"]:
        rows = [r for k, r in reports.items() if cases[k]["domain"] == layer]
        if rows:
            layers[layer] = {
                "windows": len(rows),
                "initial": metrics(rows, "initial"),
                "final": metrics(rows, "final"),
            }
    rows = list(reports.values())
    return {
        "windows": len(rows),
        "missing": missing,
        "layers": layers,
        "mean_final_max_epe_nm": fmean(r["final"][MAX] for r in rows),
        "successful_windows": sum(r["success"] for r in rows),
        "valid_candidate_measurements": sum(
            r["candidate_outcomes"]["measurement_valid"] for r in rows
        ),
        "opc_calls_excluding_r0": sum(r["cost"]["opc_calls"] - 1 for r in rows),
        "model_calls": sum(r["cost"]["model_calls"] for r in rows),
        "pattern_jobs": sum(r["cost"]["pattern_jobs"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Summarize completed VPEvolve runs using the Table 1 conventions."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[ROOT / "data/runs/vpevolve"],
        help="Batch directories containing STATUS.json and runs/",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Allow a subset of windows. Every included run must be complete.",
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(summarize(args.paths, args.partial), indent=2, allow_nan=False)
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
