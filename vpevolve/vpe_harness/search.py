import json
from functools import lru_cache

import numpy as np

from ..evaluator.kernels.common import digest, verify_ref
from ..evaluator.kernels.operations import catalog
from ..evaluator.kernels.spatial_rules import strip, unpack
from ..evaluator.objective import ORDER
from ..skill_bank.validation import intervention_keys


def search_facts(evidence, current):
    rows = []
    ordered = sorted(evidence.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))
    for e in ordered:
        keys = intervention_keys(e)
        valid = e.get("measurement_valid") is True
        rows.append(
            {
                "trial_id": e["id"],
                "parent_sha256": e["parent_recipe"]["sha256"],
                "intervention_keys": keys,
                "measurement_valid": valid,
                "feasible": e["decision"].get("assessment", {}).get("feasible", False),
                "retained": e["decision"]["retained"],
                "max_gain_nm": e["before"][ORDER[0]] - e["after"][ORDER[0]]
                if valid
                else None,
                "retained_max_gain_nm": e["before"][ORDER[0]] - e["after"][ORDER[0]]
                if e["decision"]["retained"]
                else 0,
            }
        )
    consecutive = []
    for row in reversed(rows):
        if (
            not row["measurement_valid"]
            or not row["feasible"]
            or not row["intervention_keys"]
            or any(k.startswith("local_") for k in row["intervention_keys"])
        ):
            break
        consecutive.insert(0, row)
        if len(consecutive) == 2:
            break
    hotspots = current.get("hotspots", [])
    return {
        "recent_responses": [
            {"trial_id": e["id"], "response": e["response_profile"]}
            for e in ordered[-3:]
            if "response_profile" in e
        ],
        "trial_history": rows[-12:],
        "older_trial_ids": [r["trial_id"] for r in rows[:-12]],
        "last_consecutive_feasible_global_trials": [r["trial_id"] for r in consecutive],
        "retained_gain_in_these_trials_nm": sum(
            r["retained_max_gain_nm"] for r in consecutive
        ),
        "single_worst_only_gain_ceiling_nm": max(
            0, hotspots[0]["magnitude_epe_nm"] - hotspots[1]["magnitude_epe_nm"]
        )
        if len(hotspots) >= 2
        else None,
        "ceiling_assumption": "Only the worst listed gauge improves; every other gauge stays unchanged. Not a prediction for a pattern matching multiple edges.",
    }


def parent_settings(deck):
    controls = {
        "max_iter_movement",
        "max_opc_move",
        "feedback",
        "fragment_min",
        "fragment_max",
        "jog_freeze",
    }
    settings = {}
    for row in catalog(unpack(deck)[0]):
        if row["command"] in controls:
            settings.setdefault(row["scope"] + "|" + row["command"], []).append(
                row["line"]
            )
    return settings


def feasible_tradeoffs(ordered):
    metrics = [ORDER[0], *ORDER[2:]]
    points = []
    if ordered:
        points.append(
            {
                "trial_id": "R0",
                "recipe": ordered[0]["parent_recipe"],
                "metrics": ordered[0]["before"],
            }
        )
    points.extend(
        {"trial_id": e["id"], "recipe": e["child_recipe"], "metrics": e["after"]}
        for e in ordered
        if e.get("measurement_valid")
        and e["decision"].get("assessment", {}).get("feasible")
    )
    frontier = [
        p
        for p in points
        if not any(
            all(q["metrics"][k] <= p["metrics"][k] for k in metrics)
            and any(q["metrics"][k] < p["metrics"][k] for k in metrics)
            for q in points
        )
    ]
    result = []
    for p in frontier[-6:]:
        deck = verify_ref(p["recipe"]).read_text()
        local = {"displacement": strip(deck)[1], "feedback": unpack(deck)[1]}
        result.append(
            {
                "trial_id": p["trial_id"],
                "recipe_sha256": p["recipe"]["sha256"],
                "metrics": {k: p["metrics"][k] for k in metrics},
                "settings": parent_settings(deck),
                "local_state": {
                    kind: {"count": len(rules), "sha256": digest(rules)}
                    for kind, rules in local.items()
                },
            }
        )
    return result


@lru_cache(maxsize=16)
def _tail(path, sha256):
    ref = {"path": path, "sha256": sha256}
    with np.load(verify_ref(ref), allow_pickle=False) as values:
        errors = np.abs(values["signed_epe_nm"])
        edges = values["edge_index"]
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite measured gauge")
        return {
            "sample_count": int(errors.size),
            "sampled_edges": int(np.unique(edges).size),
            "above_nm": {
                str(t): {
                    "gauges": int((errors > t).sum()),
                    "edges": int(np.unique(edges[errors > t]).size),
                    "mean_excess_nm": float(np.maximum(errors - t, 0).mean()),
                }
                for t in (2, 3, 5)
            },
            "interpretation": "Gauges count samples above the threshold. Edges count their distinct source edges. Mean excess averages max(abs(EPE) - threshold, 0) over all samples. Multiple gauges can share an edge.",
        }


def search_board(evidence, current):
    ordered = sorted(evidence.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))
    trials = []
    for e in ordered:
        valid = e.get("measurement_valid") is True
        assessment = e["decision"].get("assessment", {})
        row = {
            "trial_id": e["id"],
            "controls": intervention_keys(e),
            "control_changes": e.get("executed_changes", {}).get("control_changes"),
            "parent_sha256": e["parent_recipe"]["sha256"],
            "child_is_current": e["child_recipe"]["sha256"] == current["recipe_sha256"],
            "measurement_valid": valid,
            "feasible": assessment.get("feasible", False),
            "retained": e["decision"]["retained"],
            "reasons": assessment.get("reasons", []),
        }
        if not valid:
            row["error"] = e.get("error", {}).get("type", e.get("status"))
        for label, metric in zip(
            ("max_gain_nm", "top10_gain_nm", "mean_gain_nm", "pvb_gain_um"),
            ORDER,
            strict=True,
        ):
            row[label] = e["before"][metric] - e["after"][metric] if valid else None
        trials.append(row)
    local_responses = []
    for e in ordered:
        if "local_displacement" not in intervention_keys(e) or not e.get(
            "measurement_valid"
        ):
            continue
        gains = [
            r.get("absolute_epe_gain_nm", 0)
            for r in e.get("spatial", {}).get("fixed_focus_responses", [])
        ]
        local_responses.append(
            {
                "trial_id": e["id"],
                "largest_tracked_focus_gain_nm": max(gains, default=0),
                "global_max_gain_nm": e["before"][ORDER[0]] - e["after"][ORDER[0]],
            }
        )
    ref = current.get("artifacts", {}).get("normal", {}).get("all_gauge_values")
    return {
        "trials": trials,
        "gain_definition": "Parent minus candidate, including rejected candidates. Null for invalid measurements.",
        "feasible_tradeoffs": feasible_tradeoffs(ordered),
        "tradeoff_interpretation": "Up to six recent nondominated feasible measurements in Max, Mean and PVB. Global settings do not include the local rules in local_state. The retained recipe remains the parent.",
        "local_focus_vs_global_response": local_responses[-3:],
        "tail": _tail(ref["path"], ref["sha256"]) if ref else {"available": False},
    }


def planning_horizon(counts, limits, terminal_repeat):
    slots = max(0, limits["candidates"] - counts.get("candidates", 0))
    opc = max(0, limits["opc_calls"] - counts.get("opc_calls", 0))
    reserve = int(bool(terminal_repeat))
    return {
        "candidate_slots_remaining": slots,
        "opc_calls_remaining": opc,
        "endpoint_repeat_reserve": reserve,
        "search_trials_remaining": min(slots, max(0, opc - reserve)),
    }


def planning_context(tools):
    horizon = planning_horizon(
        tools.budget.counts(),
        tools.budget.data["limits"],
        tools.protocol.get("terminal_repeat", False),
    )
    return "\nCurrent measured-run planning horizon: " + json.dumps(horizon)


def search_context(tools, **extra):
    board = search_board(tools.state["evidence"], tools.state["current"])
    return "\nMeasured search context: " + json.dumps({"search_board": board, **extra})
