"""Measured search progress and revision context; no predetermined recipe schedule."""

from functools import lru_cache

import numpy as np

from ..environment.kernels.common import digest, verify_ref
from ..environment.objective import ORDER
from .decision import search_facts
from .experience.revisions import intervention_keys, topic_keys


def feasible_tradeoffs(ordered):
    """Measured alternatives in Max/Mean/PVB, not predicted safe proposals."""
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
    from ..environment.kernels.recipe_compiler import strip, unpack
    from .experience.retrieval import parent_settings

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
            "above_nm": {
                str(t): {
                    "gauges": int((errors > t).sum()),
                    "edges": int(np.unique(edges[errors > t]).size),
                    "mean_excess_nm": float(np.maximum(errors - t, 0).mean()),
                }
                for t in (2, 3, 5)
            },
            "interpretation": "Fixed-gauge tail, not independent failure modes. Group geometry and observed response before extrapolating a local rule's coverage.",
        }


def search_board(evidence, current):
    facts = search_facts(evidence, current)
    ordered = sorted(evidence.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))
    productive, unsuccessful = [], []
    for e in ordered:
        if not e.get("measurement_valid"):
            continue
        gain = e["before"][ORDER[0]] - e["after"][ORDER[0]]
        row = {
            "trial_id": e["id"],
            "controls": intervention_keys(e),
            "parent_sha256": e["parent_recipe"]["sha256"],
            "child_is_current": e["child_recipe"]["sha256"] == current["recipe_sha256"],
            "proposed_commands": [
                line
                for op in e["proposal"]["operations"]
                for line in op.get("lines", [])
            ],
            "max_gain_nm": gain,
            "feasible": e["decision"]["assessment"]["feasible"],
            "retained": e["decision"]["retained"],
        }
        (productive if gain > 0 else unsuccessful).append(row)
    low_gain = (
        len(facts["last_consecutive_feasible_global_trials"]) == 2
        and facts["retained_gain_in_these_trials_nm"] < 0.1
    )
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
        "two_consecutive_feasible_global_low_gain": low_gain,
        "global_optimality_established": False,
        "plateau_scope": "Only tested interventions; persistent hotspots and untried coupled directions still need inspection.",
        "productive_trials": productive[-6:],
        "non_improving_trials": unsuccessful[-4:],
        "single_control_trials": [
            r
            for r in productive + unsuccessful
            if len(r["controls"]) == 1 and not r["controls"][0].startswith("local_")
        ],
        "single_control_interpretation": "Multi-command edits are excluded. One isolated command contrast does not establish a monotonic trend; a feedback schedule can still change multiple coefficients. Compare parent settings and context.",
        "feasible_tradeoffs": feasible_tradeoffs(ordered),
        "tradeoff_interpretation": "Measured feasible alternatives in Max/Mean/PVB, at most six recent nondominated states. Compare a compensating global edit with local repair when current headroom is tight. Check local_state: global values alone do not restore a recipe with different local rules. All new proposals remain bound to the current recipe and ordinary budget; these alternatives are not predicted outcomes or automatic parent changes.",
        "local_focus_vs_global_response": local_responses[-3:],
        "tail": _tail(ref["path"], ref["sha256"]) if ref else {"available": False},
        "next_decision": "After a productive global bundle, compare a coupled follow-up and constraint repair before a single-point probe. Do not infer a sign/direction from EPE alone. A failed scalar trial rules out neither its family nor coupled edits. Tail reduction matters only with the frozen Max-first acceptance contract.",
    }


def revision_context(evidence, judgments, registry):
    keys = intervention_keys(evidence)
    return {
        "latest_trial": evidence["id"],
        "actual_intervention_keys": keys,
        "existing_topics": [
            {
                "id": j["id"],
                "intervention_keys": topic_keys(j, registry),
                "supports": j.get("supports", []),
                "counterexamples": j.get("counterexamples", []),
                "same_control_set": set(topic_keys(j, registry)) == set(keys),
            }
            for j in judgments
            if not j.get("superseded")
        ][-12:],
        "guidance": "Keep the earlier successful joint intervention when a follow-up changes one component. UPDATE only the same intervention question; otherwise ADD a separate conditional judgment. Preserve evidence roles on UPDATE unless explicitly reviewing them. A quality violation can support EPE response while falsifying feasibility; describe both. Do not rewrite every source judgment or convert correlation into a verified cause.",
    }


def normalize_patch(patch):
    """Decode one JSON object string; preserve all semantics for normal validation."""
    if isinstance(patch, str):
        import json

        patch = json.loads(patch)
    if not isinstance(patch, dict):
        raise ValueError("Experience patch must decode to an object")  # noqa: TRY004 -- invalid tool payload
    return patch
