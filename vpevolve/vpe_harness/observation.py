from ..evaluator.objective import HARD, ORDER
from ..evaluator.kernels.common import digest, load, verify_ref
from ..evaluator.measurement import fixed_gauge_responses
from .actions import changes_view, editable, rule_id


def compact_hotspot(hotspot):
    keys = (
        "gauge_id",
        "hotspot_id",
        "edge_id",
        "x_um",
        "y_um",
        "category",
        "magnitude_epe_nm",
        "signed_epe_nm",
        "normal",
        "target_edge_endpoints_um",
        "target_edge_length_um",
        "normal_ray_target_space_um",
        "normal_ray_target_width_um",
    )
    return {key: hotspot[key] for key in keys if key in hotspot}


def evidence_summary(evidence):
    summary = {
        k: evidence[k]
        for k in (
            "id",
            "status",
            "context",
            "before",
            "after",
            "decision",
            "actual_diff",
            "executed_changes",
            "suggestion_use",
            "response_profile",
            "error",
            "measurement_valid",
        )
        if k in evidence
    }
    if "executed_changes" in evidence:
        summary["executed_changes"] = changes_view(evidence["executed_changes"])
        summary["actual_diff"] = evidence["executed_changes"]["global_diff"]
    if len(summary.get("actual_diff", "")) > 4000:
        summary["actual_diff_characters"] = len(summary["actual_diff"])
        summary["actual_diff"] = summary["actual_diff"][:4000]
        summary["actual_diff_truncated"] = True
    spatial = evidence.get("spatial", {})
    if evidence.get("measurement_valid") is False:
        summary["after"] = None
        spatial = {"unknown": "Invalid measurement. No verified spatial response."}
    summary["spatial"] = {
        "fixed_focus_responses": spatial.get("fixed_focus_responses", []),
        "new_hotspots": [
            compact_hotspot(h) for h in spatial.get("new_hotspots", [])[:3]
        ],
        "new_hotspot_responses": spatial.get("new_hotspot_responses", [])[:3],
        "unknown": spatial.get("unknown"),
    }
    summary["evidence_sha256"] = digest(evidence)
    summary["detail_access"] = (
        "read_evidence: proposal or spatial section; spatial uses offset/limit pagination"
    )
    return summary


def observe(recipe, current, r0, budget, judgments):
    return {
        **editable(recipe),
        "current": current,
        "R0": r0,
        "budget_used": budget.counts(),
        "budget_limits": budget.data["limits"],
        "experience": judgments,
    }


def _edited_gauges(changes):
    before = {rule_id(r): r for r in changes["local_rules_before"]}
    after = {rule_id(r): r for r in changes["local_rules_after"]}
    for key, rule in (before | after).items():
        if before.get(key) == after.get(key):
            continue
        asset = load(verify_ref(rule["asset_ref"]))
        geometry = next(
            ref
            for ref in asset["evidence_refs"]
            if ref["path"].endswith("/geometry.json")
        )
        target = load(verify_ref(geometry))["hotspot"]
        if (
            asset["target_edge_id"] != target["edge_id"]
            or rule["focus_um"] != [target["x_um"], target["y_um"]]
            or rule["normal"] != target["normal"]
        ):
            raise ValueError("Local rule does not match its source gauge")
        yield key, target


def _single_rule_step(changes):
    if changes.get("global_diff") or "feedback_rules_after" in changes:
        return None
    steps = [m for m in changes.get("mask_motion", []) if m["requested_increment_nm"]]
    return steps[0] if len(steps) == 1 else None


def _consecutive_gains(parent, history, changes, row, key):
    step = _single_rule_step(changes)
    if (
        not step
        or step["rule_id"] != key
        or not step["parent_requested_nm"]
        or "unknown" in row
    ):
        return
    previous = next(
        (
            trial
            for trial in history.values()
            if trial["decision"]["retained"]
            and trial["measurement_valid"]
            and trial["child_recipe"]["sha256"] == parent["recipe_sha256"]
        ),
        None,
    )
    if previous is None:
        return
    prior = _single_rule_step(previous["executed_changes"])
    if (
        not prior
        or prior["rule_id"] != key
        or prior["requested_total_nm"] != step["parent_requested_nm"]
    ):
        return
    for gauge in previous["spatial"]["fixed_focus_responses"]:
        if (
            gauge["gauge_id"] == row["gauge_id"]
            and gauge.get("after_signed_epe_nm") == row["before_signed_epe_nm"]
        ):
            row["consecutive_local_edits"] = {
                "previous_retained_trial": previous["id"],
                "requested_totals_nm": [
                    prior["parent_requested_nm"],
                    step["parent_requested_nm"],
                    step["requested_total_nm"],
                ],
                "signed_epe_nm": [
                    gauge["before_signed_epe_nm"],
                    row["before_signed_epe_nm"],
                    row["after_signed_epe_nm"],
                ],
                "previous_step_gain_nm": gauge["absolute_epe_gain_nm"],
                "current_step_gain_nm": row["absolute_epe_gain_nm"],
                "combined_gain_nm": abs(gauge["before_signed_epe_nm"])
                - abs(row["after_signed_epe_nm"]),
            }
            return


def spatial_response(parent, child, changes=None, history=None):
    old = parent.get("hotspots", [])[:10]
    original_count = len(old)
    new = child.get("hotspots", [])[:10]
    targets = {}
    if changes and child.get("measurement_valid"):
        tracked = {h.get("gauge_id", h.get("hotspot_id")) for h in old}
        for key, target in _edited_gauges(changes):
            targets[target["gauge_id"]] = key
            if target["gauge_id"] not in tracked:
                old.append(target)
                tracked.add(target["gauge_id"])
    rows = fixed_gauge_responses(parent, child, old + new)
    fixed = rows[: len(old)]
    for index, row in enumerate(fixed):
        key = targets.get(row["gauge_id"])
        if key is not None:
            if index >= original_count:
                row["edited_local_rule_id"] = key
            if history:
                _consecutive_gains(parent, history, changes, row, key)
    return {
        "fixed_focus_responses": fixed,
        "new_hotspots": new,
        "new_hotspot_responses": rows[len(old) :],
    }


def proposal_view(evidence):
    if evidence.get("intent_ref"):
        return load(verify_ref(evidence["intent_ref"]))
    proposal = evidence["proposal"]
    return {k: v for k, v in proposal.items() if k != "local_rules"} | {
        "compiled_rule_count": len(proposal.get("local_rules", [])),
        "rule_details": "read_evidence section=compiled_rules with offset/limit",
    }


def main_geometry(lines, hotspots):
    rows = [row for row in lines if row["scope"] == "denseopc_options METAL_OPTS"]
    settings = {row["command"]: row["line"].split()[1:] for row in rows}
    sizes = {
        name: round(float(settings[name][0]) * 1000, 5)
        for name in (
            "fragment_min",
            "fragment_max",
            "max_iter_movement",
            "max_opc_move",
        )
    }
    blocks = [
        int(row["line"].split()[1]) for row in rows if row["command"] == "OPC_ITERATION"
    ]
    step = sizes["max_iter_movement"]
    context = {
        "main_nm": sizes,
        "iteration_blocks": blocks,
        "steps": sum(blocks),
        "step_over_min_piece": round(step / sizes["fragment_min"], 4),
        "travel_ceiling_nm": min(sizes["max_opc_move"], sum(blocks) * step),
        "interpretation": "Configured lengths and upper bounds. Actual motion and printed error can differ.",
    }
    arguments = settings["fragment_max"]
    if "-minlen" in arguments:
        threshold = round(float(arguments[arguments.index("-minlen") + 1]) * 1000, 5)
        lengths = [
            round(h["target_edge_length_um"] * 1000, 5)
            for h in hotspots
            if h.get("target_edge_length_um") is not None
        ]
        context.update(
            minlen_nm=threshold,
            visible_edge_lengths_nm=lengths,
            shorter_than_minlen=sum(v < threshold for v in lengths),
        )
    return context


def response_profile(evidence, r0, quality_ratio):
    if evidence.get("measurement_valid") is not True:
        return {"measurement": "unknown", "objective_response": "unknown"}
    before, after = evidence["before"], evidence["after"]
    gain = before[ORDER[0]] - after[ORDER[0]]
    margins = {}
    for key in ORDER[2:]:
        cap = r0[key] * quality_ratio
        margins[key] = {
            "value": after[key],
            "cap": cap,
            "headroom": cap - after[key],
            "excess_fraction": max(0, after[key] / cap - 1) if cap else None,
        }
    return {
        "measurement": "valid",
        "objective_response": "improved"
        if gain > 0
        else "worsened"
        if gain < 0
        else "unchanged",
        "max_gain_nm": gain,
        "metric_gains": {key: before[key] - after[key] for key in ORDER},
        "quality": margins,
        "hard_violations": {key: after[key] for key in HARD},
        "feasible": evidence["decision"]["assessment"]["feasible"],
        "retained": evidence["decision"]["retained"],
        "interpretation": "Observed intervention response at this parent and scope; objective benefit and feasibility are separate. No single-control causal attribution for a joint edit.",
    }
