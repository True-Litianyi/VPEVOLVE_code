"""Expose measurements, not preselected decisions."""

from ..environment.kernels.common import digest, load, verify_ref
from ..environment.measurement import fixed_gauge_responses
from .actions import changes_view, editable
from .experience.conditions import source_recipe_context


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
    """Shared, deterministic context view; the full trial stays on disk."""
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
            "response_profile",
            "experiment_basis",
            "experiment_conditions",
            "error",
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
    summary["spatial"] = {
        "fixed_focus_responses": spatial.get("fixed_focus_responses", []),
        "new_hotspots": [
            compact_hotspot(h) for h in spatial.get("new_hotspots", [])[:3]
        ],
        "new_hotspot_responses": spatial.get("new_hotspot_responses", [])[:3],
        "unknown": spatial.get("unknown"),
    }
    summary["evidence_sha256"] = digest(evidence)
    source_context = source_recipe_context(evidence)
    if source_context is not None:
        summary["source_recipe_context"] = source_context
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


def spatial_response(parent, child):
    old = parent.get("hotspots", [])[:10]
    new = child.get("hotspots", [])[:10]
    rows = fixed_gauge_responses(parent, child, old + new)
    return {
        "fixed_focus_responses": rows[: len(old)],
        "new_hotspots": new,
        "new_hotspot_responses": rows[len(old) :],
    }


def proposal_view(evidence):
    """Show the agent's small intent; compiled full rule state stays auditable."""
    if evidence.get("intent_ref"):
        return load(verify_ref(evidence["intent_ref"]))
    proposal = evidence["proposal"]
    return {k: v for k, v in proposal.items() if k != "local_rules"} | {
        "compiled_rule_count": len(proposal.get("local_rules", [])),
        "rule_details": "read_evidence section=compiled_rules with offset/limit",
    }
