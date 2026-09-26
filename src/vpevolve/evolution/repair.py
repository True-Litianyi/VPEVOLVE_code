"""Measured control-state context for agent-chosen compensation experiments.

This is an observation builder, not a controller. In particular, a rejected
recipe remains a measured reference and never becomes the execution parent.
"""

from copy import deepcopy

from ..environment.kernels.common import digest, verify_ref
from ..environment.kernels.operations import catalog
from ..environment.kernels.recipe_compiler import strip, unpack
from ..environment.objective import HARD, ORDER, assess
from .actions import changes_view, executed_changes, rule_view
from .experience.retrieval import parent_settings
from .strategy import response_profile

METRICS = (ORDER[0], ORDER[2], ORDER[3])
GUIDANCE = (
    "A repair must identify its measured reference trial, the joint settings to "
    "preserve, the compensation to test, and separate expected Max/Mean/PVB changes. "
    "Compare those settings with the actual current recipe: a rejected reference's "
    "benefit is not already present in the incumbent. Compile the complete change "
    "against the current parent, including local rule differences. A joint response "
    "does not establish each control's causal effect or a SRAF mechanism. These are "
    "measured alternatives, not automatic recommendations or parent switches; "
    "normal physical budgets and frozen R0 constraints still apply."
)


def _assessment(metrics, r0, quality_ratio):
    # Counted violations are already in immutable trial measurements. The shared
    # evaluator still checks every number and requires both hard counts to be zero.
    return assess(
        {"metrics": metrics, "measurement_valid": True, "hard_feasible": True},
        r0,
        quality_ratio,
    )


def _valid(assessment):
    return not any(r.startswith("invalid:") for r in assessment["reasons"])


def _recipe(ref):
    deck = verify_ref(ref).read_text()
    clean, feedback = unpack(deck)
    displacement = strip(deck)[1]
    settings = parent_settings(deck)
    # parent_settings intentionally covers the usual search controls. Include
    # every remaining editable family too, using the compiler's own catalog.
    other = {}
    for row in catalog(clean):
        key = row["scope"] + "|" + row["command"]
        if key not in settings:
            other.setdefault(key, []).append(row["line"])
    settings.update(other)
    return deck, {
        "recipe_ref": dict(ref),
        "settings": settings,
        "local_state": {
            "displacement": {
                "sha256": digest(displacement),
                "rules": [rule_view(r) for r in displacement],
            },
            "feedback": {"sha256": digest(feedback), "rules": feedback},
        },
    }


def _settings_difference(before, after):
    return {
        key: {"before": before.get(key, []), "after": after.get(key, [])}
        for key in sorted(before.keys() | after.keys())
        if before.get(key, []) != after.get(key, [])
    }


def _local_difference(before, after):
    old = {r["rule_id"]: r for r in before["displacement"]["rules"]}
    new = {r["rule_id"]: r for r in after["displacement"]["rules"]}
    return {
        "added_rule_ids": sorted(new.keys() - old.keys()),
        "removed_rule_ids": sorted(old.keys() - new.keys()),
        "updated_rule_ids": sorted(
            k for k in old.keys() & new.keys() if old[k] != new[k]
        ),
        "rule_order_changed": list(old) != list(new),
        "feedback_changed": before["feedback"] != after["feedback"],
        "details": "Scope, displacement and asset hashes are in the two recipe local_state fields.",
    }


def _current_ref(rows, current):
    sha = current.get("recipe_sha256")
    explicit = current.get("recipe_ref")
    if explicit:
        if explicit["sha256"] != sha:
            raise ValueError("Current recipe reference/hash mismatch")
        return explicit
    return next(
        (
            row[key]
            for row in rows
            for key in ("child_recipe", "parent_recipe")
            if row.get(key, {}).get("sha256") == sha
        ),
        None,
    )


def repair_context(evidence, current, r0, quality_ratio):
    """Show at most three distinct measured repair/quality alternatives.

    ``evidence`` is a trial-ID mapping or sequence; ``current`` is the measured
    incumbent response. Its optional ``recipe_ref`` is useful when the caller
    supplies only a subset of history. All recipe contents are hash-verified.
    Invalid/failed measurements cannot supply a physical repair hypothesis.
    """
    rows = list(evidence.values()) if isinstance(evidence, dict) else list(evidence)
    current_assessment = _assessment(current["metrics"], r0, quality_ratio)
    context = {
        "reference_trials": [],
        "unmeasured_trial_ids": [],
        "guidance": GUIDANCE,
    }
    if current.get("measurement_valid") is not True or not _valid(current_assessment):
        return context | {"status": "current_measurement_unknown"}

    options = []
    for row in rows:
        if row.get("measurement_valid") is not True:
            context["unmeasured_trial_ids"].append(row["id"])
            continue
        before = _assessment(row["before"], r0, quality_ratio)
        after = _assessment(row["after"], r0, quality_ratio)
        if not _valid(before) or not _valid(after):
            context["unmeasured_trial_ids"].append(row["id"])
            continue
        profile = response_profile(
            row | {"decision": row["decision"] | {"assessment": after}},
            r0,
            quality_ratio,
        )
        reasons = []
        if profile["max_gain_nm"] > 0 and not after["feasible"]:
            reasons.append("measured_gain_requires_constraint_repair")
        if after["feasible"]:
            if profile["max_gain_nm"] > 0 and any(
                profile["metric_gains"][k] < 0 for k in ORDER[2:]
            ):
                reasons.append("feasible_gain_with_quality_tradeoff")
            if any(row["after"][k] < current["metrics"][k] for k in ORDER[2:]):
                reasons.append("measured_quality_alternative")
        if reasons:
            options.append((row, profile, reasons))

    if not options:
        return context | {"status": "no_measured_repair_or_tradeoff"}
    ref = _current_ref(rows, current)
    if ref is None:
        return context | {"status": "current_recipe_reference_unavailable"}
    _, current_recipe = _recipe(ref)
    context["current"] = current_recipe | {
        "metrics": {k: current["metrics"][k] for k in METRICS},
        "quality": {
            k: {
                "cap": r0[k] * quality_ratio,
                "headroom": r0[k] * quality_ratio - current["metrics"][k],
            }
            for k in ORDER[2:]
        },
        "hard_violations": {k: current["metrics"][k] for k in HARD},
    }

    # Present distinct evidence: best measured Max needing repair, the smallest
    # constraint debt, and a feasible quality alternative. This selects context,
    # never an action, and identical recipes do not crowd out other alternatives.
    repairs = [o for o in options if not o[1]["feasible"]]
    feasible = [o for o in options if o[1]["feasible"]]
    ranked = []
    if repairs:
        ranked.append(min(repairs, key=lambda o: (o[0]["after"][ORDER[0]], o[0]["id"])))
        ranked.append(
            min(
                repairs,
                key=lambda o: (
                    sum(o[1]["hard_violations"].values()),
                    sum(
                        v["excess_fraction"]
                        if v["excess_fraction"] is not None
                        else float("inf")
                        if v["headroom"] < 0
                        else 0
                        for v in o[1]["quality"].values()
                    ),
                    o[0]["after"][ORDER[0]],
                    o[0]["id"],
                ),
            )
        )
    if feasible:
        ranked.append(
            min(
                feasible,
                key=lambda o: (*[o[0]["after"][k] for k in ORDER[2:]], o[0]["id"]),
            )
        )
    ranked.extend(sorted(options, key=lambda o: (o[0]["after"][ORDER[0]], o[0]["id"])))
    seen = set()
    for row, profile, reasons in ranked:
        if row["child_recipe"]["sha256"] in seen:
            continue
        seen.add(row["child_recipe"]["sha256"])
        parent_deck, parent = _recipe(row["parent_recipe"])
        child_deck, child = _recipe(row["child_recipe"])
        joint = _settings_difference(parent["settings"], child["settings"])
        missing = {
            key: values | {"current": current_recipe["settings"].get(key, [])}
            for key, values in joint.items()
            if values["after"] != current_recipe["settings"].get(key, [])
        }
        actual_change = executed_changes(parent_deck, child_deck)
        joint_change = changes_view(actual_change)
        joint_change.pop("global_diff", None)
        joint_change.update(
            global_settings=joint, executed_changes_sha256=digest(actual_change)
        )
        context["reference_trials"].append(
            {
                "trial_id": row["id"],
                "evidence_sha256": digest(row),
                "measurement_ref": row.get("measurement_ref"),
                "context": row.get("context", {}),
                "relevance": reasons,
                "reference_parent": parent["recipe_ref"],
                "reference_parent_is_current": parent["recipe_ref"]["sha256"]
                == ref["sha256"],
                "measured_recipe": child,
                "child_is_current": child["recipe_ref"]["sha256"] == ref["sha256"],
                "before_metrics": {k: row["before"][k] for k in METRICS},
                "measured_metrics": {k: row["after"][k] for k in METRICS},
                "response": profile,
                "original_joint_change": joint_change,
                "current_to_reference_settings": _settings_difference(
                    current_recipe["settings"], child["settings"]
                ),
                "joint_change_components_absent_from_current": missing,
                "local_state_matches_current": child["local_state"]
                == current_recipe["local_state"],
                "current_to_reference_local_change": _local_difference(
                    current_recipe["local_state"], child["local_state"]
                ),
                "interpretation": "The benefit was measured for this whole recipe at its reference parent and scope. Absent components are not individually proven causes. Current-to-reference differences are observations, not an executable proposal or a parent switch.",
            }
        )
        if len(context["reference_trials"]) == 3:
            break
    return context | {"status": "available"}


def _local_state_summary(state):
    return {
        kind: {"sha256": value["sha256"], "count": len(value["rules"])}
        for kind, value in state.items()
    }


def _local_decision_view(current, option):
    reference = option["measured_recipe"]["local_state"]
    old = {r["rule_id"]: r for r in current["displacement"]["rules"]}
    new = {r["rule_id"]: r for r in reference["displacement"]["rules"]}
    difference = option["current_to_reference_local_change"]
    changed = difference["added_rule_ids"] + difference["updated_rule_ids"]
    original = option["original_joint_change"]
    unretained = [
        change["rule_id"]
        for change in original["local_changes"]
        if old.get(change["rule_id"]) != new.get(change["rule_id"])
    ]
    result = {
        "matches_current": option["local_state_matches_current"],
        "reference_state": _local_state_summary(reference),
        "added_or_updated_rules": [
            {
                "rule_id": key,
                "current_delta_nm": old.get(key, {}).get("delta_nm"),
                "reference_delta_nm": new[key]["delta_nm"],
                "asset_sha256": new[key]["asset_sha256"],
            }
            for key in changed
        ],
        "removed_rule_ids": difference["removed_rule_ids"],
        "joint_changes_not_in_current": unretained,
        "feedback_changed": difference["feedback_changed"],
        "joint_feedback_change_not_in_current": difference["feedback_changed"]
        and "feedback_rules_after" in original,
    }
    if difference["rule_order_changed"]:
        result["reference_rule_order"] = list(new)
    return result


def decision_view(full):
    """Build a reconstructable prompt view, without truncating command values.

    The actor already receives the current editable catalog. Applying every
    ``current_to_reference_settings`` replacement (or deletion for ``after=[]``)
    to that catalog reconstructs the full reference settings. Local rule counts,
    state hashes and changes stay explicit; complete scopes remain retrievable
    through the existing read_evidence tool. The full view is retained for audit.
    """
    result = {
        "status": full["status"],
        "full_context_sha256": digest(full),
        "reference_trials": [],
        "unmeasured_trial_ids": full["unmeasured_trial_ids"],
        "guidance": full["guidance"],
        "reconstruction": (
            "Start from inspect_state's current editable settings, bound to current.recipe_sha256. "
            "For each scope|command in current_to_reference_settings, replace its entire command "
            "list with after; after=[] removes that family. Unlisted settings are unchanged. "
            "This reconstructs global settings only: compare local state hashes and fetch changed "
            "rule scopes using read_evidence before adapting a reference. No parent switch is implied."
        ),
    }
    if "current" not in full:
        return deepcopy(result)
    current = full["current"]
    result["current"] = {
        "recipe_sha256": current["recipe_ref"]["sha256"],
        "metrics": current["metrics"],
        "quality": current["quality"],
        "hard_violations": current["hard_violations"],
        "local_state": _local_state_summary(current["local_state"]),
    }
    for option in full["reference_trials"]:
        response = option["response"]
        result["reference_trials"].append(
            {
                "trial_id": option["trial_id"],
                "evidence_sha256": option["evidence_sha256"],
                "parent_sha256": option["reference_parent"]["sha256"],
                "recipe_sha256": option["measured_recipe"]["recipe_ref"]["sha256"],
                "relevance": option["relevance"],
                "before_metrics": option["before_metrics"],
                "measured_metrics": option["measured_metrics"],
                "max_gain_at_reference_parent_nm": response["max_gain_nm"],
                "feasible": response["feasible"],
                "quality_headroom": {
                    k: v["headroom"] for k, v in response["quality"].items()
                },
                "constraint_debt": {
                    k: max(0, -v["headroom"]) for k, v in response["quality"].items()
                },
                "hard_violations": response["hard_violations"],
                "current_to_reference_settings": option[
                    "current_to_reference_settings"
                ],
                "joint_change_components_absent_from_current": option[
                    "joint_change_components_absent_from_current"
                ],
                "local": _local_decision_view(current["local_state"], option),
                "read_evidence": {"trial_id": option["trial_id"], "section": "summary"},
                "read_compiled_rules": {
                    "trial_id": option["trial_id"],
                    "section": "compiled_rules",
                    "offset": 0,
                    "limit": 3,
                },
            }
        )
    return deepcopy(result)


def compact_repair_context(evidence, current, r0, quality_ratio):
    """Convenience entrypoint for callers that do not need the full audit view."""
    return decision_view(repair_context(evidence, current, r0, quality_ratio))
