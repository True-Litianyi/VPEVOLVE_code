"""Structural guards for revising a scoped engineering question, not a truth oracle."""

import re
from pathlib import Path

from ...environment.kernels.common import load, reference, verify_ref


def failure_stage(evidence):
    """Bind failure diagnostics to the existing process receipt, when available."""
    result = {"execution": "unknown", "measurement": "unavailable"}
    request = evidence.get("request_ref")
    if request:
        receipt = Path(verify_ref(request)).parent / "opc-result.json"
        if receipt.is_file():
            process = load(receipt)
            result.update(
                execution="unknown"
                if process.get("returncode") is None
                else "succeeded"
                if process["returncode"] == 0
                else "failed",
                process_result_ref=reference(receipt),
                returncode=process.get("returncode"),
            )
    error = evidence.get("error", {})
    if str(error.get("message", "")).startswith(
        (
            "nonunique_target_contour_feature_mapping:",
            "ambiguous_halo_contour_enters_scoring_core:",
            "ambiguous_remote_contour_affects_core_corner:",
            "contour_merges_multiple_target_features",
        )
    ):
        result["measurement"] = "scoring_failed"
    result["reported_error"] = error
    return result


def diagnostic_only(judgment, evidence):
    """All cited evidence is known to lack a valid physical measurement."""
    ids = judgment.get("supports", []) + judgment.get("counterexamples", [])
    return bool(ids) and all(
        eid in evidence
        and (
            evidence[eid].get("status") == "evaluation_failed"
            or evidence[eid].get("measurement_valid") is False
        )
        for eid in ids
    )


def intervention_keys(evidence):
    keys = {key.split("|")[-1] for key in evidence.get("changes", {})}
    changes = evidence.get("executed_changes", {})
    diff = changes.get("global_diff", evidence.get("actual_diff", ""))
    keys.update(re.findall(r"^[+-]\s*([a-z][a-z_]+)\s", diff, re.MULTILINE))
    if changes.get("local_rules_before", []) != changes.get("local_rules_after", []):
        keys.add("local_displacement")
    if changes.get("feedback_rules_before", []) != changes.get(
        "feedback_rules_after", []
    ):
        keys.add("local_feedback")
    if evidence.get("local_rule_change") or evidence.get("local_action"):
        keys.add("local_feedback")
    return sorted(keys)


def topic_keys(judgment, evidence):
    if judgment.get("intervention_keys"):
        return judgment["intervention_keys"]
    return sorted(
        {
            key
            for eid in judgment.get("supports", [])
            + judgment.get("counterexamples", [])
            for key in intervention_keys(evidence[eid])
        }
    )


def validate_revision(operation, previous, evidence, *, enforce_scope=True):
    """Keep topic identity and require explanations for evidence reclassification.

    Keys identify affected controls, not semantics. Models can still make false
    statements about those controls; these checks do not certify causality.
    """
    new = operation["judgments"]
    for j in new:
        keys = j.get("intervention_keys")
        if (
            not isinstance(keys, list)
            or not keys
            or any(not isinstance(k, str) or not k for k in keys)
        ):
            raise ValueError(
                "Scoped revision needs intervention_keys; use the measured control names"
            )
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate intervention key")
        cited = j.get("supports", []) + j.get("counterexamples", [])
        if any(eid not in evidence for eid in cited):
            raise ValueError("Unknown trial evidence")
        observed = {k for eid in cited for k in intervention_keys(evidence[eid])}
        if not set(keys) <= observed:
            raise ValueError("Intervention keys must be present in cited actual edits")
        options = j.get("next_experiments")
        if not isinstance(options, list) or len(options) > 2:
            raise ValueError("Provide next_experiments (zero to two concrete tests)")
        for option in options:
            text_fields = {
                "action",
                "expected_local",
                "expected_global",
                "falsification",
            }
            if (
                not text_fields <= set(option)
                or set(option) - text_fields - {"condition_anchor"}
                or any(
                    not isinstance(option[k], str)
                    or not option[k].strip()
                    or len(option[k]) > 800
                    for k in text_fields
                )
            ):
                raise ValueError(
                    "Invalid next experiment; specify action, local/global predictions and falsification"
                )
            if "condition_anchor" in option:
                from .conditional import validate_anchor

                validate_anchor(option["condition_anchor"], cited, evidence)
    if not enforce_scope:
        return []
    if operation["type"] == "UPDATE" and set(new[0]["intervention_keys"]) != set(
        topic_keys(previous[0], evidence)
    ):
        raise ValueError(
            "UPDATE changes the intervention question; use ADD or an explicit SPLIT/MERGE"
        )

    old_roles, new_roles = {}, {}
    for judgments, result in [(previous, old_roles), (new, new_roles)]:
        for j in judgments:
            for role in ("supports", "counterexamples"):
                for eid in j.get(role, []):
                    result.setdefault(eid, set()).add(role)
    changed = {
        eid for eid, roles in old_roles.items() if roles != new_roles.get(eid, set())
    }
    reviews = operation.get("evidence_reviews", [])
    if not isinstance(reviews, list):
        raise TypeError("evidence_reviews must be a list")
    reviewed = set()
    for review in reviews:
        if (
            set(review) != {"trial_id", "reason"}
            or not isinstance(review["reason"], str)
            or not review["reason"].strip()
        ):
            raise ValueError("Each evidence review needs trial_id and a reason")
        if review["trial_id"] not in changed or review["trial_id"] in reviewed:
            raise ValueError(
                "Evidence review must identify one changed prior evidence role"
            )
        reviewed.add(review["trial_id"])
    if reviewed != changed:
        raise ValueError(
            "Evidence roles cannot silently disappear or flip; retain them or supply evidence_reviews"
        )
    inherited = {
        r["trial_id"]: r for j in previous for r in j.get("evidence_reviews", [])
    }
    for review in reviews:
        inherited[review["trial_id"]] = review | {
            "previous_roles": sorted(old_roles[review["trial_id"]])
        }
    return list(inherited.values())
