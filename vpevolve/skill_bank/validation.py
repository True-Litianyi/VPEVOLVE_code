import re
from pathlib import Path

from ..evaluator.kernels.common import load, reference, verify_ref


def failure_stage(evidence):
    if (
        evidence.get("status") == "measured"
        and evidence.get("measurement_valid") is False
    ):
        return {
            "execution": "succeeded",
            "measurement": "invalid",
            "reported_error": evidence.get("error"),
        }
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
    changes = evidence.get("executed_changes", {})
    diff = changes.get("global_diff", evidence.get("actual_diff", ""))
    if "changed_controls" in changes:
        keys = set(changes["changed_controls"])
    else:
        keys = set(
            re.findall(r"^[+-][ \t]*([A-Za-z][A-Za-z_0-9]*)[ \t]", diff, re.MULTILINE)
        )
    if changes.get("local_rules_before", []) != changes.get("local_rules_after", []):
        keys.add("local_displacement")
    if changes.get("feedback_rules_before", []) != changes.get(
        "feedback_rules_after", []
    ):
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


def validate_revision(operation, previous, evidence):
    new = operation["judgments"]
    for index, j in enumerate(new, start=1):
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
        diagnostic = diagnostic_only(j, evidence)
        observed = {
            eid: intervention_keys(evidence[eid])
            for eid in cited
            if diagnostic or evidence[eid].get("measurement_valid") is True
        }
        if not any(set(keys) <= set(actual) for actual in observed.values()):
            raise ValueError(
                f"Judgment {index} {keys} needs a trial that made all these changes together. "
                f"Actual edits: {observed}. Keep supported judgments, remove the unsupported one. "
                "Put untested actions in next_experiments."
            )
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
            if set(option) - {"edit"} != text_fields or any(
                not isinstance(option[k], str)
                or not option[k].strip()
                or len(option[k]) > 800
                for k in text_fields
            ):
                raise ValueError(
                    "Invalid next experiment; specify action, local/global predictions and falsification"
                )
            if "edit" in option:
                edit = option["edit"]
                if (
                    not isinstance(edit, dict)
                    or set(edit) != {"operations", "local_actions"}
                    or not all(isinstance(items, list) for items in edit.values())
                    or len(edit["local_actions"]) > 1
                ):
                    raise ValueError("Invalid optional experiment edit")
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
