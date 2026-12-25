import difflib

from ..evaluator.kernels.common import digest, once, reference, verify_ref
from ..evaluator.motion import audit as audit_motion
from ..evaluator.objective import decide
from .actions import executed_changes, mask_motion
from .observation import response_profile, evidence_summary, spatial_response


def submit_trial(
    candidate,
    *,
    root,
    state,
    case,
    quality_ratio,
    budget,
    evaluate,
    save,
):
    proposal = candidate["proposal"]
    if proposal["parent_sha256"] != state["recipe"]["sha256"]:
        raise ValueError("Stale candidate")
    if candidate["semantic_key"] in state["seen"]:
        raise ValueError("Already evaluated candidate")
    trial_id = "trial-" + str(len(state["evidence"]) + 1)
    parent_recipe, parent = state["recipe"], state["current"]
    parent_text = verify_ref(parent_recipe).read_text()
    child_text = verify_ref(candidate["recipe"]).read_text()
    changes = executed_changes(parent_text, child_text)
    budget.reserve(trial_id, "candidates", proposal)
    evidence = {
        "id": trial_id,
        "intent_ref": candidate.get("intent_ref"),
        "context": {
            "case": case["case"],
            "parent_recipe_sha256": parent_recipe["sha256"],
            "contract_sha256": digest(case["contract"]),
        },
        "proposal": proposal,
        "parent_recipe": parent_recipe,
        "child_recipe": candidate["recipe"],
        "child_semantic_key": candidate["semantic_key"],
        "before": parent["metrics"],
    }
    try:
        result = evaluate(trial_id, candidate["recipe"], "candidate")
        rules = changes["local_rules_after"]
        motion = {"actions": []}
        if rules:
            motion = audit_motion(
                verify_ref(result["movement_log_ref"]).read_text(), rules
            )
            once(root / "trials" / trial_id / "motion-audit.json", motion)
        if rules or changes["local_rules_before"]:
            changes["mask_motion"] = mask_motion(
                changes, motion, state.get("retained_motion", [])
            )
        decision = decide(parent, result, state["R0"], quality_ratio)
        evidence.update(
            status="measured",
            measurement_valid=result["measurement_valid"],
            after=result["metrics"],
            decision=decision,
            spatial=spatial_response(parent, result, changes, state["evidence"]),
            measurement_ref=reference(root / "trials" / trial_id / "response.json"),
        )
        if not result["measurement_valid"]:
            diagnostics = result.get("diagnostics", {}).get("normal", {})
            evidence["error"] = {
                "type": "InvalidMeasurement",
                "message": "Measurement validity check failed",
                "gauge_diagnostics": {
                    key: diagnostics[key]
                    for key in (
                        "gauge_count",
                        "missing_crossing_count",
                        "nearest_tie_count",
                    )
                    if key in diagnostics
                },
            }
    except Exception as exc:
        decision = {
            "retained": False,
            "feasible": False,
            "reason": "evaluation_failed",
        }
        evidence.update(
            status="evaluation_failed",
            measurement_valid=False,
            after=None,
            decision=decision,
            spatial={"unknown": "No validated child measurement"},
            error={"type": type(exc).__name__, "message": str(exc)},
            request_ref=reference(root / "trials" / trial_id / "request.json"),
        )
    evidence["actual_diff"] = "".join(
        difflib.unified_diff(
            parent_text.splitlines(True),
            child_text.splitlines(True),
        )
    )
    evidence["executed_changes"] = changes
    if candidate.get("suggestion_use"):
        evidence["suggestion_use"] = candidate["suggestion_use"] | {
            "measured": evidence.get("measurement_valid") is True
        }
    evidence["response_profile"] = response_profile(
        evidence, state.get("R0", {}), quality_ratio
    )
    once(root / "evidence" / (trial_id + ".json"), evidence)
    state["evidence"][trial_id] = evidence
    state["seen"].append(candidate["semantic_key"])
    if decision["retained"]:
        state.update(recipe=candidate["recipe"], current=result)
        state["retained_motion"] = changes.get("mask_motion", [])
    budget.finish(
        trial_id,
        {"evidence_hash": digest(evidence)},
        "failed" if evidence["status"] == "evaluation_failed" else "complete",
    )
    save()
    return evidence_summary(evidence)
