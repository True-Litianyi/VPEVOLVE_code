"""Bind experiment advice to measured backgrounds without choosing interventions."""

import copy
from importlib.resources import files

from ...environment.kernels import recipe_compiler
from ...environment.kernels.common import digest, verify_ref
from ..actions import rule_view
from .conditions import recipe_state

ANCHOR_SCHEMA = {
    "type": "object",
    "properties": {
        "trial_id": {"type": "string"},
        "recipe_state": {"enum": ["parent", "child"]},
    },
    "required": ["trial_id", "recipe_state"],
    "additionalProperties": False,
}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "basis_trial_ids": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 3,
            "description": "Optional precise trial references, including source: IDs in the first round. Use [] when citing judgments through experience_ids; their visible evidence will be bound separately without rewriting your proposal.",
        },
        "reuse_intent": {
            "enum": [
                "preserve_background",
                "adapt_background",
                "joint_test",
                "new_direction",
            ],
        },
        "background_reason": {"type": "string"},
        "sequence_reason": {"type": "string"},
    },
    "required": [
        "basis_trial_ids",
        "reuse_intent",
        "background_reason",
        "sequence_reason",
    ],
    "additionalProperties": False,
}


def guidance():
    return files("vpevolve.evolution").joinpath("skills/conditional.md").read_text()


def background(ref):
    settings, feedback_rules = recipe_state(ref["path"], ref["sha256"])
    # Source overlays and current displacement rules have distinct semantics.
    # Never omit retained native rules when comparing a target's background.
    native = recipe_compiler.strip(verify_ref(ref).read_text())[1]
    return {
        "settings": settings,
        "feedback_rules": feedback_rules,
        "displacement_rules": [rule_view(rule) for rule in native],
    }


def comparison(evidence, current_recipe, current_case, side="parent"):
    reference = evidence[side + "_recipe"]
    historical, current = background(reference), background(current_recipe)
    before, now = historical["settings"], current["settings"]
    differences = {
        key: {"reference": before.get(key, []), "current": now.get(key, [])}
        for key in sorted(before.keys() | now.keys())
        if before.get(key, []) != now.get(key, [])
    }
    rule_match = all(
        historical[key] == current[key]
        for key in ("feedback_rules", "displacement_rules")
    )
    return {
        "trial_id": evidence["id"],
        "recipe_state": side,
        "reference_recipe_sha256": reference["sha256"],
        "current_recipe_sha256": current_recipe["sha256"],
        "source_case": evidence.get("context", {}).get("case", {}),
        "current_case": current_case,
        "parameter_differences": differences,
        "local_background_matches": rule_match,
        "recorded_controls_match": not differences and rule_match,
        "measurement_valid": evidence.get("measurement_valid") is True,
        "interpretation": "A measured background, not a necessary physical condition. Matching controls does not establish transfer across geometry/process; a mismatch remains a legal experiment whose outcome only tests that background.",
    }


def enrich_views(views, evidence, recipe, case):
    result = []
    for view in views:
        ids = list(
            dict.fromkeys(
                view.get("supports", [])[-2:] + view.get("counterexamples", [])[-1:]
            )
        )
        result.append(
            view
            | {
                "condition_comparisons": [
                    comparison(evidence[eid], recipe, case)
                    for eid in ids
                    if eid in evidence
                ],
            }
        )
    return result


def validate_plan(plan, allowed, *, has_judgment_basis=False):
    if not isinstance(plan, dict) or set(plan) != set(PLAN_SCHEMA["properties"]):
        raise ValueError(
            "Provide experiment_plan: basis_trial_ids, reuse_intent, background_reason, sequence_reason"
        )
    ids = plan["basis_trial_ids"]
    if (
        not isinstance(ids, list)
        or len(ids) > 3
        or any(not isinstance(i, str) for i in ids)
    ):
        raise ValueError("Use up to three visible trial IDs in experiment_plan")
    if len(set(ids)) != len(ids) or set(ids) - set(allowed):
        raise ValueError("Experiment basis must contain distinct visible trial IDs")
    if plan["reuse_intent"] not in PLAN_SCHEMA["properties"]["reuse_intent"]["enum"]:
        raise ValueError("Unknown reuse intent")
    for key in ("background_reason", "sequence_reason"):
        if not isinstance(plan[key], str) or not plan[key].strip():
            raise ValueError("Explain the background and experiment order")
    if not ids and not has_judgment_basis and plan["reuse_intent"] != "new_direction":
        raise ValueError(
            "Reusing experience needs a visible trial reference or an experience_ids judgment citation. Source trial IDs are valid in the first round; do not relabel reuse as a new direction to remove a citation."
        )


def resolve_basis(plan, judgment_ids, judgments, allowed):
    """Resolve explicit citations, not free-text mentions or presumed model intent."""
    by_id = {j["id"]: j for j in judgments}
    context = []
    for jid in dict.fromkeys(judgment_ids):
        if jid not in by_id:
            raise ValueError("Unknown cited judgment")
        judgment = by_id[jid]
        for role in ("supports", "counterexamples"):
            for eid in judgment.get(role, []):
                if eid not in allowed:
                    raise ValueError("Cited judgment evidence is not visible: " + eid)
                context.append(
                    {
                        "judgment_id": jid,
                        "judgment_version": judgment.get("version", 0),
                        "evidence_role": role,
                        "trial_id": eid,
                    }
                )
    validate_plan(plan, allowed, has_judgment_basis=bool(context))
    explicit = plan["basis_trial_ids"]
    resolved = list(dict.fromkeys(explicit + [c["trial_id"] for c in context]))
    mode = (
        "model_trials_and_cited_judgments"
        if explicit and context
        else "model_trial_ids"
        if explicit
        else "resolved_from_experience_ids"
        if context
        else "no_measured_basis_declared"
    )
    return {
        "resolution_mode": mode,
        "declared_trial_ids": list(explicit),
        "judgment_context": context,
        "resolved_trial_ids": resolved,
        "interpretation": "Judgment context is resolved by the program from explicit citations, preserving support and counterexample roles. It is not an actor-selected contrast, proof of mental use, or proof of applicability. The model's original proposal is unchanged.",
    }


def validate_anchor(anchor, cited, evidence):
    if not isinstance(anchor, dict) or set(anchor) != {"trial_id", "recipe_state"}:
        raise ValueError(
            "Next experiment needs condition_anchor with trial_id and recipe_state"
        )
    if anchor["trial_id"] not in cited or anchor["trial_id"] not in evidence:
        raise ValueError("Advice anchor must refer to evidence cited by this judgment")
    if anchor["recipe_state"] not in {"parent", "child"}:
        raise ValueError("Advice anchor state must be parent or child")
    verify_ref(evidence[anchor["trial_id"]][anchor["recipe_state"] + "_recipe"])


def validate_patch(patch, evidence):
    for operation in patch.get("operations", []):
        for judgment in operation["judgments"]:
            cited = judgment.get("supports", []) + judgment.get("counterexamples", [])
            for option in judgment.get("next_experiments", []):
                validate_anchor(option.get("condition_anchor"), cited, evidence)


def contextualize_advice(options, evidence, recipe, case):
    result = []
    for option in options:
        anchor = option.get("condition_anchor")
        if anchor is None:
            context = {"status": "unbound_legacy_advice", "requires_review": True}
        else:
            context = comparison(
                evidence[anchor["trial_id"]], recipe, case, anchor["recipe_state"]
            )
            context["requires_review"] = not context["recorded_controls_match"]
        result.append(option | {"current_applicability": context})
    return result


def tools_with_conditions(tools, role):
    result = copy.deepcopy(tools)
    for tool in result:
        props = tool["parameters"]["properties"]
        if role == "actor" and tool["name"] in {
            "compile_candidate",
            "evaluate_proposal",
        }:
            schema = props["proposal"]
            schema["properties"]["experiment_plan"] = copy.deepcopy(PLAN_SCHEMA)
            schema["required"].append("experiment_plan")
        if role == "curator" and tool["name"] == "update_experience":
            schema = props["patch"]["properties"]["operations"]["items"]["properties"][
                "judgments"
            ]["items"]
            option = schema["properties"]["next_experiments"]["items"]
            option["properties"]["condition_anchor"] = copy.deepcopy(ANCHOR_SCHEMA)
            option["required"].append("condition_anchor")
    return result


def revision_context(trials, recipe, case):
    ordered = sorted(trials.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))
    return {
        "tested_contexts": [
            {
                "trial_id": e["id"],
                "experiment_plan": e["proposal"].get("experiment_plan"),
                "basis_resolution": e.get("experiment_basis"),
                "basis_conditions_at_execution": e.get("experiment_conditions", []),
                "tested_parent_vs_current": comparison(e, recipe, case),
                "response": e.get("response_profile"),
                "evidence_sha256": digest(e),
            }
            for e in ordered[-4:]
        ],
        "scope": "Revise the tested contrast, not an entire control family. A failed measurement leaves its physical response unknown. Parent mismatch does not prove it caused a different response.",
    }
