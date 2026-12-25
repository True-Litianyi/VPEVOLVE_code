from ..evaluator.kernels.common import digest, verify_ref
from ..evaluator.kernels.spatial_rules import semantic_recipe_key
from .validation import diagnostic_only
from ..vpe_harness.actions import (
    compile_candidate,
    editable,
    resolve_local_actions,
    rule_view,
)


def edit_context(parent):
    catalog = editable(verify_ref(parent).read_text())
    return {
        "retained_recipe": parent["sha256"],
        "targets": {row["id"]: [row["scope"], row["line"]] for row in catalog["lines"]},
        "active_rules": [rule_view(rule) for rule in catalog["local_rules"]],
        "usage": (
            "For a precise next experiment, supply edit with operations and local_actions arrays. "
            "Use these numeric string target IDs and complete command lines on the retained parent. "
            "Use [] for the unused array. Omit edit when the action is conditional or needs a new pattern."
        ),
    }


def planned_recipe(option, parent, templates):
    if "edit" not in option:
        return None
    deck = verify_ref(parent).read_text()
    proposal = {
        "parent_sha256": parent["sha256"],
        "diagnosis": option["action"],
        "expected": option["expected_global"],
        "falsification": option["falsification"],
        "operations": option["edit"]["operations"],
        "local_actions": option["edit"]["local_actions"],
    }
    try:
        resolved = resolve_local_actions(deck, proposal, templates)
        return semantic_recipe_key(compile_candidate(deck, resolved))
    except (ValueError, RuntimeError, KeyError, TypeError, AttributeError, IndexError):
        return None


def experiment_options(judgments, evidence, parent, templates):
    trials = [
        e for e in evidence.values() if e["parent_recipe"]["sha256"] == parent["sha256"]
    ]
    measured = {
        e["child_semantic_key"]
        for e in trials
        if e.get("measurement_valid") is True and "child_semantic_key" in e
    }
    references = {
        e["suggestion_use"]["suggestion_id"]: e["id"]
        for e in trials
        if e.get("suggestion_use")
    }
    pending, review = {}, []
    for j in sorted(judgments, key=lambda row: row["version"], reverse=True):
        if diagnostic_only(j, evidence) or not j.get("next_experiments"):
            continue
        origin = j.get("suggestion_parent_sha256")
        if origin != parent["sha256"]:
            review.append({"judgment_id": j["id"], "original_parent_sha256": origin})
            continue
        refs = list(dict.fromkeys(j["supports"] + j["counterexamples"]))
        for option in j["next_experiments"]:
            key = planned_recipe(option, parent, templates)
            if key and key in measured:
                continue
            identity = key or {
                "action": option["action"].strip(),
                "edit": option.get("edit"),
            }
            sid = "suggestion-" + digest([origin, identity])[:16]
            prediction = {**option, "judgment_id": j["id"], "evidence_ids": refs}
            if sid in pending:
                pending[sid].setdefault("other_predictions", []).append(prediction)
                continue
            pending[sid] = {
                **prediction,
                "suggestion_id": sid,
                "current_parent_sha256": origin,
                "planned_recipe_key": key,
                "reuse_warning": "Check scope and conditions. A citation alone does not verify execution.",
            }
            if sid in references:
                pending[sid]["referenced_without_verified_match"] = references[sid]
    return list(pending.values()), review


def link_suggestion(proposal, actual_key, options):
    selected = proposal.get("decision", {}).get("selected_suggestion_id")
    if not selected:
        return None
    item = next((o for o in options if o["suggestion_id"] == selected), None)
    link = {"suggestion_id": selected, "match": "unknown_reference"}
    if item:
        key = item["planned_recipe_key"]
        predictions = [item, *item.get("other_predictions", [])]
        link["judgment_ids"] = [p["judgment_id"] for p in predictions]
        link["match"] = "unconfirmed"
        if key:
            link["match"] = "as_proposed" if key == actual_key else "modified"
    return link
