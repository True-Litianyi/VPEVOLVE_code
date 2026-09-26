"""Typed domain interventions; values are selected by the agent."""

import copy
import difflib
import hashlib
import json

from ..environment.kernels import local_feedback
from ..environment.kernels import recipe_compiler as compiler
from ..environment.kernels.operations import apply_operations, catalog


def recipe_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


LOCAL_RULE_FIELDS = {
    "asset_ref",
    "edge_bbox_um",
    "focus_um",
    "normal",
    "reach_um",
    "delta_nm",
}


def validate_local_rule_fields(rules):
    if not isinstance(rules, list) or len(rules) > 6:
        raise ValueError("local_rules must be the complete list of at most six rules")
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != LOCAL_RULE_FIELDS:
            raise ValueError(
                "Invalid local rule. Copy build_pattern.rule_template completely and change delta_nm; "
                "required fields: asset_ref, edge_bbox_um, focus_um, normal, reach_um, delta_nm. "
                "Do not use action, feedback_factor or pattern_sha256. Retain other active rules."
            )


def compile_candidate(parent, proposal, allow_local):
    if proposal["parent_sha256"] != recipe_hash(parent):
        raise ValueError("Stale parent recipe")
    for key in ("diagnosis", "expected", "falsification"):
        if not isinstance(proposal.get(key), str) or not proposal[key].strip():
            raise ValueError("Missing experimental reasoning: " + key)
    _clean, prior = compiler.strip(parent)
    base, feedback = compiler.unpack(parent)
    operations = proposal.get("operations", [])
    changed = apply_operations(base, operations) if operations else base
    updated = proposal.get("local_rules", prior)
    validate_local_rule_fields(updated)
    if updated != prior:
        if not allow_local:
            raise ValueError("Local actions disabled in this method")
        compiler.validate_transition(prior, updated)
    child = compiler.render(local_feedback.render(changed, feedback), updated)
    if compiler.protected_projection(child) != compiler.protected_projection(parent):
        raise ValueError("Protected physical contract changed")
    if compiler.semantic_recipe_key(child) == compiler.semantic_recipe_key(parent):
        raise ValueError("No physical change")
    return child


def editable(parent):
    return {
        "parent_sha256": recipe_hash(parent),
        "lines": catalog(compiler.unpack(parent)[0]),
        "local_rules": compiler.strip(parent)[1],
        "numeric_bounds": compiler.NUMERIC,
    }


def executed_changes(parent, child):
    """Describe actual compiled edits without expanding generated local Tcl."""
    parent_base, parent_feedback = compiler.unpack(parent)
    child_base, child_feedback = compiler.unpack(child)
    result = {
        "global_diff": "".join(
            difflib.unified_diff(
                parent_base.splitlines(True), child_base.splitlines(True)
            )
        ),
        "local_rules_before": compiler.strip(parent)[1],
        "local_rules_after": compiler.strip(child)[1],
    }
    if parent_feedback != child_feedback:
        result["feedback_rules_before"] = parent_feedback
        result["feedback_rules_after"] = child_feedback
    return result


def rule_id(rule):
    scope = {k: v for k, v in rule.items() if k != "delta_nm"}
    return (
        "rule-"
        + hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:16]
    )


def rule_view(rule):
    return {
        "rule_id": rule_id(rule),
        **{k: v for k, v in rule.items() if k != "asset_ref"},
        "asset_sha256": rule["asset_ref"]["sha256"],
    }


def resolve_local_actions(parent, proposal, templates):
    """Apply a small intent patch to the exact retained parent; never choose actions."""
    if proposal["parent_sha256"] != recipe_hash(parent):
        raise ValueError("Stale parent recipe")
    if "local_rules" in proposal:
        raise ValueError(
            "Use local_actions add/update/remove; do not rewrite local_rules"
        )
    result = copy.deepcopy(proposal)
    actions = result.pop("local_actions", [])
    if not isinstance(actions, list) or len(actions) > 1:
        raise ValueError(
            "At most one local action per candidate; retained rule capacity is six"
        )
    rules = copy.deepcopy(compiler.strip(parent)[1])
    original = {rule_id(r): r for r in rules}
    touched = set()
    for action in actions:
        kind = action.get("kind")
        fields = {
            "add": {"kind", "pattern_id", "delta_nm"},
            "update": {"kind", "rule_id", "delta_nm"},
            "remove": {"kind", "rule_id"},
        }
        if kind not in fields or set(action) != fields[kind]:
            raise ValueError(
                "Use add(pattern_id, delta_nm), update(rule_id, delta_nm), or remove(rule_id)"
            )
        if kind == "add":
            if action["pattern_id"] not in templates:
                raise ValueError("Unknown pattern_id; call build_pattern for this task")
            new_rule = copy.deepcopy(templates[action["pattern_id"]])
            new_rule["delta_nm"] = action["delta_nm"]
            identity = rule_id(new_rule)
            if identity in original or identity in touched:
                raise ValueError(
                    "Region already has a rule; update its current rule_id"
                )
            rules.append(new_rule)
        else:
            identity = action["rule_id"]
            if identity not in original or identity in touched:
                raise ValueError(
                    "Unknown or repeated rule_id; inspect current retained rules"
                )
            target = original[identity]
            if kind == "remove":
                rules.remove(target)
            else:
                target["delta_nm"] = action["delta_nm"]
        touched.add(identity)
    validate_local_rule_fields(rules)
    prior = compiler.strip(parent)[1]
    if rules != prior:
        compiler.validate_transition(prior, rules)
    result["local_rules"] = rules
    return result


def changes_view(changes):
    """Show changed interventions, not repeated copies of all active rules."""
    before, after = changes["local_rules_before"], changes["local_rules_after"]
    old = {rule_id(r): (i, r) for i, r in enumerate(before)}
    new = {rule_id(r): (i, r) for i, r in enumerate(after)}
    rows = []
    for identity in dict.fromkeys([*old, *new]):
        a, b = old.get(identity), new.get(identity)
        if a and b and a[1] == b[1]:
            continue
        rows.append(
            {
                "rule_id": identity,
                "before": ({"index": a[0], **rule_view(a[1])} if a else None),
                "after": ({"index": b[0], **rule_view(b[1])} if b else None),
            }
        )
    return {
        k: v
        for k, v in changes.items()
        if k not in {"local_rules_before", "local_rules_after"}
    } | {
        "local_changes": rows,
        "active_rules_before": len(before),
        "active_rules_after": len(after),
        "rule_order_before": list(old),
        "rule_order_after": list(new),
        "detail_access": "Full parent/child recipes and proposal remain in immutable trial evidence",
    }
