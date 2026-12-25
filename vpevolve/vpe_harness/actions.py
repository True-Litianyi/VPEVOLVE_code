import copy
import difflib
import hashlib
import json

from ..evaluator.kernels import local_feedback, spatial_rules
from ..evaluator.kernels.operations import apply_operations, catalog
from ..evaluator.kernels.recipe_validation import NUMERIC, semantic_recipe_key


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


def compile_candidate(parent, proposal):
    if proposal["parent_sha256"] != recipe_hash(parent):
        raise ValueError("Stale parent recipe")
    for key in ("diagnosis", "expected", "falsification"):
        if not isinstance(proposal.get(key), str) or not proposal[key].strip():
            raise ValueError("Missing experimental reasoning: " + key)
    _clean, prior = spatial_rules.strip(parent)
    base, feedback = spatial_rules.unpack(parent)
    operations = proposal.get("operations", [])
    changed = apply_operations(base, operations) if operations else base
    updated = proposal.get("local_rules", prior)
    validate_local_rule_fields(updated)
    if updated != prior:
        spatial_rules.validate_transition(prior, updated)
    child = spatial_rules.render(local_feedback.render(changed, feedback), updated)
    if spatial_rules.protected_projection(child) != spatial_rules.protected_projection(
        parent
    ):
        raise ValueError("Protected physical contract changed")
    if spatial_rules.semantic_recipe_key(child) == spatial_rules.semantic_recipe_key(
        parent
    ):
        raise ValueError("No physical change")
    return child


def editable(parent):
    return {
        "parent_sha256": recipe_hash(parent),
        "lines": catalog(spatial_rules.unpack(parent)[0]),
        "local_rules": spatial_rules.strip(parent)[1],
        "numeric_bounds": NUMERIC,
    }


def _control_lines(deck):
    lines = {}
    for row in catalog(deck):
        key = row["scope"], row["command"]
        lines.setdefault(key, []).append(row["line"])
    return lines


def _arguments(line):
    command, *args = line.split()
    if command == "fragment_corner":
        mode = "split" if "split" in args else "fragment"
        index = args.index(mode)
        length = args.index("length")
        return {
            "corner": args[:length],
            "length": args[length + 1 : index],
            mode: args[index + 1 :],
        }
    if command == "feedback":
        return {"coefficients": args}
    fields = {}
    if not args[0].startswith("-"):
        fields["value"] = args.pop(0)
    for option, value in zip(args[::2], args[1::2], strict=True):
        key = option.removeprefix("-")
        if key in fields:
            return {"arguments": line.split()[1:]}
        fields[key] = value
    return fields


def _control_changes(parent, child):
    before, after = _control_lines(parent), _control_lines(child)
    changes = []
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key, []), after.get(key, [])
        if list(map(semantic_recipe_key, old)) == list(map(semantic_recipe_key, new)):
            continue
        if max(len(old), len(new)) > 1:
            left = {"occurrences": [_arguments(line) for line in old]}
            right = {"occurrences": [_arguments(line) for line in new]}
        else:
            left = _arguments(old[0]) if old else {}
            right = _arguments(new[0]) if new else {}
        fields = sorted(left.keys() | right.keys())
        changes.append(
            {
                "scope": key[0],
                "command": key[1],
                "before": {k: left.get(k) for k in fields},
                "after": {k: right.get(k) for k in fields},
                "changed_fields": [
                    k
                    for k in fields
                    if semantic_recipe_key(json.dumps(left.get(k)))
                    != semantic_recipe_key(json.dumps(right.get(k)))
                ],
            }
        )
    return changes


def executed_changes(parent, child):
    parent_base, parent_feedback = spatial_rules.unpack(parent)
    child_base, child_feedback = spatial_rules.unpack(child)
    changes = _control_changes(parent_base, child_base)
    result = {
        "changed_controls": sorted({row["command"] for row in changes}),
        "control_changes": changes,
        "global_diff": "".join(
            difflib.unified_diff(
                parent_base.splitlines(True), child_base.splitlines(True)
            )
        ),
        "local_rules_before": spatial_rules.strip(parent)[1],
        "local_rules_after": spatial_rules.strip(child)[1],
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


def mask_motion(changes, audit, previous):
    before = {rule_id(r): r["delta_nm"] for r in changes["local_rules_before"]}
    after = changes["local_rules_after"]
    prior = {row["rule_id"]: row for row in previous}
    rows = []
    for check in audit["actions"]:
        rule = after[check["action"]]
        identity = rule_id(rule)
        requested = rule["delta_nm"]
        old = before.get(identity, 0)
        last = prior.get(identity, {})
        rows.append(
            {
                "rule_id": identity,
                "parent_requested_nm": old,
                "requested_total_nm": requested,
                "requested_increment_nm": requested - old,
                "realized_fragments": check["fragments"],
                "parent_realized_fragments": last.get("realized_fragments", []),
            }
        )
    remaining = {rule_id(r) for r in after}
    for identity, old in before.items():
        if identity not in remaining:
            rows.append(
                {
                    "rule_id": identity,
                    "removed": True,
                    "parent_requested_nm": old,
                    "requested_total_nm": 0,
                    "requested_increment_nm": -old,
                    "realized_fragments": [],
                    "parent_realized_fragments": prior.get(identity, {}).get(
                        "realized_fragments", []
                    ),
                }
            )
    return rows


def resolve_local_actions(parent, proposal, templates):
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
    rules = copy.deepcopy(spatial_rules.strip(parent)[1])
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
    prior = spatial_rules.strip(parent)[1]
    if rules != prior:
        spatial_rules.validate_transition(prior, rules)
    result["local_rules"] = rules
    return result


def changes_view(changes):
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
