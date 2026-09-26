"""Exact-address recipe edits. Values and rules are chosen by the actor."""

from .recipe_validation import recipe_parts, validate_recipe, edit_command
from .applicability import commands


def catalog(deck):
    editable = set(recipe_parts(deck)[1])
    stack = []
    out = []
    for i, line in enumerate(deck.splitlines(keepends=True)):
        text = line.strip()
        scope = "/".join(stack)
        if (scope, text) in editable:
            out.append(
                {"id": str(i), "scope": scope, "command": text.split()[0], "line": text}
            )
        if not text.startswith(("#", "//")):
            delta = text.count("{") - text.count("}")
            for _ in range(max(0, delta)):
                stack.append(text.split("{")[0].strip())
            for _ in range(max(0, -delta)):
                stack.pop()
    return out


def apply_operations(deck, operations, *, allow_unchanged=False):
    if not operations:
        raise ValueError("empty_operations")
    known = {r["id"]: r for r in catalog(deck)}
    edits = {}
    raw = deck.splitlines(keepends=True)
    for op in operations:
        target = op["target"]
        if target not in known:
            raise ValueError("unknown_or_protected_target")
        if target in edits:
            raise ValueError("duplicate_target_combine_into_one_operation")
        action = op["action"]
        lines = op["lines"]
        if action not in ["replace", "delete", "insert_after"]:
            raise ValueError("unknown_operation")
        if not isinstance(lines, list) or any(
            not isinstance(x, str) or not x.strip() or any(c in x for c in "\r\n{}")
            for x in lines
        ):
            raise ValueError("replacement_requires_command_lines")
        if action == "delete" and lines:
            raise ValueError("delete_requires_empty_lines")
        if action != "delete" and not lines:
            raise ValueError("empty_replacement")
        i = int(target)
        indent = raw[i][: len(raw[i]) - len(raw[i].lstrip())]
        rendered = "".join(indent + x.strip() + "\n" for x in lines)
        edits[target] = (raw[i] if action == "insert_after" else "") + rendered
    child = "".join(edits.get(str(i), line) for i, line in enumerate(raw))
    validate_recipe(child, deck, allow_unchanged=allow_unchanged)
    return child


def changed_families(before, after):
    a, b = commands(before), commands(after)
    return sorted(k for k in a.keys() | b.keys() if a.get(k, []) != b.get(k, []))


def resolve_factor(before, after, factor):
    allowed = changed_families(before, after)
    if factor in allowed:
        return factor
    matches = [k for k in allowed if k.rsplit("|", 1)[-1] == factor]
    if len(matches) != 1:
        raise ValueError("factor_unknown_or_ambiguous:" + repr(allowed))
    return matches[0]


def ablate(before, after, factor):
    factor = resolve_factor(before, after, factor)
    scope, command = factor.rsplit("|", 1)
    prior = commands(before).get(factor, [])
    if not commands(after).get(factor, []):
        raise ValueError("deleted_family_requires_explicit_reinsertion_location")
    child = edit_command(after, scope, command, prior)
    validate_recipe(child, after)
    return factor, child


def executable(parent, child):
    from difflib import SequenceMatcher

    a, b = parent.splitlines(keepends=True), child.splitlines(keepends=True)
    script = ["lines = recipe.splitlines(keepends=True)"]
    for tag, i, j, k, l in reversed(
        SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    ):
        if tag != "equal":
            script.append("lines[" + str(i) + ":" + str(j) + "] = " + repr(b[k:l]))
    script.append("result = ''.join(lines)")
    return "\n".join(script)
