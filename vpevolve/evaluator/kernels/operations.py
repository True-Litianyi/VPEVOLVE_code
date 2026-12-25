from .recipe_validation import recipe_parts, validate_recipe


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
