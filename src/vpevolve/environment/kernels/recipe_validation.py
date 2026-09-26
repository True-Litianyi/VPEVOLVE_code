"""Actor-authored Python recipe transforms, with fixed external physics/checks.

Restricted Python is a capability interface, not arbitrary system shell access.
The transform operates only on the supplied recipe string; a subprocess bounds
runtime and memory. Final recipe validation is independent of the script.
"""

import ast, difflib, hashlib, json, re, subprocess, sys
from pathlib import Path

FUNCTIONS = {
    "len": len,
    "float": float,
    "int": int,
    "str": str,
    "min": min,
    "max": max,
    "range": range,
    "enumerate": enumerate,
    "round": round,
    "sum": sum,
    "sorted": sorted,
    "list": list,
    "dict": dict,
    "set": set,
    "abs": abs,
    "zip": zip,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
}
METHODS = {
    "insert",
    "replace",
    "split",
    "splitlines",
    "join",
    "append",
    "extend",
    "strip",
    "lstrip",
    "rstrip",
    "startswith",
    "endswith",
    "find",
    "index",
    "lower",
    "upper",
    "count",
    "sub",
    "subn",
    "search",
    "findall",
    "group",
    "groups",
    "escape",
}
FORBIDDEN = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.With,
    ast.AsyncWith,
    ast.Raise,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Lambda,
    ast.While,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)


def line_indent(line):
    return line[: len(line) - len(line.lstrip(" \t"))]


def line_command(line):
    tokens = line.strip().split()
    return tokens[0] if tokens else ""


def rewrite_line(line, command_text):
    if (
        not command_text
        or command_text != command_text.strip()
        or "\n" in command_text
        or "\r" in command_text
    ):
        raise ValueError("rewrite_line_requires_one_nonempty_command")
    ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
    return line_indent(line) + command_text + ending


def edit_command(recipe, scope, command, replacements):
    """Exact scoped text edit; values supplied by actor, full validation still required."""
    old_line = (
        command.strip()
        if isinstance(command, str) and len(command.split()) > 1
        else None
    )
    if old_line:
        command = line_command(old_line)
    if isinstance(replacements, str):
        replacements = [replacements]
    if not isinstance(replacements, list) or any(
        not isinstance(x, str)
        or line_command(x) != command
        or any(c in x for c in ["\n", "\r", "{", "}"])
        for x in replacements
    ):
        raise ValueError("edit_command_requires_same_family_single_lines")
    replacements = [x.strip(" \t") for x in replacements]
    lines = recipe.splitlines(keepends=True)
    stack = []
    positions = []
    for i, line in enumerate(lines):
        text = line.strip()
        if (
            "/".join(stack) == scope
            and line_command(line) == command
            and (old_line is None or line.strip() == old_line)
        ):
            positions.append(i)
        if not text.startswith(("#", "//")):
            delta = text.count("{") - text.count("}")
            for j in range(max(0, delta)):
                stack.append(text.split("{")[0].strip())
            for j in range(max(0, -delta)):
                stack.pop()
    if not positions:
        raise ValueError("edit_command_no_match:" + scope + "|" + command)
    for j, i in reversed(list(enumerate(positions))):
        values = (
            replacements[j:] if j == len(positions) - 1 else replacements[j : j + 1]
        )
        rendered = [rewrite_line(lines[i], v) for v in values]
        lines[i] = "".join(
            v if k == len(rendered) - 1 or v.endswith("\n") else v + "\n"
            for k, v in enumerate(rendered)
        )
    return "".join(lines)


FUNCTIONS.update(
    edit_command=edit_command,
    line_indent=line_indent,
    line_command=line_command,
    rewrite_line=rewrite_line,
)


def diagnose_edit(parent, child):
    if child.strip() in ["recipe", "result"]:
        raise ValueError(
            "script_output_literal_variable_name: assign result = recipe, not the quoted name"
        )
    old = parent.splitlines()
    new = child.splitlines()
    known = {line_command(x) for x in old if line_command(x)}
    for n, line in enumerate(new, 1):
        cmd = line_command(line)
        if len(cmd) > 1 and cmd[0] == cmd[1] and cmd[1:] in known:
            raise ValueError(
                "script_edit:duplicated_command_prefix: output line "
                + str(n)
                + " has "
                + cmd
                + ". With splitlines(keepends=True), len(line)-len(line.strip()) counts trailing newline too and copies the first command character. Use line_indent(line) or rewrite_line(line, new_command). Repair the script; keep the proposed process changes unchanged."
            )
    if any(line_command(x) == "feedback_mode" for x in old) and not any(
        line_command(x) == "feedback_mode" for x in new
    ):
        raise ValueError(
            "script_edit:command_prefix_collision: feedback_mode was removed. Match line_command(line) == 'feedback', never startswith('feedback'). Keep the process proposal unchanged."
        )


def run_transform(script, recipe):
    if not isinstance(script, str) or not 1 <= len(script) <= 16000:
        raise ValueError("script_size")
    tree = ast.parse(script)
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN):
            raise ValueError("script_statement_not_allowed:" + type(node).__name__)
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private_name_not_allowed")
        if isinstance(node, ast.Attribute) and node.attr not in METHODS:
            raise ValueError("script_attribute_not_allowed:" + node.attr)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in FUNCTIONS:
                    raise ValueError("script_function_not_allowed:" + node.func.id)
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("indirect_script_call_not_allowed")
    env = {"__builtins__": {}, **FUNCTIONS, "re": re, "recipe": recipe}
    exec(compile(tree, "<actor-recipe-script>", "exec"), env, env)
    result = env.get("result")
    if not isinstance(result, str) or len(result) > 150000:
        raise ValueError("script_must_set_result_string")
    diagnose_edit(recipe, result)
    return result


def transform(script, recipe):
    p = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve()), "--worker"],
        input=json.dumps({"script": script, "recipe": recipe}),
        text=True,
        capture_output=True,
        timeout=5,
    )
    if p.returncode:
        raise ValueError("script_execution_failed:" + p.stderr[-1500:])
    result = json.loads(p.stdout)
    if "error" in result:
        raise ValueError(result["error"])
    return result["result"]


# Bounds below are frozen research exploration limits, not foundry specifications.
NUMERIC = {
    "jog_freeze": (0, 0.05),
    "jog_ignore_metric": (0, 0.03),
    "max_opc_move": (0.001, 0.10),
    "max_iter_movement": (0.0001, 0.03),
    "fragment_min": (0.001, 0.08),
    "fragment_grid": (0.0001, 0.01),
    "fragment_minjog": (0.0001, 0.10),
    "minwidth": (0.02, 0.06),
    "maxwidth": (0.02, 0.10),
    "maxlength": (0.04, 0.50),
    "extension": (0, 0.10),
    "minlength": (0.02, 0.20),
    "minsquarelength": (0.02, 0.20),
    "minoffset": (0.02, 0.20),
    "maxoffset": (0.03, 0.50),
    "minfeaturespace": (0.02, 0.20),
}
ENUMS = {"line_end_fragment": {"on", "off"}, "fragment_layer_order": {"full"}}
ALLOWED = (
    set(NUMERIC)
    | set(ENUMS)
    | {
        "fragment_max",
        "fragment_corner",
        "feedback",
        "OPC_ITERATION",
        "sraf_sites_create",
        "sraf_print_avoidance",
    }
)


def recipe_parts(deck):
    """Only recognized recipe lines inside the two existing option blocks vary."""
    protected = []
    editable = []
    stack = []
    for line in deck.splitlines():
        text = line.strip()
        family = text.split()[0] if text else ""
        scope = "/".join(stack)
        active = (
            "denseopc_options METAL_OPTS" in scope
            or "sraf_options METAL_SRAF_OPTS" in scope
        )
        if active and family in ALLOWED:
            if any(v in text for v in ["{", "}", "[", "]", ";", "#", "//", "\\"]):
                raise ValueError("control_syntax_in_editable_line")
            editable.append((scope, text))
        else:
            protected.append(line)
        # Original inline MRC blocks are kept verbatim and do not change scope.
        if not text.startswith(("#", "//")):
            delta = text.count("{") - text.count("}")
            for _ in range(max(0, delta)):
                stack.append(text.split("{")[0].strip())
            for _ in range(max(0, -delta)):
                if not stack:
                    raise ValueError("unbalanced_block")
                stack.pop()
    if stack:
        raise ValueError("unbalanced_block")
    return "\n".join(protected), editable


def protected_projection(deck):
    return recipe_parts(deck)[0]


def semantic_recipe_key(deck):
    # Preserve command order. Normalize only whitespace and numeric spelling.
    def number(m):
        return format(float(m[0]), ".12g")

    lines = []
    for line in deck.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        line = " ".join(line.split())
        line = re.sub(
            r"(?<![\w/])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w/])",
            number,
            line,
        )
        lines.append(line)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def validate_recipe(child, parent, *, allow_unchanged=False):
    fixed, rows = recipe_parts(child)
    if fixed != protected_projection(parent):
        delta = [
            line
            for line in difflib.unified_diff(
                protected_projection(parent).splitlines(), fixed.splitlines(), n=0
            )
            if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
        ]
        raise ValueError(
            "fixed_model_target_evaluator_or_block_structure_changed: "
            + json.dumps(delta[:6])
            + "; preserve these exact lines. Match full command token, e.g. feedback is distinct from feedback_mode."
        )
    if not allow_unchanged and semantic_recipe_key(child) == semantic_recipe_key(
        parent
    ):
        raise ValueError(
            "semantic_no_op: no command changed. Actual recipe lines have leading indentation; line.startswith(command) and ^command regex do not match. Use line.strip().split()[0] == exact_command, or exact substring replacement. feedback is distinct from immutable feedback_mode."
        )
    if len(rows) > 100:
        raise ValueError("too_many_recipe_commands")
    counts = {}
    values = {}
    total = 0
    corner_count = 0
    for scope, text in rows:
        t = text.split()
        name = t[0]
        key = (scope, name)
        counts[key] = counts.get(key, 0) + 1
        if name in NUMERIC:
            if len(t) != 2:
                raise ValueError("numeric_command_arity:" + name)
            value = float(t[1])
            lo, hi = NUMERIC[name]
            if not lo <= value <= hi:
                raise ValueError("exploration_bound:" + name + ":" + str((lo, hi)))
            if abs(value / 0.0001 - round(value / 0.0001)) > 1e-7:
                raise ValueError("not_on_0.1nm_grid:" + name)
            values[key] = value
        elif name in ENUMS:
            if len(t) != 2 or t[1] not in ENUMS[name]:
                raise ValueError("unsupported_enum:" + name)
        elif name == "fragment_max":
            if not re.fullmatch(
                r"fragment_max [0-9.]+(?: -(?:rem|minlen) [0-9.]+)*", text
            ):
                raise ValueError("fragment_max_syntax")
            value = float(t[1])
            if not 0.005 <= value <= 0.20:
                raise ValueError("fragment_max_bound")
            values[key] = value
        elif name == "fragment_corner":
            corner_count += 1
            if not re.fullmatch(
                r"fragment_corner (?:convex|concave|any)(?: (?:convex|concave|any))? length (?:[<>]=? [0-9.]+ ?){1,2}(?:fragment (?:breakinhalf|[0-9.]+(?: [0-9.]+)*)|split [0-9]+)",
                text,
            ):
                raise ValueError("fragment_corner_syntax")
            if "split" in t and not 2 <= int(t[-1]) <= 40:
                raise ValueError("corner_split_bound")
            if "fragment" in t and t[-1] != "breakinhalf":
                lengths = [float(v) for v in t[t.index("fragment") + 1 :]]
                if not all(0.001 <= v <= 0.20 for v in lengths):
                    raise ValueError("corner_length_bound")
        elif name == "OPC_ITERATION":
            if len(t) != 2 or not t[1].isdigit() or not 1 <= int(t[1]) <= 30:
                raise ValueError("iteration_count_required")
            total += int(t[1])
        elif name == "feedback":
            if not 1 <= len(t[1:]) <= 50 or not all(-1 <= float(v) < 0 for v in t[1:]):
                raise ValueError(
                    "feedback_bound: require 1..50 negative gains, each -1 <= value < 0; observed "
                    + repr(t[1:])
                )
        elif name == "sraf_sites_create":
            if not re.fullmatch(
                r"sraf_sites_create -layer METAL_SRAF_INITIAL(?: -(?:site_spacing|extent_outward|extent_inward) [0-9.]+)*",
                text,
            ):
                raise ValueError("site_command_syntax")
            for v in t[4::2]:
                if not 0 < float(v) <= 0.2:
                    raise ValueError("site_option_bound")
        elif name == "sraf_print_avoidance":
            if not re.fullmatch(
                r"sraf_print_avoidance -layer METAL_SRAF_INITIAL -step [0-9.]+", text
            ):
                raise ValueError("avoidance_syntax")
            if not 0.0001 <= float(t[-1]) <= 0.01:
                raise ValueError("avoidance_step_bound")
    if not 1 <= total <= 50 or corner_count > 16:
        raise ValueError("schedule_or_corner_count_bound")
    for (scope, name), count in counts.items():
        if (
            name
            not in {
                "fragment_corner",
                "OPC_ITERATION",
                "sraf_print_avoidance",
                "sraf_sites_create",
            }
            and count != 1
        ):
            raise ValueError("duplicate_setting:" + name)
    for scope in {scope for scope, _ in rows}:
        mn = values.get((scope, "fragment_min"))
        mx = values.get((scope, "fragment_max"))
        if mn is not None and mx is not None and mn > mx:
            raise ValueError("fragment_min_exceeds_max")
        for low, high in [
            ("minwidth", "maxwidth"),
            ("minoffset", "maxoffset"),
            ("minlength", "maxlength"),
        ]:
            if (
                (scope, low) in values
                and (scope, high) in values
                and values[(scope, low)] > values[(scope, high)]
            ):
                raise ValueError("ordered_parameters:" + low + ":" + high)
        if mn is not None:
            for sc, text in rows:
                if (
                    sc == scope
                    and text.startswith("fragment_corner")
                    and " fragment " in text
                    and "breakinhalf" not in text
                ):
                    lengths = [float(v) for v in text.split(" fragment ")[1].split()]
                    if min(lengths) < mn:
                        raise ValueError(
                            "fragment_min_conflicts_with_explicit_corner_lengths"
                        )
    # The template width is protected in this interface. Validate against its actual value.
    for block in re.findall(
        r"sraf_options METAL_SRAF_OPTS\s*\{([^{}]*)\}", child, re.S
    ):
        settings = {
            name: float(value)
            for name, value in re.findall(
                r"^\s*(minwidth|maxwidth|width)\s+([0-9.]+)\s*$", block, re.M
            )
        }
        template = re.search(r"localmaxgradient\s+width\s+([0-9.]+)", block)
        if template:
            settings["width"] = float(template[1])
        if (
            "minwidth" in settings
            and "maxwidth" in settings
            and settings["minwidth"] >= settings["maxwidth"]
        ):
            raise ValueError(
                "sraf_width_range_empty: minwidth must be strictly below maxwidth for this backend/template"
            )
        if "width" in settings:
            if (
                settings.get("minwidth", 0) > settings["width"]
                or settings.get("maxwidth", float("inf")) < settings["width"]
            ):
                raise ValueError(
                    "sraf_template_width_conflict: protected template width="
                    + str(settings["width"])
                    + " must lie within minwidth/maxwidth; choose a compatible legal process edit"
                )
    # Required operations cannot disappear; new commands can be inserted/reordered.
    for command in [
        "fragment_min",
        "fragment_max",
        "max_iter_movement",
        "max_opc_move",
        "feedback",
        "sraf_sites_create",
        "OPC_ITERATION",
    ]:
        if not any(text.split()[0] == command for _, text in rows):
            raise ValueError("required_command_missing:" + command)
    return {
        "editable_lines": len(rows),
        "iteration_total": total,
        "corner_rules": corner_count,
        "external_contract_unchanged": True,
    }


def compile_proposal(
    proposal,
    *,
    parent_deck,
    parent,
    task,
    policy,
    manual,
    hotspot_ids=None,
    evaluated_recipe_keys=(),
):
    try:
        if (
            proposal["parent_deck_sha256"] != parent["deck_sha256"]
            or proposal["parent_record_sha256"] != parent["record_sha256"]
        ):
            raise ValueError("script_parent_changed")
        child = transform(proposal["script"], parent_deck)
        validation = validate_recipe(child, parent_deck)
        key = semantic_recipe_key(child)
        if key in evaluated_recipe_keys:
            raise ValueError("already_evaluated_final_recipe")
        return {
            "execute": True,
            "child_deck": child,
            "physical_recipe_key": key,
            "proposal": proposal,
            "audit": {
                "schema": "vpevolve.script_compile/v1",
                "script_sha256": hashlib.sha256(
                    proposal["script"].encode()
                ).hexdigest(),
                "parent": parent,
                "task": task,
                "validation": validation,
                "compiler_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
            },
        }
    except (
        ValueError,
        KeyError,
        TypeError,
        SyntaxError,
        subprocess.TimeoutExpired,
    ) as e:
        return {"execute": False, "reason": str(e)}


if __name__ == "__main__" and "--worker" in sys.argv:
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
    try:
        data = json.load(sys.stdin)
        print(json.dumps({"result": run_transform(data["script"], data["recipe"])}))
    except Exception as e:
        print(json.dumps({"error": type(e).__name__ + ":" + str(e)}))
