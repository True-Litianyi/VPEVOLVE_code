import difflib
import hashlib
import json
import re


DECIMAL = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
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
                rf"fragment_max {DECIMAL}(?: -(?:rem|minlen) {DECIMAL})*", text
            ):
                raise ValueError("fragment_max_syntax")
            qualifiers = t[2::2]
            if len(qualifiers) != len(set(qualifiers)):
                raise ValueError("fragment_max_duplicate_qualifier")
            value = float(t[1])
            if not 0.005 <= value <= 0.20:
                raise ValueError("fragment_max_bound")
            if "-minlen" in qualifiers and float(t[t.index("-minlen") + 1]) <= value:
                raise ValueError(
                    "fragment_max: -minlen must be greater than the maximum edge length"
                )
            values[key] = value
        elif name == "fragment_corner":
            corner_count += 1
            if not re.fullmatch(
                r"fragment_corner (?:convex|concave|any)(?: (?:convex|concave|any))? length "
                rf"(?:[<>]=? {DECIMAL} ){{1,2}}(?:fragment (?:breakinhalf|{DECIMAL}(?: {DECIMAL})*)|split [0-9]+)",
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
    for command in [
        "fragment_min",
        "fragment_max",
        "max_iter_movement",
        "max_opc_move",
        "feedback",
        "sraf_sites_create",
        "OPC_ITERATION",
    ]:
        if ("denseopc_options METAL_OPTS", command) not in counts:
            raise ValueError("required_command_missing:" + command)
    return {
        "editable_lines": len(rows),
        "iteration_total": total,
        "corner_rules": corner_count,
        "external_contract_unchanged": True,
    }
