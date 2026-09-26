"""Cumulative, occurrence-scoped Manhattan fragment displacement after OPC."""

import base64, hashlib, json, math, re
from . import local_displacement as legacy
from . import local_feedback as base
from .common import require, load, verify_ref, digest

PREFIX = "// VPE_SHARED_DISPLACEMENT_V1 "


def checked(a):
    require(
        set(a)
        == {"asset_ref", "edge_bbox_um", "focus_um", "reach_um", "delta_nm", "normal"},
        "action_schema",
    )
    b = a["edge_bbox_um"]
    f = a["focus_um"]
    n = a["normal"]
    require(
        len(b) == 4
        and len(f) == 2
        and len(n) == 2
        and all(
            type(v) in (int, float) and math.isfinite(v)
            for v in b + f + n + [a["delta_nm"]]
        ),
        "finite_action",
    )
    horizontal = b[1] == b[3] and b[0] < b[2]
    vertical = b[0] == b[2] and b[1] < b[3]
    require(horizontal != vertical, "manhattan_edge_required")
    require(
        n in ([0, 1], [0, -1]) if horizontal else n in ([1, 0], [-1, 0]),
        "normal_not_perpendicular",
    )
    require(
        b[0] - 1e-8 <= f[0] <= b[2] + 1e-8 and b[1] - 1e-8 <= f[1] <= b[3] + 1e-8,
        "focus_off_edge",
    )
    require(a["reach_um"] == 0.08 and abs(a["delta_nm"]) <= 6, "action_bound")
    asset = load(verify_ref(a["asset_ref"]))
    base.checked_rules([{"pattern_ref": a["asset_ref"], "feedback_factor": 1.0}])
    require(asset["marker_scope"] == "full", "full_marker_required")
    return asset


def block(a, i):
    b = a["edge_bbox_um"]
    f = a["focus_um"]
    vertical = b[0] == b[2]
    projected = (
        dict(a, edge_bbox_um=[b[1], b[0], b[3], b[2]], focus_um=[f[1], f[0]])
        if vertical
        else a
    )
    text = legacy.block(projected)
    if vertical:
        # Swap coordinate access and selection axes; leave the offset scalar in
        # native outward-normal units. Audit the resulting x/y motion separately.
        text = re.sub(
            r"vp_dd_f\(([xy])([12])\)",
            lambda m: "vp_dd_f(" + ("y" if m[1] == "x" else "x") + m[2] + ")",
            text,
        )
        # Logging must always preserve the ordinary x1,y1,x2,y2 field order.
        text = text.replace(
            "$vp_dd_f(y1) $vp_dd_f(x1) $vp_dd_f(y2) $vp_dd_f(x2)",
            "$vp_dd_f(x1) $vp_dd_f(y1) $vp_dd_f(x2) $vp_dd_f(y2)",
        )
    return text.replace("VP_DD_", f"VP_CD_{i}_").replace("vp_dd_", f"vp_cd_{i}_")


def render(parent, actions):
    require(
        PREFIX not in parent and "VP_CD_" not in parent and legacy.PREFIX not in parent,
        "clean_base_required",
    )
    require(isinstance(actions, list) and len(actions) <= 6, "six_active_rule_limit")
    if not actions:
        return parent
    # Validate submitted rules, then omit inactive rules from executable OPC input.
    for action in actions:
        checked(action)
    actions = [action for action in actions if action["delta_nm"] != 0]
    if not actions:
        return parent
    assets = [checked(a) for a in actions]
    target = re.search(r"^LAYER METAL_TARGET (9|11) 0\n", parent, re.M)
    require(target is not None, "unsupported_target_layer")
    for a in assets:
        geometry = next(
            (
                load(verify_ref(x))
                for x in a["evidence_refs"]
                if x["path"].endswith("/geometry.json")
            ),
            None,
        )
        require(
            geometry is not None and geometry["target_layer"] == int(target[1]),
            "pattern_target_layer_mismatch",
        )
    # Avoid accidental repeated motion of the same fragment in this pilot.
    for i, a in enumerate(actions):
        for b in actions[:i]:
            require(
                a["edge_bbox_um"] != b["edge_bbox_um"], "one_action_per_source_edge"
            )
    text = parent
    changes = []

    def change(old, new):
        nonlocal text
        require(text.count(old) == 1, "unique_anchor:" + old[:60])
        text = text.replace(old, new, 1)
        changes.append({"old": old, "new": new})

    markers = " ".join(f"VP_CD_{i}_MARKER" for i in range(len(actions)))
    declarations = ""
    existing = {
        load(verify_ref(rule["pattern_ref"]))["macro_name"]: rule["pattern_ref"]
        for rule in base.unpack(parent)[1]
    }
    declared = set()
    declared_refs = {}
    for i, a in enumerate(assets):
        name = a["macro_name"]
        require(
            name not in declared_refs or declared_refs[name] == actions[i]["asset_ref"],
            "conflicting_shared_macro_asset",
        )
        declared_refs[name] = actions[i]["asset_ref"]
        include = f'INCLUDE "{a["remote_macro_path"]}"\n'
        if name in existing:
            require(
                actions[i]["asset_ref"] == existing[name],
                "reuse_exact_parent_asset_for_shared_macro",
            )
            # Move the original declaration ahead of both users, once; retain
            # distinct CMACRO output markers for feedback and displacement.
            if name not in declared:
                change(include, f"// VP_CD_REUSED_INCLUDE_{i}\n")
        if name not in declared:
            declarations += include
            declared.add(name)
        declarations += (
            f'CMACRO {name} METAL_TARGET " " VP_CD_{i}_MARKER VP_CD_{i}_COUNT\n'
        )
    change(target[0], target[0] + declarations)
    for prefix in [
        "LITHO DENSEOPC METAL_TARGET METAL_SRAF_INITIAL",
        "setlayer METAL_OPC_RESULT = denseopc METAL_TARGET METAL_SRAF_INITIAL",
        "setlayer METAL_SRAF_RESULT = denseopc METAL_TARGET METAL_SRAF_INITIAL",
    ]:
        change(prefix, prefix + " " + markers)
    change(
        "    layer METAL_SRAF_INITIAL\n",
        "    layer METAL_SRAF_INITIAL\n"
        + "".join(f"    layer VP_CD_{i}_MARKER\n" for i in range(len(actions))),
    )
    change(
        "        layer METAL_SRAF_INITIAL sraf\n",
        "        layer METAL_SRAF_INITIAL sraf\n"
        + "".join(
            f"        layer VP_CD_{i}_MARKER hidden\n" for i in range(len(actions))
        ),
    )
    change(
        "        OPC_ITERATION 2\n    }\n",
        "        OPC_ITERATION 2\n"
        + "".join(block(a, i) for i, a in enumerate(actions))
        + "    }\n",
    )
    require("{{" not in text and "}}" not in text, "transport_braces")
    state = {"actions": actions, "changes": changes}
    return (
        PREFIX
        + base64.b64encode(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
        ).decode()
        + "\n"
        + text
    )


def strip(deck):
    if not deck.startswith(PREFIX):
        require(PREFIX not in deck and "VP_CD_" not in deck, "unrecognized_overlay")
        return deck, []
    line, text = deck.split("\n", 1)
    s = json.loads(base64.b64decode(line[len(PREFIX) :], validate=True))
    require(set(s) == {"actions", "changes"}, "overlay_schema")
    for c in reversed(s["changes"]):
        require(text.count(c["new"]) == 1, "overlay_modified")
        text = text.replace(c["new"], c["old"], 1)
    require(render(text, s["actions"]) == deck, "overlay_roundtrip")
    return text, s["actions"]


def unpack(deck):
    return base.unpack(strip(deck)[0])


def protected_projection(deck):
    return base.protected_projection(strip(deck)[0])


def semantic_recipe_key(deck):
    clean, actions = strip(deck)
    return (
        digest({"parent": base.semantic_recipe_key(clean), "actions": actions})
        if actions
        else base.semantic_recipe_key(clean)
    )


def displacement_assets(deck):
    return [a["asset_ref"] for a in strip(deck)[1]]


def validate_transition(old, new):
    require(old != new, "unchanged_rule_set")
    if len(new) == len(old) + 1:
        require(
            new[:-1] == old and abs(new[-1]["delta_nm"]) <= 2, "invalid_append_or_step"
        )
    elif len(new) == len(old):
        changed = [i for i in range(len(old)) if old[i] != new[i]]
        require(len(changed) == 1, "one_rule_update_per_candidate")
        i = changed[0]
        require(
            {k: v for k, v in old[i].items() if k != "delta_nm"}
            == {k: v for k, v in new[i].items() if k != "delta_nm"},
            "update_changed_scope",
        )
        require(
            abs(new[i]["delta_nm"] - old[i]["delta_nm"]) <= 2
            and abs(new[i]["delta_nm"]) <= 6,
            "update_step_bound",
        )
    else:
        require(
            len(new) == len(old) - 1
            and any(old[:i] + old[i + 1 :] == new for i in range(len(old))),
            "invalid_remove",
        )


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
        require(
            proposal["capability"] == "shared-local-displacement/v1",
            "unsupported_capability",
        )
        require(
            parent["deck_sha256"]
            == proposal["parent_deck_sha256"]
            == hashlib.sha256(parent_deck.encode()).hexdigest(),
            "parent_recipe_changed",
        )
        require(
            parent["record_sha256"] == proposal["parent_record_sha256"],
            "parent_record_changed",
        )
        clean, old = strip(parent_deck)
        actions = proposal["actions"]
        validate_transition(old, actions)
        child = render(clean, actions)
        require(
            protected_projection(child) == protected_projection(parent_deck),
            "protected_contract_changed",
        )
        return {
            "execute": True,
            "child_deck": child,
            "audit": {
                "schema": "shared-local-displacement/v1",
                "retained_actions": len(old),
                "actions": actions,
                "scope": "native pattern marker plus one source occurrence per action; after final OPC before verification",
            },
        }
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"execute": False, "reason": str(exc)}
