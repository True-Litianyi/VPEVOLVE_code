"""Composable native-pattern local feedback; compile only, no physical calls."""

from . import recipe_validation as base
import base64
import hashlib
import json
import math
import re
from pathlib import Path
from .common import require, load, verify_ref, digest

PREFIX = "// VPE_LOCAL_STATE_V1 "


def checked_rules(rules):
    require(isinstance(rules, list) and len(rules) <= 4, "at_most_four_local_rules")
    seen = set()
    for rule in rules:
        require(set(rule) == {"pattern_ref", "feedback_factor"}, "local_rule_schema")
        factor = rule["feedback_factor"]
        require(
            type(factor) in (float, int)
            and math.isfinite(factor)
            and 0.25 <= factor <= 1.75,
            "local_feedback_factor_outside_research_bounds",
        )
        asset = load(verify_ref(rule["pattern_ref"]))
        require(
            asset["schema"] == "validated-native-pattern/v1"
            and asset["validated"] is True,
            "pattern_validation_required",
        )
        require(
            asset["fixture_audit"]["pass"] and asset["source_match_audit"]["pass"],
            "pattern_match_audit_failed",
        )
        for ref in asset["evidence_refs"]:
            verify_ref(ref)
        verify_ref(asset["macro_ref"])
        verify_ref(asset["library_ref"])
        require(
            asset["arguments"]
            == ["in_target", "options_string", "out_Marker", "out_match_count"],
            "unsupported_native_macro_signature",
        )
        require(
            re.fullmatch(r"[A-Za-z0-9_:]+", asset["macro_name"]), "invalid_macro_name"
        )
        require(
            re.fullmatch(r"/[A-Za-z0-9_./-]+\.svrf", asset["remote_macro_path"]),
            "invalid_owned_macro_path",
        )
        require(
            ".." not in Path(asset["remote_macro_path"]).parts, "macro_path_traversal"
        )
        require(
            Path(asset["remote_macro_path"]).resolve()
            == Path(asset["macro_ref"]["path"]).resolve(),
            "portable_macro_include_must_match_verified_file",
        )
        signature = asset["library_ref"]["sha256"]
        require(signature not in seen, "duplicate_pattern_update_existing_rule")
        seen.add(signature)
    return rules


def render(clean, rules):
    checked_rules(rules)
    require(PREFIX not in clean and "VP_LR_" not in clean, "unrecognized_local_overlay")
    if not rules:
        return clean
    text = clean
    changes = []

    def replace(old, new):
        nonlocal text
        require(text.count(old) == 1, "nonunique_local_dependency_anchor:" + old[:100])
        text = text.replace(old, new, 1)
        changes.append({"old": old, "new": new})

    target = re.search(r"^LAYER METAL_TARGET (9|11) 0\n", text, re.M)
    require(target is not None, "unsupported_target_layer")
    markers = [f"VP_LR_{i}_MARKER" for i in range(len(rules))]
    declarations = []
    for i, rule in enumerate(rules):
        asset = load(verify_ref(rule["pattern_ref"]))
        declarations.extend(
            [
                f'INCLUDE "{asset["remote_macro_path"]}"',
                f'CMACRO {asset["macro_name"]} METAL_TARGET " " {markers[i]} VP_LR_{i}_COUNT',
                f"VP_LR_{i}_CHECK {{ COPY {markers[i]} }}",
                f"DRC CHECK MAP VP_LR_{i}_CHECK {910 + i} 0",
            ]
        )
    replace(target[0], target[0] + "\n".join(declarations) + "\n")
    marker_args = " ".join(markers)
    replace(
        "LITHO DENSEOPC METAL_TARGET METAL_SRAF_INITIAL FILE NMOPC_SETUP",
        "LITHO DENSEOPC METAL_TARGET METAL_SRAF_INITIAL "
        + marker_args
        + " FILE NMOPC_SETUP",
    )
    replace(
        "    layer METAL_TARGET\n    layer METAL_SRAF_INITIAL\n",
        "    layer METAL_TARGET\n    layer METAL_SRAF_INITIAL\n"
        + "".join(f"    layer {m}\n" for m in markers),
    )
    replace(
        "        layer METAL_SRAF_INITIAL sraf\n",
        "        layer METAL_SRAF_INITIAL sraf\n"
        + "".join(f"        layer {m} hidden\n" for m in markers),
    )
    for out in ("METAL_OPC_RESULT", "METAL_SRAF_RESULT"):
        old = "setlayer " + out + " = denseopc METAL_TARGET METAL_SRAF_INITIAL MAP"
        replace(old, old.replace(" MAP", " " + marker_args + " MAP"))
    feedbacks = re.findall(r"^        feedback ([^\n]+)$", text, re.M)
    require(len(feedbacks) == 1, "one_global_feedback_schedule_required")
    feedback = list(map(float, feedbacks[0].split()))
    stages = list(re.finditer(r"^        OPC_ITERATION (\d+)\n", text, re.M))
    require(
        stages and sum(int(m[1]) for m in stages) <= len(feedback),
        "feedback_schedule_too_short",
    )
    start, end = stages[0].start(), stages[-1].end()
    old = text[start:end]
    offset = 0
    stage = 0
    lines = []
    for line in old.splitlines(keepends=True):
        m = re.fullmatch(r"        OPC_ITERATION (\d+)\n", line)
        if not m:
            lines.append(line)
            continue
        n = int(m[1])
        for i, rule in enumerate(rules):
            tag = f"VP_LR_{i}_TAG"
            lines.append(
                f"        NEWTAG topological inside_edge METAL_TARGET {markers[i]} -out {tag}\n"
            )
            values = " ".join(
                format(v * rule["feedback_factor"], ".10g")
                for v in feedback[offset : offset + n]
            )
            lines.append(f"        FEEDBACK -keep {tag} {values}\n")
            lines.append(
                "        lapi_exec_tcl {\n"
                f"            TAG tolist {tag} -out vp_lr_ids\n"
                "            catch {llength $vp_lr_ids} vp_lr_count\n"
                f'            puts "VP_LR_COUNT {i} {stage} $vp_lr_count"\n'
                "            foreach vp_lr_id $vp_lr_ids {\n"
                "                FRAGMENT_GET $vp_lr_id -top -out vp_lr_o\n"
                f'                puts "VP_LR_FRAME {i} {stage} $vp_lr_id $vp_lr_o(x1) $vp_lr_o(y1) $vp_lr_o(x2) $vp_lr_o(y2)"\n'
                "            }\n"
                "        }\n"
            )
        lines.append(line)
        offset += n
        stage += 1
    replace(old, "".join(lines))
    require("{{" not in text and "}}" not in text, "unsafe_transport_braces")
    state = {"rules": rules, "changes": changes}
    encoded = base64.b64encode(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ).decode()
    return PREFIX + encoded + "\n" + text


def unpack(deck):
    if not deck.startswith(PREFIX):
        require(
            PREFIX not in deck and "VP_LR_" not in deck, "unrecognized_local_overlay"
        )
        return deck, []
    first, text = deck.split("\n", 1)
    state = json.loads(base64.b64decode(first[len(PREFIX) :], validate=True))
    require(set(state) == {"rules", "changes"}, "overlay_state_schema")
    restored = text
    for change in reversed(state["changes"]):
        require(
            restored.count(change["new"]) == 1, "overlay_restoration_anchor_changed"
        )
        restored = restored.replace(change["new"], change["old"], 1)
    require(
        render(restored, state["rules"]) == deck, "overlay_does_not_match_typed_rules"
    )
    return restored, state["rules"]


def protected_projection(deck):
    return base.protected_projection(unpack(deck)[0])


def semantic_recipe_key(deck):
    clean, rules = unpack(deck)
    identities = [
        {
            "library_sha256": load(verify_ref(r["pattern_ref"]))["library_ref"][
                "sha256"
            ],
            "feedback_factor": float(r["feedback_factor"]),
        }
        for r in rules
    ]
    if not identities:
        return base.semantic_recipe_key(clean)
    return digest(
        {"global_recipe": base.semantic_recipe_key(clean), "local_rules": identities}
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
    if proposal.get("capability") != "pattern-local-feedback/v1":
        require(
            not parent_deck.startswith(PREFIX),
            "local_parent_requires_composite_compiler",
        )
        return base.compile_proposal(
            proposal,
            parent_deck=parent_deck,
            parent=parent,
            task=task,
            policy=policy,
            manual=manual,
            hotspot_ids=hotspot_ids,
            evaluated_recipe_keys=evaluated_recipe_keys,
        )
    try:
        require(
            proposal["parent_deck_sha256"]
            == parent["deck_sha256"]
            == hashlib.sha256(parent_deck.encode()).hexdigest(),
            "parent_deck_changed",
        )
        require(
            proposal["parent_record_sha256"] == parent["record_sha256"],
            "parent_record_changed",
        )
        clean, prior_rules = unpack(parent_deck)
        from .operations import apply_operations

        child_global = (
            apply_operations(clean, proposal["operations"], allow_unchanged=True)
            if proposal["operations"]
            else clean
        )
        rules = checked_rules(proposal["local_rules"])
        child = render(child_global, rules)
        require(
            protected_projection(child) == protected_projection(parent_deck),
            "protected_contract_changed",
        )
        key = semantic_recipe_key(child)
        require(key != semantic_recipe_key(parent_deck), "semantic_no_change")
        require(key not in evaluated_recipe_keys, "already_evaluated_recipe")
        return {
            "execute": True,
            "child_deck": child,
            "physical_recipe_key": key,
            "proposal": proposal,
            "audit": {
                "schema": "composable-pattern-local-feedback/v1",
                "parent": parent,
                "prior_rule_count": len(prior_rules),
                "new_rule_count": len(rules),
                "local_rules": rules,
                "global_operations": proposal["operations"],
                "overlap_precedence": "Later rules override feedback on overlapping fragments; expose order to actor and log selection.",
            },
        }
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"execute": False, "reason": str(exc)}
