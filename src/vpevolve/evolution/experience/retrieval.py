"""Source-verified card selection; preserves the author parent/diversity policy.

Raw-source verification occurs during the export. These checks authenticate the
exported card content, not the absent licensed physical artifacts.
"""

import copy
import hashlib
import json
import math

from ...environment.objective import ORDER


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def verify_card(card):
    expected = "public-" + digest({k: v for k, v in card.items() if k != "id"})[:24]
    if card.get("id") != expected:
        raise ValueError("card_integrity_failed")
    f = card["facts"]
    if abs(f["before"][ORDER[0]] - f["after"][ORDER[0]] - f["gain_nm"]) > 1e-8:
        raise ValueError("card_gain_mismatch")
    return card


def select(
    cards,
    case,
    current_settings,
    current_metrics,
    stage="global",
    limit=3,
    *,
    cross_layer=False,
    ranking="parent_diverse",
):
    if ranking not in {
        "parent_diverse",
        "author_family",
        "response_diverse",
        "quality_diverse",
    }:
        raise ValueError("Unknown source ranking")
    pool = []
    for c in cards:
        verify_card(c)
        ctx = c["context"]
        facts = c["facts"]
        if ctx.get("comparison_baseline") or ctx["case_id"] == case["case_id"]:
            continue
        if set(ctx.get("layout_hashes", [])) & set(case.get("layout_hashes", [])):
            continue
        if cross_layer:
            if ctx["target_layer"] not in ([9, 0], [11, 0]):
                continue
        elif ctx["target_layer"] != case["target_layer"]:
            continue
        if stage == "global" and (
            facts.get("local_rule_change") or facts.get("local_action")
        ):
            continue
        keys = set(c["parent_settings"]) | set(current_settings)
        mismatch = sorted(
            k for k in keys if c["parent_settings"].get(k) != current_settings.get(k)
        )
        match = {
            "exact_controls": not mismatch,
            "mismatched_controls": mismatch,
            "matched_fraction": (len(keys) - len(mismatch)) / max(1, len(keys)),
        }
        sim = 1 + abs(
            math.log(
                max(0.001, facts["before"][ORDER[0]])
                / max(0.001, current_metrics[ORDER[0]])
            )
        )
        score = (
            match["exact_controls"],
            match["matched_fraction"],
            stage == "local"
            and bool(facts.get("local_rule_change") or facts.get("local_action")),
            ctx.get("family") == case.get("pattern_family"),
            abs(facts["gain_nm"]) / max(0.001, facts["before"][ORDER[0]]) / sim,
            c["id"],
        )
        pool.append((c, match, score))
    if ranking == "quality_diverse":
        from .quality import quality_diverse

        if type(limit) is not int or not 1 <= limit <= 3:
            raise ValueError("quality_diverse limit must be 1..3")
        chosen = quality_diverse(pool, current_metrics, stage, limit)
        if chosen is not None:
            return [{"card": c, "parent_match": match} for c, match, _ in chosen]
        # No measured, feasible Mean improvement at nonworsened Max: preserve
        # the exact existing response-diverse ordering and deduplication.
        ranking = "response_diverse"
    if ranking == "response_diverse":
        # Match the current optimization regime before density labels. A large
        # R0 improvement should not crowd out smaller, relevant follow-up steps.
        def response_score(item):
            c, match, _ = item
            f = c["facts"]
            distance = abs(
                math.log(
                    max(0.001, f["before"][ORDER[0]])
                    / max(0.001, current_metrics[ORDER[0]])
                )
            )
            relative_gain = abs(f["gain_nm"]) / max(0.001, f["before"][ORDER[0]])
            return (
                stage == "local"
                and bool(f.get("local_rule_change") or f.get("local_action")),
                relative_gain / (1 + distance) ** 3,
                match["matched_fraction"],
                c["context"].get("family") == case.get("pattern_family"),
                c["id"],
            )

        positives = sorted(
            [x for x in pool if x[0]["facts"]["gain_nm"] > 0],
            key=response_score,
            reverse=True,
        )
        others = sorted(
            [x for x in pool if x[0]["facts"]["gain_nm"] <= 0],
            key=response_score,
            reverse=True,
        )
        chosen, seen = [], set()

        def add(item):
            f = item[0]["facts"]
            signature = digest(
                [f["changes"], f.get("local_rule_change"), f.get("local_action")]
            )
            if signature not in seen and len(chosen) < limit:
                seen.add(signature)
                chosen.append(item)

        if positives:
            add(positives[0])
            keys = set(positives[0][0]["facts"]["changes"])
            alternative = next(
                (x for x in positives[1:] if set(x[0]["facts"]["changes"]) != keys),
                None,
            )
            if alternative:
                add(alternative)
        if others:
            add(others[0])
        for item in positives + others:
            add(item)
        return [{"card": c, "parent_match": match} for c, match, _ in chosen]
    if ranking == "author_family":
        # Historical family/effect selector: family/effect ranking, two
        # improvements plus a non-improvement, without an exact-parent cutoff.
        # Parent compatibility is still exposed for adaptation, not assumed.
        def author_score(item):
            c, _, _ = item
            ctx, facts = c["context"], c["facts"]
            sim = 1 + abs(
                math.log(
                    max(0.001, facts["before"][ORDER[0]])
                    / max(0.001, current_metrics[ORDER[0]])
                )
            )
            return (
                ctx.get("family") == case.get("pattern_family"),
                abs(facts["gain_nm"]) / max(0.001, facts["before"][ORDER[0]]) / sim,
                ctx.get("metric_contract") == "window-fixed-core-v1",
                c.get("source_card_id", c["id"]),
            )

        positives = sorted(
            [x for x in pool if x[0]["facts"]["outcome"] == "max_improved"],
            key=author_score,
            reverse=True,
        )
        others = sorted(
            [x for x in pool if x[0]["facts"]["outcome"] != "max_improved"],
            key=author_score,
            reverse=True,
        )
        ranked = positives[:2] + others[:1] + positives[2:] + others[1:]
        chosen, seen = [], set()
        for c, match, _ in ranked:
            f = c["facts"]
            signature = digest(
                [
                    c["context"]["case_id"],
                    f["changes"],
                    f.get("local_rule_change"),
                    f.get("local_action"),
                ]
            )
            if signature in seen:
                continue
            seen.add(signature)
            chosen.append({"card": c, "parent_match": match})
            if len(chosen) == limit:
                break
        return chosen
    exact = [x for x in pool if x[1]["exact_controls"]]
    pool = exact or pool
    positive = sorted(
        [x for x in pool if x[0]["facts"]["outcome"] == "max_improved"],
        key=lambda x: x[2],
        reverse=True,
    )
    other = sorted(
        [x for x in pool if x[0]["facts"]["outcome"] != "max_improved"],
        key=lambda x: x[2],
        reverse=True,
    )
    chosen = []
    signatures = set()
    families = set()

    def family(x):
        f = x[0]["facts"]
        return tuple(sorted({k.split("|")[-1] for k in f["changes"]})) or (
            "local",
            str((f.get("local_action") or {}).get("marker_scope", "full")),
        )

    def add(x):
        f = x[0]["facts"]
        signature = digest(
            [f["changes"], f.get("local_rule_change"), f.get("local_action")]
        )
        if signature not in signatures:
            chosen.append(x)
            signatures.add(signature)
            families.add(family(x))

    if positive:
        add(positive[0])
    diverse = next((x for x in positive[1:] if family(x) not in families), None)
    if diverse:
        add(diverse)
    if other:
        add(other[0])
    for x in positive + other:
        if len(chosen) >= limit:
            break
        add(x)
    return [{"card": c, "parent_match": m} for c, m, _ in chosen[:limit]]


def parent_settings(deck):
    from ...environment.kernels.operations import catalog
    from ...environment.kernels.recipe_compiler import unpack

    controls = {
        "max_iter_movement",
        "max_opc_move",
        "feedback",
        "fragment_min",
        "fragment_max",
        "jog_freeze",
    }
    out = {}
    for row in catalog(unpack(deck)[0]):
        if row["command"] in controls:
            out.setdefault(row["scope"] + "|" + row["command"], []).append(row["line"])
    return out


def select_shared(
    cards,
    case,
    current_settings,
    current_metrics,
    stage="global",
    limit=3,
    *,
    ranking="parent_diverse",
):
    """Pool eligible Poly/Metal cards before parent/diversity ranking.

    The original same-layer selector remains unchanged for historical replay.
    Unknown process/geometry compatibility is exposed, never assumed true.
    """
    chosen = select(
        cards,
        case,
        current_settings,
        current_metrics,
        stage,
        limit,
        cross_layer=True,
        ranking=ranking,
    )
    for entry in chosen:
        card = entry["card"]
        ctx = card["context"]
        facts = card["facts"]
        entry["parent_match"]["control_differences"] = {
            key: {
                "historical_parent": copy.deepcopy(card["parent_settings"].get(key)),
                "current_parent": copy.deepcopy(current_settings.get(key)),
            }
            for key in entry["parent_match"]["mismatched_controls"]
        }
        is_cross = ctx["target_layer"] != case["target_layer"]
        matched = []
        mismatched = []
        unknown = []
        (mismatched if is_cross else matched).append("source_layer")
        (matched if entry["parent_match"]["exact_controls"] else mismatched).append(
            "numeric_parent_controls"
        )
        for field in ("process_model_sha256", "metric_contract"):
            a, b = ctx.get(field), case.get(field)
            if a is None or b is None:
                unknown.append(field)
            else:
                (matched if a == b else mismatched).append(field)
        a, b = ctx.get("family"), case.get("pattern_family")
        if not a or not b or "unknown" in (a, b):
            unknown.append("geometry_family")
        else:
            (matched if a == b else mismatched).append("geometry_family")
        entry["applicability"] = {
            "knowledge_kind": "geometry_rule_method"
            if facts.get("local_action") or facts.get("local_rule_change")
            else "numerical_intervention",
            "reuse_mode": "cross_layer_adaptation"
            if is_cross
            else "same_layer_conditional_suggestion",
            "source_layer": ctx["target_layer"],
            "target_layer": case["target_layer"],
            "matched": matched,
            "mismatched": mismatched,
            "unknown": unknown,
            "target_validated": False,
            "source_numeric_values_are_target_defaults": False,
            "copy_source_coordinates_or_assets": False,
            "inclusion_reason": "Eligible source selected by parent compatibility and intervention/counterexample diversity; layer is not a blanket exclusion.",
            "runtime_capabilities": case.get("runtime_capabilities", []),
        }
    return chosen
