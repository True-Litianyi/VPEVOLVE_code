"""Bounded source retrieval and evidence views for the current physical context."""

from ...environment.kernels.common import digest, verify_ref
from ..observation import evidence_summary
from .conditions import source_recipe_context
from .retrieval import parent_settings, select_shared
from .revisions import diagnostic_only, failure_stage, topic_keys


def verified_observation(evidence):
    """Only measured data enter this view; no model prose is promoted to fact."""
    result = {
        k: evidence[k]
        for k in (
            "id",
            "context",
            "status",
            "before",
            "actual_diff",
            "changes",
            "executed_changes",
        )
        if k in evidence
    }
    if "executed_changes" in result:
        result["executed_changes"] = evidence_summary(evidence)["executed_changes"]
    if "actual_diff" in result:
        result["actual_diff"] = evidence_summary(evidence)["actual_diff"]
        result["actual_diff_truncated"] = evidence_summary(evidence).get(
            "actual_diff_truncated", False
        )
    if (
        evidence.get("status") == "measured"
        and evidence.get("measurement_valid") is True
    ):
        result.update(
            after=evidence["after"],
            decision=evidence.get("decision"),
            spatial=evidence_summary(evidence)["spatial"],
            attribution="observed_joint_intervention_only",
        )
        if "response_profile" in evidence:
            result["response_profile"] = evidence["response_profile"]
        source_context = source_recipe_context(evidence)
        if source_context is not None:
            result["source_recipe_context"] = source_context
    else:
        result.update(
            after=None,
            physical_effect="unknown",
            cause="unknown",
            error=evidence.get("error"),
        )
        if evidence.get("status") == "evaluation_failed":
            result["failure_stage"] = failure_stage(evidence)
    return result


def judgment_view(judgment, evidence, cards=()):
    ids = judgment.get("supports", []) + judgment.get("counterexamples", [])
    # Keep recent support AND counterexamples in the default view. Full evidence
    # stays immutable and accessible by read_evidence; long runs must not expand
    # every historical measurement on every role invocation.
    shown = list(
        dict.fromkeys(
            judgment.get("supports", [])[-2:] + judgment.get("counterexamples", [])[-1:]
        )
    )
    result = {
        "id": judgment["id"],
        "version": judgment.get("version", 0),
        "source_card_ids": judgment.get("source_card_ids", []),
        "supports": judgment.get("supports", []),
        "counterexamples": judgment.get("counterexamples", []),
        "lineage_evidence_ids": list(judgment.get("lineage_evidence_hashes", {})),
        "verified_observations": [verified_observation(evidence[i]) for i in shown],
        "omitted_observation_ids": [i for i in ids if i not in shown],
        "evidence_lookup": "Use read_evidence(trial_id) for any omitted observation; omission does not discard or invalidate evidence.",
        "unverified_engineering_judgment": {
            k: judgment.get(k)
            for k in (
                "statement",
                "conditions",
                "intervention",
                "effects",
                "hypotheses",
                "unknowns",
                "strategy_update",
            )
            if judgment.get("origin") != "imported_observation"
            or k in {"hypotheses", "unknowns"}
        },
        "interpretation_status": "hypothesis_not_causal_proof",
        "intervention_keys": topic_keys(judgment, evidence),
        "evidence_reviews": judgment.get("evidence_reviews", []),
        "next_experiments": judgment.get("next_experiments", []),
    }
    reviewed = [r["trial_id"] for r in judgment.get("evidence_reviews", [])]
    if diagnostic_only(judgment, evidence):
        result.update(
            evidence_scope="diagnostic_only",
            physical_reuse_eligible=False,
            physical_applicability="unknown",
            diagnostic_suggestions=result["next_experiments"],
            next_experiments=[],
            reuse_warning="Failed measurement supports an execution/measurement diagnostic only. Model prose and suggestions are unverified; do not rank physical interventions from this judgment.",
        )
    result["reviewed_observations"] = [
        verified_observation(evidence[eid]) for eid in reviewed[-1:]
    ]

    local = [
        {
            "card_id": c["id"],
            "actual_rule_change": c["facts"].get("local_rule_change"),
            "recorded_intent": c["facts"].get("local_action"),
            "scope": "historical source only; never copy source assets or coordinates",
        }
        for c in cards
        if c["id"] in judgment.get("source_card_ids", [])
        and (c["facts"].get("local_rule_change") or c["facts"].get("local_action"))
    ]
    if local:
        result["source_local_interventions"] = local
    return result


def source_selection(bundle, case, recipe, metrics, policy, stage):
    if stage not in {"global", "local"}:
        raise ValueError("Unknown retrieval stage")
    target = dict(case["case"])
    target["layout_hashes"] = sorted(
        set(target.get("layout_hashes", []))
        | {
            r["sha256"]
            for k, r in case["contract"].get("input_refs", {}).items()
            if k in {"target", "source", "layout"}
        }
    )
    target.setdefault("metric_contract", "window-fixed-core-v1")
    settings = parent_settings(verify_ref(recipe).read_text())
    cards = [
        c
        for c in bundle.get("cards", [])
        if c["context"]["metric_contract"] in policy["metric_contracts"]
    ]
    # Shared selector supplies compatibility reasons; same-layer policy narrows the pool first.
    if policy["mode"] == "same_layer":
        cards = [
            c for c in cards if c["context"]["target_layer"] == target["target_layer"]
        ]
    return select_shared(
        cards,
        target,
        settings,
        metrics,
        stage,
        policy["limit"],
        ranking=policy.get("ranking", "parent_diverse"),
    )


def deduplicate_observations(views):
    """A trial shared by several judgments needs only one factual expansion."""
    delivered = set()
    result = []
    for view in views:
        if "verified_observations" not in view:
            result.append(view)
            continue
        observations, shared = [], []
        for observation in view["verified_observations"]:
            key = digest(observation)
            if key in delivered:
                shared.append(observation["id"])
            else:
                observations.append(observation)
                delivered.add(key)
        result.append(
            view
            | {
                "verified_observations": observations,
                "shared_observation_ids": shared,
                "shared_observation_lookup": "Shared observations appear in an earlier judgment in this context; read_evidence retrieves full trial details.",
            }
        )
    return result


def visible_context(store, evidence, selected):
    source_ids = {e["card"]["id"] for e in selected}
    active = store.visible()
    # Revisions derived from an eligible source stay with that source; unrelated target notes remain visible.
    visible = [
        j
        for j in active
        if not j.get("source_card_ids") or set(j["source_card_ids"]) <= source_ids
    ]
    recent_targets = {j["id"] for j in visible if not j.get("source_card_ids")}
    recent_targets = {
        j["id"]
        for j in sorted(
            [j for j in visible if j["id"] in recent_targets],
            key=lambda j: j.get("version", 0),
        )[-4:]
    }
    result = []
    for j in visible:
        if j.get("source_card_ids") or j["id"] in recent_targets:
            result.append(judgment_view(j, evidence, [e["card"] for e in selected]))
        else:
            brief = {
                "id": j["id"],
                "version": j.get("version", 0),
                "source_card_ids": [],
                "statement": j.get("statement", "")[:240],
                "on_demand": "Use read_judgment for this older active judgment.",
            }
            if diagnostic_only(j, evidence):
                brief.update(
                    evidence_scope="diagnostic_only",
                    physical_reuse_eligible=False,
                    physical_applicability="unknown",
                )
                brief["unverified_diagnostic_statement"] = brief.pop("statement")
            result.append(brief)
    by_card = {e["card"]["id"]: e for e in selected}
    for item in result:
        item["source_applicability"] = [
            {
                "card_id": c,
                "parent_match": by_card[c]["parent_match"],
                "applicability": by_card[c]["applicability"],
            }
            for c in item["source_card_ids"]
        ]
    return deduplicate_observations(result)
