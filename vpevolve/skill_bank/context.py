import json

from ..evaluator.kernels.common import digest
from ..evaluator.objective import ORDER
from ..vpe_harness.observation import evidence_summary
from .retrieval import experience_budget, rank_judgments
from .validation import diagnostic_only, failure_stage, topic_keys


def verified_observation(evidence):
    result = {
        k: evidence[k]
        for k in (
            "id",
            "context",
            "status",
            "before",
            "actual_diff",
            "executed_changes",
            "suggestion_use",
        )
        if k in evidence
    }
    summary = evidence_summary(evidence)
    if "executed_changes" in result:
        result["executed_changes"] = summary["executed_changes"]
    if "actual_diff" in result:
        result["actual_diff"] = summary["actual_diff"]
        result["actual_diff_truncated"] = summary.get("actual_diff_truncated", False)
    if (
        evidence.get("status") == "measured"
        and evidence.get("measurement_valid") is True
    ):
        result.update(
            after=evidence["after"],
            decision=evidence.get("decision"),
            spatial=summary["spatial"],
            attribution="observed_joint_intervention_only",
        )
        if "response_profile" in evidence:
            result["response_profile"] = evidence["response_profile"]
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


def judgment_view(judgment, evidence):
    ids = judgment.get("supports", []) + judgment.get("counterexamples", [])
    shown = list(
        dict.fromkeys(
            judgment.get("supports", [])[-2:] + judgment.get("counterexamples", [])[-1:]
        )
    )
    result = {
        "id": judgment["id"],
        "version": judgment.get("version", 0),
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
        },
        "interpretation_status": "hypothesis_not_causal_proof",
        "intervention_keys": topic_keys(judgment, evidence),
        "evidence_reviews": judgment.get("evidence_reviews", []),
        "next_experiments": judgment.get("next_experiments", []),
    }
    if "suggestion_parent_sha256" in judgment:
        result["suggestion_parent_sha256"] = judgment["suggestion_parent_sha256"]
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

    return result


def deduplicate_observations(views):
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


def brief_view(judgment, evidence):
    brief = {
        "id": judgment["id"],
        "version": judgment.get("version", 0),
        "statement": judgment.get("statement", "")[:240],
        "on_demand": "Use read_judgment for this active judgment.",
    }
    if diagnostic_only(judgment, evidence):
        brief.update(evidence_scope="diagnostic_only", physical_reuse_eligible=False)
        brief["unverified_diagnostic_statement"] = brief.pop("statement")
    return brief


def focused_view(view, brief):
    observations = []
    for item in view["verified_observations"]:
        if item.get("after") is None:
            continue
        spatial = item["spatial"]
        observations.append(
            {
                "id": item["id"],
                "max_before_nm": item["before"][ORDER[0]],
                "max_after_nm": item["after"][ORDER[0]],
                "decision": item["decision"],
                "first_tracked_gauge": spatial["fixed_focus_responses"][:1],
                "new_worst_gauge": spatial["new_hotspot_responses"][:1],
            }
        )
    if not observations:
        return brief
    judgment = view["unverified_engineering_judgment"]
    return {
        **brief,
        "intervention_keys": view["intervention_keys"],
        "unverified_guidance": {
            key: judgment[key] for key in ("conditions", "strategy_update")
        },
        "supports": view["supports"],
        "counterexamples": view["counterexamples"],
        "measured_examples": observations,
    }


def visible_context(
    judgments, evidence, *, case, recipe, current, stage, model, count_tokens
):
    if not judgments:
        return []
    budget = experience_budget(model)

    def fits(views):
        return count_tokens(json.dumps(views, ensure_ascii=False)) <= budget

    views = {j["id"]: judgment_view(j, evidence) for j in judgments}
    complete = deduplicate_observations(list(views.values()))
    if stage is None and fits(complete):
        return complete
    ranked = rank_judgments(judgments, evidence, case, recipe, current, stage)
    if stage is not None:
        complete = deduplicate_observations([views[j["id"]] for j in ranked])
        if fits(complete):
            return complete
    selected = [brief_view(j, evidence) for j in ranked]
    if not fits(selected):
        for brief in selected:
            brief.pop("on_demand")
            for field in ("statement", "unverified_diagnostic_statement"):
                if field in brief:
                    brief[field] = brief[field][:64]
        if not fits(selected):
            raise ValueError("Insufficient context for the Skill Bank index")
    for i, j in enumerate(ranked):
        candidate = selected.copy()
        view = views[j["id"]]
        candidate[i] = view
        if fits(deduplicate_observations(candidate)):
            selected = candidate
        elif not diagnostic_only(j, evidence):
            candidate[i] = focused_view(view, selected[i])
            if fits(deduplicate_observations(candidate)):
                selected = candidate
    return deduplicate_observations(selected)
