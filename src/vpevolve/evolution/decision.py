"""Measured search state and explicit experiment comparison; never chooses an action."""

from ..environment.kernels.common import digest
from ..environment.objective import ORDER
from .experience.revisions import diagnostic_only, intervention_keys


def search_facts(evidence, current):
    rows = []
    # State JSON sorts object keys; trial-10 must follow trial-9 after resume.
    ordered = sorted(evidence.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))
    for e in ordered:
        keys = intervention_keys(e)
        valid = e.get("measurement_valid") is True
        rows.append(
            {
                "trial_id": e["id"],
                "parent_sha256": e["parent_recipe"]["sha256"],
                "intervention_keys": keys,
                "measurement_valid": valid,
                "feasible": e["decision"].get("assessment", {}).get("feasible", False),
                "retained": e["decision"]["retained"],
                "max_gain_nm": e["before"][ORDER[0]] - e["after"][ORDER[0]]
                if valid
                else None,
                "retained_max_gain_nm": e["before"][ORDER[0]] - e["after"][ORDER[0]]
                if e["decision"]["retained"]
                else 0,
            }
        )
    consecutive = []
    for row in reversed(rows):
        if (
            not row["measurement_valid"]
            or not row["feasible"]
            or not row["intervention_keys"]
            or any(k.startswith("local_") for k in row["intervention_keys"])
        ):
            break
        consecutive.insert(0, row)
        if len(consecutive) == 2:
            break
    hotspots = current.get("hotspots", [])
    return {
        "recent_responses": [
            {"trial_id": e["id"], "response": e["response_profile"]}
            for e in ordered[-3:]
            if "response_profile" in e
        ],
        "trial_history": rows[-12:],
        "older_trial_ids": [r["trial_id"] for r in rows[:-12]],
        "last_consecutive_feasible_global_trials": [r["trial_id"] for r in consecutive],
        "retained_gain_in_these_trials_nm": sum(
            r["retained_max_gain_nm"] for r in consecutive
        ),
        "single_worst_only_gain_ceiling_nm": max(
            0, hotspots[0]["magnitude_epe_nm"] - hotspots[1]["magnitude_epe_nm"]
        )
        if len(hotspots) >= 2
        else None,
        "ceiling_assumption": "Only the worst listed gauge improves; every other gauge stays unchanged. Not a prediction for a pattern matching multiple edges.",
        "interpretation": "A failed direction is not an exhausted control family. Consecutive trial facts do not prove global optimality. Read evidence before transferring across parents.",
    }


def pending_experiments(
    judgments, evidence, current_parent, *, include_superseded=True
):
    used = {
        e["proposal"].get("decision", {}).get("selected_suggestion_id")
        for e in evidence.values()
    }
    options = {}
    # Historical compare runs retain old advice. New advisory runs use active
    # judgments; superseded versions remain in the immutable audit history.
    for j in sorted(judgments, key=lambda x: x.get("version", 0), reverse=True):
        if j.get("origin") != "measured_reflection":
            continue
        if not include_superseded and j.get("superseded"):
            continue
        if diagnostic_only(j, evidence):
            # Keep the raw diagnostic and its suggested tests in memory, but do
            # not rank it as evidence-backed physical intervention advice.
            continue
        for option in j.get("next_experiments", []):
            sid = "suggestion-" + digest(option)[:16]
            if sid in used or sid in options:
                continue
            refs = [
                eid
                for eid in j.get("supports", []) + j.get("counterexamples", [])
                if eid in evidence
            ]
            options[sid] = option | {
                "suggestion_id": sid,
                "judgment_id": j["id"],
                "evidence_ids": refs,
                "current_parent_sha256": current_parent,
                "reuse_warning": "Unverified suggestion; recheck current parent, scope and budget. Superseded advice is not an active verified claim.",
            }
    return list(options.values())


def validate_comparison(proposal, options):
    decision = proposal.get("decision", {})
    alternatives = decision.get("alternatives", [])
    if not 2 <= len(alternatives) <= 3:
        raise ValueError(
            "Compare two or three alternatives before compiling; no extra physical calls are required"
        )
    ids = [a.get("id") for a in alternatives]
    if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("Alternative IDs must be distinct")
    for a in alternatives:
        for key in ("action", "expected_global", "risk"):
            if not isinstance(a.get(key), str) or not a[key].strip():
                raise ValueError("Alternative needs action, expected_global and risk")
    if decision.get("selected_id") not in ids or not decision.get("reason"):
        raise ValueError(
            "Choose an alternative and explain the budget/evidence tradeoff"
        )
    pending = {o["suggestion_id"] for o in options}
    selected = decision.get("selected_suggestion_id")
    if selected and selected not in pending:
        raise ValueError("Unknown or already attempted suggestion")
    if pending - {selected} and not decision.get("defer_reason"):
        raise ValueError(
            "Explain why other pending verification suggestions are deferred"
        )
