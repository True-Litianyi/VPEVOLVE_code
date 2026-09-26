"""Measured response decomposition and role-specific evolving strategy guidance."""

from importlib.resources import files

from ..environment.objective import HARD, ORDER


def planning_horizon(counts, limits, terminal_repeat):
    """Budget available for search after reserving the required endpoint repeat."""
    slots = max(0, limits["candidates"] - counts.get("candidates", 0))
    opc = max(0, limits["opc_calls"] - counts.get("opc_calls", 0))
    reserve = int(bool(terminal_repeat))
    return {
        "candidate_slots_remaining": slots,
        "opc_calls_remaining": opc,
        "endpoint_repeat_reserve": reserve,
        "search_trials_remaining": min(slots, max(0, opc - reserve)),
    }


def response_profile(evidence, r0, quality_ratio):
    if evidence.get("measurement_valid") is not True:
        return {"measurement": "unknown", "objective_response": "unknown"}
    before, after = evidence["before"], evidence["after"]
    gain = before[ORDER[0]] - after[ORDER[0]]
    margins = {}
    for key in ORDER[2:]:
        cap = r0[key] * quality_ratio
        margins[key] = {
            "value": after[key],
            "cap": cap,
            "headroom": cap - after[key],
            "excess_fraction": max(0, after[key] / cap - 1) if cap else None,
        }
    return {
        "measurement": "valid",
        "objective_response": "improved"
        if gain > 0
        else "worsened"
        if gain < 0
        else "unchanged",
        "max_gain_nm": gain,
        "metric_gains": {key: before[key] - after[key] for key in ORDER},
        "quality": margins,
        "hard_violations": {key: after[key] for key in HARD},
        "feasible": evidence["decision"]["assessment"]["feasible"],
        "retained": evidence["decision"]["retained"],
        "interpretation": "Observed intervention response at this parent and scope; objective benefit and feasibility are separate. No single-control causal attribution for a joint edit.",
    }


def strategy_guidance(mode, role, *, memory_ablation="none"):
    if mode not in {"response_guided", "search_guided"}:
        return ""
    task = {
        "actor": "Use applicable strategy_update entries to improve your candidate generation. Compare exploitation, repair and exploration when relevant; select one experiment using the remaining budget.",
        "reflector": "Assess objective, constraints and spatial effects separately. Explain how this result changes the next experiment strategy, including useful responses in rejected candidates.",
        "curator": "Write a concise strategy_update on each revised judgment: what to do next under which measured conditions, and what would make you change that strategy. Revise it after new results. State support/counterexamples by response dimension in effects; do not equate a quality violation with no objective benefit. Rank concrete next_experiments by useful feasible improvement within search_trials_remaining. For an information-seeking test explain which different subsequent actions its outcomes would trigger; check expected_local, expected_global and falsification are mutually consistent. When no search budget remains, record future strategy without implying another test will run.",
    }[role]
    guide = (
        files("vpevolve.evolution")
        .joinpath(
            "skills/search.md" if mode == "search_guided" else "skills/evolution.md"
        )
        .read_text()
    )
    if role != "actor" and memory_ablation == "advice":
        # Remove the explicit recommendation contract, not the other modules'
        # parameter semantics, measured-response guidance or initial knowledge.
        guide = guide.replace(
            "Put a concrete conditional\nnext step in strategy_update and next_experiments; do not merely paraphrase metrics.\n",
            "",
        )
        if role == "reflector":
            guide = guide.replace(
                "State the next recipe controls/scope to change and why\nthat differs from the previous proposal. ",
                "",
            )
            task = "Assess objective, constraints and spatial effects separately, including useful responses in rejected candidates. Record retrospective judgments; do not prescribe future experiments."
        else:
            task = "State support/counterexamples by response dimension in effects; do not equate a quality violation with no objective benefit. Record conditions, observations and unverified explanations. Do not produce strategy_update or next_experiments."
    if role == "curator" and memory_ablation == "revision":
        guide = guide.replace(
            "Use revision_context to find the same\nintervention topic; a different follow-up should not overwrite the successful\nbundle. Prefer one ADD or one UPDATE instead of a complex SPLIT when independent\nquestions suffice. Keep source scope and counterexamples. ",
            "",
        )
    return "\n" + guide + "\nRole task: " + task
