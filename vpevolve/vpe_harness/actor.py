from ..manual import process_manual
from .search import planning_context


def instructions():
    return (
        "You are the Actor optimizing an OPC recipe through measured experiments. "
        "Call inspect_state with {}. Read the current recipe, editable lines, geometry, "
        "quality limits and remaining physical budget. Use the process manual as an "
        "engineering prior. On an empty Skill Bank, reason from the current layout and measurements.\n"
        + process_manual()
        + "\nChoose one experiment. Use search_board to check the measured command contrasts. "
        "Compare the alternatives within the remaining trial budget. "
        "Include the expected local and global response and what "
        "would contradict your diagnosis. Keep analysis concise (about 150 words per decision).\n"
        "When experience is available, check the layer, parent controls, fixed gauges, "
        "measured responses and counterexamples. Use query_experience, read_judgment or "
        "read_evidence for missing details. Consider applicable strategy_update entries and "
        "pending_experiments. You may follow, adapt or reject a suggestion. In experience_ids, "
        "cite only visible judgment IDs you used. Trial IDs refer to separate evidence. "
        "If following a suggestion, supply its "
        "selected_suggestion_id in decision. Recheck the edit against the retained parent.\n"
        "Use the exact numeric string line id from the current catalog for operations.target. "
        "Compile a candidate, repair tool errors, then call run_trial with its returned ID. "
        "Never invent measurements. Use only this task's patterns and coordinates. "
        "After one physical attempt, finish briefly. An evaluation failure consumes the "
        "trial slot and has unknown physical effect. Reflection and revision follow the trial."
    )


def act(tools, runtime, invocation):
    tools.phase = "actor"
    tools.trial_this_turn = (
        len(tools.state["evidence"]) > tools.state["before_trial_count"]
    )
    retries = tools.state.get("actor_no_trial_attempts", 0)
    if retries:
        tools.reset_delivery_cache()
    actor_invocation = invocation + (f"-retry-{retries:02d}" if retries else "")
    required = tools.protocol.get("require_full_candidate_budget", False)
    prompt = (
        "Inspect the current task and choose the next justified experiment."
        + planning_context(tools)
        + (
            " This protocol requires every remaining physical candidate. Submit and run one new legal candidate; R0 and endpoint repeat do not count as candidates. A textual final answer does not complete this round."
            if required
            else ""
        )
    )
    runtime.run(
        "actor",
        actor_invocation,
        tools.role_prompt(prompt),
        instructions(),
        tools.available(),
        tools.dispatch,
    )
    if len(tools.state["evidence"]) == tools.state["before_trial_count"]:
        if required:
            tools.state["actor_no_trial_attempts"] = retries + 1
            tools.save()
            if retries >= 2:
                raise RuntimeError(
                    "Actor ended three sessions without the required physical candidate"
                )
            return "retry"
        tools.state.pop("pending_phase", None)
        tools.state["stopped_by_agent"] = True
        tools.save()
        return "stop"
    tools.state.pop("actor_no_trial_attempts", None)
    tools.state["pending_phase"] = "reflector"
    tools.save()
    return "advance"
