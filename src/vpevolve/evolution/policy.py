"""Build the decision context; never hard-code a global/local switch."""

from importlib.resources import files

from .strategy import strategy_guidance


def instructions(method):
    direct = method.get("interaction_mode") == "direct"
    common = (
        "You are optimizing an OPC recipe through measured experiments. Use available tools. "
        + (
            "Review the supplied current state and editable lines before proposing changes. Retrieve only missing facts through read tools. Read tool failures and repair proposals. "
            if direct
            else "Inspect state and editable lines before proposing changes. Read tool failures and repair proposals. "
        )
        + "For operations.target use the numeric string id from the current editable catalog, never a scope or command name. "
        "Keep analysis concise (about 150 words per decision); use tools to resolve a specific uncertainty rather than repeatedly restating all observations. "
        "Never invent measurements. Follow the frozen budget and constraints. "
        "After one attempted physical trial, including evaluation_failed, end this turn with a concise assessment; "
        "An evaluation failure consumes the trial slot and has unknown physical effect. "
        "reflection and memory updates occur before your next experiment. "
        "You may stop without a trial if no justified action remains."
    )
    if method["domain_guidance"]:
        common += (
            "\n"
            + files("vpevolve.evolution").joinpath("skills/engineering.md").read_text()
        )
    if method.get("decision_policy") == "compare":
        submit = "evaluate_proposal" if direct else "compile_candidate"
        common += (
            f"\nBefore {submit}, provide proposal.decision with 2-3 alternatives "
            "(id, action, expected_global, risk), selected_id and reason. Compare expected global benefit, "
            "quality headroom, unresolved directions and remaining budget; do not invent numerical gains. "
            "Inspect pending_experiments: if testing one, set selected_suggestion_id; explain deferrals with defer_reason. "
            "An alternative must describe the actual selected intervention, not merely justify a choice after the fact. "
            "Use query_trials(control) before revisiting a failed direction; distinguish different parents. "
            "Use search_facts for consecutive trials; do not skip infeasible trials when claiming consecutive feasibility. "
            "Local success alone does not establish useful global improvement. The single-worst gain ceiling assumes "
            "all other gauges unchanged; a pattern covering multiple edges can violate that assumption. "
            "A useful but infeasible trial can motivate a smaller dose or scope; this is a hypothesis, not an automatic action."
        )
    if method.get("decision_policy") == "advisory":
        common += (
            "\nUse search_board, current source contrasts and pending_experiments to choose the next action. "
            "Briefly compare a productive global continuation/repair with local scope when both are plausible. "
            "You may record proposal.decision, but a missing comparison or defer_reason does not block execution. "
            "Do not claim plateau when two_consecutive_feasible_global_low_gain is false. "
            "Even when true it describes only tested interventions, not global optimality. "
            "A useful first joint change should guide a follow-up, not trigger automatic local switching."
        )
    if method.get("measured_priority", False):
        from .priorities import priority_guidance

        common += "\n" + priority_guidance()
    if method.get("conditional_planning", False):
        from .experience.conditional import guidance

        common += "\n" + guidance()
    return (
        common
        + "\nMethod: "
        + method["instruction"]
        + strategy_guidance(method.get("evolution_strategy", "standard"), "actor")
    )
