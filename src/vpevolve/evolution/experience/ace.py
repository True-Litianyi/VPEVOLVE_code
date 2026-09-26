"""ACE prompt reuse through Pi; OPC feedback replaces answer-key supervision.

This is an explicit task adaptation, not the original ACE evaluation runner.
Source templates and license are pinned in SOURCE_MANIFEST.json.
"""

import json
from importlib.resources import files

from ..interaction import render_packet
from ..observation import evidence_summary, proposal_view
from .ace_prompts.curator import CURATOR_PROMPT_NO_GT
from .ace_prompts.reflector import REFLECTOR_PROMPT_NO_GT
from .revisions import intervention_keys


def failed_measurement_guidance(evidence):
    """Give both roles the same factual recording route after evaluation failure."""
    failed = [
        {
            "trial_id": e["id"],
            "status": e.get("status"),
            "reported_error": e.get("error"),
            "actual_intervention_keys": intervention_keys(e),
            "physical_effect": "unknown",
        }
        for e in evidence
        if e.get("status") == "evaluation_failed" or e.get("measurement_valid") is False
    ]
    if not failed:
        return ""
    return (
        "\nFailed-measurement recording contract: "
        + json.dumps(failed, ensure_ascii=False)
        + "\nDescribe the observed execution/measurement error, not a physical failure or a proven cause. "
        "Do not infer that Calibre failed, that PVB worsened, or that a parameter bound was established. "
        "A useful diagnostic judgment may use ADD with that trial in supports, counterexamples=[], "
        "and the listed actual_intervention_keys. State effects as measurement unavailable and physical "
        "response unknown; keep proposed explanations unverified. Retained local rules and guessed "
        "parameter names are not newly changed controls. Do not rewrite a prior physical judgment "
        "using this failed measurement as a counterexample. If no new judgment is useful, submit "
        "an empty operations list; the immutable failure evidence is still retained."
    )


def reflection_prompt(
    evidence, judgments, domain_guidance, *, compact=False, experiment_advice=True
):
    # Reuse ACE's evidence/playbook context while removing its assumption that
    # every prediction was wrong. Successful experiments need no invented cause.
    context = REFLECTOR_PROMPT_NO_GT.split("**Question:**", 1)[1].split(
        "**Answer in this exact JSON format:**", 1
    )[0]
    prompt = (
        "Review whether the experimental prediction was supported, contradicted, or unresolved. "
        "Compare actual measurements with the prediction. An accurate prediction requires no invented error. "
        "Retain useful strategies and propose changes only when the evidence warrants them. "
        "Return ACE reflection fields: reasoning (brief evidence assessment, <=80 words), "
        "error_identification (observed discrepancy, or none), root_cause_analysis "
        "(possible explanations explicitly unverified, or unknown), correct_approach "
        "(next justified experiment or keep the effective approach), key_insight "
        "(a scoped engineering judgment), and bullet_tags (id and helpful/harmful/neutral).\n"
        "**Question:**" + context
    ).format(
        "Choose an OPC recipe experiment within a frozen budget.",
        json.dumps(proposal_view(evidence), ensure_ascii=False),
        evidence["proposal"]["expected"],
        json.dumps(evidence_summary(evidence), ensure_ascii=False),
        render_packet(judgments)
        if compact
        else json.dumps(judgments, ensure_ascii=False),
    )
    if domain_guidance:
        prompt += (
            "\n"
            + files("vpevolve.evolution").joinpath("skills/engineering.md").read_text()
        )
        prompt += (
            "\nOPC guidance: compare fixed-focus response, new worst points, global constraints and side effects. "
            "Inspect trial evidence with tools if needed. Separate observed effects from hypotheses. "
            "A joint edit supports the combined effect only. An evaluation failure is not a valid physical counterexample; "
            "its physical effect and cause remain unknown. Explain which prior judgment should change and why."
        )
    prompt += (
        "\nReturn one complete concise JSON object, at most 350 words total. "
        "Give conclusions with evidence references, not an extended deliberation. "
        "No error is required: if the prediction matched, state that directly. "
        "Tag only judgments actually used; keep speculative explanations explicitly unverified."
    )
    if not experiment_advice:
        prompt = prompt.replace(
            "(next justified experiment or keep the effective approach)",
            "(retrospective assessment of the tested intervention)",
        )
        prompt += "\nRecord observations and revised judgments only; do not prescribe future experiments."
    return prompt + failed_measurement_guidance([evidence])


def curator_prompt(
    reflection,
    store,
    evidence,
    grounded,
    visible=None,
    domain_guidance=False,
    revision_policy="legacy",
    compact=False,
    scoped_revision=True,
    experiment_advice=True,
):
    visible = store.visible() if visible is None else visible
    # Retain ACE's curation guidance; replace its original textual ADD-only
    # output transport with our versioned tool contract, without conflicting
    # instructions telling the model to emit a plain JSON final answer.
    template = CURATOR_PROMPT_NO_GT.split("**Your Task:**", 1)[0]
    template = template.replace(
        "**CRITICAL: You MUST respond with valid JSON only. Do not use markdown formatting or code blocks.**",
        "**Required action: call update_experience with a versioned delta.**",
    ).replace(
        "- Format your response as a PURE JSON object with specific sections",
        "- Submit the revision through the update_experience tool",
    )
    prompt = template.format(
        current_step=len(evidence),
        total_samples=len(evidence),
        token_budget=4000,
        playbook_stats=json.dumps({"judgments": len(visible)}),
        recent_reflection=reflection,
        current_playbook=render_packet(visible)
        if compact
        else json.dumps(visible, ensure_ascii=False),
        question_context="OPC recipe optimization using real physical measurements.",
    )
    prompt += """\nTask adapter output contract (replaces the output format above):
Call update_experience exactly once with base_version and operations. An operation has
{type: ADD|UPDATE|MERGE|SPLIT, targets: [existing IDs], judgments: [new judgments]}.
ADD has no target and one judgment; UPDATE one target/one judgment;
MERGE multiple targets/one judgment; SPLIT one target/multiple judgments.
Each judgment has string fields statement, conditions, intervention, effects, hypotheses,
unknowns, plus supports and counterexamples containing trial IDs. Use an empty operations
list when no revision is justified. Do not fabricate evidence IDs.
"""
    if grounded:
        prompt += (
            "Keep measured effects separate from explanations. Bind each judgment to supporting trials or counterexamples. "
            "Record mismatched applicability as untested. Do not infer individual-parameter causes from joint changes. "
            "Revise previous judgments when warranted, rather than one log entry per trial."
            "A failed measurement is not a physical counterexample. It can support a diagnostic observation only; "
            "the physical effect and cause remain unknown. Cross-check the reflection against actual evidence."
        )
    if revision_policy == "scoped" and scoped_revision and experiment_advice:
        prompt += (
            "\nScoped revision contract: every new judgment needs intervention_keys (actual command names from cited edits, "
            "or local_displacement/local_feedback) and next_experiments (zero to two objects with action, expected_local, "
            "expected_global, falsification). UPDATE must retain the target's intervention_keys; a new control question "
            "requires ADD or explicit SPLIT/MERGE. Retain prior supports/counterexamples. To omit or reclassify one, supply "
            "operation.evidence_reviews=[{trial_id,reason}]; its old evidence remains available for review. "
            "Do not replace a multi-control success with a different single-control lesson. "
            "Turn a worthwhile uncertainty into a concrete next_experiment (e.g. a smaller dose or alternative scope), "
            "not just unknowns text. Empty next_experiments is correct if no justified test remains. "
            "Same control keys do not establish same geometry or causality; explicitly qualify conditions."
        )
    elif revision_policy == "scoped":
        prompt += (
            "\nEvery judgment needs intervention_keys naming actual changed controls in cited evidence. "
            "Use local_displacement/local_feedback for local changes."
        )
        if scoped_revision:
            prompt += (
                " UPDATE must retain the target's intervention_keys. Different questions require ADD, SPLIT or MERGE. "
                "Retain supports/counterexamples; omissions or reclassifications require "
                "operation.evidence_reviews=[{trial_id,reason}]. Qualify geometry and parent conditions."
            )
        if experiment_advice:
            prompt += (
                " Provide next_experiments: zero to two objects with action, expected_local, expected_global, "
                "falsification. State a justified concrete next experiment; use [] if none remains."
            )
        else:
            prompt += (
                " Record retrospective engineering judgments only. Do not submit strategy_update or "
                "next_experiments; the Actor designs its next experiment from observations and judgments."
            )
    prompt += (
        "\nbase_version="
        + str(store.data["version"])
        + "\nAvailable trial IDs="
        + json.dumps(list(evidence))
    )
    prompt += "\nRecent actual evidence=" + json.dumps(
        [evidence_summary(e) for e in list(evidence.values())[-2:]], ensure_ascii=False
    )
    prompt += failed_measurement_guidance(list(evidence.values())[-2:])
    if domain_guidance:
        prompt += (
            "\n"
            + files("vpevolve.evolution").joinpath("skills/engineering.md").read_text()
        )
    if compact:
        prompt += (
            "\nSubmit patch as a JSON OBJECT, never an escaped JSON string. "
            "Use concise engineering judgments: cite trial IDs and measured directions instead of rewriting the evidence table. "
            "Keep supports and counterexamples explicit and conditions precise. Explain only changed beliefs or a specific next experiment. "
            "No separate prose before update_experience is needed; put the justification in the judgment."
        )
    if not experiment_advice:
        prompt += "\nThis curation step updates descriptive judgments only, not future trial recommendations."
    return prompt
