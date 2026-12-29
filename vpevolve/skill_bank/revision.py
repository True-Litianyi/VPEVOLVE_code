"""Curation prompts adapted from ACE for OPC experiments."""

import json

from ..evaluator.kernels.common import once
from ..manual import process_manual
from ..runtimes.base import SessionCallLimit
from ..vpe_harness.observation import evidence_summary
from ..vpe_harness.search import planning_context, search_context
from .experiment_guidance import edit_context
from .reflection import FAILED_MEASUREMENT_LIMITS, failed_measurement_context
from .validation import intervention_keys, topic_keys

CURATOR_SYSTEM = (
    "You are the experience curator. Keep analysis under 150 words and submit "
    "the smallest justified revision directly. Avoid exhausting the output budget "
    "rephrasing the evidence. Call update_experience exactly once with a valid "
    "versioned patch, including an empty operations list if nothing is justified. "
    "A textual final answer does not update memory. Check the actual evidence "
    "before accepting the reflector's explanations. Do not turn a measurement "
    "failure into a verified physical cause or counterexample. A proposed but untried "
    "control belongs in next_experiments, never in intervention_keys. After the tool "
    "succeeds, finish briefly."
)


CURATION_CONTEXT = """Scoped experience revision

Update the Skill Bank using measured trial evidence and the recent reflection.
Check the actual edits before attributing an effect. Revise one coherent
intervention question at a time. Preserve useful judgments and their scope.
Submit only the changes warranted by this evidence through update_experience.

Recent reflection
{recent_reflection}

Current judgments
{current_playbook}
"""


def curator_prompt(reflection, bank_version, evidence, visible):
    recent = sorted(evidence.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))[
        -2:
    ]
    prompt = CURATION_CONTEXT.format(
        recent_reflection=reflection,
        current_playbook=json.dumps(visible, ensure_ascii=False),
    )
    prompt += """\nCall update_experience exactly once with base_version and operations. An operation has
{type: ADD|UPDATE|MERGE|SPLIT, targets: [existing IDs], judgments: [new judgments]}.
ADD has no target and one judgment; UPDATE one target/one judgment;
MERGE multiple targets/one judgment; SPLIT one target/multiple judgments.
Each judgment has string fields statement, conditions, intervention, effects, hypotheses,
unknowns, plus supports and counterexamples containing trial IDs. Use an empty operations
list when no revision is justified. Do not fabricate evidence IDs.
"""
    prompt += (
        "Keep measured effects separate from explanations. Bind each judgment to supporting trials or counterexamples. "
        "Record mismatched applicability as untested. Do not infer individual-parameter causes from joint changes. "
        "Check revision_context for prior questions on these controls. Include a concise strategy_update "
        "describing when to reuse the finding and what would change it. If a candidate improved EPE "
        "but violated a constraint, record support and counterevidence separately by response. "
        "A failed measurement is not a physical counterexample. It can support a diagnostic observation only; "
        "the physical effect and cause remain unknown. Cross-check the reflection against actual evidence."
    )
    prompt += (
        "\nScoped revision contract: every new judgment needs intervention_keys (actual command names from cited edits, "
        "or local_displacement/local_feedback) and next_experiments (zero to two objects with action, expected_local, "
        "expected_global, falsification). UPDATE must retain the target's intervention_keys; a new control question "
        "requires ADD or explicit SPLIT/MERGE. Retain prior supports/counterexamples. To omit or reclassify one, supply "
        "operation.evidence_reviews=[{trial_id,reason}]; its old evidence remains available for review. "
        "Do not replace a multi-control success with a different single-control lesson. "
        "Rank experiments by feasible improvement within search_trials_remaining. Use next_experiment_editor "
        "for concrete edits on this parent. Supply compatible local and global predictions and a measurable "
        "falsification condition. For a diagnostic probe state which subsequent actions it distinguishes. "
        "Leave next_experiments empty when there is no budget or no useful test. "
        "One cited trial must change all intervention_keys together. Use separate judgments for independent edits. "
        "Same control keys do not establish same geometry or causality; explicitly qualify conditions."
    )
    prompt += (
        "\nbase_version="
        + str(bank_version)
        + "\nAvailable trial IDs="
        + json.dumps(list(evidence))
    )
    prompt += "\nRecent actual evidence=" + json.dumps(
        [evidence_summary(e) for e in recent], ensure_ascii=False
    )
    failure = failed_measurement_context(recent)
    if failure:
        prompt += (
            f"{failure} "
            "A useful diagnostic judgment may use ADD with that trial in supports, counterexamples=[], "
            "and the listed actual_intervention_keys. "
            f"{FAILED_MEASUREMENT_LIMITS} "
            "Do not rewrite a prior physical judgment using this failed measurement as a counterexample. "
            "If no new judgment is useful, submit an empty operations list; the immutable failure evidence "
            "is still retained."
        )
    prompt += "\n" + process_manual()
    return prompt


def revision_context(evidence, judgments, registry):
    keys = intervention_keys(evidence)
    return {
        "latest_trial": evidence["id"],
        "actual_intervention_keys": keys,
        "existing_topics": [
            {
                "id": j["id"],
                "intervention_keys": topic_keys(j, registry),
                "supports": j.get("supports", []),
                "counterexamples": j.get("counterexamples", []),
                "same_control_set": set(topic_keys(j, registry)) == set(keys),
            }
            for j in judgments
            if not j.get("superseded")
        ][-12:],
    }


def revision_inputs(tools):
    evidence = tools.state["evidence"]
    value = {}
    if len(evidence) < tools.budget.data["limits"]["candidates"]:
        value["next_experiment_editor"] = edit_context(tools.state["recipe"])
    latest = max(evidence.values(), key=lambda e: int(e["id"].rsplit("-", 1)[-1]))
    exposed = [j for j in tools.bank.visible() if j["id"] in tools.exposed_judgments]
    value["revision_context"] = revision_context(latest, exposed, evidence)
    return value


def revise(tools, runtime, invocation):
    tools.phase = "curator"
    tools.memory_updated = (
        tools.bank.data["version"] > tools.state["curator_base_version"]
    )
    if not tools.memory_updated:
        prompt = (
            curator_prompt(
                tools.state["reflection"],
                tools.bank.data["version"],
                tools.state["evidence"],
                tools.visible_experience(),
            )
            + planning_context(tools)
            + search_context(tools, **revision_inputs(tools))
        )
        try:
            runtime.run(
                "curator",
                invocation,
                tools.role_prompt(prompt),
                CURATOR_SYSTEM,
                tools.available(),
                tools.dispatch,
                final_prompt=(
                    "Finish now. Call update_experience with only the supported judgments. "
                    "Drop any operation that failed validation. "
                    "If uncertain, use "
                    + json.dumps(
                        {
                            "patch": {
                                "base_version": tools.bank.data["version"],
                                "operations": [],
                            }
                        }
                    )
                    + ". No other tool or text."
                ),
            )
        except SessionCallLimit as exc:
            if any(
                e["status"] == "intent" for e in tools.budget.data["entries"].values()
            ):
                raise RuntimeError(
                    "Cannot retain memory with an unresolved operation"
                ) from exc
            failure = {
                "round": tools.state["round"],
                "error": str(exc),
                "retained_memory_version": tools.bank.data["version"],
                "status": "update_skipped_call_limit",
            }
            tools.state.setdefault("memory_update_failures", []).append(failure)
            once(
                tools.root / "memory" / f"skipped-{tools.state['round']:04d}.json",
                failure,
            )
            tools.state["pending_phase"] = None
            tools.save()
            return
    if not tools.memory_updated:
        raise ValueError("Curator did not submit a memory delta")
    tools.state["pending_phase"] = None
    tools.save()
