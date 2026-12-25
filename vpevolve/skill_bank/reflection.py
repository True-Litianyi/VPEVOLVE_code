"""Reflection prompts adapted from ACE for OPC experiments."""

import json

from ..manual import process_manual
from ..runtimes.base import SessionCallLimit
from ..vpe_harness.observation import evidence_summary, proposal_view
from ..vpe_harness.search import planning_context, search_context
from .validation import intervention_keys

REFLECTOR_SYSTEM = (
    "Analyze the real experiment. Return the reflection directly when the supplied "
    "observations suffice. Use read-only tools only for a specific missing fact. "
    "Do not run new experiments."
)


REFLECTION_FIELDS = (
    "reasoning",
    "error_identification",
    "root_cause_analysis",
    "correct_approach",
    "key_insight",
    "bullet_tags",
)
FINAL_REFLECTION = (
    "The evidence review is complete. No more tools are available. "
    "Use only the observations above. Return the requested reflection now as "
    "one JSON object with the six fields " + ", ".join(REFLECTION_FIELDS) + ". "
    "Mark missing evidence unknown. No markdown. Limit the entire object to "
    "220 words, including at most 55 words for the evidence assessment. "
    "State the measured parent and candidate maximum EPE if available and whether "
    "the candidate was retained."
)


def _reflection_fields(raw):
    decoder = json.JSONDecoder()
    result = {}
    rest = raw[1:].lstrip()
    while rest:
        if any(rest.startswith(field + '"') for field in REFLECTION_FIELDS):
            rest = '"' + rest
        name, pos = decoder.raw_decode(rest)
        rest = rest[pos:].lstrip()
        if not isinstance(name, str) or not rest.startswith(":") or name in result:
            raise ValueError("Invalid reflection field")
        if name == "patch" and len(result) == len(REFLECTION_FIELDS):
            return result
        rest = rest[1:].lstrip()
        value, pos = decoder.raw_decode(rest)
        if name in REFLECTION_FIELDS:
            result[name] = value
        rest = rest[pos:].lstrip()
        if rest.startswith("}"):
            return result
        if not rest.startswith(","):
            break
        rest = rest[1:].lstrip()
    raise ValueError("Unterminated reflection object")


def checked_reflection(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("Missing reflection object")
    result = _reflection_fields(text[start:])
    if not all(k in result for k in REFLECTION_FIELDS):
        raise ValueError("Incomplete reflection fields")
    if not all(isinstance(result[k], str) for k in REFLECTION_FIELDS[:-1]):
        raise ValueError("Expected text reflection fields")
    if not isinstance(result["bullet_tags"], (list, str, dict)):
        raise ValueError("Invalid reflection tags")
    if not any(result[k] for k in REFLECTION_FIELDS[:-1]):
        raise ValueError("Empty reflection")
    return json.dumps(result, ensure_ascii=False)


REFLECTION_CONTEXT = """
{}

**Submitted proposal:**
{}

**Expected response:**
{}

**Environment Feedback:**
{}

**Available judgments (see the proposal for citations):**
{}

"""


def failed_measurement_guidance(evidence):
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


def reflection_prompt(evidence, judgments):
    prompt = (
        "Review whether the experimental prediction was supported, contradicted, or unresolved. "
        "Compare actual measurements with the prediction. An accurate prediction requires no invented error. "
        "Retain useful strategies and propose changes only when the evidence warrants them. "
        "Return ACE reflection fields: reasoning (brief evidence assessment, <=80 words), "
        "error_identification (observed discrepancy, or none), root_cause_analysis "
        "(possible explanations explicitly unverified, or unknown), correct_approach "
        "(next justified experiment or keep the effective approach), key_insight "
        "(a scoped engineering judgment), and bullet_tags (id and helpful/harmful/neutral).\n"
        "**Question:**" + REFLECTION_CONTEXT
    ).format(
        "Choose an OPC recipe experiment within a frozen budget.",
        json.dumps(proposal_view(evidence), ensure_ascii=False),
        evidence["proposal"]["expected"],
        json.dumps(evidence_summary(evidence), ensure_ascii=False),
        json.dumps(judgments, ensure_ascii=False),
    )
    prompt += "\n" + process_manual()
    prompt += (
        "\nDomain response reflection: compare the original gauge, newly limiting gauges and whole-window effects. "
        "Separate requested mask motion, measured motion and printed EPE. Compare local, Max, "
        "Mean and PVB responses with expectations even for a rejected recipe. Distinguish observed "
        "effects from hypotheses. Read trial evidence with tools only for a missing fact. "
        "A joint edit supports the combined effect only. An evaluation failure is not a valid physical counterexample; "
        "its physical effect and cause remain unknown. Explain what the evidence changes about prior judgments and the next test, if anything."
    )
    prompt += (
        "\nReturn one complete concise JSON object, at most 350 words total. "
        "Give conclusions with evidence references, not an extended deliberation. "
        "No error is required: if the prediction matched, state that directly. "
        "Tag only judgments actually used; keep speculative explanations explicitly unverified."
    )
    return prompt + failed_measurement_guidance([evidence])


def reflect(tools, runtime, invocation):
    evidence = tools.state["evidence"][f"trial-{tools.state['round']}"]
    tools.phase = "reflector"
    prompt = (
        reflection_prompt(evidence, tools.visible_experience())
        + planning_context(tools)
        + search_context(tools)
    )
    try:
        text = runtime.run(
            "reflector",
            invocation,
            tools.role_prompt(prompt),
            REFLECTOR_SYSTEM,
            tools.available(),
            tools.dispatch,
            final_prompt=FINAL_REFLECTION,
        )
    except SessionCallLimit:
        text = ""
    try:
        reflection = checked_reflection(text)
    except ValueError as exc:
        failure = {"trial_id": evidence["id"], "error": str(exc)}
        tools.state.setdefault("reflection_failures", []).append(failure)
        reflection = (
            "No validated reflection for " + evidence["id"] + ". "
            "Use only actual trial evidence. Leave the bank unchanged if uncertain."
        )
    tools.state["reflection"] = reflection
    tools.state["curator_base_version"] = tools.bank.data["version"]
    tools.state["pending_phase"] = "curator"
    tools.save()
