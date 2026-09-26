"""Explicit textual-memory and ReasoningBank-style task adaptations.

These are strategy adaptations, not reproductions of the original benchmark agents.
The initial retriever is lexical and deterministic; no hidden embedding service.
"""

import json
import re


def reflection_context(evidence, method):
    instruction = (
        "Summarize the attempt, measured outcome and relevant failures in concise text."
        if method == "textual"
        else "Extract a reusable problem-solving lesson from this attempt, including a failure pitfall and when it applies."
    )
    return instruction + "\n" + json.dumps(evidence, ensure_ascii=False)


def append_summary(store, evidence, reflection, method):
    # An interrupted replay of the same finished reflection must not duplicate a summary.
    if any(
        j.get("supports") == [evidence["id"]] and j.get("statement") == reflection
        for j in store.visible()
    ):
        return
    judgment = {
        "statement": reflection,
        "conditions": json.dumps(evidence["context"]),
        "intervention": evidence["proposal"]["diagnosis"],
        "effects": reflection,
        "hypotheses": "",
        "unknowns": "Model-authored summary; not a causal proof",
        "supports": [evidence["id"]],
        "counterexamples": [],
    }
    store.apply(
        {
            "base_version": store.data["version"],
            "operations": [{"type": "ADD", "targets": [], "judgments": [judgment]}],
        },
        {evidence["id"]: evidence},
        grounded=False,
    )


def retrieve(judgments, case, current, limit=3):
    query = set(
        re.findall(
            r"\w+",
            json.dumps(
                {"case": case, "hotspots": current.get("hotspots", [])[:3]}
            ).lower(),
        )
    )

    def score(judgment):
        terms = set(re.findall(r"\w+", judgment["statement"].lower()))
        return len(query & terms) / max(1, len(query | terms))

    return sorted(judgments, key=lambda j: (-score(j), j["id"]))[:limit]
