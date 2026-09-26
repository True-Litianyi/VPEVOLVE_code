"""Explicit method presets sharing the same tools and evaluator."""

from copy import deepcopy

METHODS = {
    "textual": {
        "domain_guidance": False,
        "memory_mode": "online",
        "memory_engine": "textual",
        "allow_local": True,
        "instruction": "Use the chronological textual summaries of previous attempts.",
    },
    "reasoningbank": {
        "domain_guidance": False,
        "memory_mode": "online",
        "memory_engine": "reasoningbank",
        "allow_local": True,
        "instruction": "Retrieve relevant lessons and pitfalls from previous attempts and apply them cautiously.",
    },
    "vpevolve": {
        "domain_guidance": True,
        "memory_mode": "online",
        "memory_engine": "evidence",
        "allow_local": True,
        "instruction": "Use engineering experience to diagnose and design the next experiment.",
    },
    "ace": {
        "domain_guidance": False,
        "memory_mode": "online",
        "memory_engine": "ace",
        "allow_local": True,
        "instruction": "Use the ACE playbook and reflect on successes and failures.",
    },
    "react": {
        "domain_guidance": False,
        "memory_mode": "none",
        "memory_engine": "none",
        "allow_local": True,
        "instruction": "Alternate reasoning, tool action and observation; use the current feedback.",
    },
    "raw": {
        "domain_guidance": False,
        "memory_mode": "none",
        "memory_engine": "none",
        "allow_local": True,
        "instruction": "Propose an intervention from the current task and measurements.",
    },
    "static": {
        "domain_guidance": True,
        "memory_mode": "frozen",
        "memory_engine": "none",
        "allow_local": True,
        "instruction": "Use the frozen engineering guidance and initial experience.",
    },
}


def method_config(name, overrides=None):
    if name not in METHODS:
        raise ValueError("Method not implemented: " + name)
    result = deepcopy(METHODS[name])
    result.update(
        revision_policy="legacy",
        decision_policy="direct",
        evolution_strategy="standard",
        memory_failure_policy="abort",
        interaction_mode="interactive",
        repair_guidance=False,
        measured_priority=False,
        conditional_planning=False,
    )
    unknown = set(overrides or {}) - set(result) - {"memory_ablation", "history_visibility"}
    if unknown:
        raise ValueError("Unknown method overrides: " + repr(unknown))
    result.update(overrides or {})
    if "history_visibility" in result and (
        result["history_visibility"] != "latest_only"
        or result["memory_mode"] != "frozen"
        or result.get("conditional_planning")
        or result.get("direction_guidance")
        or result.get("memory_ablation", "none") != "none"
    ):
        raise ValueError(
            "Latest-only visibility requires frozen experience without online planning"
        )
    if result.get("memory_ablation", "none") not in {
        "none",
        "reflection",
        "revision",
        "advice",
    }:
        raise ValueError("Unknown memory ablation")
    if result.get("memory_ablation", "none") != "none" and (
        name != "vpevolve"
        or result["memory_mode"] != "online"
        or result["revision_policy"] != "scoped"
        or result["evolution_strategy"] != "search_guided"
        or result["conditional_planning"]
        or result["measured_priority"]
    ):
        raise ValueError(
            "Memory ablations require the scoped search-guided main method"
        )
    if result["memory_mode"] not in {"none", "frozen", "online"} or result[
        "memory_engine"
    ] not in {"none", "ace", "evidence", "textual", "reasoningbank"}:
        raise ValueError("Invalid memory configuration")
    if result["revision_policy"] not in {"legacy", "scoped"} or result[
        "decision_policy"
    ] not in {"direct", "compare", "advisory"}:
        raise ValueError("Invalid experience or decision policy")
    if result["revision_policy"] == "scoped" and result["memory_engine"] != "evidence":
        raise ValueError("Scoped revisions require the evidence engine")
    if result["evolution_strategy"] not in {
        "standard",
        "response_guided",
        "search_guided",
    }:
        raise ValueError("Unknown evolution strategy")
    if result["memory_failure_policy"] not in {"abort", "retain"}:
        raise ValueError("Unknown memory failure policy")
    if result["interaction_mode"] not in {"interactive", "direct"}:
        raise ValueError("Unknown interaction mode")
    if type(result["repair_guidance"]) is not bool:
        raise ValueError("Repair guidance must be an explicit boolean")
    if type(result["measured_priority"]) is not bool:
        raise ValueError("Measured priority guidance must be an explicit boolean")
    if result["measured_priority"] and result["evolution_strategy"] != "search_guided":
        raise ValueError(
            "Measured priorities require shared search-guided role context"
        )
    if type(result["conditional_planning"]) is not bool:
        raise ValueError("Conditional planning must be an explicit boolean")
    if result["conditional_planning"] and (
        result["evolution_strategy"] != "search_guided"
        or result["revision_policy"] != "scoped"
    ):
        raise ValueError(
            "Conditional planning requires scoped, search-guided experience"
        )
    return result
