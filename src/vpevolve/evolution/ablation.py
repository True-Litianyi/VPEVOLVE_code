"""Table 2 interventions on memory roles, leaving physics and Actor priors intact.

These controls remove explicit mechanisms, not the model's ability to reason about
space, applicability or future actions from shared raw feedback.
"""

from copy import deepcopy


def disabled(method, component):
    return method.get("memory_ablation", "none") == component


def without_advice(value):
    """Remove only the explicit recommendation channel, including nested views."""
    if isinstance(value, dict):
        return {
            k: without_advice(v)
            for k, v in value.items()
            if k not in {"next_experiments", "strategy_update", "pending_experiments"}
            or v is None
            or v == []
            or v == ""
        }
    if isinstance(value, list):
        return [without_advice(v) for v in value]
    return value


def memory_view(value, method):
    return without_advice(value) if disabled(method, "advice") else value


def curator_schema(tools, method):
    if not disabled(method, "advice"):
        return tools
    result = deepcopy(tools)
    tool = next(t for t in result if t["name"] == "update_experience")
    fields = tool["parameters"]["properties"]["patch"]["properties"]["operations"][
        "items"
    ]["properties"]["judgments"]["items"]
    for key in ("next_experiments", "strategy_update"):
        fields["properties"].pop(key, None)
    return result


def memory_patch(patch, method):
    if not disabled(method, "advice"):
        return patch
    result = deepcopy(patch)
    for op in result.get("operations", []):
        for judgment in op.get("judgments", []):
            if judgment.get("strategy_update") or judgment.get("next_experiments"):
                raise ValueError("Experiment advice is disabled for this ablation")
            judgment.pop("strategy_update", None)
            # The shared scoped validator still checks evidence/control identity.
            judgment["next_experiments"] = []
    return result
