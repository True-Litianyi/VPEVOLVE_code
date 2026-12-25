from ..evaluator.kernels.common import verify_ref
from ..evaluator.objective import ORDER
from ..vpe_harness.actions import editable, rule_id
from .validation import diagnostic_only, topic_keys


def experience_budget(model):
    compaction = model.get("compaction", {})
    reserve = model["max_tokens"] + model.get("context_margin", 512)
    if compaction.get("enabled"):
        reserve = max(reserve, compaction["reserveTokens"])
    return max(0, model["context_window"] - reserve) // 2


def _settings(recipe):
    values = editable(verify_ref(recipe).read_text())
    settings = {}
    for row in values["lines"]:
        settings.setdefault(row["command"], []).append((row["scope"], row["line"]))
    settings["local_displacement"] = [
        (rule_id(r), r["delta_nm"]) for r in values["local_rules"]
    ]
    return settings


def _response_similarity(current, trial):
    maximum = current["metrics"][ORDER[0]]
    spatial = trial.get("spatial", {})
    old = spatial.get("fixed_focus_responses", [])
    new = spatial.get("new_hotspots", [])
    gauges = {h["gauge_id"] for h in current.get("hotspots", [])[:10]}
    matches = gauges & {h["gauge_id"] for h in old + new}
    values = [m[ORDER[0]] for m in (trial["before"], trial.get("after")) if m]
    closeness = max(1 - abs(maximum - v) / max(maximum, v, 1e-9) for v in values)
    return (closeness + len(matches) / max(1, len(gauges))) / 2


def rank_judgments(judgments, evidence, case, recipe, current, stage):
    settings = {}

    def controls(ref):
        if ref["sha256"] not in settings:
            settings[ref["sha256"]] = _settings(ref)
        return settings[ref["sha256"]]

    def recipe_match(ref, keys):
        if ref["sha256"] == recipe["sha256"]:
            return 1.0
        active, old = controls(recipe), controls(ref)
        shared = sum(k in active and active[k] == old.get(k) for k in keys)
        return shared / max(len(keys), 1)

    def rank(j):
        keys = topic_keys(j, evidence)
        scope_match = stage is None or any(
            k.startswith("local_") == (stage == "local") for k in keys
        )
        scores = []
        for eid in j["supports"] + j["counterexamples"]:
            trial = evidence[eid]
            origin = trial["context"]["case"]
            same_layer = origin["target_layer"] == case["target_layer"]
            same_family = origin.get("pattern_family") == case.get("pattern_family")
            similarity = recipe_match(trial["parent_recipe"], keys)
            if trial.get("measurement_valid"):
                similarity = max(similarity, recipe_match(trial["child_recipe"], keys))
                similarity += _response_similarity(current, trial)
            scores.append((same_layer, same_family, similarity))
        layer, family, score = max(scores)
        return (
            not diagnostic_only(j, evidence),
            layer,
            scope_match,
            family,
            score,
            bool(j["supports"] and j["counterexamples"]),
            j.get("version", 0),
        )

    return sorted(judgments, key=rank, reverse=True)
