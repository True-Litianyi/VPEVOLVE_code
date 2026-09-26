"""Observation-only ablation: initial experience, current recipe, latest feedback.

The shared engine still stores complete audit evidence. This class changes model
visibility, not physics, acceptance, model settings or the autonomous policy.
"""

import json
from copy import deepcopy

from ..environment.kernels import recipe_compiler
from ..environment.kernels.common import digest, load, once, verify_ref
from .engine import EvolutionEngine
from .observation import evidence_summary

STATE_FIELDS = {
    "parent_sha256",
    "lines",
    "numeric_bounds",
    "current",
    "R0",
    "budget_used",
    "budget_limits",
    "experience",
    "local_rules",
    "case",
    "memory_version",
    "local_actions_enabled",
    "acceptance",
    "planning_horizon",
}
FEEDBACK_FIELDS = {
    "id",
    "status",
    "before",
    "after",
    "decision",
    "actual_diff",
    "executed_changes",
    "spatial",
    "error",
}


class InitialExperienceEngine(EvolutionEngine):
    def initialize(self):
        super().initialize()
        self.initial_experience()

    def initial_experience(self):
        path = self.root / "visibility/initial-experience.json"
        if not hasattr(self, "_initial_experience"):
            if path.exists():
                snapshot = load(path)
            else:
                if self.state["evidence"] or self.store.data["version"] != 0:
                    raise ValueError("Initial-only ablation must start from R0")
                snapshot = {}
                for stage in ("global", "local"):
                    views = super().experience(stage)
                    snapshot[stage] = deepcopy(views)
                snapshot["source_ids"] = sorted(self.exposed_sources)
                snapshot = json.loads(json.dumps(snapshot))
                once(path, snapshot)
            self._initial_experience = snapshot
        if self.store.data["version"] != 0:
            raise ValueError("Frozen initial experience changed")
        self.exposed_sources.update(self._initial_experience["source_ids"])
        return self._initial_experience

    def experience(self, stage="global", *, compact_repeat=False):
        views = deepcopy(self.initial_experience()[stage])
        self.exposed_judgments.update(j["id"] for j in views)
        return views

    def latest_feedback(self):
        if not self.state["evidence"]:
            return None
        evidence = max(
            self.state["evidence"].values(), key=lambda e: int(e["id"].split("-")[-1])
        )
        # Never expose the previous Actor's diagnosis, expectations or advice.
        return {
            k: v for k, v in evidence_summary(evidence).items() if k in FEEDBACK_FIELDS
        }

    def previously_evaluated(self, semantic_key):
        # A rejection based on an older trial would itself reveal hidden history.
        # Repeating an older recipe is allowed and consumes the ordinary budget.
        return semantic_key == recipe_compiler.semantic_recipe_key(
            verify_ref(self.state["recipe"]).read_text()
        )

    def pending_experiments(self):
        return []

    def search_context(self, *, revising=False):
        return ""

    def repair_context(self):
        return ""

    def priority_view(self):
        return {}

    def actor_tools(self):
        return [t for t in super().actor_tools() if t["name"] != "query_trials"]

    def dispatch(self, name, args):
        if self.phase != "actor":
            raise ValueError("Initial-only ablation has no experience-update roles")
        if name in {"query_trials", "update_experience"}:
            raise ValueError("Target history and experience updates are unavailable")
        if name == "read_judgment":
            views = self.initial_experience()
            match = next(
                (
                    j
                    for stage in ("global", "local")
                    for j in views[stage]
                    if j["id"] == args["judgment_id"]
                ),
                None,
            )
            if match is None:
                raise ValueError("Only initial judgments are available")
            return deepcopy(match)
        if name == "read_evidence" and not args["trial_id"].startswith("source:"):
            latest = self.latest_feedback()
            if (
                latest is None
                or args["trial_id"] != latest["id"]
                or args.get("section", "summary") != "summary"
            ):
                raise ValueError(
                    "Only the latest measured feedback summary is available"
                )
            return latest
        result = super().dispatch(name, args)
        if name == "inspect_state" and "unchanged_state" not in result:
            result = {k: v for k, v in result.items() if k in STATE_FIELDS}
            result["latest_feedback"] = self.latest_feedback()
            result["history_visibility"] = (
                "Initial experience is fixed. Only current recipe and latest measured feedback are visible; earlier target trials and Actor explanations are not available."
            )
            result = json.loads(json.dumps(result))
            once(
                self.root
                / "visibility"
                / ("observation-" + digest(result)[:16] + ".json"),
                result,
            )
        elif name == "run_trial":
            result = self.latest_feedback()
        return result
