"""Versioned engineering judgments. Raw evidence is never model-writable."""

import copy
from pathlib import Path

from ...environment.kernels.common import digest, load, once, write
from .revisions import diagnostic_only, failure_stage, validate_revision


class ExperienceStore:
    def __init__(self, root, initial=()):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "current.json"
        self.data = (
            load(self.path)
            if self.path.exists()
            else {"version": 0, "judgments": list(initial)}
        )
        once(self.root / "initial.json", list(initial))
        if not self.path.exists():
            write(self.path, self.data)

    def visible(self):
        return [
            copy.deepcopy(j) for j in self.data["judgments"] if not j.get("superseded")
        ]

    def apply(
        self,
        patch,
        evidence,
        *,
        grounded=True,
        revision_policy="legacy",
        scoped_revision=True,
        experiment_advice=True,
    ):
        if revision_policy not in {"legacy", "scoped"}:
            raise ValueError("Unknown revision policy")
        if patch.get("base_version") != self.data["version"]:
            raise ValueError("Stale memory version")
        if (
            not isinstance(patch.get("operations"), list)
            or len(patch["operations"]) > 8
        ):
            raise ValueError("Invalid memory delta")
        state = copy.deepcopy(self.data)
        existing = {j["id"]: j for j in state["judgments"]}
        source_ancestry = {}
        for judgment in existing.values():
            for eid in judgment.get("supports", []) + judgment.get(
                "counterexamples", []
            ):
                source_ancestry.setdefault(eid, set()).update(
                    judgment.get("source_card_ids", [])
                )
        for operation in patch["operations"]:
            kind, targets, judgments = (
                operation["type"],
                operation.get("targets", []),
                operation["judgments"],
            )
            valid = (
                (kind == "ADD" and not targets and len(judgments) == 1)
                or (kind == "UPDATE" and len(targets) == 1 and len(judgments) == 1)
                or (kind == "MERGE" and len(targets) >= 2 and len(judgments) == 1)
                or (kind == "SPLIT" and len(targets) == 1 and len(judgments) >= 2)
            )
            if not valid or len(set(targets)) != len(targets):
                raise ValueError("Invalid revision operation")
            if any(t not in existing or existing[t].get("superseded") for t in targets):
                raise ValueError("Unknown or superseded judgment")
            reviews = (
                validate_revision(
                    operation,
                    [existing[t] for t in targets],
                    evidence,
                    enforce_scope=scoped_revision,
                )
                if revision_policy == "scoped"
                else []
            )
            lineage = {}
            source_cards = set()
            for target in targets:
                previous = existing[target]
                lineage.update(previous.get("lineage_evidence_hashes", {}))
                lineage.update(previous.get("evidence_hashes", {}))
                source_cards.update(previous.get("source_card_ids", []))
            if any(
                t not in evidence or digest(evidence[t]) != h
                for t, h in lineage.items()
            ):
                raise ValueError("Prior evidence changed during revision")
            for raw in judgments:
                if (
                    raw.get("causal_verified")
                    or raw.get("verification_status") == "causal"
                ):
                    raise ValueError("Model text cannot certify causality")
                for key in (
                    "statement",
                    "conditions",
                    "intervention",
                    "effects",
                    "hypotheses",
                    "unknowns",
                ):
                    if not isinstance(raw.get(key), str):
                        raise TypeError("Missing judgment field: " + key)
                supports, counters = (
                    raw.get("supports", []),
                    raw.get("counterexamples", []),
                )
                if not isinstance(supports, list) or not isinstance(counters, list):
                    raise TypeError("Evidence IDs must be lists")
                if set(supports) & set(counters):
                    raise ValueError("Conflicting evidence tags")
                if grounded and not supports and not counters:
                    raise ValueError("Evidence required")
                if any(t not in evidence for t in supports + counters):
                    raise ValueError("Unknown trial evidence")
                if any(
                    evidence[t].get("status") != "measured"
                    or evidence[t].get("measurement_valid") is not True
                    for t in counters
                ):
                    raise ValueError(
                        "Failed evaluation cannot be a physical counterexample"
                    )
                judgment = {
                    k: raw[k]
                    for k in (
                        "statement",
                        "conditions",
                        "intervention",
                        "effects",
                        "hypotheses",
                        "unknowns",
                    )
                }
                judgment.update(
                    source_card_ids=sorted(
                        source_cards
                        | set().union(
                            *(
                                source_ancestry.get(t, set())
                                for t in supports + counters
                            )
                        )
                    ),
                    lineage_evidence_hashes=lineage,
                    supports=supports,
                    counterexamples=counters,
                    replaces=targets,
                    version=state["version"] + 1,
                    origin="measured_reflection",
                    interpretation_status="model_interpretation_not_causal_proof",
                    observed_contexts=[
                        evidence[t]["context"] for t in supports + counters
                    ],
                    evidence_hashes={
                        t: digest(evidence[t]) for t in supports + counters
                    },
                    evidence_statuses={
                        t: evidence[t].get("status", "unspecified")
                        for t in supports + counters
                    },
                )
                if experiment_advice and "strategy_update" in raw:
                    if not isinstance(raw["strategy_update"], str):
                        raise TypeError("strategy_update must be text")
                    judgment["strategy_update"] = raw["strategy_update"]
                if revision_policy == "scoped":
                    judgment.update(
                        intervention_keys=sorted(raw["intervention_keys"]),
                        next_experiments=copy.deepcopy(raw["next_experiments"]),
                        evidence_reviews=reviews,
                    )
                    if not experiment_advice:
                        judgment.pop("next_experiments")
                if diagnostic_only(raw, evidence):
                    judgment.update(
                        evidence_scope="diagnostic_only",
                        physical_reuse_eligible=False,
                        physical_applicability="unknown",
                        physical_effect="unknown",
                        failure_observations={
                            eid: failure_stage(evidence[eid])
                            for eid in supports + counters
                        },
                    )
                judgment["id"] = "judgment-" + digest(judgment)[:16]
                if judgment["id"] in existing:
                    raise ValueError("Duplicate judgment")
                state["judgments"].append(judgment)
                existing[judgment["id"]] = judgment
            for target in targets:
                existing[target]["superseded"] = True
        state["version"] += 1
        once(
            self.root / f"revision-{state['version']:04d}.json",
            {"patch": patch, "state": state},
        )
        write(self.path, state)
        self.data = state
        return {"version": state["version"], "active_judgments": len(self.visible())}
