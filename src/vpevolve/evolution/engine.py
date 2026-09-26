"""Domain evolution coordinator, running all model roles through Pi."""

import difflib
import json
from pathlib import Path

from ..environment import physical
from ..environment.kernels import recipe_compiler as compiler
from ..environment.kernels.common import (
    digest,
    load,
    once,
    reference,
    verify_ref,
    write,
)
from ..environment.measurement import geometry_repeat
from ..environment.motion import audit as audit_motion
from ..environment.objective import ORDER, assess, decide
from .ablation import curator_schema, disabled, memory_patch, memory_view
from .actions import (
    changes_view,
    compile_candidate,
    executed_changes,
    resolve_local_actions,
    rule_view,
)
from .decision import pending_experiments, search_facts, validate_comparison
from .experience.ace import curator_prompt, reflection_prompt
from .experience.context import judgment_view, source_selection, visible_context
from .experience.store import ExperienceStore
from .observation import (
    compact_hotspot,
    evidence_summary,
    observe,
    proposal_view,
    spatial_response,
)
from .policy import instructions
from .strategy import planning_horizon, response_profile, strategy_guidance


def object_schema(properties=None, required=None):
    return {
        "type": "object",
        "properties": properties or {},
        "required": required or [],
        "additionalProperties": False,
    }


def tool(name, description, properties=None, required=None):
    return {
        "name": name,
        "description": description,
        "parameters": object_schema(properties, required),
    }


STRING = {"type": "string"}
NEXT_EXPERIMENT = object_schema(
    {
        k: STRING
        for k in ("action", "expected_local", "expected_global", "falsification")
    },
    ["action", "expected_local", "expected_global", "falsification"],
)
DECISION = object_schema(
    {
        "alternatives": {
            "type": "array",
            "minItems": 2,
            "maxItems": 3,
            "items": object_schema(
                {k: STRING for k in ("id", "action", "expected_global", "risk")},
                ["id", "action", "expected_global", "risk"],
            ),
        },
        "selected_id": STRING,
        "reason": STRING,
        "selected_suggestion_id": STRING,
        "defer_reason": STRING,
    },
    ["alternatives", "selected_id", "reason"],
)
LOCAL_ACTION = {
    "anyOf": [
        object_schema(
            {
                "kind": {"enum": ["add"]},
                "pattern_id": STRING,
                "delta_nm": {"type": "number", "minimum": -6, "maximum": 6},
            },
            ["kind", "pattern_id", "delta_nm"],
        ),
        object_schema(
            {
                "kind": {"enum": ["update"]},
                "rule_id": STRING,
                "delta_nm": {"type": "number", "minimum": -6, "maximum": 6},
            },
            ["kind", "rule_id", "delta_nm"],
        ),
        object_schema(
            {"kind": {"enum": ["remove"]}, "rule_id": STRING}, ["kind", "rule_id"]
        ),
    ]
}
PROPOSAL = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "parent_sha256": STRING,
        "diagnosis": STRING,
        "expected": STRING,
        "falsification": STRING,
        "experience_ids": {"type": "array", "items": STRING},
        "decision": DECISION,
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Exact numeric string line ID from inspect_state.lines[].id (for example '129'); never a command name or scope|command key from source experience.",
                    },
                    "action": {"enum": ["replace", "delete", "insert_after"]},
                    "lines": {"type": "array", "items": STRING},
                },
                "required": ["target", "action", "lines"],
            },
        },
        "local_actions": {
            "type": "array",
            "maxItems": 1,
            "items": LOCAL_ACTION,
            "description": "At most ONE incremental local edit per candidate. add uses build_pattern.pattern_id; update/remove use inspect_state.local_rules[].rule_id. Omitted rules are retained automatically. delta_nm is the desired total displacement, not an increment.",
        },
    },
    "required": [
        "parent_sha256",
        "diagnosis",
        "expected",
        "falsification",
        "operations",
    ],
}
READ_TOOLS = [
    tool(
        "query_trials",
        "Read up to three recent target trials changing a named control (e.g. max_iter_movement or local_displacement), independent of memory revisions.",
        {"control": STRING},
        ["control"],
    ),
    tool(
        "read_judgment",
        "Read a previously exposed judgment to revise it after parent recipe changes.",
        {"judgment_id": STRING},
        ["judgment_id"],
    ),
    tool(
        "query_experience",
        "Retrieve source judgments with applicability checks for the chosen stage.",
        {"stage": {"enum": ["global", "local"]}},
        ["stage"],
    ),
    tool(
        "inspect_state",
        "Read current recipe controls, measured feedback, budget and visible experience.",
    ),
    tool(
        "read_evidence",
        "Read a completed trial's immutable evidence.",
        {
            "trial_id": STRING,
            "section": {"enum": ["summary", "proposal", "spatial", "compiled_rules"]},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 3},
        },
        ["trial_id"],
    ),
]
ACTOR_TOOLS = READ_TOOLS + [
    tool(
        "compile_candidate",
        "Compile a proposed intervention; this does not run Calibre.",
        {"proposal": PROPOSAL},
        ["proposal"],
    ),
    tool(
        "run_trial",
        "Run one compiled candidate through Calibre and fixed measurement. Consumes budget.",
        {"candidate_id": STRING},
        ["candidate_id"],
    ),
    tool(
        "build_pattern",
        "Build and validate a native pattern for a current measured hotspot. Consumes pattern budget.",
        {"hotspot_id": STRING},
        ["hotspot_id"],
    ),
]
EVALUATE_PROPOSAL = tool(
    "evaluate_proposal",
    "Submit one experiment: validate and compile the exact proposal, then evaluate it through Calibre. Compile failures return without consuming physical budget. A valid proposal executes immediately and ends this actor turn; no extra confirmation is needed.",
    {"proposal": PROPOSAL},
    ["proposal"],
)
JUDGMENT_FIELDS = (
    "statement",
    "conditions",
    "intervention",
    "effects",
    "hypotheses",
    "unknowns",
)
JUDGMENT = object_schema(
    {
        **{k: STRING for k in JUDGMENT_FIELDS},
        "supports": {"type": "array", "items": STRING},
        "counterexamples": {"type": "array", "items": STRING},
        "intervention_keys": {"type": "array", "items": STRING},
        "strategy_update": STRING,
        "next_experiments": {"type": "array", "items": NEXT_EXPERIMENT, "maxItems": 2},
    },
    list(JUDGMENT_FIELDS) + ["supports", "counterexamples"],
)
REVISION = object_schema(
    {
        "type": {"enum": ["ADD", "UPDATE", "MERGE", "SPLIT"]},
        "targets": {"type": "array", "items": STRING},
        "judgments": {"type": "array", "items": JUDGMENT},
        "evidence_reviews": {
            "type": "array",
            "items": object_schema(
                {"trial_id": STRING, "reason": STRING}, ["trial_id", "reason"]
            ),
        },
    },
    ["type", "targets", "judgments"],
)
CURATOR_TOOLS = READ_TOOLS + [
    tool(
        "update_experience",
        "Submit one version-bound delta to the engineering judgments.",
        {
            "patch": {
                "type": "object",
                "properties": {
                    "base_version": {"type": "integer"},
                    "operations": {"type": "array", "items": REVISION, "maxItems": 8},
                },
                "required": ["base_version", "operations"],
            }
        },
        ["patch"],
    )
]


class EvolutionEngine:
    def __init__(self, root, spec, budget, harness):
        self.root, self.spec, self.budget, self.harness = (
            Path(root),
            spec,
            budget,
            harness,
        )
        self.case, self.method = spec["case"], spec["method"]
        self.protocol = spec["protocol"]
        self.source_bundle = {}
        self.exposed_judgments = set()
        self.exposed_sources = set()
        self.store = ExperienceStore(self.root / "memory")
        self.state_path = self.root / "state.json"
        self.state = (
            load(self.state_path)
            if self.state_path.exists()
            else {
                "recipe": self.case["initial_recipe"],
                "evidence": {},
                "candidates": {},
                "patterns": {},
                "pattern_templates": {},
                "round": 0,
            }
        )
        self.phase = "actor"
        self.trial_this_turn = False
        self.memory_updated = False
        self.delivered_state = set()
        self.delivered_experience = set()
        self.delivered_judgments = set()

    def judgment_delivery_key(self, judgment):
        return (
            self.state["round"],
            self.phase,
            judgment["id"],
            judgment.get("version", 0),
        )

    def evidence_registry(self):
        return self.source_bundle.get("evidence", {}) | self.state["evidence"]

    def previously_evaluated(self, semantic_key):
        return semantic_key in self.state["seen"]

    def experience(self, stage="global", *, compact_repeat=False):
        if self.method["memory_mode"] == "none":
            return []
        selected = (
            source_selection(
                self.source_bundle,
                self.case,
                self.state["recipe"],
                self.state["current"]["metrics"],
                self.spec["source_policy"],
                stage,
            )
            if self.source_bundle
            else []
        )
        self.exposed_sources.update(
            "source:" + e["card"]["source_card_id"] for e in selected
        )
        if self.method["memory_engine"] == "evidence" or self.source_bundle:
            visible = visible_context(self.store, self.evidence_registry(), selected)
        else:
            visible = self.store.visible()
        if self.method.get("conditional_planning", False):
            from .experience.conditional import enrich_views

            visible = enrich_views(
                visible,
                self.evidence_registry(),
                self.state["recipe"],
                self.case["case"],
            )
        self.exposed_judgments.update(j["id"] for j in visible)
        fingerprint = digest(
            {
                "round": self.state["round"],
                "phase": self.phase,
                "recipe": self.state["recipe"]["sha256"],
                "version": self.store.data["version"],
                "visible": visible,
            }
        )
        if compact_repeat and fingerprint in self.delivered_experience:
            return [
                {
                    "id": j["id"],
                    "previously_supplied": True,
                    "notice": "Full judgment and applicability already supplied in this session; use that evidence.",
                }
                for j in visible
            ]
        delivered = []
        for judgment in visible:
            if (
                compact_repeat
                and "verified_observations" in judgment
                and self.judgment_delivery_key(judgment) in self.delivered_judgments
            ):
                delivered.append(
                    {
                        key: judgment[key]
                        for key in (
                            "id",
                            "version",
                            "supports",
                            "counterexamples",
                            "source_applicability",
                        )
                        if key in judgment
                    }
                    | {
                        "previously_supplied": True,
                        "notice": "This judgment version was already supplied in this session. Reuse its observations; current source applicability is listed here. Individual details remain available via read_evidence.",
                    }
                )
            else:
                delivered.append(judgment)
        self.delivered_experience.add(fingerprint)
        self.delivered_judgments.update(
            self.judgment_delivery_key(j)
            for j in visible
            if "verified_observations" in j
        )
        return memory_view(delivered, self.method)

    def save(self):
        write(self.state_path, self.state)

    @staticmethod
    def pattern_view(asset, hotspot):
        (x1, y1), (x2, y2) = hotspot["target_edge_endpoints_um"]
        record = load(verify_ref(asset))
        return {
            "validated": record["validated"],
            "marker_scope": record["marker_scope"],
            "target_edge_id": record["target_edge_id"],
            "validation": {
                "fixture_pass": record["fixture_audit"]["pass"],
                "source_match_pass": record["source_match_audit"]["pass"],
                "scope": "Native matching only; physical effectiveness requires a trial.",
            },
            "asset_ref": asset,
            "actuation_scope": {
                "direct_target": "one original source-edge occurrence",
                "selection": "native pattern match plus original edge coordinates and focus +/-0.08 um overlap",
                "movement": "whole selected fragments; endpoints may extend beyond the focus range",
                "timing": "after final OPC, before verification",
                "other_pattern_occurrences_directly_moved": False,
                "indirect_optical_response": "requires measurement; not equivalent to directly moved scope",
            },
            "rule_template": {
                "asset_ref": asset,
                "edge_bbox_um": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                "focus_um": [hotspot["x_um"], hotspot["y_um"]],
                "normal": hotspot["normal"],
                "reach_um": 0.08,
                "delta_nm": 0,
            },
            "guidance": "Use local_actions add with the returned pattern_id and desired total delta_nm; do not copy rule_template. Update existing rules by rule_id. Step <=2 nm, absolute <=6 nm. Historical seed: opposite-sign 1 nm; check actual response.",
        }

    def evaluate(self, name, recipe, kind):
        folder = self.root / "trials" / name
        request = {
            "operation": "evaluate",
            "recipe_path": recipe["path"],
            "recipe_sha256": recipe["sha256"],
            "contract": self.case["contract"],
        }
        once(folder / "request.json", request)
        response = folder / "response.json"
        key = "physical/" + name
        if response.exists():
            result = load(response)
            if result["request_sha256"] != digest(request):
                raise ValueError("Response/request mismatch")
            if self.budget.data["entries"].get(key, {}).get("status") == "intent":
                self.budget.finish(
                    key, {"response": reference(response), "purpose": kind}
                )
            return result
        self.budget.reserve(key, "opc_calls", request)
        try:
            physical.backend(folder / "request.json", response)
            result = load(response)
            self.budget.finish(key, {"response": reference(response), "purpose": kind})
            return result
        except Exception as exc:
            self.budget.finish(key, {"error": str(exc), "purpose": kind}, "failed")
            raise

    def initialize(self):
        if "R0" in self.state:
            return
        baseline = self.evaluate("R0", self.state["recipe"], "baseline")
        if not assess(baseline, baseline["metrics"], self.protocol["quality_ratio"])[
            "feasible"
        ]:
            raise ValueError("Initial recipe infeasible")
        self.state.update(
            R0=baseline["metrics"],
            current=baseline,
            seen=[
                compiler.semantic_recipe_key(
                    verify_ref(self.state["recipe"]).read_text()
                )
            ],
        )
        if self.protocol["calibration_repeat"]:
            repeated = self.evaluate(
                "R0-repeat", self.state["recipe"], "calibration_repeat"
            )
            self.check_repeat(baseline, repeated)
        self.save()

    def check_repeat(self, original, repeated):
        if not assess(repeated, self.state["R0"], self.protocol["quality_ratio"])[
            "feasible"
        ]:
            raise ValueError("Invalid repeat measurement")
        if any(
            abs(original["metrics"][k] - repeated["metrics"][k])
            > self.protocol["repeat_tolerance"]
            for k in ORDER
        ):
            raise ValueError("Repeat metrics differ")
        if not geometry_repeat(original["result_gds_ref"], repeated["result_gds_ref"])[
            "pass"
        ]:
            raise ValueError("Repeat geometry differs")

    def dispatch(self, name, args):
        allowed = {
            x["name"]
            for x in (
                ACTOR_TOOLS
                if self.phase == "actor"
                else CURATOR_TOOLS
                if self.phase == "curator"
                else READ_TOOLS
            )
        }
        if self.phase == "actor" and self.method.get("interaction_mode") == "direct":
            allowed.add("evaluate_proposal")
        if name not in allowed:
            raise ValueError("Tool unavailable for this role")
        if name == "evaluate_proposal":
            if self.trial_this_turn:
                raise ValueError("One physical experiment per actor turn")
            compiled = self.dispatch(
                "compile_candidate", {"proposal": args["proposal"]}
            )
            return self.dispatch(
                "run_trial", {"candidate_id": compiled["candidate_id"]}
            )
        if name == "query_trials":
            from .experience.revisions import intervention_keys

            matching = [
                e
                for e in sorted(
                    self.state["evidence"].values(),
                    key=lambda row: int(row["id"].rsplit("-", 1)[-1]),
                )
                if args["control"] in intervention_keys(e)
            ]
            return {
                "trials": [evidence_summary(e) for e in matching[-3:]],
                "older_trial_ids": [e["id"] for e in matching[:-3]],
                "warning": "Different parents/scopes are conditional evidence, not proof of failure for this proposal.",
            }
        if name == "read_judgment":
            if (
                self.method["memory_mode"] == "none"
                or args["judgment_id"] not in self.exposed_judgments
            ):
                raise ValueError("Judgment not visible in this task context")
            judgment = next(
                j
                for j in self.store.data["judgments"]
                if j["id"] == args["judgment_id"]
            )
            delivery_key = self.judgment_delivery_key(judgment)
            if delivery_key in self.delivered_judgments:
                return {
                    "id": judgment["id"],
                    "version": judgment.get("version", 0),
                    "previously_supplied": True,
                    "notice": "This exact judgment version and its observations were already supplied in this session. Use the earlier context; read_evidence can retrieve individual trial details.",
                    "supports": judgment.get("supports", []),
                    "counterexamples": judgment.get("counterexamples", []),
                    "reuse_warning": "Reassess applicability against the current parent; prior exposure does not establish transfer.",
                }
            self.delivered_judgments.add(delivery_key)
            view = judgment_view(
                judgment, self.evidence_registry(), self.source_bundle.get("cards", [])
            )
            if self.method.get("conditional_planning", False):
                from .experience.conditional import enrich_views

                view = enrich_views(
                    [view],
                    self.evidence_registry(),
                    self.state["recipe"],
                    self.case["case"],
                )[0]
            return memory_view(view, self.method) | {
                "superseded": judgment.get("superseded", False),
                "reuse_warning": "Reassess applicability against the current parent; this lookup does not establish transfer.",
            }
        if name == "query_experience":
            if args["stage"] == "local" and not self.method["allow_local"]:
                raise ValueError("Local actions disabled")
            return {
                "stage": args["stage"],
                "memory_version": self.store.data["version"],
                "judgments": self.experience(args["stage"], compact_repeat=True),
            }
        if name == "inspect_state":
            visible = self.experience(compact_repeat=True)
            if self.method["memory_engine"] == "reasoningbank":
                from ..baselines.memory import retrieve

                visible = retrieve(visible, self.case["case"], self.state["current"])
            feedback = {
                k: self.state["current"][k]
                for k in ("metrics", "measurement_valid", "hard_feasible", "hotspots")
            }
            feedback["hotspots"] = [
                compact_hotspot(h) for h in feedback["hotspots"][:5]
            ]
            value = observe(
                verify_ref(self.state["recipe"]).read_text(),
                feedback,
                self.state["R0"],
                self.budget,
                visible,
            )
            value["local_rules"] = [rule_view(r) for r in value["local_rules"]]
            value.update(
                case=self.case["case"],
                trial_ids=list(self.state["evidence"]),
                source_evidence_ids=sorted(self.exposed_sources),
                attempted_local_actions=[
                    {
                        "trial_id": e["id"],
                        "parent_sha256": e["parent_recipe"]["sha256"],
                        "status": e["status"],
                        "changes": changes_view(e["executed_changes"])["local_changes"],
                    }
                    for e in self.state["evidence"].values()
                    if e["proposal"].get("local_rules")
                ],
                patterns=self.state["patterns"],
                memory_version=self.store.data["version"],
                local_actions_enabled=self.method["allow_local"],
                acceptance={
                    "reference": "frozen_R0",
                    "quality_ratio": self.protocol["quality_ratio"],
                    "upper_bounds": {
                        k: self.protocol["quality_ratio"] * self.state["R0"][k]
                        for k in ORDER[2:]
                    },
                    "required_zero": [
                        "mrc_total_result_count",
                        "sraf_printability_violation_count",
                    ],
                    "ranking": list(ORDER),
                    "success_delta_nm": self.protocol["success_delta_nm"],
                    "measurement_valid_required": True,
                },
            )
            value["search_facts"] = search_facts(
                self.state["evidence"], self.state["current"]
            )
            value["planning_horizon"] = self.planning_horizon()
            if self.method.get("measured_priority", False):
                value["measured_priorities"] = self.priority_view()
            if self.method.get("decision_policy") in {"compare", "advisory"}:
                value["pending_experiments"] = self.pending_experiments()[:3]
            if self.method.get("evolution_strategy") == "search_guided":
                from .search import search_board

                value["search_board"] = search_board(
                    self.state["evidence"], self.state["current"]
                )
            fingerprint = digest(
                {
                    "round": self.state["round"],
                    "phase": self.phase,
                    "recipe": self.state["recipe"],
                    "trials": value["trial_ids"],
                    "memory": self.store.data["version"],
                    "patterns": self.state["patterns"],
                }
            )
            if fingerprint in self.delivered_state:
                return {
                    "unchanged_state": fingerprint,
                    "notice": "Recipe, feedback and experience already supplied in this session remain unchanged; use the earlier tool result.",
                    "parent_sha256": value["parent_sha256"],
                    "budget_used": self.budget.counts(),
                    "budget_limits": self.budget.data["limits"],
                }
            self.delivered_state.add(fingerprint)
            value["state_id"] = fingerprint
            return value
        if name == "read_evidence":
            if (
                args["trial_id"].startswith("source:")
                and args["trial_id"] not in self.exposed_sources
            ):
                raise ValueError("Source evidence not visible in this task context")
            evidence = self.evidence_registry()[args["trial_id"]]
            section = args.get("section", "summary")
            if section == "summary":
                return evidence_summary(evidence)
            if section == "proposal":
                return proposal_view(evidence)
            if section == "compiled_rules":
                offset, limit = args.get("offset", 0), args.get("limit", 3)
                if (
                    type(offset) is not int
                    or offset < 0
                    or type(limit) is not int
                    or not 1 <= limit <= 3
                ):
                    raise ValueError("Invalid evidence page")
                rules = evidence["proposal"].get("local_rules", [])
                return {
                    "total": len(rules),
                    "offset": offset,
                    "rules": rules[offset : offset + limit],
                }
            if section == "spatial":
                offset, limit = args.get("offset", 0), args.get("limit", 3)
                if (
                    type(offset) is not int
                    or offset < 0
                    or type(limit) is not int
                    or not 1 <= limit <= 3
                ):
                    raise ValueError("Invalid evidence page")
                rows = evidence["spatial"].get("new_hotspots", [])
                return {
                    "total": len(rows),
                    "offset": offset,
                    "hotspots": rows[offset : offset + limit],
                    "new_hotspot_responses": evidence["spatial"].get(
                        "new_hotspot_responses", []
                    )[offset : offset + limit],
                    "fixed_focus_responses": evidence["spatial"].get(
                        "fixed_focus_responses", []
                    ),
                }
            raise ValueError("Unknown evidence section")
        if name == "compile_candidate":
            if self.method.get("decision_policy") == "compare":
                validate_comparison(args["proposal"], self.pending_experiments()[:3])
            parent = verify_ref(self.state["recipe"]).read_text()
            proposal = resolve_local_actions(
                parent, args["proposal"], self.state.get("pattern_templates", {})
            )
            known = (
                self.exposed_judgments
                if self.method["memory_mode"] != "none"
                else set()
            )
            if set(proposal.get("experience_ids", [])) - known:
                raise ValueError("Unknown experience reference")
            conditions = None
            if self.method.get("conditional_planning", False):
                from .experience.conditional import comparison, resolve_basis

                plan = proposal.get("experiment_plan")
                basis = resolve_basis(
                    plan,
                    proposal.get("experience_ids", []),
                    self.store.data["judgments"],
                    set(self.state["evidence"]) | self.exposed_sources,
                )
                conditions = [
                    comparison(
                        self.evidence_registry()[eid],
                        self.state["recipe"],
                        self.case["case"],
                    )
                    for eid in basis["resolved_trial_ids"]
                ]
            for rule in proposal.get("local_rules", []):
                if rule["asset_ref"] not in list(self.state["patterns"].values()):
                    raise ValueError("Pattern was not issued by this task")
            parent = verify_ref(self.state["recipe"]).read_text()
            child = compile_candidate(parent, proposal, self.method["allow_local"])
            key = compiler.semantic_recipe_key(child)
            if self.previously_evaluated(key):
                raise ValueError("Already evaluated physical recipe")
            candidate_id = "candidate-" + digest(proposal)[:16]
            folder = self.root / "candidates" / candidate_id
            once(folder / "intent.json", args["proposal"])
            once(folder / "proposal.json", proposal)
            path = folder / "recipe.svrf"
            if path.exists() and path.read_text() != child:
                raise ValueError("Candidate changed")
            path.write_text(child)
            self.state["candidates"][candidate_id] = {
                "recipe": reference(path),
                "intent_ref": reference(folder / "intent.json"),
                "proposal": proposal,
                "semantic_key": key,
            }
            if conditions is not None:
                self.state["candidates"][candidate_id]["experiment_basis"] = basis
                self.state["candidates"][candidate_id]["experiment_conditions"] = (
                    conditions
                )
            diff_path = folder / "recipe.diff"
            diff_path.write_text(
                "".join(
                    difflib.unified_diff(
                        parent.splitlines(True), child.splitlines(True)
                    )
                )
            )
            self.save()
            return {
                "candidate_id": candidate_id,
                "recipe_sha256": reference(path)["sha256"],
                "executed_changes": changes_view(executed_changes(parent, child)),
                "full_diff_ref": reference(diff_path),
            }
        if name == "build_pattern":
            if not self.method["allow_local"]:
                raise ValueError("Local actions disabled")
            h = next((h for h in self.state["current"]["hotspots"]
                      if h.get("hotspot_id", h.get("gauge_id")) == args["hotspot_id"]), None)
            if h is None:
                raise ValueError("Unknown current hotspot_id; use inspect_state current hotspots, not a source experience hotspot")
            key = "pattern-" + digest({"h": h, "parent": self.state["recipe"]})[:16]
            if key in self.state["patterns"]:
                return {
                    "pattern_id": key,
                    **self.pattern_view(self.state["patterns"][key], h),
                }
            self.budget.reserve(key, "pattern_jobs", args)
            folder = self.root / "patterns" / key
            request = {
                "operation": "build_pattern",
                "contract": self.case["contract"],
                "hotspot": h,
                "marker_scope": "full",
            }
            once(folder / "request.json", request)
            try:
                physical.backend(folder / "request.json", folder / "response.json")
                asset = load(folder / "response.json")["asset_ref"]
                self.budget.finish(
                    key, {"asset_ref": asset, "native_drc": 2, "pdl_compile": 1}
                )
            except Exception as exc:
                self.budget.finish(key, {"error": str(exc)}, "failed")
                raise
            view = self.pattern_view(asset, h)
            self.state["patterns"][key] = asset
            self.state.setdefault("pattern_templates", {})[key] = view["rule_template"]
            self.save()
            return {"pattern_id": key, **view}
        if name == "run_trial":
            if self.trial_this_turn:
                raise ValueError(
                    "One physical trial per actor turn; reflect before next trial"
                )
            candidate = self.state["candidates"][args["candidate_id"]]
            proposal = candidate["proposal"]
            if proposal["parent_sha256"] != self.state["recipe"]["sha256"]:
                raise ValueError("Stale candidate")
            if self.previously_evaluated(candidate["semantic_key"]):
                raise ValueError("Already evaluated candidate")
            trial_id = "trial-" + str(len(self.state["evidence"]) + 1)
            self.budget.reserve(trial_id, "candidates", proposal)
            parent_recipe, parent = self.state["recipe"], self.state["current"]
            evidence = {
                "id": trial_id,
                "intent_ref": candidate.get("intent_ref"),
                "context": {
                    "case": self.case["case"],
                    "parent_recipe_sha256": parent_recipe["sha256"],
                    "contract_sha256": digest(self.case["contract"]),
                },
                "proposal": proposal,
                "parent_recipe": parent_recipe,
                "child_recipe": candidate["recipe"],
                "before": parent["metrics"],
            }
            if "experiment_conditions" in candidate:
                evidence["experiment_conditions"] = candidate["experiment_conditions"]
            if "experiment_basis" in candidate:
                evidence["experiment_basis"] = candidate["experiment_basis"]
            try:
                result = self.evaluate(trial_id, candidate["recipe"], "candidate")
                rules = compiler.strip(verify_ref(candidate["recipe"]).read_text())[1]
                if rules:
                    motion = audit_motion(
                        verify_ref(result["movement_log_ref"]).read_text(), rules
                    )
                    once(self.root / "trials" / trial_id / "motion-audit.json", motion)
                decision = decide(
                    parent, result, self.state["R0"], self.protocol["quality_ratio"]
                )
                evidence.update(
                    status="measured",
                    measurement_valid=result["measurement_valid"],
                    after=result["metrics"],
                    decision=decision,
                    spatial=spatial_response(parent, result),
                    measurement_ref=reference(
                        self.root / "trials" / trial_id / "response.json"
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - preserve failed physical attempt evidence
                # An attempted experiment consumes its slot even if execution or
                # measurement fails. Missing measurement is neither zero gain nor
                # evidence that a physical hypothesis was disproved.
                decision = {
                    "retained": False,
                    "feasible": False,
                    "reason": "evaluation_failed",
                }
                evidence.update(
                    status="evaluation_failed",
                    after=None,
                    decision=decision,
                    spatial={"unknown": "No validated child measurement"},
                    error={"type": type(exc).__name__, "message": str(exc)},
                    request_ref=reference(
                        self.root / "trials" / trial_id / "request.json"
                    ),
                )
            evidence["actual_diff"] = "".join(
                difflib.unified_diff(
                    verify_ref(parent_recipe).read_text().splitlines(True),
                    verify_ref(candidate["recipe"]).read_text().splitlines(True),
                )
            )
            evidence["executed_changes"] = executed_changes(
                verify_ref(parent_recipe).read_text(),
                verify_ref(candidate["recipe"]).read_text(),
            )
            evidence["response_profile"] = response_profile(
                evidence, self.state.get("R0", {}), self.protocol["quality_ratio"]
            )
            once(self.root / "evidence" / (trial_id + ".json"), evidence)
            self.state["evidence"][trial_id] = evidence
            self.state["seen"].append(candidate["semantic_key"])
            if decision["retained"]:
                self.state.update(recipe=candidate["recipe"], current=result)
            self.budget.finish(
                trial_id,
                {"evidence_hash": digest(evidence)},
                "failed" if evidence["status"] == "evaluation_failed" else "complete",
            )
            self.trial_this_turn = True
            self.save()
            return evidence_summary(evidence)
        if name == "update_experience":
            if self.memory_updated:
                raise ValueError("One memory delta per curator turn")
            if self.method["memory_mode"] != "online":
                raise ValueError("Memory updates disabled")
            if self.method.get("evolution_strategy") == "search_guided":
                from .search import normalize_patch

                args = args | {"patch": normalize_patch(args["patch"])}
            args = args | {"patch": memory_patch(args["patch"], self.method)}
            for op in args["patch"].get("operations", []):
                if set(op.get("targets", [])) - self.exposed_judgments:
                    raise ValueError("Judgment not visible in this task context")
                for j in op.get("judgments", []):
                    if set(j.get("supports", []) + j.get("counterexamples", [])) - (
                        set(self.state["evidence"]) | self.exposed_sources
                    ):
                        raise ValueError("Evidence not visible in this task context")
            if self.method.get("conditional_planning", False):
                from .experience.conditional import validate_patch

                validate_patch(args["patch"], self.evidence_registry())
            result = self.store.apply(
                args["patch"],
                self.evidence_registry(),
                grounded=self.method["memory_engine"] == "evidence",
                revision_policy=self.method.get("revision_policy", "legacy"),
                scoped_revision=not disabled(self.method, "revision"),
                experiment_advice=not disabled(self.method, "advice"),
            )
            self.memory_updated = True
            return result
        raise ValueError("Unknown tool")

    def pending_experiments(self):
        if self.method["memory_mode"] == "none" or disabled(self.method, "advice"):
            return []
        options = pending_experiments(
            self.store.data["judgments"],
            self.state["evidence"],
            self.state["recipe"]["sha256"],
            include_superseded=self.method.get("decision_policy") != "advisory",
        )
        if self.method.get("conditional_planning", False):
            from .experience.conditional import contextualize_advice

            options = contextualize_advice(
                options,
                self.evidence_registry(),
                self.state["recipe"],
                self.case["case"],
            )
        return options

    def planning_horizon(self):
        return planning_horizon(
            self.budget.counts(),
            self.budget.data["limits"],
            self.protocol.get("terminal_repeat", False),
        )

    def planning_context(self):
        return "\nCurrent measured-run planning horizon: " + json.dumps(
            self.planning_horizon()
        )

    def reflection_context(self, evidence):
        if self.method["memory_engine"] in {"textual", "reasoningbank"}:
            from ..baselines.memory import reflection_context

            return reflection_context(evidence, self.method["memory_engine"])
        return (
            reflection_prompt(
                evidence,
                self.experience(),
                self.method["domain_guidance"]
                and not disabled(self.method, "reflection"),
                compact=self.method.get("interaction_mode") == "direct",
                experiment_advice=not disabled(self.method, "advice"),
            )
            + self.memory_strategy("reflector")
            + self.repair_context()
        )

    def memory_strategy(self, role):
        if role == "reflector" and disabled(self.method, "reflection"):
            return ""
        return strategy_guidance(
            self.method.get("evolution_strategy", "standard"),
            role,
            memory_ablation=self.method.get("memory_ablation", "none"),
        )

    def repair_context(self):
        if not self.method.get("repair_guidance", False):
            return ""
        from .repair import decision_view, repair_context

        full = repair_context(
            self.state["evidence"],
            self.state["current"] | {"recipe_ref": self.state["recipe"]},
            self.state["R0"],
            self.protocol["quality_ratio"],
        )
        once(
            self.root / "contexts" / ("repair-" + digest(full)[:16] + ".json"),
            full,
        )
        return "\nMeasured settings for joint quality repair: " + json.dumps(
            decision_view(full), ensure_ascii=False, separators=(",", ":")
        )

    def curator_tools(self):
        # A string alternative lets schema-constrained generation emit arbitrary
        # malformed JSON inside patch. Keep one object contract in every loop.
        # normalize_patch still supports valid historical strings at the Python
        # boundary; malformed history is never repaired or silently submitted.
        if self.method.get("conditional_planning", False):
            from .experience.conditional import tools_with_conditions

            return tools_with_conditions(CURATOR_TOOLS, "curator")
        return curator_schema(CURATOR_TOOLS, self.method)

    def actor_tools(self):
        tools = ACTOR_TOOLS if self.method["allow_local"] else ACTOR_TOOLS[:-1]
        if self.method.get("conditional_planning", False):
            from .experience.conditional import tools_with_conditions

            tools = tools_with_conditions(tools, "actor")
        if self.method.get("interaction_mode") != "direct":
            return tools
        import copy

        tools = [
            t for t in tools if t["name"] not in {"compile_candidate", "run_trial"}
        ]
        submit = copy.deepcopy(EVALUATE_PROPOSAL)
        if self.method.get("conditional_planning", False):
            submit = tools_with_conditions([submit], "actor")[0]
        submit["parameters"]["properties"]["proposal"]["properties"]["experience_ids"][
            "items"
        ] = {
            "type": "string",
            "description": "Engineering judgment ID from the supplied experience, never a trial ID. Omit experience_ids if none is cited.",
        }
        return tools + [submit]

    def actor_context(self, invocation):
        if self.method.get("interaction_mode") != "direct":
            return ""
        from .interaction import render_packet

        value = self.dispatch("inspect_state", {})
        once(self.root / "contexts" / (invocation + "-actor.json"), value)
        return (
            "\nThe current state, editable lines, constraints, budget and relevant experience are already supplied below. "
            "Do not call inspect_state merely to retrieve the same data. Use read tools only for a specific missing fact. "
            "Submit a complete proposal through evaluate_proposal; the program compiles and executes it without a confirmation round. "
            "Put the justification in the proposal instead of repeating it before the tool call.\n"
            + render_packet(value)
            + self.repair_context()
        )

    def search_context(self, *, revising=False):
        if self.phase == "reflector" and disabled(self.method, "reflection"):
            return ""
        if self.method.get("evolution_strategy") != "search_guided":
            return ""
        from .search import revision_context, search_board

        value = {
            "search_board": search_board(self.state["evidence"], self.state["current"])
        }
        conditional_guidance = ""
        if self.method.get("conditional_planning", False):
            from .experience.conditional import (
                guidance,
            )
            from .experience.conditional import (
                revision_context as conditions_context,
            )

            value["condition_revision"] = conditions_context(
                self.state["evidence"], self.state["recipe"], self.case["case"]
            )
            conditional_guidance = "\n" + guidance()
        if revising and not disabled(self.method, "revision"):
            evidence = max(
                self.state["evidence"].values(),
                key=lambda e: int(e["id"].rsplit("-", 1)[-1]),
            )
            value["revision_context"] = revision_context(
                evidence,
                [j for j in self.store.visible() if j["id"] in self.exposed_judgments],
                self.evidence_registry(),
            )
        if self.method.get("measured_priority", False):
            from .priorities import priority_guidance

            value["measured_priorities"] = self.priority_view()
            return (
                "\nMeasured search context: "
                + json.dumps(value)
                + "\n"
                + priority_guidance()
                + conditional_guidance
            )
        return "\nMeasured search context: " + json.dumps(value) + conditional_guidance

    def priority_view(self):
        from .priorities import measured_priorities

        value = measured_priorities(
            self.state["evidence"], self.state["current"], self.state["recipe"]
        )
        once(
            self.root / "contexts" / ("priorities-" + digest(value)[:16] + ".json"),
            value,
        )
        return value

    def run_curator(self, invocation, prompt, system):
        from ..harness.runner import SessionCallLimit

        try:
            self.harness.run(
                "curator",
                invocation,
                prompt,
                system,
                self.curator_tools(),
                self.dispatch,
            )
        except SessionCallLimit as exc:
            if self.method.get("memory_failure_policy", "abort") != "retain":
                raise
            if any(
                e["status"] == "intent" for e in self.budget.data["entries"].values()
            ):
                raise RuntimeError(
                    "Cannot retain memory with an unresolved operation"
                ) from exc
            failure = {
                "round": self.state["round"],
                "error": str(exc),
                "retained_memory_version": self.store.data["version"],
                "status": "update_skipped_call_limit",
            }
            self.state.setdefault("memory_update_failures", []).append(failure)
            once(
                self.root / "memory" / f"skipped-{self.state['round']:04d}.json",
                failure,
            )
            self.save()
            return False
        return True

    def run(self):
        self.initialize()
        while True:
            phase = self.state.get("pending_phase")
            if phase is None:
                if (
                    self.budget.counts()["candidates"]
                    >= self.budget.data["limits"]["candidates"]
                ):
                    break
                self.state["round"] += 1
                self.state["pending_phase"] = "actor"
                self.state["before_trial_count"] = len(self.state["evidence"])
                self.save()
                phase = "actor"
            invocation = f"round-{self.state['round']:04d}"
            if phase == "actor":
                self.phase = "actor"
                self.trial_this_turn = (
                    len(self.state["evidence"]) > self.state["before_trial_count"]
                )
                retries = self.state.get("actor_no_trial_attempts", 0)
                if retries:
                    # A new Pi session has no earlier tool context to refer to.
                    self.delivered_state.clear()
                    self.delivered_experience.clear()
                    self.delivered_judgments.clear()
                actor_invocation = invocation + (
                    f"-retry-{retries:02d}" if retries else ""
                )
                required = self.protocol.get("require_full_candidate_budget", False)
                self.harness.run(
                    "actor",
                    actor_invocation,
                    "Inspect the current task and choose the next justified experiment."
                    + self.planning_context()
                    + (
                        " This protocol requires every remaining physical candidate. Submit and run one new legal candidate; R0 and endpoint repeat do not count as candidates. A textual final answer does not complete this round."
                        if required
                        else ""
                    )
                    + self.actor_context(actor_invocation),
                    instructions(self.method),
                    self.actor_tools(),
                    self.dispatch,
                )
                if len(self.state["evidence"]) == self.state["before_trial_count"]:
                    if required:
                        self.state["actor_no_trial_attempts"] = retries + 1
                        self.save()
                        if retries >= 2:
                            raise RuntimeError(
                                "Actor ended three sessions without the required physical candidate"
                            )
                        continue
                    self.state.pop("pending_phase", None)
                    self.state["stopped_by_agent"] = True
                    self.save()
                    break
                self.state.pop("actor_no_trial_attempts", None)
                online = (
                    self.method["memory_mode"] == "online"
                    and self.method["memory_engine"] != "none"
                )
                self.state["pending_phase"] = "reflector" if online else None
                self.save()
                if not online:
                    continue
                phase = "reflector"
            if phase == "reflector":
                evidence = list(self.state["evidence"].values())[-1]
                self.phase = "reflector"
                reflection = self.harness.run(
                    "reflector",
                    invocation,
                    self.reflection_context(evidence)
                    + self.planning_context()
                    + self.search_context(),
                    "Analyze the real experiment. Use read-only tools to inspect evidence. Do not run new experiments.",
                    READ_TOOLS,
                    self.dispatch,
                )
                if self.method["memory_engine"] in {"textual", "reasoningbank"}:
                    from ..baselines.memory import append_summary

                    append_summary(
                        self.store, evidence, reflection, self.method["memory_engine"]
                    )
                    self.state["pending_phase"] = None
                    self.save()
                    continue
                self.state["reflection"] = reflection
                self.state["curator_base_version"] = self.store.data["version"]
                self.state["pending_phase"] = "curator"
                self.save()
                phase = "curator"
            if phase == "curator":
                self.phase = "curator"
                self.memory_updated = (
                    self.store.data["version"] > self.state["curator_base_version"]
                )
                if not self.memory_updated:
                    completed_update = self.run_curator(
                        invocation,
                        curator_prompt(
                            self.state["reflection"],
                            self.store,
                            {
                                k: v
                                for k, v in self.evidence_registry().items()
                                if k in self.state["evidence"]
                                or k in self.exposed_sources
                            },
                            self.method["memory_engine"] == "evidence",
                            visible=self.experience(),
                            domain_guidance=self.method["domain_guidance"],
                            revision_policy=self.method.get(
                                "revision_policy", "legacy"
                            ),
                            compact=self.method.get("interaction_mode") == "direct",
                            scoped_revision=not disabled(self.method, "revision"),
                            experiment_advice=not disabled(self.method, "advice"),
                        )
                        + self.memory_strategy("curator")
                        + self.planning_context()
                        + self.search_context(revising=True)
                        + self.repair_context(),
                        "You are the experience curator. Keep analysis under 150 words and submit the smallest justified revision directly; do not exhaust the output budget rephrasing the evidence. Call update_experience exactly once with a valid versioned patch, "
                        "including an empty operations list if nothing is justified. A textual final answer does not update memory. "
                        "Check the actual evidence before accepting the reflector's explanations. Do not turn a measurement "
                        "failure into a verified physical cause or counterexample. After the tool succeeds, finish briefly.",
                    )
                    if not completed_update:
                        self.state["pending_phase"] = None
                        self.save()
                        continue
                if not self.memory_updated:
                    raise ValueError("Curator did not submit a memory delta")
                self.state["pending_phase"] = None
                self.save()
        if any(e["status"] == "intent" for e in self.budget.data["entries"].values()):
            raise RuntimeError(
                "Unresolved operation; reconcile evidence before completing run"
            )
        repeated = None
        if self.protocol["terminal_repeat"]:
            repeated = self.evaluate(
                "endpoint-repeat", self.state["recipe"], "terminal_repeat"
            )
            self.check_repeat(self.state["current"], repeated)
        report = {
            "status": "complete",
            "scope": self.spec["scope"],
            "initial": self.state["R0"],
            "final": self.state["current"]["metrics"],
            "cost": self.budget.counts(),
            "candidate_outcomes": {
                "compiled": len(self.state["candidates"]),
                "measurement_valid": sum(
                    e.get("measurement_valid") is True
                    for e in self.state["evidence"].values()
                ),
                "accepted": sum(
                    e["decision"]["retained"] for e in self.state["evidence"].values()
                ),
                "evaluation_failed": sum(
                    e["status"] == "evaluation_failed"
                    for e in self.state["evidence"].values()
                ),
            },
            "model_usage": self.budget.usage(),
            "success": self.state["R0"][ORDER[0]]
            - self.state["current"]["metrics"][ORDER[0]]
            >= self.protocol["success_delta_nm"],
            "terminal_repeat": "passed" if repeated else "not_requested",
            "memory_version": self.store.data["version"],
            "memory_update_failures": self.state.get("memory_update_failures", []),
            "final_recipe": self.state["recipe"],
            "trial_ids": list(self.state["evidence"]),
        }
        write(self.root / "REPORT.json", report)
        return report
