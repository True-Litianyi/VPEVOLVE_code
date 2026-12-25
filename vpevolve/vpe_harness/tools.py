import copy
import difflib
from pathlib import Path

from ..evaluator import physical
from ..evaluator.kernels.common import (
    digest,
    load,
    once,
    reference,
    verify_ref,
)
from ..evaluator.kernels.spatial_rules import semantic_recipe_key
from ..evaluator.objective import ORDER
from .actions import (
    changes_view,
    compile_candidate,
    editable,
    executed_changes,
    resolve_local_actions,
    rule_view,
)
from .presentation import display_blocks, layout_case
from .observation import (
    main_geometry,
    compact_hotspot,
    evidence_summary,
    observe,
    proposal_view,
)
from ..skill_bank.experiment_guidance import experiment_options, link_suggestion
from .search import planning_horizon, search_board, search_facts
from .trial import submit_trial
from ..skill_bank.context import judgment_view, visible_context
from ..skill_bank.validation import intervention_keys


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
                        "description": "Exact numeric string line ID from inspect_state.lines[].id. Use the current recipe ID, not a command name or a key from a previous trial.",
                    },
                    "action": {"enum": ["replace", "delete", "insert_after"]},
                    "lines": {"type": "array", "items": STRING},
                },
                "required": ["target", "action", "lines"],
                "additionalProperties": False,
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
        "Read an active judgment by its exact ID after parent recipe changes.",
        {"judgment_id": STRING},
        ["judgment_id"],
    ),
    tool(
        "query_experience",
        "Retrieve the active Skill Bank judgments and their measured evidence.",
        {"stage": {"enum": ["global", "local"]}},
        ["stage"],
    ),
    tool(
        "inspect_state",
        "Read current recipe controls, measurements, budget and experience. Call with {} only. No query, section, offset or limit.",
    ),
    tool(
        "read_evidence",
        "Read a completed trial's immutable evidence. R0 is the unedited baseline and has no proposal. Page spatial and compiled_rules with offset and limit.",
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
        "Compile one proposal without running Calibre. Always include proposal.operations (empty array for local-only edits). proposal.local_actions is an optional array.",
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
        "Build and validate a native pattern for a planned local edit. Inspect geometry in inspect_state first. This consumes pattern budget and is unnecessary for global edits.",
        {"hotspot_id": STRING},
        ["hotspot_id"],
    ),
]

NEXT_EXPERIMENT = object_schema(
    {
        "action": STRING,
        "expected_local": STRING,
        "expected_global": STRING,
        "falsification": STRING,
        "edit": {
            **object_schema(
                {k: PROPOSAL["properties"][k] for k in ("operations", "local_actions")},
                ["operations", "local_actions"],
            ),
            "description": "Optional exact edit on the current retained recipe. Omit when conditional or uncertain.",
        },
    },
    ["action", "expected_local", "expected_global", "falsification"],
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
    list(JUDGMENT_FIELDS)
    + ["supports", "counterexamples", "intervention_keys", "next_experiments"],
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
        "Submit one version-bound delta. ADD takes one judgment without targets. UPDATE takes one target and one judgment. For two independent lessons submit two operations. An empty operations array keeps current knowledge.",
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

ROLE_TOOLS = {
    "actor": ACTOR_TOOLS,
    "reflector": READ_TOOLS,
    "curator": CURATOR_TOOLS,
}


class ToolDispatcher:
    def __init__(
        self,
        *,
        root,
        case,
        protocol,
        state,
        budget,
        bank,
        evaluate,
        save,
        models,
        count_tokens,
    ):
        self.root = Path(root)
        self.case = case
        self.display_case = layout_case(case.get("case", {}))
        self.protocol = protocol
        self.models = models
        self.count_tokens = count_tokens
        self.context_revision = None
        self.context_cache = {}
        self.state = state
        self.budget = budget
        self.bank = bank
        self.evaluate = evaluate
        self.save = save

        self.phase = "actor"
        self.trial_this_turn = False
        self.memory_updated = False
        self.exposed_judgments = set()
        self.delivered_state = set()
        self.delivered_experience = set()
        self.delivered_judgments = set()

    def available(self):
        tools = []
        judgments = [j["id"] for j in self.bank.visible()]
        evidence = list(self.state["evidence"])
        for tool_spec in ROLE_TOOLS[self.phase]:
            name = tool_spec["name"]
            if not evidence and name == "query_trials":
                continue
            if not judgments and name in {"query_experience", "read_judgment"}:
                continue
            if name == "build_pattern" and not self.state["current"].get("hotspots"):
                continue
            item = copy.deepcopy(tool_spec)
            properties = item["parameters"]["properties"]
            if name == "read_evidence":
                properties["trial_id"] = {"type": "string", "enum": ["R0", *evidence]}
            if name == "read_judgment":
                properties["judgment_id"] = {"type": "string", "enum": judgments}
            tools.append(item)
        return tools

    def reset_delivery_cache(self):
        self.delivered_state.clear()
        self.delivered_experience.clear()
        self.delivered_judgments.clear()

    def judgment_delivery_key(self, judgment):
        return (
            self.state["round"],
            self.phase,
            judgment["id"],
            judgment.get("version", 0),
        )

    def visible_experience(self, *, stage=None, compact_repeat=False):
        revision = (
            self.phase,
            self.state["round"],
            self.state["recipe"]["sha256"],
            self.bank.data["version"],
        )
        if revision != self.context_revision:
            self.context_revision = revision
            self.context_cache.clear()
        if stage not in self.context_cache:
            self.context_cache[stage] = visible_context(
                self.bank.visible(),
                self.state["evidence"],
                case=self.case["case"],
                recipe=self.state["recipe"],
                current=self.state["current"],
                stage=stage,
                model=self.models[self.phase],
                count_tokens=lambda text: self.count_tokens(self.phase, text),
            )
        visible = self.context_cache[stage]
        self.exposed_judgments.update(j["id"] for j in visible)
        fingerprint = digest(
            {
                "round": self.state["round"],
                "phase": self.phase,
                "recipe": self.state["recipe"]["sha256"],
                "version": self.bank.data["version"],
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
                if "verified_observations" in j
                else j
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
                        for key in ("id", "version", "supports", "counterexamples")
                        if key in judgment
                    }
                    | {
                        "previously_supplied": True,
                        "notice": "This judgment version was already supplied in this session. Individual details remain available via read_evidence.",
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
        return delivered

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
            "guidance": "Use local_actions add with the returned pattern_id and desired total delta_nm. Update existing rules by rule_id. Step <=2 nm, absolute <=6 nm.",
        }

    def role_prompt(self, prompt):
        layer = self.display_case.get("layout_layer")
        if not layer:
            return display_blocks(prompt)
        number, datatype = self.display_case["target_layer"]
        return (
            f"Physical layout layer: {layer} (GDS {number}/{datatype}). "
            "Recipe block names are shared across layout layers.\n"
            + display_blocks(prompt)
        )

    def dispatch(self, name, args):
        allowed = {x["name"] for x in self.available()}
        if name not in allowed:
            raise ValueError("Tool unavailable for this role")
        handlers = {
            "query_trials": self._query_trials,
            "read_judgment": self._read_judgment,
            "query_experience": self._query_experience,
            "inspect_state": self._inspect_state,
            "read_evidence": self._read_evidence,
            "compile_candidate": self._compile_candidate,
            "build_pattern": self._build_pattern,
            "run_trial": self._run_trial,
            "update_experience": self._update_experience,
        }
        if name not in handlers:
            raise ValueError("Unknown tool")
        return display_blocks(handlers[name](args))

    def _ordered_trials(self):
        return sorted(
            self.state["evidence"].values(),
            key=lambda row: int(row["id"].rsplit("-", 1)[-1]),
        )

    def _query_trials(self, args):
        matching = [
            e for e in self._ordered_trials() if args["control"] in intervention_keys(e)
        ]
        return {
            "trials": [evidence_summary(e) for e in matching[-3:]],
            "older_trial_ids": [e["id"] for e in matching[:-3]],
            "warning": "Different parents/scopes are conditional evidence, not proof of failure for this proposal.",
        }

    def _read_judgment(self, args):
        active = {j["id"]: j for j in self.bank.visible()}
        if args["judgment_id"] not in active:
            raise ValueError(f"Available active judgments: {list(active)}")
        judgment = active[args["judgment_id"]]
        self.exposed_judgments.add(judgment["id"])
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
        return judgment_view(judgment, self.state["evidence"]) | {
            "superseded": judgment.get("superseded", False),
            "reuse_warning": "Reassess applicability against the current parent; this lookup does not establish transfer.",
        }

    def _query_experience(self, args):
        return {
            "stage": args["stage"],
            "memory_version": self.bank.data["version"],
            "judgments": self.visible_experience(
                stage=args["stage"], compact_repeat=True
            ),
        }

    def _options(self):
        return experiment_options(
            self.bank.visible(),
            self.state["evidence"],
            self.state["recipe"],
            self.state.get("pattern_templates", {}),
        )

    def _inspect_state(self, args):
        if args:
            raise ValueError("Call inspect_state with {} only")
        visible = self.visible_experience(compact_repeat=True)
        feedback = {
            k: self.state["current"][k]
            for k in ("metrics", "measurement_valid", "hard_feasible", "hotspots")
        }
        feedback["hotspots"] = [compact_hotspot(h) for h in feedback["hotspots"][:5]]
        value = observe(
            verify_ref(self.state["recipe"]).read_text(),
            feedback,
            self.state["R0"],
            self.budget,
            visible,
        )
        value["local_rules"] = [rule_view(r) for r in value["local_rules"]]
        value.update(
            case=self.display_case,
            trial_ids=[e["id"] for e in self._ordered_trials()],
            attempted_local_actions=[
                {
                    "trial_id": e["id"],
                    "parent_sha256": e["parent_recipe"]["sha256"],
                    "status": e["status"],
                    "changes": changes_view(e["executed_changes"])["local_changes"],
                }
                for e in self._ordered_trials()
                if e["proposal"].get("local_rules")
            ],
            patterns=self.state["patterns"],
            memory_version=self.bank.data["version"],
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
                "comparison": "Retain a feasible candidate when its ordered metrics are lexicographically lower than the current recipe. No minimum per-trial gain.",
                "measurement_valid_required": True,
            },
            run_success={
                "minimum_max_epe_reduction_from_R0_nm": self.protocol[
                    "success_delta_nm"
                ],
                "scope": "Final reporting only",
            },
        )
        value["search_facts"] = search_facts(
            self.state["evidence"], self.state["current"]
        )
        value["planning_horizon"] = planning_horizon(
            self.budget.counts(),
            self.budget.data["limits"],
            self.protocol.get("terminal_repeat", False),
        )
        pending, review = self._options()
        value["pending_experiments"] = pending[:3]
        if review:
            value["suggestions_requiring_recheck"] = review
        value["search_board"] = search_board(
            self.state["evidence"], self.state["current"]
        )
        fingerprint = digest(
            {
                "round": self.state["round"],
                "phase": self.phase,
                "recipe": self.state["recipe"]["sha256"],
                "trials": value["trial_ids"],
                "memory": self.bank.data["version"],
                "patterns": sorted(self.state["patterns"]),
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
        value["main_geometry"] = main_geometry(value["lines"], feedback["hotspots"])
        return value

    def _read_evidence(self, args):
        trial_id = args["trial_id"]
        section = args.get("section", "summary")
        if section in {"compiled_rules", "spatial"}:
            offset, limit = args.get("offset", 0), args.get("limit", 3)
            if (
                type(offset) is not int
                or offset < 0
                or type(limit) is not int
                or not 1 <= limit <= 3
            ):
                raise ValueError("Invalid evidence page")
        if trial_id == "R0":
            initial = self.case["initial_recipe"]
            if section == "proposal":
                return {
                    "id": "R0",
                    "status": "baseline",
                    "recipe_sha256": initial["sha256"],
                    "proposal": None,
                }
            if section == "compiled_rules":
                rules = editable(verify_ref(initial).read_text())["local_rules"]
                return {
                    "id": "R0",
                    "total": len(rules),
                    "offset": offset,
                    "rules": [rule_view(r) for r in rules[offset : offset + limit]],
                }
            baseline = load(self.root / "trials/R0/response.json")
            if (
                baseline["metrics"] != self.state["R0"]
                or baseline["recipe_sha256"] != initial["sha256"]
            ):
                raise ValueError("R0 metrics do not match the frozen baseline")
            rows = baseline["hotspots"]
            if section == "summary":
                return {
                    "id": "R0",
                    "status": "baseline",
                    "recipe_sha256": initial["sha256"],
                    "metrics": baseline["metrics"],
                    "measurement_valid": baseline["measurement_valid"],
                    "hotspots": [compact_hotspot(row) for row in rows[:5]],
                }
            if section == "spatial":
                return {
                    "id": "R0",
                    "total": len(rows),
                    "offset": offset,
                    "hotspots": [
                        compact_hotspot(row) for row in rows[offset : offset + limit]
                    ],
                }
            raise ValueError("Unknown evidence section")
        if trial_id not in self.state["evidence"]:
            raise ValueError(
                f"Available evidence: R0, {', '.join(self.state['evidence'])}"
            )
        evidence = self.state["evidence"][trial_id]
        if section == "summary":
            return evidence_summary(evidence)
        if section == "proposal":
            return proposal_view(evidence)
        if section == "compiled_rules":
            rules = evidence["proposal"].get("local_rules", [])
            return {
                "total": len(rules),
                "offset": offset,
                "rules": rules[offset : offset + limit],
            }
        if section == "spatial":
            if evidence.get("measurement_valid") is not True:
                return {
                    "total": 0,
                    "offset": offset,
                    "hotspots": [],
                    "unknown": "No validated spatial response",
                    "error": evidence.get("error"),
                }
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

    def _compile_candidate(self, args):
        parent = verify_ref(self.state["recipe"]).read_text()
        proposal = resolve_local_actions(
            parent, args["proposal"], self.state.get("pattern_templates", {})
        )
        active = {j["id"] for j in self.bank.visible()} & self.exposed_judgments
        if set(proposal.get("experience_ids", [])) - active:
            raise ValueError(
                f"Use only exposed active experience IDs: {sorted(active)}"
            )
        for rule in proposal.get("local_rules", []):
            if rule["asset_ref"] not in list(self.state["patterns"].values()):
                raise ValueError("Pattern was not issued by this task")
        child = compile_candidate(parent, proposal)
        key = semantic_recipe_key(child)
        if key in self.state["seen"]:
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
            "suggestion_use": link_suggestion(proposal, key, self._options()[0]),
        }
        diff_path = folder / "recipe.diff"
        diff_path.write_text(
            "".join(
                difflib.unified_diff(parent.splitlines(True), child.splitlines(True))
            )
        )
        self.save()
        return {
            "candidate_id": candidate_id,
            "recipe_sha256": reference(path)["sha256"],
            "executed_changes": changes_view(executed_changes(parent, child)),
            "full_diff_ref": reference(diff_path),
        }

    def _build_pattern(self, args):
        hotspot = next(
            (
                row
                for row in self.state["current"]["hotspots"]
                if row.get("hotspot_id", row.get("gauge_id")) == args["hotspot_id"]
            ),
            None,
        )
        if hotspot is None:
            raise ValueError(
                "Unknown current hotspot_id; use inspect_state current hotspots"
            )
        key = (
            "pattern-"
            + digest({"h": hotspot, "parent": self.state["recipe"]["sha256"]})[:16]
        )
        if key in self.state["patterns"]:
            return {
                "pattern_id": key,
                **self.pattern_view(self.state["patterns"][key], hotspot),
            }
        self.budget.reserve(key, "pattern_jobs", args)
        folder = self.root / "patterns" / key
        request = {
            "operation": "build_pattern",
            "contract": self.case["contract"],
            "hotspot": hotspot,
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
        view = self.pattern_view(asset, hotspot)
        self.state["patterns"][key] = asset
        self.state.setdefault("pattern_templates", {})[key] = view["rule_template"]
        self.save()
        return {"pattern_id": key, **view}

    def _on_trial_submitted(self):
        self.trial_this_turn = True
        self.save()

    def _run_trial(self, args):
        if self.trial_this_turn:
            raise ValueError(
                "One physical trial per actor turn; reflect before next trial"
            )
        if args["candidate_id"] not in self.state["candidates"]:
            raise ValueError(
                "Use the exact candidate_id from a successful compile_candidate call"
            )
        return submit_trial(
            self.state["candidates"][args["candidate_id"]],
            root=self.root,
            state=self.state,
            case=self.case,
            quality_ratio=self.protocol["quality_ratio"],
            budget=self.budget,
            evaluate=self.evaluate,
            save=self._on_trial_submitted,
        )

    def _update_experience(self, args):
        if self.memory_updated:
            raise ValueError("One memory delta per curator turn")
        patch = args["patch"]
        if not isinstance(patch, dict):
            raise ValueError("Experience patch must be an object")
        evidence = self.state["evidence"]
        for op in patch.get("operations", []):
            if set(op.get("targets", [])) - self.exposed_judgments:
                raise ValueError("Judgment not visible in this task context")
            for j in op.get("judgments", []):
                cited = set(j.get("supports", []) + j.get("counterexamples", []))
                if cited - evidence.keys():
                    raise ValueError("Evidence not visible in this task context")
        result = self.bank.apply(
            patch, evidence, suggestion_parent=self.state["recipe"]["sha256"]
        )
        self.memory_updated = True
        return result
