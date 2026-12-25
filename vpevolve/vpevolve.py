from pathlib import Path

from .evaluator import physical
from .evaluator.kernels.common import (
    digest,
    load,
    once,
    reference,
    verify_ref,
    write,
)
from .evaluator.kernels.spatial_rules import semantic_recipe_key
from .evaluator.measurement import geometry_repeat
from .evaluator.objective import ORDER, assess
from .skill_bank.reflection import reflect
from .skill_bank.revision import revise
from .skill_bank.store import SkillBank
from .vpe_harness.actor import act
from .vpe_harness.tools import ToolDispatcher


class VPEvolveEngine:
    def __init__(self, root, spec, budget, runtime):
        self.root = Path(root)
        self.spec = spec
        self.budget = budget
        self.runtime = runtime
        self.case = spec["case"]
        self.protocol = spec["protocol"]

        self.bank = SkillBank(self.root / "memory")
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
        self.tools = ToolDispatcher(
            root=self.root,
            case=self.case,
            protocol=self.protocol,
            models=spec["models"],
            count_tokens=runtime.count_tokens,
            state=self.state,
            budget=self.budget,
            bank=self.bank,
            evaluate=self.evaluate,
            save=self.save,
        )

    def save(self):
        write(self.state_path, self.state)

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
            seen=[semantic_recipe_key(verify_ref(self.state["recipe"]).read_text())],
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

    def _finalize(self):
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
            "memory_version": self.bank.data["version"],
            "reflection_failures": self.state.get("reflection_failures", []),
            "memory_update_failures": self.state.get("memory_update_failures", []),
            "final_recipe": self.state["recipe"],
            "trial_ids": sorted(
                self.state["evidence"], key=lambda id_: int(id_.rsplit("-", 1)[-1])
            ),
        }
        write(self.root / "REPORT.json", report)
        return report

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
                outcome = act(self.tools, self.runtime, invocation)
                if outcome == "stop":
                    break
                if outcome == "retry":
                    continue
                phase = "reflector"
            if phase == "reflector":
                reflect(self.tools, self.runtime, invocation)
                phase = "curator"
            if phase == "curator":
                revise(self.tools, self.runtime, invocation)
        return self._finalize()
