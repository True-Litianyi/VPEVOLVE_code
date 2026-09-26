"""Task freezing and execution: no OPC strategy decisions live here."""

import importlib.metadata
import math
import os
from copy import deepcopy
from pathlib import Path

from ..baselines.registry import method_config
from ..environment.kernels.common import load, once, reference, write
from ..paths import location, resolve
from .state import Budget, run_lock


def bind_seed(models, seed):
    """Bind a run seed to every supported role, including direct CLI runs."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Run seed must be a nonnegative integer")
    for profile in models.values():
        if profile.get("supports_seed", False):
            if "seed" in profile and profile["seed"] != seed:
                raise ValueError("Role seed conflicts with frozen run seed")
            profile["seed"] = seed
            profile.pop("seed_unavailable", None)
        else:
            profile.pop("seed", None)
            profile["seed_unavailable"] = True


def freeze(config):
    cfg = deepcopy(config)
    if cfg.get("schema") != "vpevolve.run/1":
        raise ValueError("Unknown run schema")
    cfg["case"] = load(resolve(cfg.pop("case_file")))
    cfg["method"] = method_config(
        cfg.pop("method_name"), cfg.pop("method_overrides", {})
    )
    if any(cfg.get(key) for key in (
        "source_bundle_file", "source_bundle", "initial_memory_file", "initial_memory"
    )):
        raise ValueError("These experiments start with empty experience; imported memories are disabled")
    models = cfg["models"]
    for role in ("actor", "reflector", "curator"):
        if isinstance(models[role], str):
            models[role] = load(resolve(models[role]))
    overrides = cfg.get("role_model_overrides", {})
    if set(overrides) - {"actor", "reflector", "curator"}:
        raise ValueError("Unknown model role override")
    for role, values in overrides.items():
        if set(values) - {
            "max_tokens",
            "temperature",
            "session_timeout_s",
            "max_session_calls",
            "strict_tools",
        }:
            raise ValueError("Unsupported role model override")
        models[role] = {**models[role], **values}
    if "seed" in cfg:
        bind_seed(models, cfg["seed"])
    protocol = cfg["protocol"]
    for key in (
        "quality_ratio",
        "success_delta_nm",
        "repeat_tolerance",
        "calibration_repeat",
        "terminal_repeat",
    ):
        if key not in protocol:
            raise ValueError("Missing protocol field: " + key)
    counts = cfg["budget"]
    for key in ("candidates", "opc_calls", "pattern_jobs", "model_calls"):
        if key not in counts:
            raise ValueError("Missing budget: " + key)
    if any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Budget limits must be nonnegative integers")
    for key in ("quality_ratio", "success_delta_nm", "repeat_tolerance"):
        value = protocol[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid protocol value: " + key)
    if protocol["quality_ratio"] < 1 or protocol["success_delta_nm"] <= 0:
        raise ValueError("Invalid quality ratio or success threshold")
    if any(
        type(protocol[k]) is not bool for k in ("calibration_repeat", "terminal_repeat")
    ):
        raise ValueError("Repeat flags must be booleans")
    if type(protocol.get("require_full_candidate_budget", False)) is not bool:
        raise ValueError("Full candidate budget flag must be boolean")
    minimum = (
        1
        + int(protocol["calibration_repeat"])
        + int(protocol["terminal_repeat"])
        + counts["candidates"]
    )
    if counts["opc_calls"] < minimum:
        raise ValueError("OPC budget must include candidates, R0 and required repeats")
    required_roles = ["actor"]
    if cfg["method"]["memory_mode"] == "online":
        required_roles.append("reflector")
        if cfg["method"]["memory_engine"] in {"ace", "evidence"}:
            required_roles.append("curator")
    for role in required_roles:
        model = models[role]
        for key in ("base_url", "model", "context_window", "max_tokens"):
            if key not in model:
                raise ValueError("Missing model field: " + role + "/" + key)
        if model.get("thinking", "off") != "off":
            raise ValueError("Only explicit thinking=off is supported")
        if any(
            type(model[k]) is not int or model[k] < 1
            for k in ("context_window", "max_tokens")
        ):
            raise ValueError("Positive integer model token limits required")
        if model["max_tokens"] >= model["context_window"]:
            raise ValueError("Output limit must leave space for input context")
        if "max_session_calls" in model and (
            type(model["max_session_calls"]) is not int
            or model["max_session_calls"] < 1
        ):
            raise ValueError("Positive integer session call limit required")
        compact = model.get("compaction", {"enabled": False})
        if type(compact.get("enabled")) is not bool:
            raise ValueError("Compaction enabled flag must be boolean")
        if compact["enabled"]:
            reserve, recent = (
                compact.get("reserveTokens"),
                compact.get("keepRecentTokens"),
            )
            if (
                type(reserve) is not int
                or type(recent) is not int
                or not model["max_tokens"] < reserve < model["context_window"]
                or not 0 < recent < model["context_window"] - reserve
            ):
                raise ValueError("Invalid native compaction token reserves")
        if (
            type(model.get("context_margin", 512)) is not int
            or model.get("context_margin", 512) < 0
        ):
            raise ValueError("Invalid exact-token context margin")
    from ..paths import project_root

    cfg["dependencies"] = {
        "python_packages": {
            p: importlib.metadata.version(p) for p in ("numpy", "klayout")
        },
        "node_lock": reference(project_root() / "package-lock.json"),
        "python_lock": reference(project_root() / "requirements/runtime.txt"),
    }
    root = Path(__file__).resolve().parents[1]
    cfg["implementation"] = {
        str(p.relative_to(root)): reference(p)["sha256"]
        for p in sorted(root.rglob("*"))
        if p.suffix in (".py", ".ts", ".md")
    }
    return cfg


def run(config_path, output):
    from ..evolution.engine import EvolutionEngine
    from ..harness.runner import PiHarness

    root = resolve(output)
    if not root.is_relative_to(location("runs")):
        raise ValueError("Runs must live under data/runs")
    with run_lock(root):
        spec = freeze(load(resolve(config_path)))
        once(root / "manifest.json", spec)
        if (root / "REPORT.json").exists():
            report = load(root / "REPORT.json")
            if report["status"] == "complete":
                return report
        roles = ["actor"]
        if spec["method"]["memory_mode"] == "online":
            roles.append("reflector")
            if spec["method"]["memory_engine"] in {"ace", "evidence"}:
                roles.append("curator")
        for role in roles:
            key = spec["models"][role].get("api_key_env")
            if key and not os.environ.get(key):
                raise ValueError("Missing credential environment variable: " + key)
        budget = Budget(root / "ledger.json", spec["budget"])
        try:
            harness = PiHarness(budget, spec["models"], root / "model")
            engine = EvolutionEngine
            if spec["method"].get("history_visibility") == "latest_only":
                from ..evolution.visibility import InitialExperienceEngine

                engine = InitialExperienceEngine
            return engine(root, spec, budget, harness).run()
        except Exception as exc:
            write(
                root / "REPORT.json",
                {
                    "status": "failed",
                    "error": str(exc),
                    "cost": budget.counts(),
                    "scope": spec["scope"],
                },
            )
            raise
