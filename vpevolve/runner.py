import importlib.metadata
import math
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from pathlib import Path

from .evaluator.kernels.common import load, once, reference, verify_ref, write
from .vpe_harness.state import Budget, run_lock
from .paths import location, project_root, resolve


def bind_seed(models, seed):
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
    if set(cfg) - {
        "schema",
        "case_file",
        "models",
        "role_model_overrides",
        "protocol",
        "budget",
        "scope",
        "seed",
    }:
        raise ValueError("Unsupported run configuration fields")
    cfg["case"] = load(resolve(cfg.pop("case_file")))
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
    models["reflector"].setdefault("max_session_calls", 10)
    models["curator"].setdefault("max_session_calls", 6)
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
    for role in ("actor", "reflector", "curator"):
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

    cfg["dependencies"] = {
        "python_packages": {
            p: importlib.metadata.version(p) for p in ("numpy", "klayout")
        },
        "node_lock": reference(project_root() / "package-lock.json"),
        "python_lock": reference(project_root() / "requirements/runtime.txt"),
    }
    root = Path(__file__).resolve().parent
    cfg["implementation"] = {
        str(p.relative_to(root)): reference(p)["sha256"]
        for p in sorted(root.rglob("*"))
        if p.suffix in (".py", ".ts", ".md")
    }
    return cfg


def run(spec, output, *, baseline_only=False):
    from .runtimes.pi.runner import PiHarness
    from .vpevolve import VPEvolveEngine

    root = resolve(output)
    if not root.is_relative_to(location("runs")):
        raise ValueError("Runs must live under data/runs")
    with run_lock(root):
        once(root / "manifest.json", spec)
        if baseline_only:
            budget = Budget(root / "ledger.json", spec["budget"])
            engine = VPEvolveEngine(
                root, spec, budget, PiHarness(budget, spec["models"], root / "model")
            )
            before = budget.counts()["opc_calls"]
            engine.initialize()
            return {
                "status": "baseline_measured",
                "initial": engine.state["R0"],
                "new_opc_calls": budget.counts()["opc_calls"] - before,
                "new_model_calls": 0,
            }
        if (root / "REPORT.json").exists():
            report = load(root / "REPORT.json")
            if report["status"] == "complete":
                return report
        for role in ("actor", "reflector", "curator"):
            key = spec["models"][role].get("api_key_env")
            if key and not os.environ.get(key):
                raise ValueError("Missing credential environment variable: " + key)
        budget = Budget(root / "ledger.json", spec["budget"])
        try:
            harness = PiHarness(budget, spec["models"], root / "model")
            return VPEvolveEngine(root, spec, budget, harness).run()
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


def select_cases(case_ids=None, layer=None):
    dataset = load(location("data") / "cases.json")
    if dataset.get("schema") != "vpevolve.dataset/1":
        raise ValueError("Unknown dataset schema")
    cases = dataset["cases"]
    known = {case["case_id"] for case in cases}
    if case_ids and set(case_ids) - known:
        raise ValueError(
            "Unknown dataset case: " + ", ".join(sorted(set(case_ids) - known))
        )
    selected = [
        case["case_id"]
        for case in cases
        if (not case_ids or case["case_id"] in case_ids)
        and (not layer or case["domain"] == layer)
    ]
    if not selected:
        raise ValueError("No matching dataset cases")
    return selected


def launch(
    config_path,
    output,
    *,
    case_ids=None,
    layer=None,
    site_path="configs/site.json",
    model_path=None,
    workers=1,
    prepare_only=False,
    baseline_only=False,
):
    from .evaluator.prepare import prepare

    if type(workers) is not int or workers < 1:
        raise ValueError("Positive worker count required")
    if prepare_only and baseline_only:
        raise ValueError("Choose either preparation or baseline measurement")
    root = resolve(output)
    if not root.is_relative_to(location("runs")):
        raise ValueError("Output must be under data/runs")
    cases = select_cases(case_ids, layer)
    template, site = load(resolve(config_path)), load(resolve(site_path))
    if model_path:
        template["models"] = {
            role: str(resolve(model_path)) for role in ("actor", "reflector", "curator")
        }
    with run_lock(root / "dispatch"):
        jobs = []
        for case_id in cases:
            folder = root / "inputs" / case_id
            if not (folder / "case.json").exists():
                prepare(case_id, site, folder)
            once(folder / "site.json", site)
            case = load(folder / "case.json")
            for ref in case["contract"]["input_refs"].values():
                verify_ref(ref)
            cfg = deepcopy(template)
            cfg["case_file"] = str(folder / "case.json")
            spec = freeze(cfg)
            once(root / "runs" / case_id / "manifest.json", spec)
            jobs.append((case_id, spec))
            print("Prepared", case_id, flush=True)
        if prepare_only:
            return {
                "status": "prepared",
                "cases": cases,
                "physical_calls": 0,
                "model_calls": 0,
            }
        status_path = root / ("BASELINES.json" if baseline_only else "STATUS.json")
        expected = "baseline_measured" if baseline_only else "complete"
        status = load(status_path) if status_path.exists() else {}
        pending = iter(jobs)
        failed = False
        with ProcessPoolExecutor(max_workers=workers) as pool:
            active = {}

            def submit():
                entry = next(pending, None)
                if entry is None:
                    return False
                case_id, spec = entry
                future = pool.submit(
                    run, spec, str(root / "runs" / case_id), baseline_only=baseline_only
                )
                active[future] = case_id
                return True

            for _ in range(workers):
                if not submit():
                    break
            completed = set()
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    case_id = active.pop(future)
                    try:
                        status[case_id] = future.result()
                        failed |= status[case_id].get("status") != expected
                    except Exception as exc:
                        status[case_id] = {"status": "failed", "error": str(exc)}
                        failed = True
                    completed.add(case_id)
                    write(status_path, status)
                    print(case_id, status[case_id]["status"], flush=True)
                if not failed:
                    while len(active) < workers and submit():
                        pass
        return {
            "status": "failed" if failed else expected,
            "results": {
                case_id: status[case_id] for case_id in cases if case_id in completed
            },
            "not_dispatched": len(jobs) - len(completed),
        }
