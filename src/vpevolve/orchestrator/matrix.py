"""Expand paired experiments and admit bounded, independent worker processes."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from itertools import product
from .run import run
from .state import run_lock
from ..environment.kernels.common import digest, load, once, write
from ..paths import location, resolve


def expand(config):
    if config.get("schema") != "vpevolve.matrix/1":
        raise ValueError("Unknown experiment matrix schema")
    jobs = []
    for case, method, model, seed in product(
        config["cases"], config["methods"], config["models"], config["seeds"]
    ):
        spec = deepcopy(config["template"])
        spec.update(
            schema="vpevolve.run/1",
            case_file=case,
            method_name=method["name"],
            method_overrides=method.get("overrides", {}),
            seed=seed,
        )
        roles = model["roles"]
        spec["models"] = {}
        for role in ("actor", "reflector", "curator"):
            profile = load(resolve(roles[role]))
            if profile.get("supports_seed", False):
                profile["seed"] = seed
            else:
                profile["seed_unavailable"] = True
            spec["models"][role] = profile
        identity = {
            "case": case,
            "method": method,
            "model": model["name"],
            "seed": seed,
        }
        jobs.append(
            {"id": "run-" + digest(identity)[:16], "identity": identity, "config": spec}
        )
    if len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate experiment cells")
    return jobs


def execute_matrix(config_path, output, *, execute=False, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("Positive worker count required")
    root = resolve(output)
    if not root.is_relative_to(location("runs")):
        raise ValueError("Matrix output must be under data/runs")
    jobs = expand(load(resolve(config_path)))
    with run_lock(root):
        once(root / "PLAN.json", {"jobs": jobs})
        for job in jobs:
            once(root / "configs" / (job["id"] + ".json"), job["config"])
        if not execute:
            return {
                "status": "planned",
                "jobs": len(jobs),
                "physical_calls": 0,
                "model_calls": 0,
            }
        status = {}
        iterator = iter(jobs)
        failed = False
        with ProcessPoolExecutor(max_workers=workers) as pool:
            active = {}

            def submit():
                job = next(iterator, None)
                if job is None:
                    return False
                active[
                    pool.submit(
                        run,
                        str(root / "configs" / (job["id"] + ".json")),
                        str(root / job["id"]),
                    )
                ] = job["id"]
                return True

            for _ in range(workers):
                if not submit():
                    break
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    key = active.pop(future)
                    try:
                        status[key] = future.result()
                    except Exception as exc:
                        status[key] = {"status": "failed", "error": str(exc)}
                        failed = True
                write(
                    root / "STATUS.json",
                    {"results": status, "stopped_dispatch": failed},
                )
                if not failed:
                    while len(active) < workers and submit():
                        pass
        return {
            "status": "failed" if failed else "complete",
            "results": status,
            "not_dispatched": len(jobs) - len(status),
        }
