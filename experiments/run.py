#!/usr/bin/env python3
"""Bind the packaged inputs, then call the unchanged experiment runner."""

import argparse
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["VPEVOLVE_PROJECT_ROOT"] = str(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from vpevolve.environment.kernels.common import load, once, verify_ref, write
from vpevolve.environment.prepare import prepare
from vpevolve.orchestrator.run import freeze, run
from vpevolve.orchestrator.state import run_lock
from vpevolve.paths import location, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=["full"], choices=[
        "full", "frozen", "without_m1", "without_m2", "without_m3"])
    parser.add_argument("--layer", choices=["poly", "metal"])
    parser.add_argument("--case", action="append")
    parser.add_argument("--output", default="data/runs/reproduce")
    parser.add_argument("--site", default="configs/site.json", help="Calibre, license and optical-model configuration")
    parser.add_argument("--model", default="configs/model.json", help="Local model profile")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = resolve(args.output)
    if not root.is_relative_to(location("runs")):
        parser.error("--output must be under data/runs")
    jobs = load(ROOT / "configs/experiments/plan.json")["jobs"]
    known_cases = {j["case_id"] for j in jobs}
    if args.case and set(args.case) - known_cases:
        parser.error("Unknown case")
    jobs = [j for j in jobs if j["arm"] in args.arms
            and (not args.case or j["case_id"] in args.case)
            and (not args.layer or j["layer"].startswith(args.layer))]
    if not jobs:
        parser.error("No matching experiments")

    with run_lock(root / "dispatch"):
        configs = []
        for job in jobs:
            case_id, arm = job["case_id"], job["arm"]
            site_path = resolve(args.site)
            site = load(site_path)
            folder = root / "inputs" / case_id
            if not (folder / "case.json").exists():
                prepare(case_id, site, folder)
            once(folder / "site.json", site)
            case = load(folder / "case.json")
            for ref in case["contract"]["input_refs"].values():
                verify_ref(ref)
            cfg = load(ROOT / job["config"])
            cfg["case_file"] = str(folder / "case.json")
            cfg["models"] = {role: str(resolve(args.model)) for role in ("actor", "reflector", "curator")}
            config_path = root / "configs" / case_id / (arm + ".json")
            once(config_path, cfg)
            once(root / "freeze" / case_id / (arm + ".json"), freeze(cfg))
            configs.append((case_id + "/" + arm, config_path))
            print("Validated", case_id, arm, flush=True)
        if args.prepare_only:
            print(f"Prepared {len(configs)} experiments; no model or Calibre calls.")
            return
        status_path = root / "STATUS.json"
        status = load(status_path) if status_path.exists() else {}
        pending = iter(configs)
        failed = False
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            active = {}

            def submit():
                entry = next(pending, None)
                if entry is None:
                    return False
                key, config = entry
                active[pool.submit(run, str(config), str(root / "runs" / key))] = key
                return True

            for _ in range(args.workers):
                if not submit():
                    break
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    key = active.pop(future)
                    try:
                        status[key] = future.result()
                        failed |= status[key].get("status") != "complete"
                    except Exception as exc:
                        status[key] = {"status": "failed", "error": str(exc)}
                        failed = True
                    write(status_path, status)
                    print(key, status[key]["status"], flush=True)
                if not failed:
                    while len(active) < args.workers and submit():
                        pass
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
