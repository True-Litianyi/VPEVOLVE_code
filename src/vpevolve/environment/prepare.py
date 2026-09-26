"""Bind user-supplied physical tools and generate fixed layout measurement points."""

import json
import math
import os
from pathlib import Path

from ..paths import location, resolve
from .kernels.common import reference, write
from .measurement import freeze as freeze_gauges


def external_resources(site):
    tool = site["calibre"]
    for key in ("home", "license_file", "model_root"):
        if not isinstance(tool.get(key), str) or not tool[key].strip():
            raise ValueError(f"Configure calibre.{key} in configs/site.json")
    home, license_file, model_root = (
        resolve(tool[key]) for key in ("home", "license_file", "model_root")
    )
    for name in ("calibre", "pdl_lib_mgr"):
        binary = home / "bin" / name
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"Provide an installed Calibre tool: {binary}")
    if not license_file.is_file():
        raise ValueError("Provide your Calibre license file via calibre.license_file")
    if not (model_root / "models/Lithomodel").is_file():
        raise ValueError(
            "Provide your optical model at calibre.model_root; the supplied recipes "
            "expect models/Lithomodel and its referenced model files"
        )
    if any(type(tool.get(k)) is not int or tool[k] < 1 for k in (
        "threads", "litho_threads", "max_concurrent_jobs", "capacity_timeout"
    )):
        raise ValueError("Positive resource limits and capacity timeout required")
    if type(site.get("mrc_profile_nm")) is not int or site["mrc_profile_nm"] <= 0:
        raise ValueError("Set a positive integer mrc_profile_nm")
    return home, license_file, model_root


def prepare(case_id, site, output):
    home, license_file, resources = external_resources(site)
    source = location("assets")
    cases = json.loads((source / "cases.json").read_text())["cases"]
    case = next((c for c in cases if c["case_id"] == case_id), None)
    if case is None:
        raise ValueError("Unknown dataset case: " + case_id)
    inputs = source / "cases" / case_id
    target = reference(inputs / "layout.gds")
    if target["sha256"] != case["layout_sha256"]:
        raise ValueError("Dataset layout hash changed")
    original = (inputs / "R0.svrf").read_text()
    token = "@LITHO_MODEL_ROOT@"
    if token not in original:
        raise ValueError("R0 recipe must reference @LITHO_MODEL_ROOT@")
    settings = case["measurement"]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
           for v in settings.values()):
        raise ValueError("Positive finite measurement settings required")
    output = Path(output).resolve()
    if not output.is_relative_to(location("runs")):
        raise ValueError("Prepared inputs must be under data/runs")
    output.mkdir(parents=True, exist_ok=False)
    (output / "R0.svrf").write_text(original.replace(token, str(resources)))
    gauges_path = output / "gauges.json"
    freeze_gauges(
        inputs / "layout.gds", gauges_path, case["target_layer"][0],
        case["core_bbox_um"], spacing=settings["spacing_um"],
        corner=settings["corner_approach_um"],
    )
    gauges = json.loads(gauges_path.read_text())
    gauges.update(settings)
    write(gauges_path, gauges)
    refs = {
        "target": target,
        "recipe": reference(output / "R0.svrf"),
        "gauges": reference(gauges_path),
    }
    for index, path in enumerate(sorted(p for p in (resources / "models").rglob("*") if p.is_file())):
        refs[f"model_{index}"] = reference(path)
    tool = site["calibre"]
    environment = {
        "CALIBRE_HOME": str(home), "MGC_HOME": str(home),
        "MGLS_LICENSE_FILE": str(license_file), "LM_LICENSE_FILE": str(license_file),
        "TMPDIR": str(location("cache") / "tmp"),
    }
    if tool.get("vco"):
        environment["USE_CALIBRE_VCO"] = tool["vco"]
    contract = {
        "mode": "physical",
        "target_layer": case["target_layer"][0],
        "mrc_profile_nm": site["mrc_profile_nm"],
        "input_refs": refs,
        "resource_pool": str(location("cache") / f"calibre-slots-{tool['max_concurrent_jobs']}"),
        "max_concurrent_jobs": tool["max_concurrent_jobs"],
        "capacity_timeout": tool["capacity_timeout"],
        "environment": environment,
        "tools": {
            "opc_argv": [str(home / "bin/calibre"), "-drc", "-hier", "-turbo",
                         str(tool["threads"]), "-turbo_litho", str(tool["litho_threads"])],
            "native_argv": [str(home / "bin/calibre"), "-drc", "-hier", "-turbo", str(tool["threads"])],
            "pdl_binary": str(home / "bin/pdl_lib_mgr"),
        },
    }
    value = {
        "schema": "vpevolve.case/1",
        "case": {k: case[k] for k in ("case_id", "target_layer", "pattern_family")},
        "initial_recipe": refs["recipe"], "contract": contract,
    }
    write(output / "case.json", value)
    return output / "case.json"
