"""Resolve project paths against a declared repository, never the working directory."""

import json
import os
from pathlib import Path


def project_root():
    explicit = os.environ.get("VPEVOLVE_PROJECT_ROOT")
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "configs/project.json").is_file():
            raise ValueError("invalid_VPEVOLVE_PROJECT_ROOT")
        return root
    for root in Path(__file__).resolve().parents:
        if (root / "configs/project.json").is_file():
            return root
    raise RuntimeError("Set VPEVOLVE_PROJECT_ROOT when using an installed wheel")


def resolve(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root() / path).resolve()


def location(name):
    config = json.loads((project_root() / "configs/project.json").read_text())
    if config.get("schema") != "vpevolve.project/v1":
        raise ValueError("unknown_project_schema")
    return resolve(config["paths"][name])


def asset(name):
    root = location("assets") / "portable"
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("asset_path_escape")
    return path
