"""Relocate input references without changing physical measurement definitions."""

import copy
import json
from pathlib import Path
from .kernels.common import reference, write


def relocate_gauges(source, target, output):
    original = json.loads(Path(source).read_text())
    target_ref = reference(Path(target).resolve())
    if target_ref["sha256"] != original["target"]["sha256"]:
        raise ValueError("relocated_gauge_target_changed")
    relocated = copy.deepcopy(original)
    relocated["target"] = target_ref
    write(output, relocated)
    return reference(Path(output).resolve())
