"""Extract comparable controls from a recipe and its local-rule overlay."""

import base64
import json

from ...environment.kernels.operations import catalog
from ...environment.kernels.recipe_compiler import unpack


def groups(recipe):
    # Restore the base recipe before comparing editable controls.
    prefix = "// VPE_LOCAL_STATE_V1 "
    if recipe.startswith(prefix):
        first, clean = recipe.split("\n", 1)
        state = json.loads(base64.b64decode(first[len(prefix) :], validate=True))
        if set(state) != {"rules", "changes"}:
            raise ValueError("Invalid historical overlay metadata")
        for change in reversed(state["changes"]):
            if clean.count(change["new"]) != 1:
                raise ValueError("Historical overlay restoration mismatch")
            clean = clean.replace(change["new"], change["old"], 1)
        local = state["rules"]
    else:
        clean, local = unpack(recipe)
    result = {}
    for row in catalog(clean):
        result.setdefault(row["scope"] + "|" + row["command"], []).append(row["line"])
    return result, [
        {
            "pattern_sha256": r["pattern_ref"]["sha256"],
            "feedback_factor": r["feedback_factor"],
        }
        for r in local
    ]
