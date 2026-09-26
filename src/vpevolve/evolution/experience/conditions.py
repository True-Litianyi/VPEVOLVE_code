"""Expose the measured recipe conditions behind an imported source contrast."""

import copy
from functools import lru_cache

from ...environment.kernels.common import verify_ref
from .recipe_context import groups


@lru_cache(maxsize=512)
def recipe_state(path, sha256):
    """Historical artifacts are immutable and addressed by their verified hash."""
    return groups(verify_ref({"path": path, "sha256": sha256}).read_text())


def source_recipe_context(evidence):
    """Keep unchanged source controls visible without prescribing target values."""
    if (
        not evidence.get("id", "").startswith("source:")
        or "parent_settings" not in evidence
        or evidence.get("status") != "measured"
        or evidence.get("measurement_valid") is not True
    ):
        return None
    parent_ref, child_ref = evidence["parent_recipe"], evidence["child_recipe"]
    parent, parent_rules = recipe_state(parent_ref["path"], parent_ref["sha256"])
    child, child_rules = recipe_state(child_ref["path"], child_ref["sha256"])
    for key, lines in evidence["parent_settings"].items():
        if parent.get(key, []) != lines:
            raise ValueError("Source parent settings differ from verified recipe")
    changes = {
        key: {"before": parent.get(key, []), "after": child.get(key, [])}
        for key in sorted(parent.keys() | child.keys())
        if parent.get(key, []) != child.get(key, [])
    }
    if changes != evidence["changes"]:
        raise ValueError("Source changes differ from verified recipe")
    # Include every imported parent control, plus edits outside the narrower
    # retrieval projection (for example an SRAF command). Empty lists mean the
    # command was absent; unrelated unimported controls are not implied absent.
    keys = sorted(evidence["parent_settings"].keys() | changes.keys())
    return copy.deepcopy(
        {
            "parent_recipe": parent_ref,
            "child_recipe": child_ref,
            "parent_settings": {key: parent.get(key, []) for key in keys},
            "child_settings": {key: child.get(key, []) for key in keys},
            "changes": changes,
            "local_rules": {"parent": parent_rules, "child": child_rules},
            "settings_scope": "All imported parent controls and every actual edited command; other recipe contents remain bound by the recipe hashes. Local rules retain source pattern hashes and feedback factors, not target assets.",
            "interpretation": "These are measured source conditions, not target defaults. Unchanged controls are part of that contrast. A different target background requires validation; this does not prove transfer or parameter causality.",
        }
    )
