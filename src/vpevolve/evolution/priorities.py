"""Measured inputs to action ranking, with no automatic optimizer or stage switch."""

from functools import lru_cache
from importlib.resources import files

import numpy as np

from ..environment.kernels.common import load, verify_ref
from ..environment.kernels.operations import catalog
from ..environment.kernels.recipe_compiler import strip, unpack
from ..environment.objective import ORDER
from .actions import rule_id


def control_settings(deck):
    """Full editable projection; source retrieval intentionally has a narrower one."""
    settings = {}
    for row in catalog(unpack(deck)[0]):
        settings.setdefault(row["scope"] + "|" + row["command"], []).append(row["line"])
    return settings


@lru_cache(maxsize=16)
def edge_tail(values_path, values_sha, gauges_path, gauges_sha):
    gauges = load(verify_ref({"path": gauges_path, "sha256": gauges_sha}))
    with np.load(
        verify_ref({"path": values_path, "sha256": values_sha}), allow_pickle=False
    ) as data:
        errors = np.abs(data["signed_epe_nm"])
        index = data["edge_index"]
        if not np.isfinite(errors).all() or not errors.size:
            raise ValueError("Valid nonempty fixed-gauge errors required")
        count = len(gauges["edges"])
        maxima = np.full(count, -np.inf)
        np.maximum.at(maxima, index, errors)
        sums = np.bincount(index, weights=errors, minlength=count)
        order = np.argsort(-maxima, kind="stable")[:6]
        rows = [
            {
                "edge_id": gauges["edges"][i]["edge_id"],
                "max_epe_nm": float(maxima[i]),
                "contribution_to_global_mean_nm": float(sums[i] / errors.size),
            }
            for i in order
            if np.isfinite(maxima[i])
        ]
        return {
            "worst_distinct_edges": rows,
            "worst_edge_only_max_gain_ceiling_nm": rows[0]["max_epe_nm"]
            - rows[1]["max_epe_nm"]
            if len(rows) > 1
            else None,
            "top_six_edges_mean_contribution_nm": sum(
                row["contribution_to_global_mean_nm"] for row in rows
            ),
            "assumption": "Other edges remain unchanged. A rule selects only part of one source edge; even removing all error on six entire edges cannot remove more than their listed Mean contribution under this assumption. Optical side effects elsewhere remain possible.",
        }


def measured_priorities(evidence, current, recipe):
    current_deck = verify_ref(recipe).read_text()
    current_settings = control_settings(current_deck)
    current_rules = {rule_id(r): r for r in strip(current_deck)[1]}
    local, global_rows, mean_repairs = [], [], []
    ordered = sorted(evidence.values(), key=lambda e: int(e["id"].split("-")[-1]))
    for e in ordered:
        # Failed measurements never generate sensitivities or physical advice.
        if e.get("measurement_valid") is not True:
            continue
        changes = e["executed_changes"]
        parent_deck = verify_ref(e["parent_recipe"]).read_text()
        child_deck = verify_ref(e["child_recipe"]).read_text()
        before_settings, after_settings = (
            control_settings(parent_deck),
            control_settings(child_deck),
        )
        gains = {key: e["before"][key] - e["after"][key] for key in ORDER}
        changed = {
            key: {"before": before_settings.get(key), "after": after_settings.get(key)}
            for key in sorted(before_settings.keys() | after_settings.keys())
            if before_settings.get(key) != after_settings.get(key)
        }
        if changed:
            differences = [
                key
                for key in before_settings.keys() | current_settings.keys()
                if key not in changed
                and before_settings.get(key) != current_settings.get(key)
            ]
            row = {
                "trial_id": e["id"],
                "changes": changed,
                "metric_gains": gains,
                "retained": e["decision"]["retained"],
                "feasible": e["decision"]["assessment"]["feasible"],
                "untested_background_controls": sorted(differences),
                "exact_parent_is_current": e["parent_recipe"]["sha256"]
                == recipe["sha256"],
            }
            global_rows.append(row)
            if gains[ORDER[2]] > 0 and not e["decision"]["retained"]:
                mean_repairs.append(row)
        else:
            if changes.get("feedback_rules_before") != changes.get(
                "feedback_rules_after"
            ):
                continue
            before = {rule_id(r): r for r in changes.get("local_rules_before", [])}
            after = {rule_id(r): r for r in changes.get("local_rules_after", [])}
            edited = [
                key
                for key in before.keys() | after.keys()
                if before.get(key) != after.get(key)
            ]
            if len(edited) != 1 or edited[0] not in after:
                continue
            key = edited[0]
            step = after[key]["delta_nm"] - before.get(key, {}).get("delta_nm", 0)
            if not step:
                continue
            focus = after[key]["focus_um"]
            responses = []
            for response in e.get("spatial", {}).get("fixed_focus_responses", []):
                # Only exact tracked gauges are reported, never a new worst point.
                responses.append(
                    {
                        "gauge_id": response["gauge_id"],
                        "before_signed_epe_nm": response["before_signed_epe_nm"],
                        "after_signed_epe_nm": response["after_signed_epe_nm"],
                        "absolute_gain_nm": response["absolute_epe_gain_nm"],
                    }
                )
            local.append(
                {
                    "trial_id": e["id"],
                    "rule_id": key,
                    "focus_um": focus,
                    "tested_increment_nm": step,
                    "metric_gains": gains,
                    "fixed_gauge_responses": responses,
                    "rule_still_active": key in current_rules,
                    "current_total_displacement_nm": current_rules.get(key, {}).get(
                        "delta_nm"
                    ),
                    "global_controls_unchanged_since_test": before_settings
                    == current_settings,
                    "exact_child_is_current": e["child_recipe"]["sha256"]
                    == recipe["sha256"],
                    "other_local_rules_unchanged": {
                        k: v for k, v in after.items() if k != key
                    }
                    == {k: v for k, v in current_rules.items() if k != key},
                    "remaining_absolute_capacity_nm": 6
                    - abs(current_rules[key]["delta_nm"])
                    if key in current_rules
                    else None,
                    "per_change_limit_nm": 2,
                }
            )
    normal = current.get("artifacts", {}).get("normal", {})
    values, gauges = normal.get("all_gauge_values"), normal.get("frozen_gauges")
    tail = (
        edge_tail(values["path"], values["sha256"], gauges["path"], gauges["sha256"])
        if values and gauges
        else {"available": False}
    )
    return {
        "parent_sha256": recipe["sha256"],
        "distinct_edge_tail": tail,
        "local_response_history": local[-6:],
        "global_response_history": global_rows[-6:],
        "unretained_mean_improvements": mean_repairs[-2:],
        "interpretation": "Observed contrasts, not predicted gains. An unchanged command name is not an unchanged intervention: match the complete feedback vector, movement cap, fragmentation and local state. Current-parent flags qualify reuse, never prove causality. Agent and experience choose the next executable experiment.",
    }


def priority_guidance():
    return files("vpevolve.evolution").joinpath("skills/priorities.md").read_text()
