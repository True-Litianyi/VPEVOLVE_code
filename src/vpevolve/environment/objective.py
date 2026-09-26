"""Frozen R0 quality constraints, independent of the proposing agent."""

import math

ORDER = (
    "edge_normal_max_epe_nm",
    "edge_normal_top10_mean_epe_nm",
    "edge_normal_mean_epe_nm",
    "pv_band_area_per_target_edge_um",
)
HARD = ("mrc_total_result_count", "sraf_printability_violation_count")


def assess(result, r0, quality_ratio):
    if not math.isfinite(quality_ratio) or quality_ratio < 1:
        raise ValueError("Invalid quality ratio")
    metrics = result["metrics"]
    reasons = []
    if result.get("measurement_valid") is not True:
        reasons.append("invalid_measurement")
    if result.get("hard_feasible") is not True:
        reasons.append("hard_constraints_unverified")
    for key in ORDER + HARD:
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            reasons.append("invalid:" + key)
    if not reasons:
        reasons.extend("violation:" + k for k in HARD if metrics[k] != 0)
        reasons.extend(
            "R0_cap:" + k for k in ORDER[2:] if metrics[k] > quality_ratio * r0[k]
        )
    return {
        "feasible": not reasons,
        "reasons": reasons,
        "rank": [metrics[k] for k in ORDER] if not reasons else None,
    }


def decide(parent, child, r0, quality_ratio):
    before, after = assess(parent, r0, quality_ratio), assess(child, r0, quality_ratio)
    return {
        "retained": after["feasible"]
        and (not before["feasible"] or after["rank"] < before["rank"]),
        "assessment": after,
    }
