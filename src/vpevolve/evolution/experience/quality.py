"""Opt-in three-slot retrieval for Max, Mean and contrary measured responses.

These scores allocate context, not physical predictions or acceptance decisions.
The 1% relative Mean threshold is a retrieval heuristic, not significance testing.
"""

import math

from ...environment.kernels.common import digest
from ...environment.objective import ORDER

MEAN_RELATIVE_GAIN = 0.01
MAX_TOLERANCE_NM = 1e-8


def _relative(card, metric):
    f = card["facts"]
    before, after = f["before"].get(metric), f["after"].get(metric)
    if any(
        type(x) not in (int, float) or not math.isfinite(x) for x in (before, after)
    ):
        return None
    return (before - after) / max(0.001, abs(before))


def _background(card):
    # The export's numeric projection omits some commands and local state. The
    # complete parent recipe hash prevents treating these backgrounds as equal.
    return [
        card["parent_settings"],
        card.get("evidence", {}).get("parent_recipe", {}).get("sha256"),
        card["context"]["target_layer"],
        card["context"].get("metric_contract"),
        card["context"].get("family"),
    ]


def _signature(card):
    f = card["facts"]
    return digest(
        [
            _background(card),
            f["changes"],
            f.get("local_rule_change"),
            f.get("local_action"),
            f.get("historical_feasible"),
            "positive" if f["gain_nm"] > MAX_TOLERANCE_NM else "nonpositive",
            # Equal interventions can have contrary quality responses across
            # source geometries; never deduplicate away the Mean objective.
            (_relative(card, ORDER[2]) or 0.0) >= MEAN_RELATIVE_GAIN,
        ]
    )


def quality_diverse(pool, current_metrics, stage, limit):
    """Return selected pool entries, or None for exact legacy response fallback."""

    def feasible(item):
        return item[0]["facts"].get("historical_feasible") is True

    def mean_eligible(item):
        c = item[0]
        gain = _relative(c, ORDER[2])
        return (
            feasible(item)
            and c["facts"]["gain_nm"] >= -MAX_TOLERANCE_NM
            and gain is not None
            and gain >= MEAN_RELATIVE_GAIN
        )

    means = [x for x in pool if mean_eligible(x)]
    if not means:
        return None

    def rank(item, objective):
        c, match, _ = item
        f = c["facts"]
        distance = abs(
            math.log(
                max(0.001, f["before"][ORDER[0]])
                / max(0.001, current_metrics[ORDER[0]])
            )
        )
        compatibility = 0.5 + 0.5 * match["matched_fraction"]
        gains = [_relative(c, k) or 0.0 for k in (ORDER[0], ORDER[2])]
        gain = (
            gains[0]
            if objective == "max"
            else gains[1]
            if objective == "mean"
            else max(abs(x) for x in gains)
        )
        return (
            stage == "local"
            and bool(f.get("local_rule_change") or f.get("local_action")),
            gain * compatibility / (1 + distance) ** 3,
            match["matched_fraction"],
            c["id"],
        )

    positives = sorted(
        [
            x
            for x in pool
            if feasible(x) and x[0]["facts"]["gain_nm"] > MAX_TOLERANCE_NM
        ],
        key=lambda x: rank(x, "max"),
        reverse=True,
    )
    means.sort(key=lambda x: rank(x, "mean"), reverse=True)
    others = sorted(
        [
            x
            for x in pool
            if x[0]["facts"]["gain_nm"] <= MAX_TOLERANCE_NM
            or x[0]["facts"].get("historical_feasible") is False
        ],
        key=lambda x: rank(x, "other"),
        reverse=True,
    )
    chosen, seen = [], set()

    def add(item):
        signature = _signature(item[0])
        if signature in seen or len(chosen) >= limit:
            return False
        chosen.append(item)
        seen.add(signature)
        return True

    if positives:
        add(positives[0])
    add(means[0])
    # If a single observation fills both objectives, prefer another productive
    # parent condition before redundant evidence of the same intervention.
    if len(chosen) == 1 and limit > 1:
        background = digest(_background(chosen[0][0]))
        alternatives = means[1:] + positives[1:]
        alternatives.sort(key=lambda x: digest(_background(x[0])) == background)
        for item in alternatives:
            if add(item):
                break
    for item in others:
        if add(item):
            break
    for item in means + positives + others:
        add(item)
    return chosen
