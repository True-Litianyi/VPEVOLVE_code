"""Compact decision packets; immutable evidence remains available through tools."""

import copy
import json

from ..environment.kernels.common import digest


def observation_record(observation):
    """Preserve metrics, interventions and evidence status; index detailed geometry."""
    result = copy.deepcopy(observation)
    result["full_observation_sha256"] = digest(observation)
    spatial = result.pop("spatial", None)
    if spatial is not None:
        result["spatial_summary"] = {
            "fixed_focus_responses": spatial.get("fixed_focus_responses", []),
            "new_hotspot_responses": spatial.get("new_hotspot_responses", []),
            "new_hotspots": [
                {
                    k: h[k]
                    for k in (
                        "gauge_id",
                        "hotspot_id",
                        "edge_id",
                        "magnitude_epe_nm",
                        "signed_epe_nm",
                    )
                    if k in h
                }
                for h in spatial.get("new_hotspots", [])
            ],
            "unknown": spatial.get("unknown"),
            "geometry_access": "read_evidence(trial_id, section=spatial); original coordinates and geometry are retained",
        }
    changes = result.get("executed_changes", {})
    if isinstance(changes, dict) and changes.get("global_diff") == result.get(
        "actual_diff"
    ):
        result.pop("actual_diff", None)
    return result


def decision_packet(value):
    """Expand each distinct measured observation once, with explicit references."""
    evidence = {}

    def visit(item):
        if isinstance(item, list):
            return [visit(v) for v in item]
        if not isinstance(item, dict):
            return item
        result = {}
        for key, val in item.items():
            if key in {"verified_observations", "reviewed_observations"}:
                refs = []
                for observation in val:
                    identity = observation["id"] + ":" + digest(observation)[:12]
                    evidence[identity] = observation_record(observation)
                    refs.append(identity)
                result[key + "_refs"] = refs
            else:
                result[key] = visit(val)
        return result

    context = visit(value)
    return {
        "context": context,
        "observations": evidence,
        "interpretation": "Judgments are revisable interpretations; observations are measured records. References resolve in observations. Full evidence remains available through read_evidence.",
    }


def render_packet(value):
    return json.dumps(decision_packet(value), ensure_ascii=False, separators=(",", ":"))
