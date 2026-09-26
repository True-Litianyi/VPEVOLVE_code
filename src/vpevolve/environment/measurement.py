"""Explicit paper gauge settings and geometry-based measurements."""

import json
import math
from pathlib import Path

from .kernels.common import reference, verify_ref, write


def freeze(target, output, layer, core, spacing=0.001, corner=0.025):
    from .kernels.gauges import freeze as original

    if (
        len(core) != 4
        or not all(math.isfinite(v) for v in core)
        or core[0] >= core[2]
        or core[1] >= core[3]
    ):
        raise ValueError("invalid_core")
    if spacing <= 0 or corner < 0:
        raise ValueError("invalid_gauge_spacing")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    value = original(
        str(Path(target).resolve()),
        output,
        spacing_um=spacing,
        core_bbox_um=core,
        target_layer=(layer, 0),
    )
    value.update(
        corner_approach_um=corner,
        endpoint_rule=f"Fixed {corner * 1000:g} nm exclusion at both original target edge ends; corners separate.",
    )
    write(output, value)
    return {
        "gauges_ref": reference(Path(output).resolve()),
        "edges": len(value["edges"]),
        "core_bbox_um": core,
    }


def measure(raw_root, target, gauges, output, profile_nm=20):
    from .kernels.contours import auxiliary_metrics
    from .kernels.gauges import analyze

    root = Path(raw_root).resolve()
    g = json.loads(Path(gauges).read_text())
    verify_ref(g["target"])
    if reference(Path(target).resolve())["sha256"] != g["target"]["sha256"]:
        raise ValueError("measurement_gauge_target_mismatch")
    raw = (
        json.loads((root / "process-proof.json").read_text())
        if (root / "process-proof.json").exists()
        else str(root)
    )
    nominal = analyze(root / "calibre_results.gds", target, gauges, output_dir=output)
    auxiliary = auxiliary_metrics(
        raw, profile_nm, target, g["core_bbox_um"], tuple(g["target_layer"])
    )
    metrics = {
        k.replace("nominal_", "edge_normal_", 1): v
        for k, v in nominal["metrics"].items()
        if k.startswith("nominal_")
    }
    metrics.update(auxiliary["metrics"])
    d = nominal["diagnostics"]
    valid = (
        auxiliary["measurement_valid"]
        and d["missing_crossing_count"] == 0
        and d["nearest_tie_count"] == 0
        and all(v is not None for v in metrics.values())
    )
    result = {
        "measurement_valid": bool(valid),
        "hard_feasible": auxiliary["hard_feasible"],
        "metrics": metrics,
        "hotspots": nominal["hotspots"],
        "corner_deviation": nominal["corner_deviation"],
        "diagnostics": {"normal": d, "auxiliary": auxiliary["diagnostics"]},
        "result_gds_ref": reference(root / "calibre_results.gds"),
        "gauges_ref": reference(Path(gauges).resolve()),
        "artifacts": {
            "normal": nominal["artifacts"],
            "auxiliary": auxiliary["artifacts"],
        },
    }
    write(Path(output) / "combined-measurement.json", result)
    return result


def geometry_repeat(first, second):
    import klayout.db as k

    def layers(ref):
        l = k.Layout()
        l.read(str(verify_ref(ref)))
        top = l.top_cell()
        out = {}
        for layer in (30, 101, 102, 40, 5, 6):
            i = l.find_layer(layer, 0)
            out[layer] = k.Region() if i is None else k.Region(top.begin_shapes_rec(i))
            out[layer].merge()
            if layer in (30, 101, 102, 5) and out[layer].is_empty():
                raise ValueError("required_repeat_layer_missing:" + str(layer))
        return l.dbu, out

    ad, a = layers(first)
    bd, b = layers(second)
    if ad != bd:
        raise ValueError("repeat_dbu_changed")
    result = {str(layer): (a[layer] ^ b[layer]).is_empty() for layer in a}
    return {"pass": all(result.values()), "xor_empty": result}


def fixed_gauge_responses(parent, result, hotspots):
    """Signed before/after values at identical gauges, loading each array once."""
    cache = {}
    if parent.get("gauges_ref") != result.get("gauges_ref"):
        raise ValueError("fixed_focus_contract_changed")

    def value(measurement, gauge_id):
        match = next(
            (
                h
                for h in measurement["hotspots"]
                if h.get("gauge_id", h.get("hotspot_id")) == gauge_id
            ),
            None,
        )
        if match is not None:
            return float(match["signed_epe_nm"])
        import numpy as np

        refs = measurement["artifacts"]["normal"]
        key = refs["all_gauge_values"]["sha256"]
        if key not in cache:
            frozen = json.loads(verify_ref(refs["frozen_gauges"]).read_text())
            with np.load(
                verify_ref(refs["all_gauge_values"]), allow_pickle=False
            ) as values:
                cache[key] = {
                    frozen["edges"][int(edge)]["edge_id"]
                    + ":"
                    + format(float(offset), ".10f"): float(signed)
                    for edge, offset, signed in zip(
                        values["edge_index"],
                        values["offset_um"],
                        values["signed_epe_nm"],
                    )
                }
        if gauge_id in cache[key]:
            return cache[key][gauge_id]
        raise ValueError("fixed_focus_gauge_missing")

    rows = []
    for hotspot in hotspots:
        gauge_id = hotspot.get("gauge_id", hotspot.get("hotspot_id"))
        row = {"gauge_id": gauge_id, "edge_id": hotspot["edge_id"]}
        try:
            before, after = value(parent, gauge_id), value(result, gauge_id)
            if not math.isfinite(before) or not math.isfinite(after):
                raise ValueError("invalid_fixed_focus_measurement")
            row.update(
                before_signed_epe_nm=before,
                after_signed_epe_nm=after,
                absolute_epe_gain_nm=abs(before) - abs(after),
                sign_flipped=before * after < 0,
            )
        except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
            row["unknown"] = str(exc)
        rows.append(row)
    return rows


def fixed_focus_gain(parent, result, hotspot):
    row = fixed_gauge_responses(parent, result, [hotspot])[0]
    if "unknown" in row:
        raise ValueError(row["unknown"])
    return row["absolute_epe_gain_nm"]
