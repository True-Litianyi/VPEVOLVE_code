import json, re
from pathlib import Path
import klayout.db as k
from .gauges import region, ref, sha


def _mrc_count(path, expected_nm):
    lines = Path(path).read_text().splitlines()
    assert len(lines) >= 5, "truncated_mrc_header"
    h = lines[2].split()
    assert len(h) >= 3 and h[0].isdigit() and h[1].isdigit(), "bad_mrc_count"
    declared = int(h[0])
    assert int(h[1]) == declared, "truncated_mrc_results"
    found = []
    for i, line in enumerate(lines):
        t = line.split()
        if len(t) == 3 and t[0] in ("p", "e") and t[1].isdigit() and t[2].isdigit():
            n = int(t[2])
            assert len(lines) >= i + 1 + n, "truncated_mrc_geometry"
            assert all(
                len(x.split()) in (2, 4)
                and all(re.fullmatch(r"-?\d+", v) for v in x.split())
                for x in lines[i + 1 : i + 1 + n]
            ), "malformed_mrc_geometry"
            found.append(int(t[1]))
    assert len(found) == declared and len(set(found)) == len(found), (
        "mrc_record_count_mismatch"
    )
    assert re.search(
        r"below\s+" + re.escape(format(expected_nm / 1000, ".2f")) + r"\s+um",
        "\n".join(lines[:8]),
    ), "mrc_profile_threshold_mismatch"
    return declared


def _mrc_hotspots(path, rule, limit=3):
    lines = Path(path).read_text().splitlines()
    precision = float(lines[0].split()[-1])
    assert precision > 0, "mrc_precision_invalid"
    out = []
    for i, line in enumerate(lines):
        t = line.split()
        if (
            len(t) != 3
            or t[0] not in ("p", "e")
            or not t[1].isdigit()
            or not t[2].isdigit()
        ):
            continue
        n = int(t[2])
        coords = []
        for row in lines[i + 1 : i + 1 + n]:
            v = [int(x) for x in row.split()]
            coords.extend([v[j : j + 2] for j in range(0, len(v), 2)])
        xs = [p[0] for p in coords]
        ys = [p[1] for p in coords]
        box = [min(xs), min(ys), max(xs), max(ys)]
        out.append(
            {
                "metric_type": "mask_rule_violation_marker",
                "rule": rule,
                "record_id": int(t[1]),
                "bbox_um": [v / precision for v in box],
                "bbox_center_um": [
                    (box[0] + box[2]) / 2 / precision,
                    (box[1] + box[3]) / 2 / precision,
                ],
                "native_bbox": box,
                "native_precision_per_um": precision,
                "source": ref(path),
                "selection": "first three native records; not severity-ranked",
            }
        )
        if len(out) >= limit:
            break
    return out


def auxiliary_metrics(raw, profile_nm, target_gds, core_bbox_um, target_layer=(9, 0)):
    root = Path(raw["raw_root"] if isinstance(raw, dict) else raw)
    col = root / "remote_collected" if (root / "remote_collected").is_dir() else root
    gds = col / "calibre_results.gds"
    tl, tr = region(target_gds, target_layer)
    l = k.Layout()
    l.read(str(gds))
    assert abs(l.dbu - tl.dbu) < 1e-12, "dbu_mismatch"
    top = l.top_cell()
    rs = {}
    for name, layer in [
        ("target", 30),
        ("nominal", 5),
        ("pv", 6),
        ("sraf", 40),
        ("mask", 102),
    ]:
        i = l.find_layer(layer, 0)
        rs[name] = k.Region() if i is None else k.Region(top.begin_shapes_rec(i))
        rs[name].merge()
        if rs[name].is_empty():
            assert name in ("pv", "sraf"), "aux_required_layer_empty:" + name
            assert (
                isinstance(raw, dict)
                and raw.get("execution_ok") is True
                and raw.get("returncode") == 0
            ), "empty_aux_requires_owned_successful_export_proof"
            rr = raw["process_refs"]["runtime_recipe"]
            pr = raw["process_refs"]["result"]
            assert (
                sha(rr["path"]) == rr["sha256"] and sha(pr["path"]) == pr["sha256"]
            ), "empty_aux_process_source_changed"
            assert json.loads(Path(pr["path"]).read_text())["returncode"] == 0, (
                "empty_aux_failed_process"
            )
            assert (
                raw["three_deck_proof"]["only_three_transport_lines_changed"] is True
                and raw["three_deck_proof"]["runtime_sha256"] == rr["sha256"]
            ), "empty_aux_runtime_proof_missing"
            text = Path(rr["path"]).read_text()
            symbol = "PV_BAND" if name == "pv" else "METAL_SRAF"
            assert re.search(
                r"^DRC CHECK MAP " + symbol + r" " + str(layer) + r"\s*$", text, re.M
            ), "empty_aux_export_map_missing"
            assert re.search(
                r"^" + symbol + r"\s*\{\s*COPY\s+" + symbol + r"\s*\}", text, re.M
            ), "empty_aux_export_check_missing"
    assert (rs["target"] ^ tr).is_empty(), "output_target_geometry_changed"
    core = k.Box(*(round(v / l.dbu) for v in core_bbox_um))
    core_r = k.Region(core)
    pvarea = (rs["pv"] & core_r).area() * l.dbu * l.dbu
    length = 0.0
    for p in tr.each():
        for e in p.each_edge():
            x1, y1, x2, y2 = e.p1.x, e.p1.y, e.p2.x, e.p2.y
            if x1 == x2 and core.left <= x1 <= core.right:
                length += (
                    max(0, min(max(y1, y2), core.top) - max(min(y1, y2), core.bottom))
                    * l.dbu
                )
            elif y1 == y2 and core.bottom <= y1 <= core.top:
                length += (
                    max(0, min(max(x1, x2), core.right) - max(min(x1, x2), core.left))
                    * l.dbu
                )
            else:
                assert x1 == x2 or y1 == y2, "nonmanhattan_target"
    assert length > 0, "empty_target_core"
    printed = rs["nominal"] & rs["sraf"] & core_r
    printed.merge()
    sc = sum(1 for _ in printed.each())
    counts = {}
    refs = {}
    mrc_hotspots = []
    for name in (
        "main_width",
        "main_space",
        "main_sraf_space",
        "sraf_width",
        "sraf_space",
    ):
        matches = list((col / "cali_res").glob("*_mrc_" + name + ".db"))
        assert matches and len({sha(p) for p in matches}) == 1, (
            "missing_or_conflicting_mrc:" + name
        )
        whole_count = _mrc_count(matches[0], profile_nm)
        all_markers = _mrc_hotspots(matches[0], name, limit=whole_count + 1)
        core_markers = [
            m
            for m in all_markers
            if m["bbox_um"][2] >= core_bbox_um[0]
            and m["bbox_um"][0] <= core_bbox_um[2]
            and m["bbox_um"][3] >= core_bbox_um[1]
            and m["bbox_um"][1] <= core_bbox_um[3]
        ]
        counts[name] = len(core_markers)
        refs[name] = {
            "primary": ref(matches[0]),
            "identical_byte_aliases": [ref(p) for p in matches[1:]],
        }
        mrc_hotspots.extend(core_markers[:3])
    return {
        "measurement_valid": True,
        "hard_feasible": sum(counts.values()) == 0 and sc == 0,
        "metrics": {
            "pv_band_area_per_target_edge_um": pvarea / length,
            "mrc_total_result_count": sum(counts.values()),
            "sraf_printability_violation_count": sc,
        },
        "diagnostics": {
            "profile_nm": profile_nm,
            "core_bbox_um": list(core_bbox_um),
            "pv_band_core_area_um2": pvarea,
            "target_edge_length_core_um": length,
            "sraf_printability_violation_area_um2": printed.area() * l.dbu * l.dbu,
            "mrc_counts": counts,
            "mrc_hotspots": mrc_hotspots,
            "mrc_scope": "Native violation record bounding box intersects fixed scoring core, including boundary; whole-context source reports retained.",
            "pv_semantics": "same exported five-corner band area per fixed core target edge length; computable even if infeasible",
        },
        "artifacts": {"result_gds": ref(gds), "target": ref(target_gds), "mrc": refs},
    }
