"""Frozen target-to-corresponding-contour distance, not normal EPE.
Pure offline functions; no model, execution, collection, or mutable run state.
"""

import json, re
from pathlib import Path
import numpy as np
import klayout.db as k
from .gauges import freeze as _freeze, region, ref, sha


def freeze(
    target_gds,
    output,
    spacing_um=0.001,
    core_bbox_um=(1.0, 1.0, 19.0, 19.0),
    search_radius_um=0.2,
    target_layer=(9, 0),
):
    f = _freeze(
        target_gds,
        output,
        spacing_um,
        core_bbox_um,
        search_radius_um,
        target_layer=target_layer,
    )
    f.update(
        schema="vpevolve.fixed_target_deviation_gauges/v3",
        primary_metric="target_to_uniquely_overlapping_nominal_feature_boundary_distance",
        primary_endpoint_rule="every original edge start vertex plus half-spacing lattice; no trimming",
        normal_diagnostic_endpoint_trim_um=0.010,
    )
    Path(output).write_text(json.dumps(f, indent=2) + "\n")
    return f


def _segs(poly, dbu):
    return np.array(
        [
            (e.p1.x * dbu, e.p1.y * dbu, e.p2.x * dbu, e.p2.y * dbu)
            for e in poly.each_edge()
        ],
        float,
    )


def _nearest(points, segs):
    best = np.full(len(points), np.inf)
    closest = np.zeros((len(points), 2))
    segment_index = np.full(len(points), -1, int)
    for j, s in enumerate(segs):
        u = s[2:] - s[:2]
        n2 = np.dot(u, u)
        if n2 == 0:
            continue
        t = np.clip(((points - s[:2]) * u).sum(axis=1) / n2, 0, 1)
        q = s[:2] + t[:, None] * u
        d2 = ((points - q) ** 2).sum(axis=1)
        win = d2 < best
        best[win] = d2[win]
        closest[win] = q[win]
        segment_index[win] = j
    return np.sqrt(best), closest, segment_index


def _clip_limits(a, b, core):
    lo, hi = 0.0, 1.0
    d = b - a
    for ax in (0, 1):
        if abs(d[ax]) < 1e-15:
            if a[ax] < core[ax] - 1e-12 or a[ax] > core[ax + 2] + 1e-12:
                return None
        else:
            v = sorted(((core[ax] - a[ax]) / d[ax], (core[ax + 2] - a[ax]) / d[ax]))
            lo = max(lo, v[0])
            hi = min(hi, v[1])
    return (max(0.0, lo), min(1.0, hi)) if lo <= hi + 1e-12 else None


def _fixed_ts(a, b, spacing, core):
    length = np.linalg.norm(b - a)
    clip = _clip_limits(a, b, core)
    if clip is None or not length:
        return np.array([])
    lo, hi = np.array(clip) * length
    ts = np.r_[0.0, np.arange(spacing / 2, length, spacing)]
    # Add the exact fixed core-edge intersections, excluding original end vertex
    # because it occurs as the next ring edge's start exactly once.
    ts = np.r_[ts, *[v for v in (lo, hi) if 0 < v < length - 1e-12]]
    ts = np.unique(np.round(ts, 12))
    return ts[(ts >= lo - 1e-12) & (ts <= hi + 1e-12)]


def _sample_segments(segs, spacing, core):
    out = []
    for s in segs:
        d = s[2:] - s[:2]
        length = np.linalg.norm(d)
        if length == 0:
            continue
        ts = _fixed_ts(s[:2], s[2:], spacing, core)
        pts = s[:2] + ts[:, None] * d / length
        out.extend(pts)
    return np.array(out, float).reshape(-1, 2)


def analyze(
    result_gds,
    target_gds,
    frozen_gauges_path,
    audit_path=None,
    output_dir=None,
    baseline_hotspots_path=None,
):
    f = json.loads(Path(frozen_gauges_path).read_text())
    assert sha(target_gds) == f["target"]["sha256"], "target_identity_changed"
    tl, tr = region(target_gds, tuple(f["target_layer"]))
    cl, cr = region(result_gds, (5, 0))
    assert abs(tl.dbu - cl.dbu) < 1e-12 and abs(tl.dbu - f["dbu_um"]) < 1e-12, (
        "dbu_changed"
    )
    tp = list(tr.each())
    cp = list(cr.each())
    mapping = []
    used = {}
    edge_feature = {}
    csegs = {}
    tsegs = {}
    problems = []
    core = f["core_bbox_um"]
    required = {
        fi
        for fi, p in enumerate(tp)
        if any(_clip_limits(s[:2], s[2:], core) is not None for s in _segs(p, tl.dbu))
    }
    for fi, p in enumerate(tp):
        hits = [
            ci
            for ci, q in enumerate(cp)
            if p.bbox().overlaps(q.bbox())
            and not (k.Region(p) & k.Region(q)).is_empty()
        ]
        mapping.append({"target_feature_index": fi, "contour_feature_indices": hits})
        if fi not in required:
            continue
        if len(hits) != 1:
            problems.append(
                {
                    "target_feature_index": fi,
                    "reason": "missing_or_split_correspondence",
                    "matches": hits,
                }
            )
            continue
        ci = hits[0]
        if ci in used:
            problems.append(
                {
                    "target_feature_index": fi,
                    "reason": "merged_correspondence",
                    "also_target": used[ci],
                }
            )
        used[ci] = fi
        csegs[fi] = _segs(cp[ci], cl.dbu)
        tsegs[fi] = _segs(p, tl.dbu)
        for s in tsegs[fi]:
            edge_feature[tuple(np.round(s, 10))] = fi
    core_box = k.Box(*(round(v / cl.dbu) for v in core))
    extras = [
        i
        for i, p in enumerate(cp)
        if i not in used and not (k.Region(p) & k.Region(core_box)).is_empty()
    ]
    halo_extras = [i for i in range(len(cp)) if i not in used and i not in extras]
    artifacts = {
        "target": ref(target_gds),
        "nominal_contour_and_mask": ref(result_gds),
        "frozen_gauges": ref(frozen_gauges_path),
        "measurement_module": ref(__file__),
    }
    sem = {
        "primary": "maximum fixed target-to-uniquely-corresponding nominal contour boundary Euclidean distance",
        "canonical": "max_nominal_contour_deviation_nm",
        "legacy_compatibility_alias": "nominal_max_epe_nm means contour deviation ONLY in this schema",
        "not_normal_epe": True,
        "not_continuous_hausdorff": True,
        "sampling": "original target edge start vertices plus frozen half-spacing lattice and exact core boundary intersections; no endpoint trimming; one vertex per ring start",
        "distance": "unsigned exact point-to-piecewise-linear-GDS-segment minimum within uniquely overlapping connected contour feature",
        "classes": "all core original straight edges, line ends, jogs, and exact vertices/corner neighborhoods; labels are topology candidates",
        "hotspot_top10": "greedy descending distinct sampled hotspots separated >=0.05um, fixed tie order by gauge index",
        "reverse": "independent contour-to-corresponding-target sampled diagnostic; not the primary fixed target denominator",
    }
    if problems or extras:
        return {
            "schema": "vpevolve.contour_deviation/v3",
            "measurement_valid": False,
            "primary_measurement_valid": False,
            "geometry_feasible": False,
            "hard_feasible": None,
            "metrics": {},
            "hotspots": [],
            "artifacts": artifacts,
            "metric_semantics": sem,
            "diagnostics": {
                "correspondence_errors": problems,
                "unmatched_contour_features": extras,
                "feature_mapping": mapping,
            },
        }
    chunks = []
    coords = []
    near = []
    edgeids = []
    offsets = []
    classes = []
    features = []
    core = f["core_bbox_um"]
    spacing = f["spacing_um"]
    for ei, e in enumerate(f["edges"]):
        a = np.array(e["a_um"])
        b = np.array(e["b_um"])
        length = e["length_um"]
        ts = _fixed_ts(a, b, spacing, core)
        if not len(ts):
            continue
        fi = edge_feature[tuple(np.round(np.r_[a, b], 10))]
        pts = a + ts[:, None] * (b - a) / length
        dist, closest, _ = _nearest(pts, csegs[fi])
        chunks.append(dist * 1000)
        coords.append(pts)
        near.append(closest)
        edgeids.extend([ei] * len(ts))
        offsets.extend(ts)
        features.extend([fi] * len(ts))
        classes.extend(
            [
                "corner_or_endpoint" if min(t, length - t) < 0.010 else e["edge_class"]
                for t in ts
            ]
        )
    values = np.concatenate(chunks)
    points = np.concatenate(coords)
    closest = np.concatenate(near)
    primary_valid = bool(len(values) and np.isfinite(values).all())
    order = np.argsort(-values, kind="stable")
    hotspots = []

    def make(i):
        e = f["edges"][edgeids[i]]
        fi = features[i]
        bb = tp[fi].bbox()
        p = points[i]
        q = closest[i]
        gid = e["edge_id"] + ":" + format(offsets[i], ".10f")
        normal = (
            np.array([-(e["b_um"][1] - e["a_um"][1]), e["b_um"][0] - e["a_um"][0]])
            / e["length_um"]
        )
        axis = 0 if normal[0] == 0 else 1
        cross = 1 - axis
        allts = np.concatenate([_segs(poly, tl.dbu) for poly in tp])
        hit = (p[axis] >= np.minimum(allts[:, axis], allts[:, axis + 2])) & (
            p[axis] < np.maximum(allts[:, axis], allts[:, axis + 2])
        )
        ss = allts[hit]
        pos = ss[:, cross] + (p[axis] - ss[:, axis]) * (
            ss[:, cross + 2] - ss[:, cross]
        ) / (ss[:, axis + 2] - ss[:, axis])
        d = (pos - p[cross]) * normal[cross]
        inside = d[d < -tl.dbu / 2]
        outside = d[d > tl.dbu / 2]
        return {
            "hotspot_id": gid,
            "gauge_id": gid,
            "edge_id": e["edge_id"],
            "metric_type": "target_to_corresponding_contour_distance",
            "x_um": float(p[0]),
            "y_um": float(p[1]),
            "deviation_nm": float(values[i]),
            "magnitude_epe_nm": float(values[i]),
            "signed_epe_nm": None,
            "category": classes[i],
            "parent_edge_class": e["edge_class"],
            "target_feature_index": fi,
            "target_feature_bbox_um": [
                bb.left * tl.dbu,
                bb.bottom * tl.dbu,
                bb.right * tl.dbu,
                bb.top * tl.dbu,
            ],
            "target_edge_length_um": e["length_um"],
            "target_edge_endpoints_um": [e["a_um"], e["b_um"]],
            "closest_contour_point_um": q.tolist(),
            "contour_displacement_um": (q - p).tolist(),
            "normal": normal.tolist(),
            "normal_ray_target_width_um": float(-inside.max()) if len(inside) else None,
            "normal_ray_target_space_um": float(outside.min())
            if len(outside)
            else None,
            "local_feature_semantics": "first inward/outward target ray crossing, diagnostic not MRC rule",
        }

    for i in order:
        if any(
            np.sum((points[i] - np.array([h["x_um"], h["y_um"]])) ** 2)
            < f["hotspot_separation_um"] ** 2
            for h in hotspots
        ):
            continue
        hotspots.append(make(i))
        if len(hotspots) == 10:
            break
    reverse_values = []
    for fi, ss in csegs.items():
        pts = _sample_segments(ss, spacing, core)
        if len(pts):
            rv, _, _ = _nearest(pts, tsegs[fi])
            reverse_values.extend(rv * 1000)
    metrics = {
        "max_nominal_contour_deviation_nm": float(values.max()),
        "top10_mean_nominal_contour_deviation_nm": float(
            np.mean([h["deviation_nm"] for h in hotspots])
        )
        if len(hotspots) == 10
        else None,
        "mean_nominal_contour_deviation_nm": float(values.mean()),
        "p95_nominal_contour_deviation_nm": float(np.quantile(values, 0.95)),
        "nominal_contour_deviation_ratio_over_5nm": float((values > 5).mean()),
    }
    for old, new in [
        ("nominal_max_epe_nm", "max_nominal_contour_deviation_nm"),
        ("nominal_top10_mean_epe_nm", "top10_mean_nominal_contour_deviation_nm"),
        ("nominal_mean_epe_nm", "mean_nominal_contour_deviation_nm"),
        ("nominal_p95_epe_nm", "p95_nominal_contour_deviation_nm"),
        (
            "nominal_violation_ratio_over_5nm",
            "nominal_contour_deviation_ratio_over_5nm",
        ),
    ]:
        metrics[old] = metrics[new]
    metrics.update(
        pv_band_area_per_target_edge_um=None,
        mrc_total_result_count=None,
        sraf_printability_violation_count=None,
    )
    diag = {
        "gauge_count": len(values),
        "missing_count": int((~np.isfinite(values)).sum()),
        "unique_feature_correspondences": len(used),
        "required_core_target_features": len(required),
        "halo_only_unmatched_contour_features": halo_extras,
        "unmatched_contour_features": extras,
        "core_bbox_um": core,
        "dbu_um": tl.dbu,
        "spacing_um": spacing,
        "sampling_error_bound_nm": spacing * 1000 / 2,
        "sampling_error_bound_note": "distance-to-fixed-boundary is 1-Lipschitz; <=half-spacing interior discretization error, exact vertices included; no claim GDS approximates continuous lithography exactly",
        "category_counts": {
            c: int(sum(z == c for z in classes)) for c in sorted(set(classes))
        },
        "reverse_contour_to_target": {
            "sample_count": len(reverse_values),
            "max_deviation_nm": max(reverse_values) if reverse_values else None,
            "missing_count": 0,
        },
        "normal_epe": "independent diagnostic module fixed-normal hotspot diagnostics; missing normal crossings never substituted in primary",
    }
    o = {
        "schema": "vpevolve.contour_deviation/v3",
        "primary_measurement_valid": primary_valid,
        "epe_measurement_valid": primary_valid,
        "measurement_valid": primary_valid,
        "geometry_feasible": True,
        "hard_feasible": None,
        "metrics": metrics,
        "hotspots": hotspots,
        "artifacts": artifacts,
        "metric_semantics": sem,
        "diagnostics": diag,
    }
    if baseline_hotspots_path:
        base = json.loads(Path(baseline_hotspots_path).read_text())
        wanted = {h["gauge_id"] for h in base["hotspots"]}
        found = {}
        for i in range(len(values)):
            gid = f["edges"][edgeids[i]]["edge_id"] + ":" + format(offsets[i], ".10f")
            if gid in wanted:
                found[gid] = i
        o["fixed_hotspot_tracks"] = [
            dict(
                h,
                current_deviation_nm=float(values[found[h["gauge_id"]]])
                if h["gauge_id"] in found
                else None,
                gauge_present=h["gauge_id"] in found,
            )
            for h in base["hotspots"]
        ]
        artifacts["baseline_hotspots"] = ref(baseline_hotspots_path)
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "fixed-gauge-deviation.npz",
            deviation_nm=values,
            points_um=points,
            closest_contour_um=closest,
            edge_index=np.array(edgeids),
            offset_um=np.array(offsets),
            feature_index=np.array(features),
        )
        artifacts["all_gauge_values"] = ref(out / "fixed-gauge-deviation.npz")
        (out / "measurement.json").write_text(
            json.dumps(o, indent=2, allow_nan=False) + "\n"
        )
    return o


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
