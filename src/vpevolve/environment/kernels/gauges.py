"""Offline fixed target normal gauges. No execution, collection, or model API.
Signed EPE is nearest direction-compatible contour intersection; NOT continuous max.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import klayout.db as k
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canonical(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def ref(p):
    return {"path": str(p), "sha256": sha(p)}


def region(path, layer):
    l = k.Layout()
    l.read(str(path))
    i = l.find_layer(*layer)
    if i is None:
        raise ValueError("missing_layer:" + str(layer))
    r = k.Region(l.top_cell().begin_shapes_rec(i))
    r.merge()
    if r.is_empty():
        raise ValueError("empty_layer:" + str(layer))
    return l, r


def freeze(
    target_gds,
    output,
    spacing_um=0.001,
    core_bbox_um=(1.0, 1.0, 19.0, 19.0),
    search_radius_um=0.2,
    target_layer=(9, 0),
):
    l, r = region(target_gds, target_layer)
    edges = []
    for p in r.each():
        # KLayout each_edge includes hull and holes with interior consistently right.
        es = list(p.each_edge())
        for j, e in enumerate(es):
            a = [e.p1.x * l.dbu, e.p1.y * l.dbu]
            b = [e.p2.x * l.dbu, e.p2.y * l.dbu]
            if a[0] != b[0] and a[1] != b[1]:
                raise ValueError("non_manhattan_target")
            length = abs(a[0] - b[0]) + abs(a[1] - b[1])
            adjacent = [
                es[(j - 1) % len(es)].length() * l.dbu,
                es[(j + 1) % len(es)].length() * l.dbu,
            ]
            cls = (
                "line_end_candidate"
                if length <= 0.06 + 1e-9 and min(adjacent) >= 0.08 - 1e-9
                else (
                    "sidewall_candidate"
                    if length >= 0.08 - 1e-9
                    else "jog_or_corner_candidate"
                )
            )
            row = {"a_um": a, "b_um": b, "length_um": length, "edge_class": cls}
            row["edge_id"] = canonical(row)[:20]
            edges.append(row)
    edges.sort(key=lambda e: e["edge_id"])
    o = {
        "schema": "vpevolve.fixed_target_normal_gauges/v2",
        "target": ref(target_gds),
        "target_layer": list(target_layer),
        "dbu_um": l.dbu,
        "core_bbox_um": list(core_bbox_um),
        "spacing_um": spacing_um,
        "endpoint_inset_um": l.dbu,
        "corner_approach_um": 0.010,
        "search_radius_um": search_radius_um,
        "nearest_tie_um": l.dbu / 2,
        "hotspot_separation_um": 0.05,
        "edges": edges,
        "pairing_rule": "nearest_direction_compatible_contour_crossing_within_frozen_radius",
        "endpoint_rule": "normal gauges exclude fixed 10nm at both original edge ends; corners reported separately",
        "category_semantics": "deterministic_topology_candidates_not_foundry_classes",
    }
    Path(output).write_text(json.dumps(o, indent=2) + "\n")
    return o


def segments(path):
    l, r = region(path, (5, 0))
    s = np.array(
        [
            (e.p1.x * l.dbu, e.p1.y * l.dbu, e.p2.x * l.dbu, e.p2.y * l.dbu)
            for p in r.each()
            for e in p.each_edge()
        ],
        dtype=float,
    )
    return l, s


def native_rdb(path):
    lines = Path(path).read_text().splitlines()
    recs = []
    cur = None
    remaining = 0
    for ln in lines[4:]:
        z = ln.split()
        if not z:
            continue
        if z[0] == "p" and len(z) == 3:
            cur = {"id": int(z[1]), "polygon": [], "properties": {}}
            recs.append(cur)
            remaining = int(z[2])
        elif cur is not None and z[0] != "CN":
            if len(z) == 2 and z[0] in (
                "max",
                "min",
                "max_magnitude",
                "min_magnitude",
                "average_magnitude",
                "average",
            ):
                cur["properties"][z[0]] = float(z[1])
            elif len(z) == 2:
                try:
                    cur["polygon"].append([int(z[0]), int(z[1])])
                    remaining -= 1
                except ValueError:
                    pass
    vals = [
        r["properties"]["max_magnitude"] * 1000
        for r in recs
        if "max_magnitude" in r["properties"]
    ]
    return {
        "source": ref(path),
        "record_count": len(recs),
        "max_of_reported_max_magnitude_nm": max(vals) if vals else None,
        "complete_fixed_gauge_coverage": False,
        "semantics": "maximum_inside_emitted_native_markers_only; zero/missing/trim censoring unresolved",
    }


def _core_sample_edges(frozen):
    """Edges used by the unchanged normal or corner sampling loops below."""
    core = frozen["core_bbox_um"]
    required = set()
    for edge in frozen["edges"]:
        a = np.array(edge["a_um"])
        b = np.array(edge["b_um"])
        length = edge["length_um"]
        lattice = np.arange(frozen["spacing_um"] / 2, length, frozen["spacing_um"])
        trim = frozen["corner_approach_um"]
        normals = lattice[(lattice >= trim) & (lattice <= length - trim)]
        corners = np.unique(np.r_[0.0, lattice, length])
        corners = corners[np.minimum(corners, length - corners) < trim]
        ts = np.r_[normals, corners]
        unit = (b - a) / length
        points = a + ts[:, None] * unit
        inside = (
            (points[:, 0] >= core[0])
            & (points[:, 0] <= core[2])
            & (points[:, 1] >= core[1])
            & (points[:, 1] <= core[3])
        )
        if inside.any():
            required.add(tuple(round(float(z), 10) for z in [*a, *b]))
    return required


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
    l, s = segments(result_gds)
    _target_layout, tr = region(target_gds, tuple(f["target_layer"]))
    _contour_layout, cr = region(result_gds, (5, 0))
    tp = list(tr.each())
    cp = list(cr.each())
    edge_features = {}
    feature_segments = {}
    mapping = []
    used = {}
    for fi, p in enumerate(tp):
        for ed in p.each_edge():
            edge_features[
                tuple(
                    round(z * l.dbu, 10) for z in (ed.p1.x, ed.p1.y, ed.p2.x, ed.p2.y)
                )
            ] = fi
    required = {edge_features[e] for e in _core_sample_edges(f)}
    matches = []
    contour_targets = {}
    for fi, p in enumerate(tp):
        hits = [
            j
            for j, q in enumerate(cp)
            if p.bbox().overlaps(q.bbox())
            and not (k.Region(p) & k.Region(q)).is_empty()
        ]
        matches.append(hits)
        for ci in hits:
            contour_targets.setdefault(ci, []).append(fi)
    ignored_halo = []
    remote_splits = {}
    remote_segments = {}
    core_region = k.Region(k.Box(*(round(v / l.dbu) for v in f["core_bbox_um"])))
    # Every bounded normal search lies inside this conservative envelope. The
    # extra DBU keeps contacts at its boundary in the ambiguity check. Corner
    # distances are unbounded and therefore need a separate per-sample check.
    radius = f["search_radius_um"]
    core = f["core_bbox_um"]
    support = k.Box(
        math.floor((core[0] - radius) / l.dbu) - 1,
        math.floor((core[1] - radius) / l.dbu) - 1,
        math.ceil((core[2] + radius) / l.dbu) + 1,
        math.ceil((core[3] + radius) / l.dbu) + 1,
    )
    for fi, hits in enumerate(matches):
        ambiguous = len(hits) != 1 or len(contour_targets[hits[0]]) != 1
        if fi not in required and ambiguous:
            # A halo defect is outside this measurement only when its contours
            # also remain outside the scoring core. Never choose its largest hit.
            if any(not (k.Region(cp[ci]) & core_region).is_empty() for ci in hits):
                raise ValueError(
                    "ambiguous_halo_contour_enters_scoring_core:" + str(fi)
                )
            ignored_halo.append(
                {"target_feature_index": fi, "contour_feature_indices": hits}
            )
            continue
        nearby = [ci for ci in hits if cp[ci].bbox().overlaps(support)]
        scoped_split = fi in required and len(hits) > 1 and len(nearby) == 1
        if len(hits) != 1 and not scoped_split:
            raise ValueError(
                "nonunique_target_contour_feature_mapping:" + str(fi) + ":" + str(hits)
            )
        if any(ci in used or len(contour_targets[ci]) != 1 for ci in hits):
            raise ValueError("contour_merges_multiple_target_features")
        for ci in hits:
            used[ci] = fi
        mapping.append({"target_feature_index": fi, "contour_feature_indices": hits})
        if scoped_split:
            remote = [ci for ci in hits if ci not in nearby]
            remote_segments[fi] = np.array(
                [ci in remote for ci in hits for _ in cp[ci].each_edge()], bool
            )
            remote_splits[fi] = {
                "target_feature_index": fi,
                "contour_feature_indices": hits,
                "scoring_support_contour_feature_index": nearby[0],
                "remote_contour_feature_indices": remote,
                "normal_search_envelope_um": [
                    v * l.dbu
                    for v in (support.left, support.bottom, support.right, support.top)
                ],
                "normal_sample_count": 0,
                "corner_sample_count": 0,
                "minimum_remote_corner_clearance_um": None,
                "all_component_boundaries_retained": True,
            }
        feature_segments[fi] = np.array(
            [
                (e.p1.x * l.dbu, e.p1.y * l.dbu, e.p2.x * l.dbu, e.p2.y * l.dbu)
                for ci in hits
                for e in cp[ci].each_edge()
            ],
            float,
        )
    extra_contour_features = [j for j in range(len(cp)) if j not in used]
    assert abs(l.dbu - f["dbu_um"]) < 1e-12, "output_dbu_changed"
    allv = []
    allx = []
    ally = []
    alle = []
    allcls = []
    allcount = []
    alltie = []
    offsets = []
    corner_rows = []
    target_segments = np.array(
        [
            (ed.p1.x * l.dbu, ed.p1.y * l.dbu, ed.p2.x * l.dbu, ed.p2.y * l.dbu)
            for p in tp
            for ed in p.each_edge()
        ],
        float,
    )
    classes = [
        "sidewall_candidate",
        "line_end_candidate",
        "jog_or_corner_candidate",
        "corner_approach",
    ]
    rad = f["search_radius_um"]
    core = f["core_bbox_um"]
    for ei, e in enumerate(f["edges"]):
        a = np.array(e["a_um"])
        b = np.array(e["b_um"])
        d = b - a
        length = e["length_um"]
        unit = d / length
        normal = np.array([-unit[1], unit[0]])
        fi = edge_features[tuple(round(float(z), 10) for z in [*a, *b])]
        if fi not in required:
            continue
        s = feature_segments[fi]
        # Corner strip includes exact vertices and all excluded short-edge gauges.
        ct = np.unique(
            np.r_[0.0, np.arange(f["spacing_um"] / 2, length, f["spacing_um"]), length]
        )
        ct = ct[np.minimum(ct, length - ct) < f["corner_approach_um"]]
        cpts = a + ct[:, None] * unit
        ckeep = (
            (cpts[:, 0] >= core[0])
            & (cpts[:, 0] <= core[2])
            & (cpts[:, 1] >= core[1])
            & (cpts[:, 1] <= core[3])
        )
        ct = ct[ckeep]
        cpts = cpts[ckeep]
        if len(ct):
            u = s[:, 2:] - s[:, :2]
            norm2 = (u * u).sum(axis=1)
            dist = np.full(len(ct), np.inf)
            remote_dist = np.full(len(ct), np.inf)
            for index, (seg, uv, n2) in enumerate(zip(s, u, norm2)):
                if n2 == 0:
                    continue
                frac = np.clip(((cpts - seg[:2]) * uv).sum(axis=1) / n2, 0, 1)
                distance = np.linalg.norm(cpts - (seg[:2] + frac[:, None] * uv), axis=1)
                dist = np.minimum(dist, distance)
                if fi in remote_segments and remote_segments[fi][index]:
                    remote_dist = np.minimum(remote_dist, distance)
            if fi in remote_splits:
                clearance = float(np.min(remote_dist - dist))
                if clearance <= f["nearest_tie_um"]:
                    raise ValueError(
                        "ambiguous_remote_contour_affects_core_corner:" + str(fi)
                    )
                split = remote_splits[fi]
                previous = split["minimum_remote_corner_clearance_um"]
                split["minimum_remote_corner_clearance_um"] = (
                    clearance if previous is None else min(previous, clearance)
                )
                split["corner_sample_count"] += len(ct)
            for j in range(len(ct)):
                corner_rows.append(
                    {
                        "edge_id": e["edge_id"],
                        "offset_um": float(ct[j]),
                        "x_um": float(cpts[j, 0]),
                        "y_um": float(cpts[j, 1]),
                        "deviation_nm": float(dist[j] * 1000),
                        "parent_edge_class": e["edge_class"],
                        "feature_index": fi,
                    }
                )
        # Fixed lattice from original vertex, plus symmetric one-dbu corner limits.
        ts = np.arange(f["spacing_um"] / 2, length, f["spacing_um"])
        ts = ts[
            (ts >= f["corner_approach_um"]) & (ts <= length - f["corner_approach_um"])
        ]
        pts = a + ts[:, None] * unit
        keep = (
            (pts[:, 0] >= core[0])
            & (pts[:, 0] <= core[2])
            & (pts[:, 1] >= core[1])
            & (pts[:, 1] <= core[3])
        )
        ts = ts[keep]
        pts = pts[keep]
        if not len(ts):
            continue
        if fi in remote_splits:
            remote_splits[fi]["normal_sample_count"] += len(ts)
        axis = 0 if abs(d[0]) > 0 else 1
        cross = 1 - axis
        t = pts[:, axis]
        base = pts[:, cross]
        q = (s[:, axis + 2] - s[:, axis]) * unit[axis] > 1e-14
        q &= np.minimum(s[:, axis], s[:, axis + 2]) <= max(t) + 1e-12
        q &= np.maximum(s[:, axis], s[:, axis + 2]) >= min(t) - 1e-12
        q &= np.minimum(s[:, cross], s[:, cross + 2]) <= base[0] + rad
        q &= np.maximum(s[:, cross], s[:, cross + 2]) >= base[0] - rad
        best = np.full(len(t), np.nan)
        second = np.full(len(t), np.inf)
        count = np.zeros(len(t), int)
        for seg in s[q]:
            # Half-open segment endpoints prevent double counting shared vertices.
            hit = (t >= min(seg[axis], seg[axis + 2])) & (
                t < max(seg[axis], seg[axis + 2])
            )
            ids = np.where(hit)[0]
            if not len(ids):
                continue
            pos = seg[cross] + (t[ids] - seg[axis]) * (seg[cross + 2] - seg[cross]) / (
                seg[axis + 2] - seg[axis]
            )
            v = (pos - base[ids]) * normal[cross]
            valid = np.abs(v) <= rad + 1e-12
            ids = ids[valid]
            v = v[valid]
            count[ids] += 1
            old = np.abs(best[ids])
            new = np.abs(v)
            win = np.isnan(old) | (new < old)
            second[ids] = np.where(
                win, np.where(np.isnan(old), np.inf, old), np.minimum(second[ids], new)
            )
            best[ids] = np.where(win, v, best[ids])
        cls = np.full(len(t), classes.index(e["edge_class"]), int)
        cls[np.minimum(ts, length - ts) <= f["corner_approach_um"]] = 3
        allv.extend(best)
        allx.extend(pts[:, 0])
        ally.extend(pts[:, 1])
        alle.extend([ei] * len(t))
        allcls.extend(cls)
        allcount.extend(count)
        alltie.extend((second - np.abs(best)) <= f["nearest_tie_um"])
        offsets.extend(ts)
    v = np.array(allv) * 1000
    av = np.abs(v)
    x = np.array(allx)
    y = np.array(ally)
    valid = np.isfinite(v)
    missing = int((~valid).sum())
    ties = int(sum(alltie))
    order = np.argsort(-np.where(valid, av, -np.inf))
    hotspots = []
    for i in order:
        if not valid[i]:
            continue
        if any(
            (x[i] - h["x_um"]) ** 2 + (y[i] - h["y_um"]) ** 2
            < f["hotspot_separation_um"] ** 2
            for h in hotspots
        ):
            continue
        edge = f["edges"][alle[i]]
        hotspots.append(
            {
                "gauge_id": edge["edge_id"] + ":" + format(offsets[i], ".10f"),
                "edge_id": edge["edge_id"],
                "x_um": float(x[i]),
                "y_um": float(y[i]),
                "signed_epe_nm": float(v[i]),
                "magnitude_epe_nm": float(av[i]),
                "category": classes[allcls[i]],
                "parent_edge_class": edge["edge_class"],
                "candidate_crossings": int(allcount[i]),
                "normal": [
                    -(edge["b_um"][1] - edge["a_um"][1]) / edge["length_um"],
                    (edge["b_um"][0] - edge["a_um"][0]) / edge["length_um"],
                ],
            }
        )
        if len(hotspots) == 10:
            break
    for h in hotspots:
        h["hotspot_id"] = h["gauge_id"]
        h["metric_type"] = "edge_normal_epe"
        e = next(e for e in f["edges"] if e["edge_id"] == h["edge_id"])
        fi = edge_features[tuple(round(float(z), 10) for z in [*e["a_um"], *e["b_um"]])]
        box = tp[fi].bbox()
        h["target_feature_bbox_um"] = [
            box.left * l.dbu,
            box.bottom * l.dbu,
            box.right * l.dbu,
            box.top * l.dbu,
        ]
        h["target_feature_index"] = fi
        h["target_edge_length_um"] = e["length_um"]
        h["target_edge_endpoints_um"] = [e["a_um"], e["b_um"]]
        h["contour_intersection_um"] = [
            h["x_um"] + h["normal"][0] * h["signed_epe_nm"] / 1000,
            h["y_um"] + h["normal"][1] * h["signed_epe_nm"] / 1000,
        ]
        axis = 0 if h["normal"][0] == 0 else 1
        cross = 1 - axis
        point = [h["x_um"], h["y_um"]]
        ss = target_segments
        hit = (point[axis] >= np.minimum(ss[:, axis], ss[:, axis + 2])) & (
            point[axis] < np.maximum(ss[:, axis], ss[:, axis + 2])
        )
        ss = ss[hit]
        pos = ss[:, cross] + (point[axis] - ss[:, axis]) * (
            ss[:, cross + 2] - ss[:, cross]
        ) / (ss[:, axis + 2] - ss[:, axis])
        dist = (pos - point[cross]) * h["normal"][cross]
        inside = dist[dist < -l.dbu / 2]
        outside = dist[dist > l.dbu / 2]
        h["normal_ray_target_width_um"] = float(-inside.max()) if len(inside) else None
        h["normal_ray_target_space_um"] = float(outside.min()) if len(outside) else None
        h["local_feature_semantics"] = (
            "first target boundary crossings on inward/outward normal ray; not a foundry width/space check"
        )
    corner_top = []
    for row in sorted(corner_rows, key=lambda r: -r["deviation_nm"]):
        if any(
            (row["x_um"] - h["x_um"]) ** 2 + (row["y_um"] - h["y_um"]) ** 2
            < f["hotspot_separation_um"] ** 2
            for h in corner_top
        ):
            continue
        row = dict(row)
        row["hotspot_id"] = (
            "corner:" + row["edge_id"] + ":" + format(row["offset_um"], ".10f")
        )
        row["metric_type"] = "corner_euclidean_boundary_deviation"
        bb = tp[row["feature_index"]].bbox()
        row["target_feature_bbox_um"] = [
            bb.left * l.dbu,
            bb.bottom * l.dbu,
            bb.right * l.dbu,
            bb.top * l.dbu,
        ]
        corner_top.append(row)
        if len(corner_top) == 10:
            break
    m = {
        "nominal_max_epe_nm": float(av[valid].max()) if valid.any() else None,
        "nominal_top10_mean_epe_nm": float(
            np.mean([h["magnitude_epe_nm"] for h in hotspots])
        )
        if len(hotspots) == 10
        else None,
        "nominal_mean_epe_nm": float(av[valid].mean()) if valid.any() else None,
        "nominal_p95_epe_nm": float(np.quantile(av[valid], 0.95))
        if valid.any()
        else None,
        "nominal_violation_ratio_over_5nm": float((av[valid] > 5).mean())
        if valid.any()
        else None,
        "pv_band_area_per_target_edge_um": None,
        "mrc_total_result_count": None,
        "sraf_printability_violation_count": None,
    }
    auxvalid = False
    art = {
        "target": ref(target_gds),
        "nominal_contour_and_mask": ref(result_gds),
        "frozen_gauges": ref(frozen_gauges_path),
    }
    if audit_path:
        au = json.loads(Path(audit_path).read_text())
        assert au["inputs"]["final_mask"]["sha256"] == sha(result_gds), (
            "audit_gds_mismatch"
        )
        assert au["inputs"]["layout"]["sha256"] == sha(target_gds), (
            "audit_target_mismatch"
        )
        pv = au["sraf_printability_and_pv"]
        m["pv_band_area_per_target_edge_um"] = pv["pv_band_area_per_target_edge_um"]
        m["mrc_total_result_count"] = au["mrc"]["total_result_count"]
        m["sraf_printability_violation_count"] = pv["sraf_printability_violation_count"]
        auxvalid = pv["metric_status"] == "valid" and all(
            c["parser_valid"] for c in au["mrc"]["checks"].values()
        )
        art["legacy_auxiliary_audit"] = ref(audit_path)
    diagnostics = {
        "gauge_count": len(v),
        "finite_count": int(valid.sum()),
        "missing_crossing_count": missing,
        "nearest_tie_count": ties,
        "multiple_direction_compatible_crossing_count": int(
            (np.array(allcount) > 1).sum()
        ),
        "dbu_um": l.dbu,
        "exact_vertex_coverage": "separate_euclidean_corner_deviation",
        "trim_applied": True,
        "normal_trim_each_original_edge_end_um": f["corner_approach_um"],
        "feature_mapping": {
            "target_features": len(tp),
            "matched_contour_features": len(used),
            "extra_contour_features": extra_contour_features,
            "unique_overlap_one_to_one": not remote_splits,
            "scope": "target_features_with_frozen_core_normal_or_corner_samples",
            "required_core_target_features": len(required),
            "ignored_halo_correspondence_errors": ignored_halo,
            "whole_context_unique_overlap_one_to_one": not ignored_halo
            and not remote_splits,
            "scoring_support_unique_overlap_one_to_one": True,
            "remote_split_correspondence": list(remote_splits.values()),
        },
        "native_calibre_equivalence_claim": False,
        "continuous_max_claim": False,
        "category_counts": {
            c: {
                "total": int((np.array(allcls) == j).sum()),
                "missing": int(((np.array(allcls) == j) & ~valid).sum()),
                "max_nm": float(np.max(av[(np.array(allcls) == j) & valid]))
                if ((np.array(allcls) == j) & valid).any()
                else None,
            }
            for j, c in enumerate(classes)
        },
        "method": "fixed_original_target_gauges_with_frozen_endpoint_exclusion; unique_overlap_feature; nearest_direction_compatible_normal_intersection; no silent missing exclusion",
    }
    o = {
        "schema": "vpevolve.nominal_hotspots/v2",
        "measurement_valid": missing == 0 and ties == 0 and auxvalid,
        "hard_feasible": auxvalid
        and m["mrc_total_result_count"] == 0
        and m["sraf_printability_violation_count"] == 0,
        "metrics": m,
        "hotspots": hotspots,
        "artifacts": art,
        "diagnostics": diagnostics,
    }
    o["corner_deviation"] = {
        "definition": "unsigned shortest Euclidean distance from fixed excluded target points/exact vertices to the uniquely overlapping contour feature boundary; NOT normal EPE",
        "sample_count": len(corner_rows),
        "missing_count": 0,
        "max_nm": max((r["deviation_nm"] for r in corner_rows), default=None),
        "mean_nm": float(np.mean([r["deviation_nm"] for r in corner_rows]))
        if corner_rows
        else None,
        "top10": corner_top,
    }
    if remote_splits:
        diagnostics["method"] = (
            "fixed_original_target_gauges_with_frozen_endpoint_exclusion; "
            "unique_overlap_in_frozen_normal_search_support; "
            "all_overlapping_component_boundaries_retained_with_remote_corner_guard; "
            "nearest_direction_compatible_normal_intersection; no silent missing exclusion"
        )
        o["corner_deviation"]["definition"] = (
            "unsigned shortest Euclidean distance from fixed excluded target "
            "points/exact vertices to all overlapping contour component boundaries; "
            "remote components cannot be nearest or tied; NOT normal EPE"
        )
    o["diagnostics"]["unmatched_normal_gauges"] = [
        {
            "edge_id": f["edges"][alle[i]]["edge_id"],
            "x_um": float(x[i]),
            "y_um": float(y[i]),
            "category": classes[allcls[i]],
            "offset_um": offsets[i],
        }
        for i in np.flatnonzero(~valid)
    ]
    if missing or ties:
        o["metrics_valid_for_retention"] = False
    if baseline_hotspots_path:
        bh = json.loads(Path(baseline_hotspots_path).read_text())["hotspots"]
        lookup = {
            (f["edges"][alle[i]]["edge_id"] + ":" + format(offsets[i], ".10f")): i
            for i in range(len(v))
        }
        o["baseline_fixed_hotspot_tracking"] = [
            dict(
                h,
                gauge_present=h["gauge_id"] in lookup,
                current_signed_epe_nm=float(v[lookup[h["gauge_id"]]])
                if h["gauge_id"] in lookup and valid[lookup[h["gauge_id"]]]
                else None,
            )
            for h in bh
        ]
        art["baseline_hotspots"] = ref(baseline_hotspots_path)
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "corner-deviation-samples.json").write_text(
            json.dumps(corner_rows, separators=(",", ":")) + "\n"
        )
        art["corner_deviation_samples"] = ref(out / "corner-deviation-samples.json")
        np.savez_compressed(
            out / "fixed-gauge-values.npz",
            signed_epe_nm=v,
            x_um=x,
            y_um=y,
            edge_index=np.array(alle),
            offset_um=np.array(offsets),
            category=np.array(allcls),
            crossing_count=np.array(allcount),
            nearest_tie=np.array(alltie),
        )
        art["all_gauge_values"] = ref(out / "fixed-gauge-values.npz")
        (out / "measurement.json").write_text(
            json.dumps(o, indent=2, allow_nan=False) + "\n"
        )
    return o


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("freeze")
    f.add_argument("--target", required=True)
    f.add_argument("--output", required=True)
    a = sp.add_parser("analyze")
    a.add_argument("--target", required=True)
    a.add_argument("--result", required=True)
    a.add_argument("--gauges", required=True)
    a.add_argument("--audit")
    a.add_argument("--output", required=True)
    a.add_argument("--baseline-hotspots")
    x = p.parse_args()
    if x.cmd == "freeze":
        z = freeze(x.target, x.output)
        print(json.dumps({"edges": len(z["edges"]), "sha256": sha(x.output)}))
    else:
        z = analyze(
            x.result, x.target, x.gauges, x.audit, x.output, x.baseline_hotspots
        )
        print(
            json.dumps(
                {
                    "measurement_valid": z["measurement_valid"],
                    "metrics": z["metrics"],
                    "diagnostics": z["diagnostics"],
                }
            )
        )
