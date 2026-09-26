"""Selected original pure functions. Provenance: docs/SOURCE_MANIFEST.json."""

from .common import require, verify_ref, once


def header(layer):
    return (
        'LAYOUT SYSTEM GDSII\nLAYOUT PATH "{input_oas_path}"\nLAYOUT PRIMARY "VPEVOLVE_WINDOW"\nDRC RESULTS DATABASE "{output_oas_path}" GDSII\nDRC MAXIMUM RESULTS ALL\nDRC MAXIMUM VERTEX 199\nPRECISION 10000\nRESOLUTION 1\nLAYER target '
        + str(layer)
        + "\n"
    )


def region(path, layer):
    import klayout.db as k

    layout = k.Layout()
    layout.read(str(path))
    require(abs(layout.dbu - 0.0001) < 1e-15, "native_dbu_mismatch")
    idx = layout.find_layer(layer, 0)
    result = k.Region()
    if idx is not None:
        for cell in layout.top_cells():
            part = k.Region(cell.begin_shapes_rec(idx))
            part.flatten()
            result += part
    result.merge()
    result.flatten()
    return result


def prepare_geometry(root, layout_ref, layer, hotspot, marker_scope="full"):
    import klayout.db as k

    layout = k.Layout()
    layout.read(str(verify_ref(layout_ref)))
    require(
        layout.top_cell().name == "VPEVOLVE_WINDOW"
        and abs(layout.dbu - 0.0001) < 1e-15,
        "layout_contract",
    )
    target = region(verify_ref(layout_ref), layer)
    endpoints = hotspot["target_edge_endpoints_um"]
    points = [[round(v / layout.dbu) for v in p] for p in endpoints]
    (x1, y1), (x2, y2) = points
    require((x1 == x2) != (y1 == y2), "only_manhattan_local_edge")
    require(max(abs(x2 - x1), abs(y2 - y1)) <= 20000, "local_edge_longer_than_2um")
    # A thin marker covers the entire real target edge, without creating a new target edge.
    require(marker_scope in ("full", "tip", "corner"), "unknown_marker_scope")
    hx, hy = round(hotspot["x_um"] / layout.dbu), round(hotspot["y_um"] / layout.dbu)
    cx, cy = min(
        ((x1, y1), (x2, y2)), key=lambda p: (p[0] - hx) ** 2 + (p[1] - hy) ** 2
    )
    marker = k.Box(*marker_box(points, [hx, hy], marker_scope))
    extent = k.Box(
        min(x1, x2) - 4500, min(y1, y2) - 4500, max(x1, x2) + 4500, max(y1, y2) + 4500
    )
    center = k.Point((x1 + x2) // 2, (y1 + y2) // 2)
    layout.top_cell().shapes(layout.layer(2000, 0)).insert(extent)
    layout.top_cell().shapes(layout.layer(2001, 0)).insert(marker)
    layout.write(str(root / "capture-input.gds"))
    require(
        (target ^ region(root / "capture-input.gds", layer)).is_empty(),
        "capture_changed_target",
    )
    stem = "vpe_" + root.name
    (root / "capture.svrf").write_text(
        header(layer)
        + f'''LAYER masks 2000
LAYER repair 2001
captured = DFM PATTERN CAPTURE
 LAYER_TARGET target
 LAYER_PATTERN_MASK masks
 LAYER_PATTERN_MARKER repair Marker
 MATCH_ORIENTATIONS YES
 PATTERN_NAME_PREFIX {stem}
 OUTFILE "{stem}.pmdb"
capture_check {{ COPY captured }}
DRC CHECK MAP capture_check 900 0
'''
    )
    # Source layout and distant orientation fixtures share one validation DRC job.
    combined = k.Layout()
    combined.dbu = layout.dbu
    cell = combined.create_cell("VPEVOLVE_WINDOW")
    idx = combined.layer(layer, 0)
    cell.shapes(idx).insert(target)
    crop = target & k.Region(extent.enlarged(2000))
    normalized = crop.transformed(k.Trans(-center.x, -center.y))
    marker0 = k.Region(marker).transformed(k.Trans(-center.x, -center.y))
    fixtures = []
    for i in range(10):
        t = k.Trans(
            i % 4 if i < 8 else 0,
            i >= 4 and i < 8,
            2000000 + (i % 5) * 100000,
            2000000 + (i // 5) * 100000,
        )
        geometry = normalized
        if i >= 8:
            notch = k.Box(-100 if i == 8 else -250, -100, 100 if i == 8 else 250, 100)
            geometry = normalized - k.Region(notch)
            require(
                not (geometry ^ normalized).is_empty(), "negative_fixture_unchanged"
            )
        cell.shapes(idx).insert(geometry.transformed(t))
        focus = marker0.transformed(t).bbox()
        fixtures.append(
            {
                "positive": i < 8,
                "focus_bbox_dbu": [focus.left, focus.bottom, focus.right, focus.top],
            }
        )
    combined.write(str(root / "source-and-fixtures.gds"))
    once(
        root / "geometry.json",
        {
            "layout_ref": layout_ref,
            "target_layer": layer,
            "hotspot": hotspot,
            "stem": stem,
            "focus_bbox_dbu": [marker.left, marker.bottom, marker.right, marker.top],
            "fixtures": fixtures,
            "extent_bbox_dbu": [extent.left, extent.bottom, extent.right, extent.top],
            "marker_scope": marker_scope,
            "corner_dbu": [cx, cy],
            "marker_reach_um": 0.08,
        },
    )


def marker_box(points, focus, scope):
    (x1, y1), (x2, y2) = points
    hx, hy = focus
    require((x1 == x2) != (y1 == y2), "only_manhattan_local_edge")
    require(scope in ("full", "tip", "corner"), "unknown_marker_scope")
    if scope == "full":
        return [min(x1, x2) - 10, min(y1, y2) - 10, max(x1, x2) + 10, max(y1, y2) + 10]
    cx, cy = min(
        ((x1, y1), (x2, y2)), key=lambda p: (p[0] - hx) ** 2 + (p[1] - hy) ** 2
    )
    reach = 800
    if scope == "corner":
        return [cx - reach, cy - reach, cx + reach, cy + reach]
    if y1 == y2:
        other = x2 if cx == x1 else x1
        inner = cx + min(reach, abs(other - cx)) * (1 if other > cx else -1)
        return [min(cx, inner) - 10, cy - 10, max(cx, inner) + 10, cy + 10]
    other = y2 if cy == y1 else y1
    inner = cy + min(reach, abs(other - cy)) * (1 if other > cy else -1)
    return [cx - 10, min(cy, inner) - 10, cx + 10, max(cy, inner) + 10]
