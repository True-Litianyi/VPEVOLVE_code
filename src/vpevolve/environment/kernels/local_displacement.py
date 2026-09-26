"""Bounded explicit-mask displacement overlay for a selected mechanism probe."""

import base64, hashlib, json, math, re
from . import local_feedback as base
from .common import require, load, verify_ref, digest

PREFIX = "// VPE_DISPLACEMENT_V1 "


def checked(action):
    require(
        set(action)
        == {"asset_ref", "edge_bbox_um", "focus_um", "reach_um", "delta_nm"},
        "displacement_schema",
    )
    require(
        type(action["delta_nm"]) in (float, int)
        and math.isfinite(action["delta_nm"])
        and abs(action["delta_nm"]) <= 2,
        "displacement_bound",
    )
    require(action["reach_um"] == 0.08, "fixed_80nm_span")
    box = action["edge_bbox_um"]
    focus = action["focus_um"]
    require(
        len(box) == 4
        and len(focus) == 2
        and all(math.isfinite(v) for v in box + focus),
        "finite_geometry",
    )
    require(
        box[1] == box[3]
        and box[0] < box[2]
        and box[0] <= focus[0] <= box[2]
        and abs(focus[1] - box[1]) < 1e-8,
        "horizontal_source_edge_required",
    )
    asset = load(verify_ref(action["asset_ref"]))
    base.checked_rules([{"pattern_ref": action["asset_ref"], "feedback_factor": 1.0}])
    require(asset["marker_scope"] == "full", "full_edge_recognition_marker_required")
    return asset


def block(action):
    # FRAGMENT_GET -top uses top-level deck precision (.0001um); DBU2UU uses an internal litho grid. Offsets remain user units; audit geometry separately.
    b = action["edge_bbox_um"]
    x, y = action["focus_um"]
    lo = max(b[0], x - 0.08)
    hi = min(b[2], x + 0.08)
    template = """        NEWTAG topological inside_edge METAL_TARGET VP_DD_MARKER -out VP_DD_MATCH
        NEWTAG all METAL_TARGET -out VP_DD_ALL_MAIN
        NEWTAG all METAL_SRAF_INITIAL -out VP_DD_ALL_SRAF
        lapi_exec_tcl {
            catch {DBU2UU 10000} vp_dd_units
            puts "VP_DD_UNITS $vp_dd_units"
            TAG tolist VP_DD_MATCH -out vp_dd_match
            TAG tolist VP_DD_ALL_MAIN -out vp_dd_main
            TAG tolist VP_DD_ALL_SRAF -out vp_dd_sraf
            catch {concat $vp_dd_main $vp_dd_sraf} vp_dd_all
            set vp_dd_selected ""
            array set vp_dd_before ""
            foreach vp_dd_id $vp_dd_all {
                FRAGMENT_GET_DISPLACEMENT $vp_dd_id -out vp_dd_v
                set vp_dd_before($vp_dd_id) $vp_dd_v
                FRAGMENT_SET_DISPLACEMENT $vp_dd_id $vp_dd_v
            }
            foreach vp_dd_id $vp_dd_match {
                FRAGMENT_GET $vp_dd_id -top -out vp_dd_f
                catch {expr {$vp_dd_f(x1) * 0.0001} } vp_dd_x1
                catch {expr {$vp_dd_f(x2) * 0.0001} } vp_dd_x2
                catch {expr {$vp_dd_f(y1) * 0.0001} } vp_dd_y1
                catch {expr {$vp_dd_f(y2) * 0.0001} } vp_dd_y2
                catch {expr {$vp_dd_x1 < $vp_dd_x2 ? $vp_dd_x1 : $vp_dd_x2} } vp_dd_lo
                catch {expr {$vp_dd_x1 > $vp_dd_x2 ? $vp_dd_x1 : $vp_dd_x2} } vp_dd_hi
                catch {expr {$vp_dd_lo > @LO@ ? $vp_dd_lo : @LO@} } vp_dd_cliplo
                catch {expr {$vp_dd_hi < @HI@ ? $vp_dd_hi : @HI@} } vp_dd_cliphi
                if {abs($vp_dd_y1 - @Y@) < 0.00005 && abs($vp_dd_y2 - @Y@) < 0.00005 && $vp_dd_lo >= @EDGELO@-0.00005 && $vp_dd_hi <= @EDGEHI@+0.00005 && $vp_dd_cliphi-$vp_dd_cliplo > 0.00005} {
                    lappend vp_dd_selected $vp_dd_id
                    FRAGMENT_GET $vp_dd_id -moved -out vp_dd_m
                    puts "VP_DD_BEFORE $vp_dd_id $vp_dd_f(x1) $vp_dd_f(y1) $vp_dd_f(x2) $vp_dd_f(y2) $vp_dd_before($vp_dd_id) $vp_dd_m(x1) $vp_dd_m(y1) $vp_dd_m(x2) $vp_dd_m(y2)"
                    FRAGMENT_SET_DISPLACEMENT $vp_dd_id @DELTA@ -incremental
                }
            }
            FRAGMENT_MOVE -freeze_nonmoving
            set vp_dd_other_changed 0
            set vp_dd_max_other 0
            foreach vp_dd_id $vp_dd_all {
                FRAGMENT_GET_DISPLACEMENT $vp_dd_id -out vp_dd_after
                catch {expr {$vp_dd_after-$vp_dd_before($vp_dd_id)} } vp_dd_diff
                catch {lsearch -exact $vp_dd_selected $vp_dd_id} vp_dd_index
                if {$vp_dd_index < 0 && abs($vp_dd_diff)>0.00000001} {
                    incr vp_dd_other_changed
                    catch {expr {($vp_dd_max_other > abs($vp_dd_diff) ? $vp_dd_max_other : abs($vp_dd_diff))} } vp_dd_max_other
                }
            }
            foreach vp_dd_id $vp_dd_selected {
                FRAGMENT_GET_DISPLACEMENT $vp_dd_id -out vp_dd_after
                FRAGMENT_GET_DISPLACEMENT $vp_dd_id -desired -out vp_dd_goal
                FRAGMENT_GET $vp_dd_id -moved -out vp_dd_m
                puts "VP_DD_AFTER $vp_dd_id $vp_dd_after $vp_dd_goal $vp_dd_m(x1) $vp_dd_m(y1) $vp_dd_m(x2) $vp_dd_m(y2)"
            }
            catch {llength $vp_dd_match} vp_dd_nmatch
            catch {llength $vp_dd_selected} vp_dd_nselected
            puts "VP_DD_COUNTS $vp_dd_nmatch $vp_dd_nselected $vp_dd_other_changed $vp_dd_max_other"
        }
"""
    for k, v in {
        "Y": y,
        "EDGELO": b[0],
        "EDGEHI": b[2],
        "LO": lo,
        "HI": hi,
        "DELTA": action["delta_nm"] / 1000,
    }.items():
        template = template.replace("@" + k + "@", format(v, ".12g"))
    return template


def render(parent, action):
    a = checked(action)
    require(PREFIX not in parent and "VP_DD_" not in parent, "no_nested_displacement")
    text = parent
    changes = []

    def change(old, new):
        nonlocal text
        require(text.count(old) == 1, "unique_displacement_anchor:" + old[:60])
        text = text.replace(old, new, 1)
        changes.append({"old": old, "new": new})

    target = re.search(r"^LAYER METAL_TARGET 11 0\n", text, re.M)
    require(target is not None, "metal1_only")
    declarations = f'INCLUDE "{a["remote_macro_path"]}"\nCMACRO {a["macro_name"]} METAL_TARGET " " VP_DD_MARKER VP_DD_COUNT\n'
    change(target[0], target[0] + declarations)
    for prefix in [
        "LITHO DENSEOPC METAL_TARGET METAL_SRAF_INITIAL",
        "setlayer METAL_OPC_RESULT = denseopc METAL_TARGET METAL_SRAF_INITIAL",
        "setlayer METAL_SRAF_RESULT = denseopc METAL_TARGET METAL_SRAF_INITIAL",
    ]:
        change(prefix, prefix + " VP_DD_MARKER")
    change(
        "    layer METAL_SRAF_INITIAL\n",
        "    layer METAL_SRAF_INITIAL\n    layer VP_DD_MARKER\n",
    )
    change(
        "        layer METAL_SRAF_INITIAL sraf\n",
        "        layer METAL_SRAF_INITIAL sraf\n        layer VP_DD_MARKER hidden\n",
    )
    anchor = "        OPC_ITERATION 2\n    }\n"
    change(anchor, "        OPC_ITERATION 2\n" + block(action) + "    }\n")
    require("{{" not in text and "}}" not in text, "unsafe_transport_braces")
    state = {"action": action, "changes": changes}
    enc = base64.b64encode(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ).decode()
    return PREFIX + enc + "\n" + text


def strip(deck):
    if not deck.startswith(PREFIX):
        require(
            PREFIX not in deck and "VP_DD_" not in deck, "unrecognized_displacement"
        )
        return deck, None
    line, text = deck.split("\n", 1)
    state = json.loads(base64.b64decode(line[len(PREFIX) :], validate=True))
    require(set(state) == {"action", "changes"}, "overlay_schema")
    for c in reversed(state["changes"]):
        require(text.count(c["new"]) == 1, "displacement_overlay_modified")
        text = text.replace(c["new"], c["old"], 1)
    require(render(text, state["action"]) == deck, "displacement_reconstruction_failed")
    return text, state["action"]


def unpack(deck):
    return base.unpack(strip(deck)[0])


def protected_projection(deck):
    return base.protected_projection(strip(deck)[0])


def semantic_recipe_key(deck):
    parent, a = strip(deck)
    return (
        base.semantic_recipe_key(parent)
        if a is None
        else digest({"parent": base.semantic_recipe_key(parent), "displacement": a})
    )


def displacement_assets(deck):
    _, a = strip(deck)
    return [] if a is None else [a["asset_ref"]]


def compile_proposal(
    proposal,
    *,
    parent_deck,
    parent,
    task,
    policy,
    manual,
    hotspot_ids=None,
    evaluated_recipe_keys=(),
):
    try:
        require(
            proposal["capability"] == "explicit-local-displacement/v1",
            "unsupported_capability",
        )
        require(
            parent["deck_sha256"]
            == proposal["parent_deck_sha256"]
            == hashlib.sha256(parent_deck.encode()).hexdigest(),
            "parent_recipe_changed",
        )
        require(
            parent["record_sha256"] == proposal["parent_record_sha256"],
            "parent_record_changed",
        )
        child = render(parent_deck, proposal["displacement"])
        require(
            protected_projection(child) == protected_projection(parent_deck),
            "protected_contract_changed",
        )
        return {
            "execute": True,
            "child_deck": child,
            "audit": {
                "schema": "explicit-local-displacement/v1",
                "action": proposal["displacement"],
                "parent": parent,
                "stage": "after final OPC_ITERATION; before independent OPCVerify",
                "scope": "pattern recognition plus source-occurrence coordinate filter; selected mechanism experiment",
            },
        }
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"execute": False, "reason": str(exc)}
