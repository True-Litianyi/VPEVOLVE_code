PREFIX = "// VPE_DISPLACEMENT_V1 "


def block(action):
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
