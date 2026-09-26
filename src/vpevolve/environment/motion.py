"""Audit actual fragment motion using the measured internal lithography grid."""

import re


def audit(text, actions):
    checks = []
    for i, action in enumerate(actions):
        prefix = f"VP_CD_{i}_"
        units = [float(x) for x in re.findall(prefix + r"UNITS ([-\d.eE+]+)", text)]
        before = re.findall(
            prefix + r"BEFORE (\S+) " + r"([-\d.eE+]+) " * 8 + r"([-\d.eE+]+)", text
        )
        after = re.findall(
            prefix + r"AFTER (\S+) " + r"([-\d.eE+]+) " * 5 + r"([-\d.eE+]+)", text
        )
        counts = [
            list(map(float, x))
            for x in re.findall(prefix + r"COUNTS (\d+) (\d+) (\d+) ([-\d.eE+]+)", text)
        ]
        if (
            not units
            or not counts
            or not before
            or any(x <= 0 or abs(x - units[0]) > 1e-12 for x in units)
        ):
            raise ValueError("missing_or_inconsistent_movement_log")
        scale = 1000 * units[0] / 10000
        queues = {}
        pairs = []
        for row in before:
            queues.setdefault(row[0], []).append(list(map(float, row[1:])))
        for row in after:
            if not queues.get(row[0]):
                raise ValueError("unpaired_movement_record")
            b = queues[row[0]].pop(0)
            a = list(map(float, row[1:]))
            delta = 1000 * (a[0] - b[4])
            normal = action["normal"]
            box = action["edge_bbox_um"]
            if abs(delta - action["delta_nm"]) > 0.026 or abs(a[0] - a[1]) > 0.000026:
                raise ValueError("requested_motion_not_realized")
            if any(
                abs(scale * (a[2 + j] - b[5 + j]) - delta * normal[j % 2])
                > scale + 0.001
                for j in range(4)
            ):
                raise ValueError("moved_frame_direction_mismatch")
            if any(
                not box[j % 2] - 0.00005 <= b[j] * 0.0001 <= box[2 + j % 2] + 0.00005
                for j in range(4)
            ):
                raise ValueError("source_edge_mismatch")
            pairs.append({"fragment": row[0], "realized_delta_nm": delta})
        if (
            len(pairs) != len(before)
            or len(pairs) != sum(int(x[1]) for x in counts)
            or any(x[2] != 0 or x[3] > 1e-8 for x in counts)
        ):
            raise ValueError("unselected_motion_or_count_mismatch")
        checks.append(
            {"action": i, "normal": action["normal"], "fragments": pairs, "pass": True}
        )
    if not checks:
        raise ValueError("empty_movement_audit")
    return {"pass": True, "actions": checks}
