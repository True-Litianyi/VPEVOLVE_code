"""Read a declared matrix without dropping failed or unfinished cells."""

from pathlib import Path
from ..environment.kernels.common import load, reference
from ..environment.objective import ORDER


def summarize(root):
    root = Path(root)
    rows = []
    for job in load(root / "PLAN.json")["jobs"]:
        report_path = root / job["id"] / "REPORT.json"
        row = {"id": job["id"], **job["identity"]}
        if not report_path.exists():
            row["status"] = (
                "unfinished"
                if (root / job["id"] / "manifest.json").exists()
                else "not_started"
            )
        else:
            report = load(report_path)
            row.update(
                status=report["status"],
                report_ref=reference(report_path),
                cost=report.get("cost", {}),
            )
            if report["status"] == "complete":
                row.update(
                    initial_max_epe_nm=report["initial"][ORDER[0]],
                    final_max_epe_nm=report["final"][ORDER[0]],
                    success=report["success"],
                    terminal_repeat=report["terminal_repeat"],
                )
            else:
                row["error"] = report.get("error", "unknown")
        rows.append(row)
    counts = {
        status: sum(r["status"] == status for r in rows)
        for status in ("complete", "failed", "unfinished", "not_started")
    }
    return {
        "planned_cells": len(rows),
        "counts": counts,
        "rows": rows,
        "note": "Per-cell evidence export; no efficacy claim or implicit exclusion of failures.",
    }
