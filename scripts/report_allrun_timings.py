#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: report_allrun_timings.py <debug_log> <run_id>", file=sys.stderr)
        return 1

    debug_log = Path(sys.argv[1])
    run_id = sys.argv[2]
    if not debug_log.exists():
        print(f"missing debug log: {debug_log}", file=sys.stderr)
        return 1

    events = []
    for line in debug_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("runId") == run_id:
            events.append(obj)

    if not events:
        print(json.dumps({"run_id": run_id, "events": [], "summary": {}}, indent=2, ensure_ascii=True))
        return 0

    events.sort(key=lambda x: x.get("timestamp", 0))
    t0 = events[0]["timestamp"]
    stage_events = [
        {
            "timestamp": e["timestamp"],
            "offset_sec": round((e["timestamp"] - t0) / 1000.0, 3),
            "location": e.get("location"),
            "message": e.get("message"),
            "data": e.get("data"),
        }
        for e in events
    ]

    summary = {}
    for event in stage_events:
        loc = event["location"] or ""
        if loc.startswith("Allrun:radiation:end"):
            data = event.get("data") or {}
            if isinstance(data, dict) and "elapsedSec" in data:
                summary["radiation_total_sec"] = data["elapsedSec"]

    print(json.dumps({"run_id": run_id, "events": stage_events, "summary": summary}, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
