#!/usr/bin/env python3
"""Export everything the static, browser-only demo needs into one JSON file.

The committed cache (data/tracks_cache.json) already holds every YOLOv8 +
ByteTrack detection. This script runs the real Python analytics once
(calibration, speeds, counting, alerts) against the default geometry and writes
a compact payload for the static site, together with the expected numbers so the
JavaScript port can be checked against the Python reference.

Usage:
    python tools/export_site_data.py --out docs/data/demo.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from alerts import AlertThresholds, evaluate_alerts  # noqa: E402
from app import DEFAULT_GEOMETRY  # noqa: E402
from calibration import CalibrationConfig, PerspectiveCalibrator  # noqa: E402
from counting import CountingLine, count_line_crossings  # noqa: E402
from tracking import ALLOWED_CLASS_NAMES, build_track_index, load_tracking_cache  # noqa: E402


def build_payload(cache_path: Path) -> Dict[str, Any]:
    cache = load_tracking_cache(cache_path)
    tracks = build_track_index(cache)
    geometry = DEFAULT_GEOMETRY

    cal_config = CalibrationConfig.from_dict(geometry["calibration"])
    assert cal_config is not None
    kinematics = PerspectiveCalibrator(cal_config).estimate_track_kinematics(tracks)

    counting = count_line_crossings(tracks, CountingLine.from_dict(geometry["counting_line"]))
    alerts = evaluate_alerts(tracks, kinematics, AlertThresholds.from_dict(geometry["alerts"]))

    # Compact per-frame detections: [track_id, x1, y1, x2, y2, cx, cy, speed_kmh|null]
    frames: List[List[List[Any]]] = []
    for frame in cache["frames"]:
        row: List[List[Any]] = []
        fidx = int(frame["frame_idx"])
        for det in frame.get("detections", []):
            tid = int(det["track_id"])
            kin = kinematics.get(tid) or {}
            speed = (kin.get("frame_speeds") or {}).get(fidx)
            bbox = det["bbox"]
            centroid = det["centroid"]
            row.append(
                [
                    tid,
                    round(float(bbox[0]), 1),
                    round(float(bbox[1]), 1),
                    round(float(bbox[2]), 1),
                    round(float(bbox[3]), 1),
                    round(float(centroid[0]), 1),
                    round(float(centroid[1]), 1),
                    None if speed is None else round(float(speed), 1),
                ]
            )
        frames.append(row)

    track_meta = []
    for tid in sorted(tracks):
        obs = tracks[tid]
        kin = kinematics.get(tid) or {}
        track_meta.append(
            {
                "id": int(tid),
                "class": str(obs[0]["class_name"]),
                "first_frame": int(obs[0]["frame_idx"]),
                "last_frame": int(obs[-1]["frame_idx"]),
                "alignment": (
                    None if kin.get("direction_alignment") is None else round(float(kin["direction_alignment"]), 4)
                ),
                "net_m": None if kin.get("net_displacement_m") is None else round(float(kin["net_displacement_m"]), 2),
                "median_kmh": (
                    None if kin.get("median_speed_kmh") is None else round(float(kin["median_speed_kmh"]), 1)
                ),
                "max_kmh": None if kin.get("max_speed_kmh") is None else round(float(kin["max_speed_kmh"]), 1),
                "first_moving_frame": kin.get("first_moving_frame"),
                "first_moving_ts": (
                    None if kin.get("first_moving_timestamp") is None else round(float(kin["first_moving_timestamp"]), 3)
                ),
            }
        )

    return {
        "video": cache["video"],
        "pipeline": cache["pipeline"],
        "classes": ALLOWED_CLASS_NAMES,
        "defaults": {
            "counting_line": geometry["counting_line"],
            "calibration": geometry["calibration"],
            "alerts": geometry["alerts"],
        },
        "tracks": track_meta,
        "frames": frames,
        "reference": {
            "counts": counting["totals"],
            "alert_total": alerts["summary"]["total"],
            "alerts_by_rule": alerts["summary"]["by_rule"],
            "alert_ids": [a["id"] for a in alerts["alerts"]],
            "compute_ms": None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(ROOT_DIR / "data" / "tracks_cache.json"))
    parser.add_argument("--out", default=str(ROOT_DIR / "docs" / "data" / "demo.json"))
    args = parser.parse_args()

    payload = build_payload(Path(args.cache))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))

    ref = payload["reference"]
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    print(f"frames: {len(payload['frames'])}  tracks: {len(payload['tracks'])}")
    print(
        "reference counts: total={total} A->B={a} B->A={b} | alerts={n} {by_rule}".format(
            total=ref["counts"]["total"],
            a=ref["counts"]["A->B"],
            b=ref["counts"]["B->A"],
            n=ref["alert_total"],
            by_rule=ref["alerts_by_rule"],
        )
    )


if __name__ == "__main__":
    main()
