"""Export a compact static web bundle into docs/ for GitHub Pages and offline viewing.

Runs the Python modules (tracking.py, calibration.py, counting.py, alerts.py) as the
single source of truth and writes:
  - docs/data/scene_data.json   (compact frames, tracks, precomputed Python kinematics, defaults)
  - docs/data/sample_traffic.mp4 (copied from data/sample_traffic.mp4)

No Python backend, model weights, or external network calls are needed to open docs/index.html.

Usage:
    python export_web_bundle.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

from alerts import AlertThresholds, evaluate_alerts
from app import DEFAULT_GEOMETRY
from calibration import CalibrationConfig, PerspectiveCalibrator
from counting import CountingLine, count_line_crossings
from tracking import ALLOWED_CLASS_NAMES, build_track_index, load_tracking_cache

ROOT_DIR = Path(__file__).resolve().parent
VIDEO_SRC = ROOT_DIR / "data" / "sample_traffic.mp4"
CACHE_SRC = ROOT_DIR / "data" / "tracks_cache.json"
DOCS_DIR = ROOT_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "data"


def build_scene_bundle() -> Dict[str, Any]:
    """Build compact JSON structure using Python calibration/counting/alerts as source of truth."""
    tracking_data = load_tracking_cache(CACHE_SRC)
    tracks = build_track_index(tracking_data)

    cal_cfg = CalibrationConfig.from_dict(DEFAULT_GEOMETRY["calibration"])
    assert cal_cfg is not None
    calibrator = PerspectiveCalibrator(cal_cfg)
    kinematics = calibrator.estimate_track_kinematics(tracks)

    line_cfg = CountingLine.from_dict(DEFAULT_GEOMETRY["counting_line"])
    ref_counts = count_line_crossings(tracks, line_cfg)
    thresholds = AlertThresholds.from_dict(DEFAULT_GEOMETRY["alerts"])
    ref_alerts = evaluate_alerts(tracks, kinematics, thresholds)

    class_to_idx = {name: idx for idx, name in enumerate(ALLOWED_CLASS_NAMES)}

    # Compact frame array: each detection is [track_id, class_idx, x1, y1, x2, y2, cx, cy]
    compact_frames: List[List[Any]] = []
    for frame in tracking_data["frames"]:
        dets = []
        for d in frame["detections"]:
            x1, y1, x2, y2 = d["bbox"]
            cx, cy = d["centroid"]
            dets.append(
                [
                    int(d["track_id"]),
                    class_to_idx[d["class_name"]],
                    round(float(x1), 1),
                    round(float(y1), 1),
                    round(float(x2), 1),
                    round(float(y2), 1),
                    round(float(cx), 1),
                    round(float(cy), 1),
                ]
            )
        compact_frames.append([int(frame["frame_idx"]), round(float(frame["timestamp"]), 4), dets])

    # Exact precomputed Python kinematics per track (source of truth for speeds & direction).
    compact_kinematics: Dict[str, Any] = {}
    for tid, kin in kinematics.items():
        # Store non-null per-frame speeds as [[frame_idx, speed_kmh], ...]
        fs_pairs = [
            [int(fidx), round(float(spd), 1)]
            for fidx, spd in sorted(kin["frame_speeds"].items())
            if spd is not None
        ]
        compact_kinematics[str(tid)] = {
            "med": kin["median_speed_kmh"],
            "max": kin["max_speed_kmh"],
            "align": kin["direction_alignment"],
            "disp": kin["net_displacement_m"],
            "f_mov": kin["first_moving_frame"],
            "t_mov": kin["first_moving_timestamp"],
            "fs": fs_pairs,
        }

    t104 = kinematics.get(104, {})
    return {
        "version": 1,
        "video": tracking_data["video"],
        "classes": ALLOWED_CLASS_NAMES,
        "pipeline": {
            "model": tracking_data["pipeline"]["model"],
            "tracker": tracking_data["pipeline"]["tracker"],
            "unique_tracks": tracking_data["pipeline"]["unique_tracks"],
        },
        "defaults": {
            "counting_line": DEFAULT_GEOMETRY["counting_line"],
            "calibration": DEFAULT_GEOMETRY["calibration"],
            "alerts": {
                **DEFAULT_GEOMETRY["alerts"],
                "min_speed_frames": 8,
                "min_zone_frames": 3,
                "wrong_way_alignment_threshold": -0.55,
            },
        },
        "reference": {
            "totals": ref_counts["totals"],
            "alerts_summary": ref_alerts["summary"],
            "track_104": {
                "median_speed_kmh": t104.get("median_speed_kmh"),
                "max_speed_kmh": t104.get("max_speed_kmh"),
            },
        },
        "kinematics": compact_kinematics,
        "frames": compact_frames,
    }


def main() -> None:
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    bundle = build_scene_bundle()

    json_out = DOCS_DATA_DIR / "scene_data.json"
    with json_out.open("w", encoding="utf-8") as fh:
        json.dump(bundle, fh, separators=(",", ":"))

    video_out = DOCS_DATA_DIR / "sample_traffic.mp4"
    if not video_out.is_file() or video_out.stat().st_size != VIDEO_SRC.stat().st_size:
        shutil.copy2(VIDEO_SRC, video_out)

    print(
        f"Wrote {json_out} ({json_out.stat().st_size / 1024:.1f} KB) and "
        f"{video_out} ({video_out.stat().st_size / (1024 * 1024):.2f} MB)"
    )
    print("Reference parity targets:", json.dumps(bundle["reference"]))


if __name__ == "__main__":
    main()
