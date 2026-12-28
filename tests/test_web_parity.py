"""Parity test suite verifying that docs/analytics.js matches the Python source of truth identically."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from alerts import AlertThresholds, evaluate_alerts
from app import DEFAULT_GEOMETRY
from calibration import CalibrationConfig, PerspectiveCalibrator
from counting import CountingLine, count_line_crossings
from tracking import build_track_index, load_tracking_cache

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "docs" / "data" / "scene_data.json"
ANALYTICS_JS = ROOT / "docs" / "analytics.js"


def _run_js_analytics(line_dict: dict, alerts_dict: dict) -> dict:
    script = f"""
const fs = require('fs');
const A = require({json.dumps(str(ANALYTICS_JS))});
const bundle = JSON.parse(fs.readFileSync({json.dumps(str(BUNDLE_PATH))}, 'utf8'));
const scene = A.unpackSceneData(bundle);
const counts = A.countLineCrossings(scene.tracks, {json.dumps(line_dict)}, scene.classes);
const alerts = A.evaluateAlerts(scene.tracks, scene.kinematics, {json.dumps(alerts_dict)});
const t104 = scene.kinematics.get(104);
console.log(JSON.stringify({{
  counts,
  alerts,
  track_104: {{ median: t104.median_speed_kmh, max: t104.max_speed_kmh }}
}}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def test_js_default_settings_exact_python_parity() -> None:
    tracking_data = load_tracking_cache(ROOT / "data" / "tracks_cache.json")
    tracks = build_track_index(tracking_data)
    cal = PerspectiveCalibrator(CalibrationConfig.from_dict(DEFAULT_GEOMETRY["calibration"]))
    kin = cal.estimate_track_kinematics(tracks)

    py_counts = count_line_crossings(tracks, CountingLine.from_dict(DEFAULT_GEOMETRY["counting_line"]))
    py_alerts = evaluate_alerts(tracks, kin, AlertThresholds.from_dict(DEFAULT_GEOMETRY["alerts"]))

    js_res = _run_js_analytics(
        DEFAULT_GEOMETRY["counting_line"],
        {**DEFAULT_GEOMETRY["alerts"], "min_speed_frames": 8, "min_zone_frames": 3},
    )

    # Exact default bar specified in requirements
    assert js_res["counts"]["totals"]["total"] == 18
    assert js_res["counts"]["totals"] == py_counts["totals"]
    assert js_res["counts"]["events"] == py_counts["events"]

    assert js_res["alerts"]["summary"]["total"] == 11
    assert js_res["alerts"]["summary"]["by_rule"]["wrong_way"] == 0
    assert js_res["alerts"]["summary"] == py_alerts["summary"]
    assert js_res["alerts"]["alerts"] == py_alerts["alerts"]

    assert js_res["track_104"]["median"] == 49.2
    assert js_res["track_104"]["max"] == 51.5


def test_js_dragged_lines_and_custom_thresholds_match_python() -> None:
    tracking_data = load_tracking_cache(ROOT / "data" / "tracks_cache.json")
    tracks = build_track_index(tracking_data)
    cal = PerspectiveCalibrator(CalibrationConfig.from_dict(DEFAULT_GEOMETRY["calibration"]))
    kin = cal.estimate_track_kinematics(tracks)

    test_lines = [
        {"p1": [200.0, 500.0], "p2": [1050.0, 500.0]},
        {"p1": [15.0, 265.0], "p2": [500.0, 360.0]},
        {"p1": [300.0, 340.0], "p2": [900.0, 620.0]},
        {"p1": [10.0, 40.0], "p2": [200.0, 40.0]},
    ]
    for line_dict in test_lines:
        py_c = count_line_crossings(tracks, CountingLine.from_dict(line_dict))
        js_r = _run_js_analytics(
            line_dict,
            {**DEFAULT_GEOMETRY["alerts"], "min_speed_frames": 8, "min_zone_frames": 3},
        )
        assert js_r["counts"]["totals"] == py_c["totals"]
        assert js_r["counts"]["events"] == py_c["events"]

    alert_cases = [
        (45.0, 60.0, 4),
        (60.0, 75.0, 12),
        (50.0, 65.0, 15),
    ]
    for sl, ex, min_f in alert_cases:
        cfg = {**DEFAULT_GEOMETRY["alerts"], "speed_limit_kmh": sl, "excessive_speed_kmh": ex}
        py_a = evaluate_alerts(tracks, kin, AlertThresholds.from_dict(cfg), min_speed_frames=min_f)
        js_r = _run_js_analytics(
            DEFAULT_GEOMETRY["counting_line"],
            {**cfg, "min_speed_frames": min_f, "min_zone_frames": 3},
        )
        assert js_r["alerts"]["summary"] == py_a["summary"]
        assert js_r["alerts"]["alerts"] == py_a["alerts"]
