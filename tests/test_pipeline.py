"""Unit and integration tests for RoadVision vehicle detection, tracking, counting, calibration, and alerts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from alerts import AlertThresholds, evaluate_alerts
from app import DEFAULT_GEOMETRY, app
from calibration import CalibrationConfig, PerspectiveCalibrator
from counting import CountingLine, count_line_crossings
from tracking import run_tracking


def _make_obs(
    track_id: int,
    coords: list[tuple[float, float]],
    *,
    fps: float = 25.0,
    cls: str = "car",
    box_w: float = 40.0,
    box_h: float = 40.0,
) -> list[dict]:
    obs = []
    for idx, (cx, cy) in enumerate(coords):
        obs.append(
            {
                "frame_idx": idx,
                "timestamp": idx / fps,
                "class_name": cls,
                "confidence": 0.9,
                "bbox": [cx - box_w / 2, cy - box_h, cx + box_w / 2, cy],
                "centroid": [cx, cy - box_h / 2],
            }
        )
    return obs


def test_counting_directions_and_no_double_count_on_recross() -> None:
    line = CountingLine(p1=(0.0, 100.0), p2=(200.0, 100.0))

    # Track 1 crosses A->B once, jitters around line, then moves back and re-crosses A->B:
    # must count A->B once (and B->A at most once), never double-counting A->B.
    t1_pts = [(100, 60), (100, 90), (100, 101), (100, 99), (100, 130), (100, 70), (100, 140)]
    # Track 2 crosses B->A cleanly once.
    t2_pts = [(50, 140), (50, 115), (50, 80)]
    # Track 3 never crosses the finite line segment (passes outside x > 200).
    t3_pts = [(260, 60), (260, 150)]

    def make_centroid_obs(pts: list[tuple[float, float]], cls: str = "car") -> list[dict]:
        return [
            {
                "frame_idx": i,
                "timestamp": i / 25.0,
                "class_name": cls,
                "confidence": 0.9,
                "bbox": [x - 10, y - 10, x + 10, y + 10],
                "centroid": [x, y],
            }
            for i, (x, y) in enumerate(pts)
        ]

    res = count_line_crossings(
        {
            1: make_centroid_obs(t1_pts, "car"),
            2: make_centroid_obs(t2_pts, "truck"),
            3: make_centroid_obs(t3_pts, "bus"),
        },
        line,
    )
    assert res["totals"]["A->B"] == 1
    assert res["totals"]["B->A"] == 2  # track 1 returned B->A once + track 2 crossed B->A once
    assert res["totals"]["by_class"]["car"]["A->B"] == 1
    assert res["totals"]["by_class"]["truck"]["B->A"] == 1
    assert res["totals"]["by_class"]["bus"]["total"] == 0


def test_calibration_exact_speed_recovery_and_scaling() -> None:
    # Identity-like top-down rectangle: 100px = 10m in X, 200px = 40m in Y (5 px/m).
    cfg = CalibrationConfig(
        points=((0.0, 0.0), (100.0, 0.0), (100.0, 200.0), (0.0, 200.0)),
        width_m=10.0,
        length_m=40.0,
        dominant_direction="forward",
    )
    cal = PerspectiveCalibrator(cfg)

    # Vehicle moves 20 m/s = 72 km/h along +Y => 100 px/s => 4 px/frame at 25 fps.
    coords = [(50.0, 10.0 + 4.0 * i) for i in range(40)]
    kin = cal.estimate_track_kinematics({1: _make_obs(1, coords, fps=25.0)})
    assert kin[1]["median_speed_kmh"] == pytest.approx(72.0, rel=0.02)
    assert kin[1]["direction_alignment"] == pytest.approx(1.0, abs=0.01)

    # Doubling length_m must double the estimated speed.
    cfg_2x = CalibrationConfig(
        points=cfg.points, width_m=10.0, length_m=80.0, dominant_direction="forward"
    )
    kin_2x = PerspectiveCalibrator(cfg_2x).estimate_track_kinematics({1: _make_obs(1, coords, fps=25.0)})
    assert kin_2x[1]["median_speed_kmh"] == pytest.approx(144.0, rel=0.02)


def test_uncalibrated_alerts_hide_speed_and_still_detect_zone() -> None:
    coords = [(100.0, 100.0 + i * 2.0) for i in range(15)]
    tracks = {7: _make_obs(7, coords)}
    thresholds = AlertThresholds(
        speed_limit_kmh=30.0,
        excessive_speed_kmh=50.0,
        restricted_polygon=((80.0, 90.0), (130.0, 90.0), (130.0, 140.0), (80.0, 140.0)),
    )
    res = evaluate_alerts(tracks, None, thresholds)
    assert res["rule_availability"]["speed_limit"]["available"] is False
    assert res["rule_availability"]["excessive_speed"]["available"] is False
    assert res["rule_availability"]["wrong_way"]["available"] is False
    assert res["rule_availability"]["restricted_zone"]["available"] is True
    assert res["summary"]["by_rule"]["restricted_zone"] == 1
    assert res["alerts"][0]["speed_kmh"] is None


def test_tracking_refuses_missing_local_weights() -> None:
    with pytest.raises(FileNotFoundError, match="Runtime weight downloads are disabled"):
        run_tracking(Path("data/sample_traffic.mp4"), weights_path=Path("models/does_not_exist.pt"))


def test_corridor_excludes_opposite_carriageway_and_detects_real_wrong_way() -> None:
    cfg = CalibrationConfig(
        points=((0.0, 0.0), (100.0, 0.0), (100.0, 200.0), (0.0, 200.0)),
        width_m=10.0,
        length_m=40.0,
        dominant_direction="forward",
        corridor_only=True,
    )
    cal = PerspectiveCalibrator(cfg)
    # Track 1 drives wrong-way (-Y) INSIDE the calibrated carriageway (x=50 -> wx=5m).
    in_wrong = [(50.0, 180.0 - 4.0 * i) for i in range(25)]
    # Track 2 drives opposite direction (-Y) OUTSIDE the barrier (x=-50 -> wx=-5m).
    out_opp = [(-50.0, 180.0 - 4.0 * i) for i in range(25)]

    tracks = {1: _make_obs(1, in_wrong), 2: _make_obs(2, out_opp)}
    kin = cal.estimate_track_kinematics(tracks)
    res = evaluate_alerts(tracks, kin, AlertThresholds())
    wrong_ids = [a["track_id"] for a in res["alerts"] if a["rule"] == "wrong_way"]
    assert wrong_ids == [1]


def test_api_end_to_end_acceptance() -> None:
    with TestClient(app) as client:
        # 1. Health & HTML UI
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["runtime_network_calls"] is False

        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "RoadVision Traffic Analytics" in r_root.text

        # 2. Initial state has real detections, realistic highway alerts, and zero false wrong-way
        #    alerts from the separated opposite carriageway behind the median barrier.
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        payload = r_state.json()
        assert len(payload["frames"]) > 100
        assert payload["pipeline"]["unique_tracks"] >= 20
        by_rule = payload["initial_analysis"]["alerts"]["summary"]["by_rule"]
        assert by_rule["speed_limit"] > 0
        assert by_rule["excessive_speed"] > 0
        assert by_rule["wrong_way"] == 0
        assert by_rule["restricted_zone"] > 0

        # 3. Flipping dominant direction inside the calibrated carriageway triggers real wrong-way alerts
        cal_rev = dict(DEFAULT_GEOMETRY["calibration"], dominant_direction="reverse")
        r_rev = client.post(
            "/api/analyze",
            json={
                "counting_line": DEFAULT_GEOMETRY["counting_line"],
                "calibration": cal_rev,
                "alerts": DEFAULT_GEOMETRY["alerts"],
            },
        )
        assert r_rev.status_code == 200
        assert r_rev.json()["alerts"]["summary"]["by_rule"]["wrong_way"] > 0

        # 4. Moving the counting line changes the counts
        base_total = payload["initial_analysis"]["counts"]["totals"]["total"]
        moved_req = {
            "counting_line": {"p1": [10.0, 50.0], "p2": [100.0, 50.0]},
            "calibration": DEFAULT_GEOMETRY["calibration"],
            "alerts": DEFAULT_GEOMETRY["alerts"],
        }
        r_moved = client.post("/api/analyze", json=moved_req)
        assert r_moved.status_code == 200
        assert r_moved.json()["counts"]["totals"]["total"] != base_total

        # 5. Changing calibration changes the speed readout
        cal_half = dict(DEFAULT_GEOMETRY["calibration"], length_m=60.0)
        r_cal = client.post(
            "/api/analyze",
            json={
                "counting_line": DEFAULT_GEOMETRY["counting_line"],
                "calibration": cal_half,
                "alerts": DEFAULT_GEOMETRY["alerts"],
            },
        )
        assert r_cal.status_code == 200
        orig_speeds = [
            v["median_speed_kmh"]
            for v in payload["initial_analysis"]["track_speeds"].values()
            if v["median_speed_kmh"] is not None
        ]
        new_speeds = [
            v["median_speed_kmh"]
            for v in r_cal.json()["track_speeds"].values()
            if v["median_speed_kmh"] is not None
        ]
        assert sum(new_speeds) / len(new_speeds) < sum(orig_speeds) / len(orig_speeds)

        # 6. Clearing calibration hides all speed numbers honestly
        r_uncal = client.post(
            "/api/analyze",
            json={
                "counting_line": DEFAULT_GEOMETRY["counting_line"],
                "calibration": {"enabled": False},
                "alerts": DEFAULT_GEOMETRY["alerts"],
            },
        )
        assert r_uncal.status_code == 200
        uncal_body = r_uncal.json()
        assert uncal_body["calibration"]["enabled"] is False
        assert uncal_body["frame_speeds"] == {}
        assert uncal_body["track_speeds"] == {}
        assert uncal_body["alerts"]["summary"]["by_rule"]["speed_limit"] == 0
        assert uncal_body["alerts"]["summary"]["by_rule"]["restricted_zone"] > 0


def test_no_unphysical_speed_spikes_and_alert_matches_box_speed() -> None:
    """Ensure occlusion-unmasking spikes are eliminated and box/alert speeds match."""
    with TestClient(app) as client:
        payload = client.get("/api/state").json()
        fps = float(payload["video"]["fps"])
        analysis = payload["initial_analysis"]
        frame_speeds = analysis["frame_speeds"]

        # Reconstruct per-track time-ordered speeds and check 0.12s delta <= 5.0 km/h.
        by_track: dict[str, list[tuple[int, float]]] = {}
        for f_str, tid_map in frame_speeds.items():
            fidx = int(f_str)
            for tid_str, spd in tid_map.items():
                by_track.setdefault(tid_str, []).append((fidx, float(spd)))

        assert len(by_track) >= 15
        for tid_str, series in by_track.items():
            series.sort(key=lambda x: x[0])
            for k in range(1, len(series)):
                dt = (series[k][0] - series[k - 1][0]) / fps
                if dt > 0:
                    delta_per_012s = abs(series[k][1] - series[k - 1][1]) * (0.12 / dt)
                    assert delta_per_012s <= 5.0, (
                        f"Track #{tid_str} jumped {delta_per_012s:.2f} km/h per 0.12s "
                        f"between frames {series[k-1][0]} and {series[k][0]}"
                    )

        # Every speed alert's reported speed must match the exact frame speed on the box.
        for alert in analysis["alerts"]["alerts"]:
            if alert["rule"] in ("speed_limit", "excessive_speed"):
                f_str = str(alert["frame_idx"])
                tid_str = str(alert["track_id"])
                assert f_str in frame_speeds and tid_str in frame_speeds[f_str]
                assert alert["speed_kmh"] == pytest.approx(frame_speeds[f_str][tid_str], abs=0.15)


