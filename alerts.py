"""Safety alert rules engine for traffic video analytics.

Evaluates four configurable rules against real track detections and (when
perspective calibration is active) calibrated ground-plane kinematics:
  1. ``speed_limit``     — estimated speed above threshold 1 (and <= threshold 2)
  2. ``excessive_speed`` — estimated speed above threshold 2 (higher threshold)
  3. ``wrong_way``       — sustained movement against the calibrated dominant direction
  4. ``restricted_zone`` — entry into a user-drawn restricted polygon
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class AlertThresholds:
    """User-configurable alert thresholds and restricted zone polygon."""

    speed_limit_kmh: float = 70.0
    excessive_speed_kmh: float = 100.0
    restricted_polygon: Tuple[Tuple[float, float], ...] = ()
    enable_speed_limit: bool = True
    enable_excessive_speed: bool = True
    enable_wrong_way: bool = True
    enable_restricted_zone: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AlertThresholds":
        if not data:
            return cls()
        speed_limit = float(data.get("speed_limit_kmh", 70.0))
        excessive = float(data.get("excessive_speed_kmh", 100.0))
        if speed_limit <= 0 or excessive <= 0:
            raise ValueError("Speed thresholds must be positive numbers.")
        if excessive < speed_limit:
            raise ValueError("Excessive speed threshold must be >= speed limit threshold.")

        raw_poly = data.get("restricted_polygon") or []
        poly: Tuple[Tuple[float, float], ...] = tuple((float(p[0]), float(p[1])) for p in raw_poly)
        if 0 < len(poly) < 3:
            raise ValueError("Restricted polygon must contain at least 3 points (or be empty).")

        return cls(
            speed_limit_kmh=speed_limit,
            excessive_speed_kmh=excessive,
            restricted_polygon=poly,
            enable_speed_limit=bool(data.get("enable_speed_limit", True)),
            enable_excessive_speed=bool(data.get("enable_excessive_speed", True)),
            enable_wrong_way=bool(data.get("enable_wrong_way", True)),
            enable_restricted_zone=bool(data.get("enable_restricted_zone", True)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speed_limit_kmh": self.speed_limit_kmh,
            "excessive_speed_kmh": self.excessive_speed_kmh,
            "restricted_polygon": [[round(p[0], 2), round(p[1], 2)] for p in self.restricted_polygon],
            "enable_speed_limit": self.enable_speed_limit,
            "enable_excessive_speed": self.enable_excessive_speed,
            "enable_wrong_way": self.enable_wrong_way,
            "enable_restricted_zone": self.enable_restricted_zone,
        }


def evaluate_alerts(
    tracks: Dict[int, List[Dict[str, Any]]],
    kinematics: Optional[Dict[int, Dict[str, Any]]],
    thresholds: AlertThresholds,
    *,
    min_zone_frames: int = 3,
    min_speed_frames: int = 3,
    wrong_way_alignment_threshold: float = -0.55,
) -> Dict[str, Any]:
    """Evaluate all four safety rules and return deduplicated alert events.

    If ``kinematics`` is ``None`` (no perspective calibration active), speed and
    wrong-way rules are marked unavailable with an explicit explanation rather
    than guessing numbers.
    """
    is_calibrated = kinematics is not None
    has_polygon = len(thresholds.restricted_polygon) >= 3

    rule_availability = {
        "speed_limit": {
            "available": is_calibrated and thresholds.enable_speed_limit,
            "reason": (
                None
                if (is_calibrated and thresholds.enable_speed_limit)
                else (
                    "Disabled by user."
                    if not thresholds.enable_speed_limit
                    else "Unavailable: requires 4-point perspective calibration."
                )
            ),
        },
        "excessive_speed": {
            "available": is_calibrated and thresholds.enable_excessive_speed,
            "reason": (
                None
                if (is_calibrated and thresholds.enable_excessive_speed)
                else (
                    "Disabled by user."
                    if not thresholds.enable_excessive_speed
                    else "Unavailable: requires 4-point perspective calibration."
                )
            ),
        },
        "wrong_way": {
            "available": is_calibrated and thresholds.enable_wrong_way,
            "reason": (
                None
                if (is_calibrated and thresholds.enable_wrong_way)
                else (
                    "Disabled by user."
                    if not thresholds.enable_wrong_way
                    else "Unavailable: requires perspective calibration to define dominant travel direction."
                )
            ),
        },
        "restricted_zone": {
            "available": has_polygon and thresholds.enable_restricted_zone,
            "reason": (
                None
                if (has_polygon and thresholds.enable_restricted_zone)
                else (
                    "Disabled by user."
                    if not thresholds.enable_restricted_zone
                    else "No restricted polygon drawn."
                )
            ),
        },
    }

    poly_np: Optional[np.ndarray] = None
    poly_bounds: Optional[Tuple[float, float, float, float]] = None
    if has_polygon and thresholds.enable_restricted_zone:
        poly_np = np.array(thresholds.restricted_polygon, dtype=np.float32)
        xs = [p[0] for p in thresholds.restricted_polygon]
        ys = [p[1] for p in thresholds.restricted_polygon]
        poly_bounds = (min(xs), max(xs), min(ys), max(ys))

    alerts: List[Dict[str, Any]] = []

    for track_id, obs in tracks.items():
        if not obs:
            continue
        cls_name = str(obs[0]["class_name"])
        kin = kinematics.get(track_id) if kinematics is not None else None
        frame_speeds: Dict[int, Optional[float]] = kin["frame_speeds"] if kin else {}

        # --- Rules 1 & 2: Speed limit & Excessive speed (calibrated only) ---
        if is_calibrated and kin is not None:
            speed_over_limit: List[Tuple[int, float, float]] = []
            speed_over_excessive: List[Tuple[int, float, float]] = []

            for item in obs:
                fidx = int(item["frame_idx"])
                ts = float(item["timestamp"])
                spd = frame_speeds.get(fidx)
                if spd is None:
                    continue
                if spd > thresholds.excessive_speed_kmh:
                    speed_over_excessive.append((fidx, ts, spd))
                if spd > thresholds.speed_limit_kmh:
                    speed_over_limit.append((fidx, ts, spd))

            if thresholds.enable_excessive_speed and len(speed_over_excessive) >= min_speed_frames:
                # Record at the peak excessive-speed frame so clicking seeks right to the infraction.
                peak_fidx, peak_ts, peak_spd = max(speed_over_excessive, key=lambda x: x[2])
                alerts.append(
                    {
                        "id": f"excessive_speed-{track_id}-{peak_fidx}",
                        "rule": "excessive_speed",
                        "rule_label": "Excessive Speed",
                        "severity": "critical",
                        "track_id": int(track_id),
                        "class_name": cls_name,
                        "frame_idx": peak_fidx,
                        "timestamp": round(peak_ts, 3),
                        "speed_kmh": round(peak_spd, 1),
                        "speed_is_estimated": True,
                        "detail": (
                            f"Est. {peak_spd:.1f} km/h exceeded excessive limit "
                            f"({thresholds.excessive_speed_kmh:g} km/h)"
                        ),
                    }
                )
            elif thresholds.enable_speed_limit and len(speed_over_limit) >= min_speed_frames:
                peak_fidx, peak_ts, peak_spd = max(speed_over_limit, key=lambda x: x[2])
                alerts.append(
                    {
                        "id": f"speed_limit-{track_id}-{peak_fidx}",
                        "rule": "speed_limit",
                        "rule_label": "Speed Limit Exceeded",
                        "severity": "warning",
                        "track_id": int(track_id),
                        "class_name": cls_name,
                        "frame_idx": peak_fidx,
                        "timestamp": round(peak_ts, 3),
                        "speed_kmh": round(peak_spd, 1),
                        "speed_is_estimated": True,
                        "detail": (
                            f"Est. {peak_spd:.1f} km/h exceeded speed limit "
                            f"({thresholds.speed_limit_kmh:g} km/h)"
                        ),
                    }
                )

            # --- Rule 3: Wrong-way movement against calibrated dominant direction ---
            alignment = kin.get("direction_alignment")
            if (
                thresholds.enable_wrong_way
                and alignment is not None
                and alignment < wrong_way_alignment_threshold
            ):
                trigger_frame = kin.get("first_moving_frame")
                trigger_ts = kin.get("first_moving_timestamp")
                if trigger_frame is None or trigger_ts is None:
                    mid = obs[len(obs) // 2]
                    trigger_frame = int(mid["frame_idx"])
                    trigger_ts = float(mid["timestamp"])
                spd_at_frame = frame_speeds.get(int(trigger_frame))
                if spd_at_frame is None:
                    spd_at_frame = kin.get("median_speed_kmh")
                alerts.append(
                    {
                        "id": f"wrong_way-{track_id}-{trigger_frame}",
                        "rule": "wrong_way",
                        "rule_label": "Wrong-Way Travel",
                        "severity": "critical",
                        "track_id": int(track_id),
                        "class_name": cls_name,
                        "frame_idx": int(trigger_frame),
                        "timestamp": round(float(trigger_ts), 3),
                        "speed_kmh": round(float(spd_at_frame), 1) if spd_at_frame is not None else None,
                        "speed_is_estimated": spd_at_frame is not None,
                        "detail": (
                            f"Sustained movement ({kin.get('net_displacement_m', 0):.1f} m) "
                            "against calibrated dominant direction"
                        ),
                    }
                )

        # --- Rule 4: Entry into restricted polygon (works with or without calibration) ---
        if poly_np is not None and poly_bounds is not None:
            min_px, max_px, min_py, max_py = poly_bounds
            consecutive_inside = 0
            entry_obs: Optional[Dict[str, Any]] = None
            for item in obs:
                x1, y1, x2, y2 = item["bbox"]
                # Test road-contact point (bottom-center) against the restricted polygon.
                gx = 0.5 * (x1 + x2)
                gy = float(y2)
                inside = (
                    min_px <= gx <= max_px
                    and min_py <= gy <= max_py
                    and cv2.pointPolygonTest(poly_np, (gx, gy), False) >= 0
                )
                if inside:
                    consecutive_inside += 1
                    if entry_obs is None:
                        entry_obs = item
                    if consecutive_inside >= min_zone_frames:
                        e_fidx = int(entry_obs["frame_idx"])
                        e_ts = float(entry_obs["timestamp"])
                        e_spd = frame_speeds.get(e_fidx) if is_calibrated else None
                        if e_spd is None and is_calibrated and kin is not None:
                            e_spd = kin.get("median_speed_kmh")
                        alerts.append(
                            {
                                "id": f"restricted_zone-{track_id}-{e_fidx}",
                                "rule": "restricted_zone",
                                "rule_label": "Restricted Zone Entry",
                                "severity": "high",
                                "track_id": int(track_id),
                                "class_name": cls_name,
                                "frame_idx": e_fidx,
                                "timestamp": round(e_ts, 3),
                                "speed_kmh": round(float(e_spd), 1) if e_spd is not None else None,
                                "speed_is_estimated": e_spd is not None,
                                "detail": "Road-contact point entered user-defined restricted polygon",
                            }
                        )
                        break
                else:
                    consecutive_inside = 0
                    entry_obs = None

    alerts.sort(key=lambda a: (a["frame_idx"], a["track_id"], a["rule"]))

    counts_by_rule = {
        "speed_limit": sum(1 for a in alerts if a["rule"] == "speed_limit"),
        "excessive_speed": sum(1 for a in alerts if a["rule"] == "excessive_speed"),
        "wrong_way": sum(1 for a in alerts if a["rule"] == "wrong_way"),
        "restricted_zone": sum(1 for a in alerts if a["rule"] == "restricted_zone"),
    }

    return {
        "alerts": alerts,
        "summary": {
            "total": len(alerts),
            "by_rule": counts_by_rule,
        },
        "rule_availability": rule_availability,
        "thresholds": thresholds.to_dict(),
    }
