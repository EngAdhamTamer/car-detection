"""Ground-plane perspective calibration (homography) and vehicle speed estimation.

All speeds produced by this module are geometric estimates derived from a 4-point
planar homography mapping image coordinates (pixels) to road-plane coordinates
(metres). When no valid calibration is active, speed is explicitly returned as
``None`` (unavailable) — never invented or estimated from pixel displacement alone.

By default (``corridor_only=True``), speed and dominant-direction checks are
scoped laterally to the calibrated carriageway corridor (calibrated width plus
adjacent shoulder margin), excluding separated opposite-direction carriageways
behind a median barrier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CalibrationConfig:
    """Four ground-plane corner points forming a known rectangle in metres.

    Points must be ordered clockwise starting from the far-left corner:
        0: Top-Left (far-left)       -> (0, 0) m
        1: Top-Right (far-right)     -> (width_m, 0) m
        2: Bottom-Right (near-right) -> (width_m, length_m) m
        3: Bottom-Left (near-left)   -> (0, length_m) m

    ``dominant_direction`` defines the expected legal travel direction along the
    calibrated road axis:
        - ``"forward"``: increasing ground-plane Y (top-to-bottom / approaching camera)
        - ``"reverse"``: decreasing ground-plane Y (bottom-to-top / receding from camera)

    ``corridor_only`` restricts speed & wrong-way evaluation to vehicles inside
    the calibrated carriageway's lateral corridor so separated opposite-direction
    lanes behind a barrier do not trigger false wrong-way alerts.
    """

    points: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    width_m: float
    length_m: float
    dominant_direction: str = "forward"
    corridor_only: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["CalibrationConfig"]:
        if not data or not data.get("enabled", True):
            return None
        raw_pts = data.get("points")
        if not raw_pts or len(raw_pts) != 4:
            return None
        width_m = float(data.get("width_m", 0))
        length_m = float(data.get("length_m", 0))
        if width_m <= 0 or length_m <= 0:
            raise ValueError("Calibration width_m and length_m must be positive.")
        pts = tuple((float(p[0]), float(p[1])) for p in raw_pts)
        direction = str(data.get("dominant_direction", "forward")).lower()
        if direction not in ("forward", "reverse"):
            raise ValueError("dominant_direction must be 'forward' or 'reverse'.")
        corridor_only = bool(data.get("corridor_only", True))
        return cls(
            points=pts,  # type: ignore[arg-type]
            width_m=width_m,
            length_m=length_m,
            dominant_direction=direction,
            corridor_only=corridor_only,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "points": [[round(p[0], 2), round(p[1], 2)] for p in self.points],
            "width_m": self.width_m,
            "length_m": self.length_m,
            "dominant_direction": self.dominant_direction,
            "corridor_only": self.corridor_only,
        }


def _fast_median(values: List[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n & 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


class PerspectiveCalibrator:
    """Projects image-space ground-contact points into metres via 2D homography."""

    def __init__(self, config: CalibrationConfig) -> None:
        self.config = config
        src = np.array(config.points, dtype=np.float32)

        area = float(cv2.contourArea(src))
        if area < 100.0:
            raise ValueError("Calibration quad area is too small; select four distinct road corners.")
        if not cv2.isContourConvex(src.astype(np.int32)):
            raise ValueError(
                "Calibration points must form a convex quadrilateral ordered clockwise "
                "(top-left, top-right, bottom-right, bottom-left)."
            )

        dst = np.array(
            [
                [0.0, 0.0],
                [config.width_m, 0.0],
                [config.width_m, config.length_m],
                [0.0, config.length_m],
            ],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(src, dst)
        if abs(float(np.linalg.det(H))) < 1e-12:
            raise ValueError("Homography matrix is singular; adjust the four calibration points.")

        self.homography: np.ndarray = H.astype(np.float64)
        self.inv_homography: np.ndarray = np.linalg.inv(self.homography)

        # Unpack scalar homography coefficients for low-latency inner-loop projection.
        self._h00 = float(self.homography[0, 0])
        self._h01 = float(self.homography[0, 1])
        self._h02 = float(self.homography[0, 2])
        self._h10 = float(self.homography[1, 0])
        self._h11 = float(self.homography[1, 1])
        self._h12 = float(self.homography[1, 2])
        self._h20 = float(self.homography[2, 0])
        self._h21 = float(self.homography[2, 1])
        self._h22 = float(self.homography[2, 2])

        # Conservative projection bounds to reject horizon/vanishing-line blow-ups.
        self._max_x = max(config.width_m * 8.0, 80.0)
        self._max_y = max(config.length_m * 8.0, 400.0)
        self._min_y = -max(config.length_m * 5.0, 250.0)

        # Lateral bounds for the calibrated carriageway corridor (calibrated lanes + adjacent
        # right shoulder margin, strictly excluding opposite-direction lanes left of P1-P4).
        self._corridor_min_x = 0.0
        self._corridor_max_x = config.width_m + 3.8

        # Restrict speed projections to the well-conditioned depth span of the quad.
        top_edge_y = min(config.points[0][1], config.points[1][1])
        bottom_edge_y = max(config.points[2][1], config.points[3][1])
        self._min_reliable_img_y = top_edge_y
        self._max_reliable_img_y = bottom_edge_y + 25.0

    @property
    def dominant_unit_vector(self) -> Tuple[float, float]:
        """Expected travel direction unit vector in ground-plane metres."""
        return (0.0, 1.0) if self.config.dominant_direction == "forward" else (0.0, -1.0)

    def _in_corridor(self, wx: float) -> bool:
        if not self.config.corridor_only:
            return True
        return self._corridor_min_x <= wx <= self._corridor_max_x

    def project_point(
        self,
        x: float,
        y: float,
        *,
        strict_region: bool = False,
        enforce_corridor: bool = False,
    ) -> Optional[Tuple[float, float]]:
        """Map an image pixel coordinate ``(x, y)`` to ground-plane metres ``(wx, wy)``.

        Returns ``None`` if the point lies near/above the vanishing line where the
        homography becomes numerically ill-conditioned, or outside the calibrated
        carriageway corridor when ``enforce_corridor=True``.
        """
        if strict_region and (y < self._min_reliable_img_y or y > self._max_reliable_img_y):
            return None

        w = self._h20 * x + self._h21 * y + self._h22
        if w <= 1e-3:
            return None

        inv_w = 1.0 / w
        wx = (self._h00 * x + self._h01 * y + self._h02) * inv_w
        wy = (self._h10 * x + self._h11 * y + self._h12) * inv_w

        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None
        if abs(wx) > self._max_x or wy > self._max_y or wy < self._min_y:
            return None
        if enforce_corridor and not self._in_corridor(wx):
            return None
        return (wx, wy)

    def estimate_track_kinematics(
        self,
        tracks: Dict[int, List[Dict[str, Any]]],
        *,
        window_seconds: float = 0.80,
        min_dt: float = 0.44,
        max_dt: float = 1.15,
        max_plausible_kmh: float = 180.0,
        max_accel_ms2: float = 8.0,
    ) -> Dict[int, Dict[str, Any]]:
        """Estimate per-frame speeds (km/h) and net travel vectors for tracks.

        Uses the bottom-center of each bounding box as the road-plane contact
        point. To eliminate false velocity spikes caused by occlusion unmasking
        (where ``y2`` drops abruptly while the vehicle roof stays steady), each
        candidate frame pair is checked for aspect/scale consistency (``dh`` vs
        ``dw``). Pairwise speeds in a sliding temporal window are combined via
        median-of-slopes, smoothed with a rolling median, and bounded by a
        zero-phase bidirectional physical acceleration limiter (``max_accel_ms2``).
        """
        results: Dict[int, Dict[str, Any]] = {}
        dom_x, dom_y = self.dominant_unit_vector
        enforce_corridor = self.config.corridor_only
        hypot = math.hypot
        max_dv_per_s = max_accel_ms2 * 3.6  # km/h per second

        for track_id, obs in tracks.items():
            corridor_world: List[Tuple[int, float, Tuple[float, float]]] = []
            # Valid speed-region points: (frame_idx, timestamp, wx, wy, h, w)
            speed_pts: List[Tuple[int, float, float, float, float, float]] = []

            for item in obs:
                x1, y1, x2, y2 = item["bbox"]
                gx = 0.5 * (x1 + x2)
                gy = float(y2)
                ts = float(item["timestamp"])
                fidx = int(item["frame_idx"])
                h = float(y2 - y1)
                w = float(x2 - x1)
                h = h if h > 1.0 else 1.0
                w = w if w > 1.0 else 1.0

                p_any = self.project_point(
                    gx,
                    gy,
                    strict_region=enforce_corridor,
                    enforce_corridor=enforce_corridor,
                )
                if p_any is not None:
                    corridor_world.append((fidx, ts, p_any))
                    if self._min_reliable_img_y <= gy <= self._max_reliable_img_y:
                        speed_pts.append((fidx, ts, p_any[0], p_any[1], h, w))

            # 1) Stride-sampled pairwise median speeds over [min_dt, max_dt] window
            #    with occlusion-aspect consistency guard.
            n_sp = len(speed_pts)
            raw_f: List[int] = []
            raw_t: List[float] = []
            raw_v: List[float] = []

            if n_sp >= 10:
                stride = 3 if n_sp > 20 else 1
                for i in range(n_sp):
                    fi, ti, wxi, wyi, hi, wi = speed_pts[i]
                    slopes: List[float] = []
                    lo = i - 27 if i > 27 else 0
                    hi_idx = i + 28 if i + 28 < n_sp else n_sp
                    for j in range(lo, hi_idx, stride):
                        if j == i:
                            continue
                        _, tj, wxj, wyj, hj, wj = speed_pts[j]
                        dt = abs(ti - tj)
                        if dt < min_dt or dt > max_dt:
                            continue
                        min_h = hi if hi < hj else hj
                        min_w = wi if wi < wj else wj
                        dh_rel = abs(hi - hj) / min_h
                        dw_rel = abs(wi - wj) / min_w
                        # Reject occlusion-unmasking pairs where box height shifts
                        # disproportionately relative to box width.
                        if abs(dh_rel - dw_rel) > 0.10 or dh_rel > 0.22:
                            continue
                        spd = (hypot(wxi - wxj, wyi - wyj) / dt) * 3.6
                        if 0.0 <= spd <= max_plausible_kmh:
                            slopes.append(spd)

                    if len(slopes) >= 4:
                        slopes.sort()
                        raw_f.append(fi)
                        raw_t.append(ti)
                        raw_v.append(slopes[len(slopes) // 2])

            smoothed_by_frame: Dict[int, Optional[float]] = {}
            valid_speeds: List[float] = []

            m = len(raw_v)
            if m >= 6:
                # 2) Rolling median (window = 11) to suppress isolated outliers.
                med_v: List[float] = [0.0] * m
                for k in range(m):
                    lo = k - 5 if k > 5 else 0
                    hi_k = k + 6 if k + 6 < m else m
                    med_v[k] = _fast_median(raw_v[lo:hi_k])

                # 3) Zero-phase bidirectional physical acceleration clamp (<= max_accel_ms2).
                fwd = list(med_v)
                for k in range(1, m):
                    dt = raw_t[k] - raw_t[k - 1]
                    if dt < 0.04:
                        dt = 0.04
                    lim = max_dv_per_s * dt
                    if fwd[k] > fwd[k - 1] + lim:
                        fwd[k] = fwd[k - 1] + lim
                    elif fwd[k] < fwd[k - 1] - lim:
                        fwd[k] = fwd[k - 1] - lim

                bwd = list(med_v)
                for k in range(m - 2, -1, -1):
                    dt = raw_t[k + 1] - raw_t[k]
                    if dt < 0.04:
                        dt = 0.04
                    lim = max_dv_per_s * dt
                    if bwd[k] > bwd[k + 1] + lim:
                        bwd[k] = bwd[k + 1] + lim
                    elif bwd[k] < bwd[k + 1] - lim:
                        bwd[k] = bwd[k + 1] - lim

                for k in range(m):
                    val = round(0.5 * (fwd[k] + bwd[k]), 1)
                    smoothed_by_frame[raw_f[k]] = val
                    valid_speeds.append(val)

            # Net travel direction strictly within the calibrated carriageway corridor.
            direction_alignment: Optional[float] = None
            net_displacement_m = 0.0
            first_moving_frame: Optional[int] = None
            first_moving_ts: Optional[float] = None

            if len(corridor_world) >= 6:
                p_start = corridor_world[0][2]
                p_end = corridor_world[-1][2]
                dx = p_end[0] - p_start[0]
                dy = p_end[1] - p_start[1]
                net_displacement_m = hypot(dx, dy)
                if net_displacement_m >= 2.0:
                    direction_alignment = (dx * dom_x + dy * dom_y) / net_displacement_m
                    for fidx_w, ts_w, pt_w in corridor_world[5:]:
                        if hypot(pt_w[0] - p_start[0], pt_w[1] - p_start[1]) >= 2.0:
                            first_moving_frame = fidx_w
                            first_moving_ts = ts_w
                            break

            results[track_id] = {
                "frame_speeds": smoothed_by_frame,
                "median_speed_kmh": round(_fast_median(valid_speeds), 1) if valid_speeds else None,
                "max_speed_kmh": round(max(valid_speeds), 1) if valid_speeds else None,
                "direction_alignment": round(direction_alignment, 3) if direction_alignment is not None else None,
                "net_displacement_m": round(net_displacement_m, 2),
                "first_moving_frame": first_moving_frame,
                "first_moving_timestamp": first_moving_ts,
                "in_calibrated_corridor": len(corridor_world) >= 6,
                "is_estimated": True,
            }

        return results


def homography_summary(config: Optional[CalibrationConfig]) -> Dict[str, Any]:
    """Return UI-safe metadata describing the current calibration state."""
    if config is None:
        return {
            "enabled": False,
            "status": "unavailable",
            "reason": "No perspective calibration set. Click 4 road corners and enter width & length in metres to estimate speeds.",
            "points": [],
            "width_m": None,
            "length_m": None,
            "dominant_direction": "forward",
            "corridor_only": True,
        }
    scope_text = (
        "Scoped to calibrated carriageway (opposite carriageway excluded)."
        if config.corridor_only
        else "Applied across full camera frame."
    )
    return {
        "enabled": True,
        "status": "calibrated",
        "reason": (
            f"4-point ground-plane homography active ({config.width_m:g}m × {config.length_m:g}m). "
            f"{scope_text} All speed readouts are geometric estimates."
        ),
        "points": [[round(p[0], 2), round(p[1], 2)] for p in config.points],
        "width_m": config.width_m,
        "length_m": config.length_m,
        "dominant_direction": config.dominant_direction,
        "corridor_only": config.corridor_only,
    }
