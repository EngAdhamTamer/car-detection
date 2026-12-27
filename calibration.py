"""Ground-plane perspective calibration (homography) and vehicle speed estimation.

All speeds produced by this module are geometric estimates derived from a 4-point
planar homography mapping image coordinates (pixels) to road-plane coordinates
(metres). When no valid calibration is active, speed is explicitly returned as
``None`` (unavailable) — never invented or estimated from pixel displacement alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CalibrationConfig:
    """Four ground-plane corner points forming a known rectangle in metres.

    Points must be ordered clockwise starting from the far-left corner:
        0: Top-Left (far-left)     -> (0, 0) m
        1: Top-Right (far-right)   -> (width_m, 0) m
        2: Bottom-Right (near-right) -> (width_m, length_m) m
        3: Bottom-Left (near-left) -> (0, length_m) m

    ``dominant_direction`` defines the expected legal travel direction along the
    calibrated road axis:
        - ``"forward"``: increasing ground-plane Y (top-to-bottom / approaching camera)
        - ``"reverse"``: decreasing ground-plane Y (bottom-to-top / receding from camera)
    """

    points: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    width_m: float
    length_m: float
    dominant_direction: str = "forward"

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
        return cls(
            points=pts,  # type: ignore[arg-type]
            width_m=width_m,
            length_m=length_m,
            dominant_direction=direction,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "points": [[round(p[0], 2), round(p[1], 2)] for p in self.points],
            "width_m": self.width_m,
            "length_m": self.length_m,
            "dominant_direction": self.dominant_direction,
        }


class PerspectiveCalibrator:
    """Projects image-space ground-contact points into metres via 2D homography."""

    def __init__(self, config: CalibrationConfig) -> None:
        self.config = config
        src = np.array(config.points, dtype=np.float32)

        # Validate non-degenerate convex quad.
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

        # Conservative projection bounds to reject horizon/vanishing-line blow-ups.
        self._max_x = max(config.width_m * 8.0, 80.0)
        self._max_y = max(config.length_m * 8.0, 220.0)
        self._min_y = -max(config.length_m * 5.0, 140.0)

        # Restrict speed projections to the well-conditioned depth span of the quad
        # (above the far edge homography errors blow up; at the bottom frame border y2 clamps).
        top_edge_y = min(config.points[0][1], config.points[1][1])
        bottom_edge_y = max(config.points[2][1], config.points[3][1])
        self._min_reliable_img_y = top_edge_y
        self._max_reliable_img_y = bottom_edge_y + 25.0

    @property
    def dominant_unit_vector(self) -> Tuple[float, float]:
        """Expected travel direction unit vector in ground-plane metres."""
        return (0.0, 1.0) if self.config.dominant_direction == "forward" else (0.0, -1.0)

    def project_point(self, x: float, y: float, *, strict_region: bool = False) -> Optional[Tuple[float, float]]:
        """Map an image pixel coordinate ``(x, y)`` to ground-plane metres ``(wx, wy)``.

        Returns ``None`` if the point lies near/above the vanishing line where the
        homography becomes numerically ill-conditioned.
        """
        if strict_region and (y < self._min_reliable_img_y or y > self._max_reliable_img_y):
            return None

        vec = np.array([x, y, 1.0], dtype=np.float64)
        projected = self.homography @ vec
        w = float(projected[2])
        if w <= 1e-3:
            return None

        wx = float(projected[0] / w)
        wy = float(projected[1] / w)
        if not np.isfinite(wx) or not np.isfinite(wy):
            return None
        if abs(wx) > self._max_x or wy > self._max_y or wy < self._min_y:
            return None
        return (wx, wy)

    def estimate_track_kinematics(
        self,
        tracks: Dict[int, List[Dict[str, Any]]],
        *,
        window_seconds: float = 0.60,
        min_dt: float = 0.32,
        max_plausible_kmh: float = 180.0,
    ) -> Dict[int, Dict[str, Any]]:
        """Estimate per-frame speeds (km/h) and net travel vectors for all tracks.

        Uses the bottom-center of each bounding box as the road-plane contact
        point. Speed is estimated as Euclidean displacement in metres divided by
        elapsed time over a sliding temporal window, guarded against sudden
        occlusion-recovery box jumps and smoothed with a rolling median.
        """
        results: Dict[int, Dict[str, Any]] = {}
        dom_x, dom_y = self.dominant_unit_vector

        for track_id, obs in tracks.items():
            world_pts: List[Optional[Tuple[float, float]]] = []
            timestamps: List[float] = []
            frame_indices: List[int] = []
            box_heights: List[float] = []

            for item in obs:
                x1, y1, x2, y2 = item["bbox"]
                gx = 0.5 * (x1 + x2)
                gy = float(y2)
                world_pts.append(self.project_point(gx, gy, strict_region=True))
                timestamps.append(float(item["timestamp"]))
                frame_indices.append(int(item["frame_idx"]))
                box_heights.append(max(float(y2 - y1), 1.0))

            raw_speeds: List[Optional[float]] = [None] * len(obs)

            for i in range(len(obs)):
                p_cur = world_pts[i]
                if p_cur is None:
                    continue
                t_cur = timestamps[i]
                h_cur = box_heights[i]

                best_j: Optional[int] = None
                best_diff = float("inf")
                for j in range(i - 1, -1, -1):
                    dt = t_cur - timestamps[j]
                    if dt < min_dt:
                        continue
                    if world_pts[j] is None:
                        continue
                    # Reject sudden box-height expansion caused by un-occluding from behind another vehicle.
                    h_prev = box_heights[j]
                    rel_h_change = abs(h_cur - h_prev) / max(h_prev, 1.0)
                    if rel_h_change > 0.35:
                        continue
                    diff = abs(dt - window_seconds)
                    if diff < best_diff:
                        best_diff = diff
                        best_j = j
                    if dt > window_seconds * 1.6:
                        break

                if best_j is None:
                    continue

                p_prev = world_pts[best_j]
                assert p_prev is not None
                dt = t_cur - timestamps[best_j]
                dx = p_cur[0] - p_prev[0]
                dy = p_cur[1] - p_prev[1]
                dist_m = float(np.hypot(dx, dy))
                speed_kmh = (dist_m / dt) * 3.6

                if 0.0 <= speed_kmh <= max_plausible_kmh:
                    raw_speeds[i] = speed_kmh

            # Rolling median smoothing requiring >= 5 valid samples in neighborhood.
            smoothed_by_frame: Dict[int, Optional[float]] = {}
            valid_speeds: List[float] = []
            for i, fidx in enumerate(frame_indices):
                lo = max(0, i - 5)
                hi = min(len(raw_speeds), i + 4)
                neighborhood = [s for s in raw_speeds[lo:hi] if s is not None]
                if len(neighborhood) >= 5:
                    med = round(float(np.median(neighborhood)), 1)
                    smoothed_by_frame[fidx] = med
                    valid_speeds.append(med)
                else:
                    smoothed_by_frame[fidx] = None

            # Compute net travel direction in ground-plane metres across the track.
            # Use image-space fallback only when projecting inside the non-strict plane
            # so opposite-carriageway vehicles with valid ground projection are handled cleanly.
            all_world: List[Tuple[int, float, Tuple[float, float]]] = []
            for item in obs:
                x1, y1, x2, y2 = item["bbox"]
                p = self.project_point(0.5 * (x1 + x2), float(y2), strict_region=False)
                if p is not None:
                    all_world.append((int(item["frame_idx"]), float(item["timestamp"]), p))

            direction_alignment: Optional[float] = None
            net_displacement_m = 0.0
            first_moving_frame: Optional[int] = None
            first_moving_ts: Optional[float] = None

            if len(all_world) >= 6:
                p_start = all_world[0][2]
                p_end = all_world[-1][2]
                dx = p_end[0] - p_start[0]
                dy = p_end[1] - p_start[1]
                net_displacement_m = float(np.hypot(dx, dy))
                if net_displacement_m >= 1.5:
                    direction_alignment = (dx * dom_x + dy * dom_y) / net_displacement_m
                    # Find earliest frame where sustained movement (>= 1.5m) is established.
                    for fidx_w, ts_w, pt_w in all_world[5:]:
                        ddx = pt_w[0] - p_start[0]
                        ddy = pt_w[1] - p_start[1]
                        if float(np.hypot(ddx, ddy)) >= 1.5:
                            first_moving_frame = fidx_w
                            first_moving_ts = ts_w
                            break

            results[track_id] = {
                "frame_speeds": smoothed_by_frame,
                "median_speed_kmh": round(float(np.median(valid_speeds)), 1) if valid_speeds else None,
                "max_speed_kmh": round(float(max(valid_speeds)), 1) if valid_speeds else None,
                "direction_alignment": round(direction_alignment, 3) if direction_alignment is not None else None,
                "net_displacement_m": round(net_displacement_m, 2),
                "first_moving_frame": first_moving_frame,
                "first_moving_timestamp": first_moving_ts,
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
        }
    return {
        "enabled": True,
        "status": "calibrated",
        "reason": (
            f"4-point ground-plane homography active ({config.width_m:g}m × {config.length_m:g}m). "
            "All speed readouts are geometric estimates."
        ),
        "points": [[round(p[0], 2), round(p[1], 2)] for p in config.points],
        "width_m": config.width_m,
        "length_m": config.length_m,
        "dominant_direction": config.dominant_direction,
    }
