"""Directional line-crossing vehicle counter.

Counts tracked objects when their bounding-box centroid crosses a user-defined
line segment ``[A, B]`` in image coordinates. Each track ID is counted at most
once per direction (``A->B`` and ``B->A``), with a perpendicular hysteresis band
to prevent jitter near the line from triggering spurious double counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tracking import ALLOWED_CLASS_NAMES


@dataclass(frozen=True)
class CountingLine:
    """Line segment defined by two image-space endpoints ``p1`` (A) and ``p2`` (B)."""

    p1: Tuple[float, float]
    p2: Tuple[float, float]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CountingLine":
        p1 = data.get("p1")
        p2 = data.get("p2")
        if not p1 or not p2 or len(p1) != 2 or len(p2) != 2:
            raise ValueError("Counting line requires p1=[x,y] and p2=[x,y].")
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        if (x2 - x1) ** 2 + (y2 - y1) ** 2 < 4.0:
            raise ValueError("Counting line endpoints must be at least 2 pixels apart.")
        return cls(p1=(x1, y1), p2=(x2, y2))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p1": [round(self.p1[0], 2), round(self.p1[1], 2)],
            "p2": [round(self.p2[0], 2), round(self.p2[1], 2)],
        }


def _signed_distance_to_line(
    pt: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]
) -> float:
    """Signed perpendicular distance from ``pt`` to the directed line ``p1 -> p2``.

    In image coordinates (x right, y down):
      - negative => Side A (left of p1->p2; above a left-to-right horizontal line)
      - positive => Side B (right of p1->p2; below a left-to-right horizontal line)
    """
    lx = p2[0] - p1[0]
    ly = p2[1] - p1[1]
    length = (lx * lx + ly * ly) ** 0.5
    if length < 1e-9:
        return 0.0
    cross = lx * (pt[1] - p1[1]) - ly * (pt[0] - p1[0])
    return cross / length


def _segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
    endpoint_margin: float = 0.02,
) -> Optional[Tuple[float, float]]:
    """Return the intersection point of segments ``a1-a2`` and ``b1-b2``, or ``None``."""
    ax, ay = a2[0] - a1[0], a2[1] - a1[1]
    bx, by = b2[0] - b1[0], b2[1] - b1[1]
    denom = ax * by - ay * bx
    if abs(denom) < 1e-9:
        return None

    cx, cy = b1[0] - a1[0], b1[1] - a1[1]
    t = (cx * by - cy * bx) / denom
    u = (cx * ay - cy * ax) / denom

    if -1e-6 <= t <= 1.0 + 1e-6 and -endpoint_margin <= u <= 1.0 + endpoint_margin:
        ix = a1[0] + t * ax
        iy = a1[1] + t * ay
        return (round(ix, 1), round(iy, 1))
    return None


def count_line_crossings(
    tracks: Dict[int, List[Dict[str, Any]]],
    line: CountingLine,
    *,
    deadband_px: float = 3.0,
) -> Dict[str, Any]:
    """Compute directional line crossings for all tracks.

    Rules enforced:
      1. A vehicle is counted when its track centroid crosses the finite line segment.
      2. Side A -> Side B is reported as ``"A->B"``; Side B -> Side A as ``"B->A"``.
      3. Each track is counted at most once per direction; re-crossing in the same
         direction never double-counts, and a deadband prevents boundary jitter.
    """
    events: List[Dict[str, Any]] = []
    by_class: Dict[str, Dict[str, int]] = {
        cls_name: {"A->B": 0, "B->A": 0, "total": 0} for cls_name in ALLOWED_CLASS_NAMES
    }
    total_a_to_b = 0
    total_b_to_a = 0

    for track_id, obs in tracks.items():
        if len(obs) < 2:
            continue

        counted_dirs: Set[str] = set()
        last_confirmed_side: Optional[str] = None
        last_confirmed_pt: Optional[Tuple[float, float]] = None

        for item in obs:
            cx, cy = float(item["centroid"][0]), float(item["centroid"][1])
            pt = (cx, cy)
            dist = _signed_distance_to_line(pt, line.p1, line.p2)

            if dist <= -deadband_px:
                cur_side: Optional[str] = "A"
            elif dist >= deadband_px:
                cur_side = "B"
            else:
                # Inside deadband: hold previous confirmed side to ignore jitter.
                cur_side = None

            if cur_side is None:
                continue

            if last_confirmed_side is not None and cur_side != last_confirmed_side and last_confirmed_pt is not None:
                hit = _segments_intersect(last_confirmed_pt, pt, line.p1, line.p2)
                if hit is not None:
                    direction = "A->B" if last_confirmed_side == "A" else "B->A"
                    if direction not in counted_dirs:
                        counted_dirs.add(direction)
                        cls_name = str(item["class_name"])
                        if cls_name not in by_class:
                            by_class[cls_name] = {"A->B": 0, "B->A": 0, "total": 0}
                        by_class[cls_name][direction] += 1
                        by_class[cls_name]["total"] += 1
                        if direction == "A->B":
                            total_a_to_b += 1
                        else:
                            total_b_to_a += 1

                        events.append(
                            {
                                "track_id": int(track_id),
                                "class_name": cls_name,
                                "direction": direction,
                                "frame_idx": int(item["frame_idx"]),
                                "timestamp": round(float(item["timestamp"]), 3),
                                "point": [hit[0], hit[1]],
                            }
                        )

            last_confirmed_side = cur_side
            last_confirmed_pt = pt

    events.sort(key=lambda e: (e["frame_idx"], e["track_id"]))

    return {
        "line": line.to_dict(),
        "totals": {
            "A->B": total_a_to_b,
            "B->A": total_b_to_a,
            "total": total_a_to_b + total_b_to_a,
            "by_class": by_class,
        },
        "events": events,
    }
