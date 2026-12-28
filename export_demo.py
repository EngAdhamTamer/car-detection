"""Export an annotated MP4 video directly from real RoadVision tracking & analytics outputs.

Renders bounding boxes, persistent track IDs, motion trails, counting line with
live directional counts, 4-point calibration quad with estimated speeds,
restricted polygon, and a synchronized live telemetry sidebar into an H.264 MP4
ready to share on LinkedIn, portfolios, or client reviews without installing
Python or PyTorch.

Usage:
    python export_demo.py
    python export_demo.py --output demo/roadvision_demo.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from alerts import AlertThresholds, evaluate_alerts
from calibration import CalibrationConfig, PerspectiveCalibrator
from counting import CountingLine, count_line_crossings
from tracking import (
    ALLOWED_CLASS_NAMES,
    DEFAULT_TRACKER_CONFIG,
    DEFAULT_WEIGHTS_PATH,
    build_track_index,
    load_tracking_cache,
    run_tracking,
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO_PATH = ROOT_DIR / "data" / "sample_traffic.mp4"
DEFAULT_CACHE_PATH = ROOT_DIR / "data" / "tracks_cache.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "demo" / "roadvision_demo.mp4"

CLASS_RGB: Dict[str, Tuple[int, int, int]] = {
    "car": (56, 189, 248),
    "truck": (245, 158, 11),
    "bus": (251, 146, 60),
    "motorcycle": (45, 212, 191),
    "person": (163, 230, 53),
}

RULE_RGB: Dict[str, Tuple[int, int, int]] = {
    "speed_limit": (245, 158, 11),
    "excessive_speed": (239, 68, 68),
    "wrong_way": (244, 63, 94),
    "restricted_zone": (251, 113, 133),
}


def _load_font(candidates: List[str], size: int) -> ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_fonts() -> Dict[str, ImageFont.ImageFont]:
    sans = [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ]
    sans_b = [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    mono = [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consola.ttf",
    ]
    mono_b = [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consolab.ttf",
    ]
    return {
        "title": _load_font(sans_b, 17),
        "sub": _load_font(sans, 11),
        "head": _load_font(sans_b, 13),
        "label": _load_font(sans, 11),
        "kpi": _load_font(mono_b, 22),
        "mono_sm": _load_font(mono, 11),
        "mono_b": _load_font(mono_b, 12),
        "box": _load_font(mono_b, 11),
        "badge": _load_font(sans_b, 10),
    }


def _fmt_time(sec: float) -> str:
    m = int(sec // 60)
    r = sec - m * 60
    return f"{m:02d}:{r:04.1f}"


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: Tuple[int, int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(p1[0] + ux * pos, p1[1] + uy * pos), (p1[0] + ux * end, p1[1] + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: Tuple[int, int, int, int],
    width: int = 2,
    head: float = 9.0,
) -> None:
    draw.line([p1, p2], fill=color, width=width)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    h1 = (p2[0] - head * math.cos(ang - math.pi / 6), p2[1] - head * math.sin(ang - math.pi / 6))
    h2 = (p2[0] - head * math.cos(ang + math.pi / 6), p2[1] - head * math.sin(ang + math.pi / 6))
    draw.polygon([p2, h1, h2], fill=color)


def export_annotated_video(
    video_path: Path,
    tracking_data: Dict[str, Any],
    geometry: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Render an annotated MP4 with overlays and live telemetry sidebar."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fonts = _load_fonts()
    tracks = build_track_index(tracking_data)
    frames_data = tracking_data["frames"]
    fps = float(tracking_data["video"]["fps"] or 25.0)
    vid_w = int(tracking_data["video"]["width"])
    vid_h = int(tracking_data["video"]["height"])
    duration_s = float(tracking_data["video"]["duration_s"])

    line_cfg = CountingLine.from_dict(geometry["counting_line"])
    cal_cfg = CalibrationConfig.from_dict(geometry.get("calibration"))
    kinematics = PerspectiveCalibrator(cal_cfg).estimate_track_kinematics(tracks) if cal_cfg is not None else None
    counts = count_line_crossings(tracks, line_cfg)
    thresholds = AlertThresholds.from_dict(geometry.get("alerts"))
    alerts_res = evaluate_alerts(tracks, kinematics, thresholds)

    frame_speeds: Dict[int, Dict[int, float]] = defaultdict(dict)
    if kinematics is not None:
        for tid, k in kinematics.items():
            for fidx, spd in k["frame_speeds"].items():
                if spd is not None:
                    frame_speeds[int(fidx)][int(tid)] = float(spd)

    trails: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    for fr in frames_data:
        fidx = int(fr["frame_idx"])
        for d in fr["detections"]:
            trails[int(d["track_id"])].append((fidx, float(d["centroid"][0]), float(d["centroid"][1])))

    crossing_events = counts["events"]
    alert_events = alerts_res["alerts"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video file: {video_path}")

    sidebar_w = 340
    out_w = vid_w + sidebar_w
    out_h = vid_h

    use_ffmpeg = shutil.which("ffmpeg") is not None
    proc: Optional[subprocess.Popen[bytes]] = None
    cv_writer: Optional[cv2.VideoWriter] = None

    if use_ffmpeg:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cv_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

    cal_pts = list(cal_cfg.points) if cal_cfg is not None else []
    zone_pts = list(thresholds.restricted_polygon)
    lp1, lp2 = line_cfg.p1, line_cfg.p2
    fidx = 0

    try:
        while True:
            ok, bgr = cap.read()
            if not ok or fidx >= len(frames_data):
                break

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            canvas = Image.new("RGBA", (out_w, out_h), (11, 15, 22, 255))
            vid_img = Image.fromarray(rgb).convert("RGBA")
            overlay = Image.new("RGBA", (vid_w, vid_h), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)

            # 1. Calibration quad + perspective mesh + dominant direction arrow
            if cal_cfg is not None and len(cal_pts) == 4:
                odraw.polygon(cal_pts, fill=(245, 158, 11, 24))
                for i in range(4):
                    _draw_dashed_line(odraw, cal_pts[i], cal_pts[(i + 1) % 4], (245, 158, 11, 210), width=2)
                for frac in (0.333, 0.667):
                    lx = cal_pts[0][0] + (cal_pts[3][0] - cal_pts[0][0]) * frac
                    ly = cal_pts[0][1] + (cal_pts[3][1] - cal_pts[0][1]) * frac
                    rx = cal_pts[1][0] + (cal_pts[2][0] - cal_pts[1][0]) * frac
                    ry = cal_pts[1][1] + (cal_pts[2][1] - cal_pts[1][1]) * frac
                    odraw.line([(lx, ly), (rx, ry)], fill=(245, 158, 11, 65), width=1)
                    tx = cal_pts[0][0] + (cal_pts[1][0] - cal_pts[0][0]) * frac
                    ty = cal_pts[0][1] + (cal_pts[1][1] - cal_pts[0][1]) * frac
                    bx = cal_pts[3][0] + (cal_pts[2][0] - cal_pts[3][0]) * frac
                    by = cal_pts[3][1] + (cal_pts[2][1] - cal_pts[3][1]) * frac
                    odraw.line([(tx, ty), (bx, by)], fill=(245, 158, 11, 65), width=1)

                top_mid = ((cal_pts[0][0] + cal_pts[1][0]) * 0.5, (cal_pts[0][1] + cal_pts[1][1]) * 0.5)
                bot_mid = ((cal_pts[3][0] + cal_pts[2][0]) * 0.5, (cal_pts[3][1] + cal_pts[2][1]) * 0.5)
                start_m = top_mid if cal_cfg.dominant_direction == "forward" else bot_mid
                end_m = bot_mid if cal_cfg.dominant_direction == "forward" else top_mid
                a0 = (start_m[0] + (end_m[0] - start_m[0]) * 0.36, start_m[1] + (end_m[1] - start_m[1]) * 0.36)
                a1 = (start_m[0] + (end_m[0] - start_m[0]) * 0.64, start_m[1] + (end_m[1] - start_m[1]) * 0.64)
                _draw_arrow(odraw, a0, a1, (251, 191, 36, 220), width=3, head=11)

                for px, py in cal_pts:
                    odraw.ellipse(
                        [px - 6, py - 6, px + 6, py + 6],
                        fill=(245, 158, 11, 255),
                        outline=(11, 15, 22, 255),
                        width=2,
                    )

            # 2. Restricted zone polygon
            if len(zone_pts) >= 3:
                odraw.polygon(zone_pts, fill=(244, 63, 94, 48))
                for i in range(len(zone_pts)):
                    odraw.line([zone_pts[i], zone_pts[(i + 1) % len(zone_pts)]], fill=(244, 63, 94, 240), width=2)
                zcx = sum(p[0] for p in zone_pts) / len(zone_pts)
                zcy = sum(p[1] for p in zone_pts) / len(zone_pts)
                odraw.rounded_rectangle([zcx - 62, zcy - 11, zcx + 62, zcy + 11], radius=4, fill=(136, 19, 55, 215))
                odraw.text((zcx - 53, zcy - 6), "RESTRICTED ZONE", fill=(255, 228, 230, 255), font=fonts["badge"])

            # 3. Counting line (distinct emerald green so it never blends with cyan car trails)
            line_rgb = (16, 230, 145)
            odraw.line([lp1, lp2], fill=(*line_rgb, 250), width=4)
            for px, py in (lp1, lp2):
                odraw.ellipse(
                    [px - 7, py - 7, px + 7, py + 7],
                    fill=(*line_rgb, 255),
                    outline=(11, 15, 22, 255),
                    width=2,
                )

            # Clear "COUNT LINE" label positioned alongside the line over the open center divider
            ldx = lp2[0] - lp1[0]
            ldy = lp2[1] - lp1[1]
            llen = math.hypot(ldx, ldy) or 1.0
            lnx = -ldy / llen
            lny = ldx / llen
            cl_x = lp1[0] + ldx * 0.66 - lnx * 20
            cl_y = lp1[1] + ldy * 0.66 - lny * 20
            cl_text = "COUNT LINE"
            cl_box = odraw.textbbox((0, 0), cl_text, font=fonts["head"])
            cl_w = cl_box[2] - cl_box[0]
            cl_h = cl_box[3] - cl_box[1]
            odraw.rounded_rectangle(
                [cl_x - cl_w / 2 - 9, cl_y - cl_h / 2 - 5, cl_x + cl_w / 2 + 9, cl_y + cl_h / 2 + 5],
                radius=4,
                fill=(11, 15, 22, 235),
                outline=(*line_rgb, 255),
                width=2,
            )
            odraw.text((cl_x - cl_w / 2, cl_y - cl_h / 2 - 1), cl_text, fill=(*line_rgb, 255), font=fonts["head"])

            for ev in crossing_events:
                age = fidx - ev["frame_idx"]
                if 0 <= age <= 10:
                    ex, ey = ev["point"]
                    rad = 8 + age * 2.5
                    alpha = int(230 * (1.0 - age / 11.0))
                    odraw.ellipse([ex - rad, ey - rad, ex + rad, ey + rad], outline=(*line_rgb, alpha), width=3)

            # 4. Trails & Detections
            frame_dets = frames_data[fidx]["detections"]
            cur_speeds = frame_speeds.get(fidx, {})

            alert_tracks_now = set()
            zone_spotlight = set()
            for a in alert_events:
                if abs(a["frame_idx"] - fidx) <= 18:
                    alert_tracks_now.add(a["track_id"])
                if a["rule"] == "restricted_zone" and 0 <= (fidx - a["frame_idx"]) <= 95:
                    zone_spotlight.add(a["track_id"])

            for d in frame_dets:
                tid = int(d["track_id"])
                col = CLASS_RGB.get(d["class_name"], (56, 189, 248))
                t_pts = [(x, y) for f, x, y in trails[tid] if fidx - 22 <= f <= fidx]
                if len(t_pts) >= 2:
                    odraw.line(t_pts, fill=(*col, 150), width=2)

            for d in frame_dets:
                tid = int(d["track_id"])
                cls = d["class_name"]
                x1, y1, x2, y2 = d["bbox"]
                is_zone = tid in zone_spotlight
                has_alert = tid in alert_tracks_now
                base = CLASS_RGB.get(cls, (56, 189, 248))
                box_col = (253, 224, 71) if is_zone else ((239, 68, 68) if has_alert else base)

                if is_zone:
                    odraw.rectangle([x1, y1, x2, y2], fill=(253, 224, 71, 38), outline=(*box_col, 255), width=3)
                else:
                    odraw.rectangle([x1, y1, x2, y2], outline=(*box_col, 245), width=2)

                cx, cy = d["centroid"]
                odraw.ellipse([cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5], fill=(*box_col, 255))

                spd = cur_speeds.get(tid) if cal_cfg is not None else None
                lbl = f"#{tid} {cls}"
                if spd is not None:
                    lbl += f" · ~{int(round(spd))} km/h est."
                tb = odraw.textbbox((0, 0), lbl, font=fonts["box"])
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                lx = max(2, x1)
                ly = max(th + 6, y1)
                pill_bg = (
                    (161, 98, 7, 235)
                    if is_zone
                    else ((153, 27, 27, 225) if has_alert else (11, 15, 22, 210))
                )
                odraw.rectangle([lx, ly - th - 6, lx + tw + 8, ly], fill=pill_bg)
                odraw.text((lx + 4, ly - th - 4), lbl, fill=(248, 250, 252, 255), font=fonts["box"])

            # Top-left HUD chips
            ts = fidx / fps
            cal_chip = (
                f"Speed: Estimated ({cal_cfg.width_m:g}m × {cal_cfg.length_m:g}m)"
                if cal_cfg is not None
                else "Speed: Unavailable (no calibration)"
            )
            hud_chips = [
                f"Frame {fidx + 1:03d} / {len(frames_data)}  ({_fmt_time(ts)} / {_fmt_time(duration_s)})",
                f"{len(frame_dets)} tracked",
                cal_chip,
            ]
            hx = 14
            for chip in hud_chips:
                tb = odraw.textbbox((0, 0), chip, font=fonts["mono_sm"])
                tw = tb[2] - tb[0]
                odraw.rounded_rectangle(
                    [hx, 12, hx + tw + 16, 34],
                    radius=5,
                    fill=(11, 15, 22, 205),
                    outline=(226, 232, 240, 45),
                )
                odraw.text((hx + 8, 16), chip, fill=(226, 232, 240, 255), font=fonts["mono_sm"])
                hx += tw + 24

            disc = "Measured: boxes, IDs, line counts, zone  |  Estimated: COCO class, homography speed  |  Offline local YOLOv8n + ByteTrack"
            tb = odraw.textbbox((0, 0), disc, font=fonts["sub"])
            odraw.rounded_rectangle(
                [14, vid_h - 34, 14 + (tb[2] - tb[0]) + 18, vid_h - 12],
                radius=5,
                fill=(11, 15, 22, 210),
                outline=(226, 232, 240, 35),
            )
            odraw.text((23, vid_h - 29), disc, fill=(148, 163, 184, 255), font=fonts["sub"])

            composed_vid = Image.alpha_composite(vid_img, overlay)
            canvas.paste(composed_vid, (0, 0))

            # ---- Right Telemetry Sidebar ----
            sdraw = ImageDraw.Draw(canvas)
            sx = vid_w
            sdraw.rectangle([sx, 0, out_w, out_h], fill=(16, 22, 32, 255))
            sdraw.line([(sx, 0), (sx, out_h)], fill=(226, 232, 240, 32), width=1)

            pad = 16
            y = 14
            sdraw.text((sx + pad, y), "RoadVision Traffic Analytics", fill=(238, 242, 247, 255), font=fonts["title"])
            y += 22
            sdraw.text((sx + pad, y), "Local YOLOv8n + ByteTrack • Live Analytics", fill=(148, 163, 184, 255), font=fonts["sub"])
            y += 20
            sdraw.line([(sx + pad, y), (out_w - pad, y)], fill=(226, 232, 240, 22), width=1)
            y += 12

            # Live counts
            live_ab = sum(1 for e in crossing_events if e["frame_idx"] <= fidx and e["direction"] == "A->B")
            live_ba = sum(1 for e in crossing_events if e["frame_idx"] <= fidx and e["direction"] == "B->A")
            live_tot = live_ab + live_ba
            tot_ab = counts["totals"]["A->B"]
            tot_ba = counts["totals"]["B->A"]
            tot_all = counts["totals"]["total"]

            sdraw.text((sx + pad, y), "LIVE COUNTING LINE", fill=(52, 211, 153, 255), font=fonts["head"])
            sdraw.text((out_w - pad - 58, y + 1), "Measured", fill=(100, 116, 139, 255), font=fonts["sub"])
            y += 22

            box_w = (sidebar_w - pad * 2 - 12) // 3
            kpis = [("A -> B", live_ab, tot_ab), ("B -> A", live_ba, tot_ba), ("TOTAL", live_tot, tot_all)]
            for i, (klbl, kval, kclip) in enumerate(kpis):
                bx = sx + pad + i * (box_w + 6)
                border = (16, 230, 145, 110) if i == 2 else (226, 232, 240, 25)
                sdraw.rounded_rectangle([bx, y, bx + box_w, y + 54], radius=6, fill=(24, 33, 48, 255), outline=border)
                sdraw.text((bx + 8, y + 6), klbl, fill=(148, 163, 184, 255), font=fonts["badge"])
                sdraw.text((bx + 8, y + 22), str(kval), fill=(248, 250, 252, 255), font=fonts["kpi"])
                sdraw.text((bx + 42, y + 31), f"/{kclip}", fill=(100, 116, 139, 255), font=fonts["mono_sm"])
            y += 64

            live_by_cls = {c: [0, 0] for c in ALLOWED_CLASS_NAMES}
            for e in crossing_events:
                if e["frame_idx"] <= fidx and e["class_name"] in live_by_cls:
                    live_by_cls[e["class_name"]][0 if e["direction"] == "A->B" else 1] += 1

            sdraw.text((sx + pad, y), "CLASS", fill=(100, 116, 139, 255), font=fonts["badge"])
            sdraw.text((sx + 135, y), "A->B", fill=(100, 116, 139, 255), font=fonts["badge"])
            sdraw.text((sx + 195, y), "B->A", fill=(100, 116, 139, 255), font=fonts["badge"])
            sdraw.text((sx + 255, y), "LIVE/CLIP", fill=(100, 116, 139, 255), font=fonts["badge"])
            y += 16
            for cls in ALLOWED_CLASS_NAMES:
                col = CLASS_RGB[cls]
                ab_c, ba_c = live_by_cls[cls]
                clip_c = counts["totals"]["by_class"][cls]["total"]
                sdraw.rectangle([sx + pad, y + 3, sx + pad + 8, y + 11], fill=(*col, 255))
                sdraw.text((sx + pad + 14, y), cls, fill=(226, 232, 240, 255), font=fonts["label"])
                sdraw.text((sx + 142, y), str(ab_c), fill=(226, 232, 240, 255), font=fonts["mono_sm"])
                sdraw.text((sx + 202, y), str(ba_c), fill=(226, 232, 240, 255), font=fonts["mono_sm"])
                sdraw.text((sx + 262, y), f"{ab_c + ba_c} / {clip_c}", fill=(148, 163, 184, 255), font=fonts["mono_sm"])
                y += 18

            y += 8
            sdraw.line([(sx + pad, y), (out_w - pad, y)], fill=(226, 232, 240, 22), width=1)
            y += 12

            # Calibration & Speed
            sdraw.text((sx + pad, y), "HOMOGRAPHY SPEED (EST.)", fill=(252, 211, 77, 255), font=fonts["head"])
            cal_state_lbl = "Calibrated" if cal_cfg is not None else "Uncalibrated"
            cal_state_col = (110, 231, 183, 255) if cal_cfg is not None else (252, 211, 77, 255)
            sdraw.text((out_w - pad - 72, y + 1), cal_state_lbl, fill=cal_state_col, font=fonts["sub"])
            y += 22
            if cal_cfg is not None:
                spd_vals = sorted(cur_speeds.values())
                med_str = f"~{spd_vals[len(spd_vals)//2]:.1f} km/h est." if spd_vals else "No vehicle in quad"
                max_str = f"~{max(spd_vals):.1f} km/h est." if spd_vals else "--"
            else:
                med_str = "Unavailable"
                max_str = "Unavailable"
            sdraw.rounded_rectangle([sx + pad, y, out_w - pad, y + 48], radius=6, fill=(24, 33, 48, 255), outline=(226, 232, 240, 25))
            sdraw.text((sx + pad + 10, y + 6), "Active Median (Est.)", fill=(148, 163, 184, 255), font=fonts["badge"])
            sdraw.text((sx + pad + 10, y + 23), med_str, fill=(248, 250, 252, 255), font=fonts["mono_b"])
            sdraw.text((sx + pad + 168, y + 6), "Active Peak (Est.)", fill=(148, 163, 184, 255), font=fonts["badge"])
            sdraw.text((sx + pad + 168, y + 23), max_str, fill=(252, 211, 77, 255), font=fonts["mono_b"])
            y += 58

            sdraw.line([(sx + pad, y), (out_w - pad, y)], fill=(226, 232, 240, 22), width=1)
            y += 12

            # Live Alerts
            triggered = [a for a in alert_events if a["frame_idx"] <= fidx]
            sdraw.text((sx + pad, y), "LIVE SAFETY ALERTS", fill=(253, 164, 175, 255), font=fonts["head"])
            sdraw.text((out_w - pad - 64, y + 1), f"{len(triggered)} / {len(alert_events)}", fill=(148, 163, 184, 255), font=fonts["mono_sm"])
            y += 22

            r_counts = [
                ("Speed", sum(1 for a in triggered if a["rule"] == "speed_limit"), RULE_RGB["speed_limit"]),
                ("Excess", sum(1 for a in triggered if a["rule"] == "excessive_speed"), RULE_RGB["excessive_speed"]),
                ("Wrong", sum(1 for a in triggered if a["rule"] == "wrong_way"), RULE_RGB["wrong_way"]),
                ("Zone", sum(1 for a in triggered if a["rule"] == "restricted_zone"), RULE_RGB["restricted_zone"]),
            ]
            pw = (sidebar_w - pad * 2 - 12) // 4
            for i, (rl, rc, rcol) in enumerate(r_counts):
                px = sx + pad + i * (pw + 4)
                sdraw.rounded_rectangle([px, y, px + pw, y + 36], radius=5, fill=(24, 33, 48, 255), outline=(*rcol, 90))
                sdraw.text((px + 6, y + 4), rl, fill=(*rcol, 255), font=fonts["badge"])
                sdraw.text((px + 6, y + 18), str(rc), fill=(248, 250, 252, 255), font=fonts["mono_b"])
            y += 46

            recent = list(reversed(triggered[-5:]))
            zone_alerts = [a for a in triggered if a["rule"] == "restricted_zone"]
            if zone_alerts and zone_alerts[0] not in recent:
                recent = [zone_alerts[0]] + recent[:4]

            for a in recent[:5]:
                rcol = RULE_RGB.get(a["rule"], (245, 158, 11))
                is_fresh = 0 <= (fidx - a["frame_idx"]) <= 20
                bg = (34, 47, 68, 255) if is_fresh else (22, 30, 44, 255)
                sdraw.rounded_rectangle([sx + pad, y, out_w - pad, y + 46], radius=5, fill=bg, outline=(226, 232, 240, 24))
                sdraw.rectangle([sx + pad, y + 2, sx + pad + 3, y + 44], fill=(*rcol, 255))
                sdraw.text((sx + pad + 10, y + 5), a["rule_label"], fill=(*rcol, 255), font=fonts["badge"])
                sdraw.text((out_w - pad - 48, y + 5), _fmt_time(a["timestamp"]), fill=(148, 163, 184, 255), font=fonts["mono_sm"])
                spd_txt = f"~{a['speed_kmh']:.1f} km/h est." if a["speed_kmh"] is not None else "Speed N/A"
                sdraw.text(
                    (sx + pad + 10, y + 23),
                    f"#{a['track_id']} {a['class_name']} · {spd_txt}",
                    fill=(226, 232, 240, 255),
                    font=fonts["mono_sm"],
                )
                y += 52
                if y > out_h - 36:
                    break

            bar_y = out_h - 18
            sdraw.rounded_rectangle([sx + pad, bar_y, out_w - pad, bar_y + 6], radius=3, fill=(30, 41, 59, 255))
            frac_t = fidx / max(1, len(frames_data) - 1)
            fill_w = int((sidebar_w - pad * 2) * frac_t)
            if fill_w > 0:
                sdraw.rounded_rectangle([sx + pad, bar_y, sx + pad + fill_w, bar_y + 6], radius=3, fill=(34, 211, 238, 255))

            out_rgb = canvas.convert("RGB")
            if proc is not None and proc.stdin is not None:
                proc.stdin.write(out_rgb.tobytes())
            elif cv_writer is not None:
                cv_writer.write(cv2.cvtColor(np.array(out_rgb), cv2.COLOR_RGB2BGR))
            fidx += 1
    finally:
        cap.release()
        if cv_writer is not None:
            cv_writer.release()
        if proc is not None:
            if proc.stdin is not None:
                proc.stdin.close()
            stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed ({rc}): {stderr_out}")

    return output_path


def main() -> None:
    from app import DEFAULT_GEOMETRY

    parser = argparse.ArgumentParser(description="Export annotated RoadVision demo MP4.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO_PATH, help="Input video path")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH, help="Tracking JSON cache path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output MP4 path")
    parser.add_argument("--live", action="store_true", help="Run YOLOv8 + ByteTrack live instead of reading cache")
    args = parser.parse_args()

    if not args.live and args.cache.is_file():
        tracking_data = load_tracking_cache(args.cache)
    else:
        tracking_data = run_tracking(
            args.video,
            weights_path=DEFAULT_WEIGHTS_PATH,
            tracker_config=DEFAULT_TRACKER_CONFIG,
        )

    out = export_annotated_video(args.video, tracking_data, DEFAULT_GEOMETRY, args.output)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Exported annotated demo video: {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
