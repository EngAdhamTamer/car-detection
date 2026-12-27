"""YOLOv8 object detection and ByteTrack multi-object tracking pipeline.

Enforces strictly local model weight loading (never downloads weights at runtime)
and offline Ultralytics settings so no network requests occur during inference.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Enforce offline operation before importing ultralytics.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")

import cv2

# COCO class IDs required by the specification.
TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
ALLOWED_CLASS_NAMES: List[str] = ["car", "motorcycle", "bus", "truck", "person"]

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_PATH = ROOT_DIR / "models" / "yolov8n.pt"
DEFAULT_TRACKER_CONFIG = ROOT_DIR / "configs" / "bytetrack.yaml"


def _ensure_local_weights(weights_path: Path) -> Path:
    resolved = weights_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Local YOLOv8 weights not found at '{resolved}'. "
            "Runtime weight downloads are disabled. Download yolov8n.pt or yolov8s.pt "
            "manually (see README.md) and place it in the models/ directory."
        )
    if resolved.stat().st_size < 1_000_000:
        raise ValueError(f"Weights file '{resolved}' appears corrupted or incomplete.")
    return resolved


def run_tracking(
    video_path: Path,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    tracker_config: Path = DEFAULT_TRACKER_CONFIG,
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    imgsz: int = 640,
    min_track_frames: int = 3,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Run local YOLOv8 + ByteTrack across all frames of ``video_path``.

    Returns a JSON-serializable dictionary containing video metadata and
    frame-by-frame detections with persistent track IDs and stabilized class
    labels (confidence-weighted majority vote per track to eliminate class flicker).
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    local_weights = _ensure_local_weights(Path(weights_path))
    tracker_arg = str(tracker_config.resolve()) if Path(tracker_config).is_file() else "bytetrack.yaml"

    # Lazy import keeps startup fast when loading cached tracks.
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    # Disable Ultralytics telemetry/sync checks at runtime.
    try:
        SETTINGS["sync"] = False
    except Exception:
        pass

    model = YOLO(str(local_weights))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video file: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0:
        fps = 25.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    raw_frames: List[Dict[str, Any]] = []
    track_counts: Counter[int] = Counter()
    track_class_weights: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    t_start = time.perf_counter()
    frame_idx = 0
    class_id_list = sorted(TARGET_CLASSES.keys())

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                frame,
                persist=True,
                tracker=tracker_arg,
                classes=class_id_list,
                conf=conf_threshold,
                iou=iou_threshold,
                agnostic_nms=True,
                imgsz=imgsz,
                verbose=False,
            )
            res = results[0]
            frame_dets: List[Dict[str, Any]] = []

            if res.boxes is not None and res.boxes.id is not None:
                ids = res.boxes.id.int().cpu().tolist()
                clss = res.boxes.cls.int().cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                boxes = res.boxes.xyxy.cpu().tolist()

                # Keep highest-confidence detection if a tracker ID ever appears twice in one frame.
                seen_in_frame: Dict[int, Dict[str, Any]] = {}
                for tid, cls_id, conf, xyxy in zip(ids, clss, confs, boxes):
                    cls_name = TARGET_CLASSES.get(int(cls_id))
                    if cls_name is None:
                        continue
                    x1, y1, x2, y2 = [round(float(v), 1) for v in xyxy]
                    cx = round(0.5 * (x1 + x2), 1)
                    cy = round(0.5 * (y1 + y2), 1)
                    conf_r = round(float(conf), 3)

                    existing = seen_in_frame.get(tid)
                    if existing is None or conf_r > existing["confidence"]:
                        seen_in_frame[tid] = {
                            "track_id": int(tid),
                            "class_name": cls_name,
                            "confidence": conf_r,
                            "bbox": [x1, y1, x2, y2],
                            "centroid": [cx, cy],
                        }

                for tid, det in seen_in_frame.items():
                    track_counts[tid] += 1
                    track_class_weights[tid][det["class_name"]] += det["confidence"]
                    frame_dets.append(det)

            raw_frames.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp": round(frame_idx / fps, 4),
                    "detections": frame_dets,
                }
            )
            frame_idx += 1
            if progress_callback is not None:
                progress_callback(frame_idx, max(reported_frames, frame_idx))
    finally:
        cap.release()

    elapsed_s = round(time.perf_counter() - t_start, 2)

    # Stabilize track classes and drop short transient noise tracks (< min_track_frames).
    valid_tracks = {tid for tid, count in track_counts.items() if count >= min_track_frames}
    stable_class: Dict[int, str] = {}
    for tid in valid_tracks:
        weights = track_class_weights[tid]
        stable_class[tid] = max(weights.items(), key=lambda kv: kv[1])[0]

    cleaned_frames: List[Dict[str, Any]] = []
    for fr in raw_frames:
        dets = []
        for d in fr["detections"]:
            tid = d["track_id"]
            if tid not in valid_tracks:
                continue
            dets.append(
                {
                    "track_id": tid,
                    "class_name": stable_class[tid],
                    "confidence": d["confidence"],
                    "bbox": d["bbox"],
                    "centroid": d["centroid"],
                }
            )
        cleaned_frames.append(
            {
                "frame_idx": fr["frame_idx"],
                "timestamp": fr["timestamp"],
                "detections": dets,
            }
        )

    duration_s = round(frame_idx / fps, 3) if frame_idx > 0 else 0.0
    class_summary = Counter(stable_class.values())

    return {
        "video": {
            "filename": video_path.name,
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_idx,
            "duration_s": duration_s,
        },
        "pipeline": {
            "model": local_weights.name,
            "tracker": "ByteTrack (ultralytics)",
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "imgsz": imgsz,
            "min_track_frames": min_track_frames,
            "processing_time_s": elapsed_s,
            "processing_fps": round(frame_idx / elapsed_s, 2) if elapsed_s > 0 else 0.0,
            "unique_tracks": len(valid_tracks),
            "tracks_by_class": {c: class_summary.get(c, 0) for c in ALLOWED_CLASS_NAMES},
        },
        "frames": cleaned_frames,
    }


def build_track_index(tracking_data: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    """Group frame-by-frame detections into chronologically ordered per-track trajectories."""
    tracks: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for frame in tracking_data.get("frames", []):
        fidx = int(frame["frame_idx"])
        ts = float(frame["timestamp"])
        for det in frame.get("detections", []):
            tracks[int(det["track_id"])].append(
                {
                    "frame_idx": fidx,
                    "timestamp": ts,
                    "class_name": det["class_name"],
                    "confidence": float(det["confidence"]),
                    "bbox": det["bbox"],
                    "centroid": det["centroid"],
                }
            )
    return dict(tracks)


def save_tracking_cache(tracking_data: Dict[str, Any], cache_path: Path) -> None:
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(tracking_data, fh, separators=(",", ":"))


def load_tracking_cache(cache_path: Path) -> Dict[str, Any]:
    with Path(cache_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
