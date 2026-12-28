"""FastAPI server for the Vehicle Detection, Tracking & Counting web app.

Run locally with:
    python app.py

Architecture transparency:
- Object detection (YOLOv8 local weights) + ByteTrack tracking can load from the
  locally generated ``data/tracks_cache.json`` for instant startup, OR be re-run
  live on demand via ``POST /api/detect/run`` (and on uploaded videos).
- Counting line crossings, 4-point homography speed estimation, and all four
  safety alert rules ALWAYS execute live on every request to ``POST /api/analyze``.
- Zero network calls are made at runtime.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from alerts import AlertThresholds, evaluate_alerts
from calibration import CalibrationConfig, PerspectiveCalibrator, homography_summary
from counting import CountingLine, count_line_crossings
from tracking import (
    ALLOWED_CLASS_NAMES,
    DEFAULT_TRACKER_CONFIG,
    DEFAULT_WEIGHTS_PATH,
    build_track_index,
    load_tracking_cache,
    run_tracking,
    save_tracking_cache,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
STATIC_DIR = ROOT_DIR / "static"
UPLOAD_DIR = DATA_DIR / "uploads"

SAMPLE_VIDEO_PATH = DATA_DIR / "sample_traffic.mp4"
DEFAULT_CACHE_PATH = DATA_DIR / "tracks_cache.json"

# Default geometry matched to the real road markings of data/sample_traffic.mp4 (1280x720):
# - Counting line spans both carriageways (left: receding B->A, right: approaching A->B).
# - Calibration quad tracks the two approaching UK dual-carriageway lanes (7.3m wide x 144m long:
#   16 full painted center-line cycles measured between y=335 and y=685 with 1:3.55 mark:gap ratio
#   and 18m alternate-gap cat's-eye studs, matching UK TSRGD Diagram 1005.1 2m mark + 7m gap = 9m).
#   corridor_only=True excludes separated opposite-carriageway vehicles behind the central barrier.
# - Speed thresholds (55 / 70 km/h) reflect a temporary incident/roadworks limit in active traffic.
# - Restricted polygon covers the right-hand hard shoulder where emergency vehicle #11 travels.
DEFAULT_GEOMETRY: Dict[str, Any] = {
    "counting_line": {
        "p1": [15.0, 265.0],
        "p2": [1110.0, 485.0],
    },
    "calibration": {
        "enabled": True,
        "points": [
            [410.0, 320.0],
            [868.0, 320.0],
            [1092.0, 680.0],
            [180.0, 680.0],
        ],
        "width_m": 7.3,
        "length_m": 144.0,
        "dominant_direction": "forward",
        "corridor_only": True,
    },
    "alerts": {
        "speed_limit_kmh": 55.0,
        "excessive_speed_kmh": 70.0,
        "restricted_polygon": [
            [865.0, 290.0],
            [1010.0, 290.0],
            [1270.0, 600.0],
            [1095.0, 705.0],
        ],
        "enable_speed_limit": True,
        "enable_excessive_speed": True,
        "enable_wrong_way": True,
        "enable_restricted_zone": True,
    },
}


class LinePayload(BaseModel):
    p1: List[float] = Field(..., min_length=2, max_length=2)
    p2: List[float] = Field(..., min_length=2, max_length=2)


class CalibrationPayload(BaseModel):
    enabled: bool = True
    points: Optional[List[List[float]]] = None
    width_m: Optional[float] = None
    length_m: Optional[float] = None
    dominant_direction: str = "forward"
    corridor_only: bool = True


class AlertsPayload(BaseModel):
    speed_limit_kmh: float = 55.0
    excessive_speed_kmh: float = 70.0
    restricted_polygon: List[List[float]] = Field(default_factory=list)
    enable_speed_limit: bool = True
    enable_excessive_speed: bool = True
    enable_wrong_way: bool = True
    enable_restricted_zone: bool = True


class AnalyzeRequest(BaseModel):
    counting_line: LinePayload
    calibration: Optional[CalibrationPayload] = None
    alerts: AlertsPayload = Field(default_factory=AlertsPayload)


class DetectRunRequest(BaseModel):
    conf_threshold: float = Field(default=0.25, ge=0.10, le=0.85)


class AppState:
    """Thread-safe container holding active video, tracks, and live-detection job state."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.video_path: Path = SAMPLE_VIDEO_PATH
        self.tracking_data: Optional[Dict[str, Any]] = None
        self.track_index: Dict[int, List[Dict[str, Any]]] = {}
        self.detection_source: str = "precomputed"
        self.job: Dict[str, Any] = {
            "running": False,
            "current_frame": 0,
            "total_frames": 0,
            "percent": 0.0,
            "error": None,
            "completed_at": None,
        }

    def initialize(self) -> None:
        with self.lock:
            if not self.video_path.is_file():
                raise FileNotFoundError(
                    f"Sample clip missing at '{self.video_path}'. Expected data/sample_traffic.mp4."
                )

            if DEFAULT_CACHE_PATH.is_file():
                cached = load_tracking_cache(DEFAULT_CACHE_PATH)
                if cached.get("video", {}).get("filename") == self.video_path.name:
                    self.tracking_data = cached
                    self.track_index = build_track_index(cached)
                    self.detection_source = "precomputed"
                    return

            # No matching cache: run local YOLOv8 + ByteTrack and save cache.
            data = run_tracking(
                self.video_path,
                weights_path=DEFAULT_WEIGHTS_PATH,
                tracker_config=DEFAULT_TRACKER_CONFIG,
            )
            save_tracking_cache(data, DEFAULT_CACHE_PATH)
            self.tracking_data = data
            self.track_index = build_track_index(data)
            self.detection_source = "live_run"

    def ensure_loaded(self) -> Dict[str, Any]:
        with self.lock:
            if self.tracking_data is None:
                self.initialize()
            assert self.tracking_data is not None
            return self.tracking_data

    def start_live_detection(self, video_path: Path, conf_threshold: float = 0.25) -> Dict[str, Any]:
        with self.lock:
            if self.job["running"]:
                raise HTTPException(status_code=409, detail="Detection job is already running.")
            self.job = {
                "running": True,
                "current_frame": 0,
                "total_frames": 0,
                "percent": 0.0,
                "error": None,
                "completed_at": None,
            }

        def _worker() -> None:
            def _progress(cur: int, total: int) -> None:
                with self.lock:
                    self.job["current_frame"] = cur
                    self.job["total_frames"] = total
                    self.job["percent"] = round((cur / total) * 100.0, 1) if total > 0 else 0.0

            try:
                data = run_tracking(
                    video_path,
                    weights_path=DEFAULT_WEIGHTS_PATH,
                    tracker_config=DEFAULT_TRACKER_CONFIG,
                    conf_threshold=conf_threshold,
                    progress_callback=_progress,
                )
                with self.lock:
                    self.video_path = video_path
                    self.tracking_data = data
                    self.track_index = build_track_index(data)
                    self.detection_source = "live_run"
                    if video_path.resolve() == SAMPLE_VIDEO_PATH.resolve():
                        save_tracking_cache(data, DEFAULT_CACHE_PATH)
                    self.job["running"] = False
                    self.job["percent"] = 100.0
                    self.job["completed_at"] = time.time()
            except Exception as exc:
                with self.lock:
                    self.job["running"] = False
                    self.job["error"] = str(exc)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return dict(self.job)


from contextlib import asynccontextmanager


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    state.initialize()
    yield


state = AppState()
app = FastAPI(
    title="RoadVision — Vehicle Detection, Tracking & Counting",
    version="1.0.0",
    lifespan=_lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _compute_analysis(
    tracks: Dict[int, List[Dict[str, Any]]],
    line_dict: Dict[str, Any],
    cal_dict: Optional[Dict[str, Any]],
    alerts_dict: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    try:
        counting_line = CountingLine.from_dict(line_dict)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cal_config: Optional[CalibrationConfig] = None
    kinematics: Optional[Dict[int, Dict[str, Any]]] = None
    frame_speeds: Dict[str, Dict[str, float]] = {}
    track_speeds: Dict[str, Dict[str, Any]] = {}

    if cal_dict and cal_dict.get("enabled", False):
        try:
            cal_config = CalibrationConfig.from_dict(cal_dict)
            if cal_config is not None:
                calibrator = PerspectiveCalibrator(cal_config)
                kinematics = calibrator.estimate_track_kinematics(tracks)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    if kinematics is not None:
        for tid, k in kinematics.items():
            track_speeds[str(tid)] = {
                "median_speed_kmh": k["median_speed_kmh"],
                "max_speed_kmh": k["max_speed_kmh"],
                "direction_alignment": k["direction_alignment"],
                "net_displacement_m": k["net_displacement_m"],
            }
            for fidx, spd in k["frame_speeds"].items():
                if spd is not None:
                    frame_speeds.setdefault(str(fidx), {})[str(tid)] = spd

    try:
        alert_thresholds = AlertThresholds.from_dict(alerts_dict)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    counting_result = count_line_crossings(tracks, counting_line)
    alert_result = evaluate_alerts(tracks, kinematics, alert_thresholds)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "counts": counting_result,
        "calibration": homography_summary(cal_config),
        "frame_speeds": frame_speeds,
        "track_speeds": track_speeds,
        "alerts": alert_result,
        "compute_ms": elapsed_ms,
    }


def _default_geometry_for_video(width: int, height: int, is_sample: bool) -> Dict[str, Any]:
    if is_sample and width == 1280 and height == 720:
        return DEFAULT_GEOMETRY
    # Generic proportional defaults for user-uploaded clips (calibration starts unset).
    return {
        "counting_line": {
            "p1": [round(width * 0.10, 1), round(height * 0.55, 1)],
            "p2": [round(width * 0.90, 1), round(height * 0.55, 1)],
        },
        "calibration": {
            "enabled": False,
            "points": [],
            "width_m": 7.3,
            "length_m": 60.0,
            "dominant_direction": "forward",
            "corridor_only": True,
        },
        "alerts": {
            "speed_limit_kmh": 70.0,
            "excessive_speed_kmh": 100.0,
            "restricted_polygon": [],
            "enable_speed_limit": True,
            "enable_excessive_speed": True,
            "enable_wrong_way": True,
            "enable_restricted_zone": True,
        },
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    data = state.ensure_loaded()
    return {
        "status": "ok",
        "video": data["video"]["filename"],
        "weights_local": DEFAULT_WEIGHTS_PATH.is_file(),
        "runtime_network_calls": False,
    }


@app.get("/api/video")
def serve_video() -> FileResponse:
    with state.lock:
        path = state.video_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found.")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/api/state")
def get_state() -> JSONResponse:
    data = state.ensure_loaded()
    with state.lock:
        tracks = state.track_index
        det_source = state.detection_source
        is_sample = state.video_path.resolve() == SAMPLE_VIDEO_PATH.resolve()

    vid = data["video"]
    defaults = _default_geometry_for_video(vid["width"], vid["height"], is_sample=is_sample)
    initial_analysis = _compute_analysis(
        tracks,
        defaults["counting_line"],
        defaults["calibration"],
        defaults["alerts"],
    )

    return JSONResponse(
        {
            "video": vid,
            "classes": ALLOWED_CLASS_NAMES,
            "pipeline": {
                **data["pipeline"],
                "detection_source": det_source,
                "weights_path": str(DEFAULT_WEIGHTS_PATH.relative_to(ROOT_DIR)),
                "weights_local_exists": DEFAULT_WEIGHTS_PATH.is_file(),
                "runtime_network_calls": False,
                "execution_model": {
                    "precomputed": (
                        "YOLOv8 + ByteTrack frame detections loaded from local cache "
                        "(generated by tracking.py; click 'Re-run YOLOv8 Live' to recompute live)"
                        if det_source == "precomputed"
                        else "YOLOv8 + ByteTrack detections computed live in this session"
                    ),
                    "live": (
                        "Counting line intersections, 4-point homography speed estimates, "
                        "and all four safety alert rules recompute live on every change."
                    ),
                },
            },
            "defaults": defaults,
            "frames": data["frames"],
            "initial_analysis": initial_analysis,
        }
    )


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> JSONResponse:
    state.ensure_loaded()
    with state.lock:
        tracks = state.track_index

    cal_dict = req.calibration.model_dump() if req.calibration is not None else None
    result = _compute_analysis(
        tracks,
        req.counting_line.model_dump(),
        cal_dict,
        req.alerts.model_dump(),
    )
    return JSONResponse(result)


@app.post("/api/detect/run")
def trigger_live_detection(req: DetectRunRequest) -> JSONResponse:
    with state.lock:
        video_path = state.video_path
    job = state.start_live_detection(video_path, conf_threshold=req.conf_threshold)
    return JSONResponse({"status": "started", "job": job})


@app.get("/api/detect/status")
def detection_status() -> JSONResponse:
    with state.lock:
        job = dict(state.job)
        pipeline = state.tracking_data["pipeline"] if state.tracking_data else None
        det_source = state.detection_source
    return JSONResponse({"job": job, "detection_source": det_source, "pipeline": pipeline})


@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...), conf_threshold: float = 0.25) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail="Supported video formats: .mp4, .mov, .avi, .mkv, .webm")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"upload_{int(time.time())}{suffix}"
    dest = UPLOAD_DIR / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    job = state.start_live_detection(dest, conf_threshold=conf_threshold)
    return JSONResponse({"status": "started", "filename": safe_name, "job": job})


@app.post("/api/export")
def export_video(req: AnalyzeRequest) -> FileResponse:
    """Render and return an annotated H.264 MP4 using the current UI configuration."""
    from export_demo import export_annotated_video

    data = state.ensure_loaded()
    with state.lock:
        video_path = state.video_path

    export_dir = DATA_DIR / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    out_path = export_dir / f"roadvision_export_{int(time.time())}.mp4"
    geometry = {
        "counting_line": req.counting_line.model_dump(),
        "calibration": req.calibration.model_dump() if req.calibration is not None else {"enabled": False},
        "alerts": req.alerts.model_dump(),
    }
    try:
        export_annotated_video(video_path, data, geometry, out_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return FileResponse(out_path, media_type="video/mp4", filename="roadvision_annotated.mp4")


@app.post("/api/video/reset")
def reset_to_sample() -> JSONResponse:
    with state.lock:
        if state.job["running"]:
            raise HTTPException(status_code=409, detail="Cannot reset while live detection is running.")
        state.video_path = SAMPLE_VIDEO_PATH
        state.tracking_data = None
        state.initialize()
    return JSONResponse({"status": "ok", "video": SAMPLE_VIDEO_PATH.name})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting RoadVision Traffic Analytics at http://127.0.0.1:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
