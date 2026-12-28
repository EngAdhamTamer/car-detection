---
title: RoadVision Traffic Analytics
emoji: 🚗
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

> **Live demo, no install:** <https://engadhamtamer.github.io/car-detection/> — the same app as a static page: detections are replayed from the committed YOLOv8 + ByteTrack cache, and the counting line, speeds and alerts are recomputed in your browser as you drag the line or change the limits.

# RoadVision — Vehicle Detection, Tracking & Counting

A production-quality, offline-first fixed-camera traffic analytics web application built with **YOLOv8 (`ultralytics`)**, **ByteTrack**, **OpenCV**, **FastAPI**, and a plain **HTML/CSS/JS** interactive frontend (no build step, no external CDN calls at runtime).

## Client-Side Interactive App (Zero Backend / GitHub Pages Ready)

[`docs/`](docs/) contains a standalone, zero-dependency HTML5 + Canvas viewer that mirrors the exported demo video and runs 100% client-side from precomputed Python outputs ([`docs/data/scene_data.json`](docs/data/scene_data.json), 371 KB) — no Python server, no PyTorch, no CDNs, and no external network calls at runtime.

- **One-command local run** (no ML packages needed):
  ```bash
  python3 -m http.server 8080 -d docs
  ```
  Then open **http://127.0.0.1:8080** — drag either amber `COUNT LINE` endpoint to recount live, edit speed limits and minimum alert duration, toggle boxes/IDs/trails/line/zone, or click any vehicle/alert to inspect.
- **GitHub Pages**: In repository **Settings → Pages**, set **Source** to **Deploy from a branch** → **`main`** → **`/docs`**.
- **Regenerate static JSON from Python source of truth**:
  ```bash
  python export_web_bundle.py
  ```

## Demo Video (No Setup Required)

Watch or share the pre-rendered annotated H.264 MP4 directly from the repo without installing Python or PyTorch:

- **[`demo/roadvision_demo.mp4`](demo/roadvision_demo.mp4)** — 16-second 1620×720 HD export rendered directly from the real YOLOv8n + ByteTrack detections, showing bounding boxes, persistent track IDs, motion trails, live directional line counts, calibrated speed estimates, and live safety alerts.

To regenerate or export a custom annotated MP4 from CLI (or click **Export MP4** in the full FastAPI web UI):

```bash
python export_demo.py --output demo/roadvision_demo.mp4
```

---

## Features

1. **Detection (`tracking.py`)**
   - Local **YOLOv8n** (`models/yolov8n.pt`, or optionally `yolov8s.pt`) targeting COCO traffic classes: `car`, `motorcycle`, `bus`, `truck`, and `person`.
   - Strictly loads weights from a local file (`YOLO_OFFLINE=1`, `ULTRALYTICS_OFFLINE=1`). If weights are missing, raises `FileNotFoundError` — never downloads weights at runtime.
   - Uses class-agnostic NMS (`agnostic_nms=True`) to eliminate overlapping duplicate boxes (e.g., classifying the same van simultaneously as both `car` and `truck`).

2. **Persistent Multi-Object Tracking (`tracking.py`)**
   - ByteTrack via `ultralytics` `model.track(persist=True)` with a tuned local config ([`configs/bytetrack.yaml`](configs/bytetrack.yaml): `track_buffer: 45`, `match_thresh: 0.82`).
   - Filters transient `< 3`-frame noise detections and stabilizes per-track class labels via confidence-weighted majority vote to eliminate class flicker without inventing boxes.

3. **Interactive Directional Counting Line (`counting.py`)**
   - Drag either endpoint handle (`Line A`, `Line B`) directly on the video canvas or redraw a new line from scratch.
   - Counts a vehicle when its bounding-box **centroid** crosses the finite line segment, reporting counts by COCO class and direction (`A → B`, `B → A`) both live at the current playback timestamp and for the full clip.
   - Enforces at most one count per `(track_id, direction)` with a `3 px` perpendicular hysteresis band so boundary jitter or re-crossing never double-counts.

4. **Perspective Calibration & Speed Estimation (`calibration.py`)**
   - Click 4 road-plane corners clockwise (`P1 TL`, `P2 TR`, `P3 BR`, `P4 BL`) or drag handles on the canvas, and enter the real-world rectangle width and length in metres.
   - Default calibration for the sample UK dual carriageway is **`7.3 m × 144 m`**:
     - Width: 2 standard `3.65 m` UK lanes (`7.3 m`).
     - Length: measured directly from frame-0 center-line pixels — **16 full painted dash-to-dash cycles** between `y = 335` and `y = 685`, with a measured paint-mark-to-gap pixel ratio of `9 px : 32 px` (`1 : 3.55`, duty cycle `20.9%`) plus reflective road studs (cat's-eyes) centered in every second gap (`y = 522`, `582`, `708`). That matches **UK TSRGD Diagram 1005.1** (`2 m` mark + `7 m` gap = `9 m` cycle, `22.2%` duty cycle, `18 m` cat's-eye spacing) → `16 × 9 m = 144 m` (projected near-field dash spacing is uniform at `8.9–9.2 m`).
   - **Occlusion-safe & physically bounded velocity**: rejects frame pairs where bounding-box height changes disproportionately to width (`|dh/h − dw/w| > 0.10`, typical of a lower bumper un-occluding from behind another vehicle), estimates speed via sliding-window median-of-slopes, and applies a zero-phase bidirectional physical acceleration clamp (`≤ 8.0 m/s²`, preventing unphysical jumps).
   - **Carriageway corridor scoping (`corridor_only=True` by default)**: speed estimation and wrong-way checks are scoped laterally and in depth to the calibrated carriageway + adjacent shoulder, excluding separated opposite-direction lanes behind the central barrier so opposing traffic does not cause false wrong-way alarms. Switch **Calibration & Wrong-Way Scope** to `Full Frame` for undivided single-carriageway roads.
   - Every speed value is explicitly labeled as an **estimate (`est.`)**. When calibration is cleared or unset, speed is shown as **Unavailable** — never guessing numbers without calibration.

5. **Safety Alert Rules (`alerts.py`)**
   - **Speed Limit Exceeded**: sustained (`≥ 8` frames / `0.32 s`) estimated speed above threshold 1 (default **`55 km/h`**, representing a temporary incident/roadworks limit in congested traffic, calibrated only).
   - **Excessive Speed**: sustained estimated speed above threshold 2 (default **`70 km/h`**, calibrated only).
   - **Wrong-Way Travel**: sustained ground-plane movement against the calibrated dominant travel direction within the monitored carriageway corridor (calibrated only). On the default clip's approaching carriageway there are `0` wrong-way drivers; flip **Calibrated Dominant Travel Direction** to `Reverse` in the UI to verify live wrong-way detection on those lanes.
   - **Restricted Zone Entry**: road-contact point enters a user-drawn polygon for `≥ 3` consecutive frames (works with or without calibration; catches Track `#11` entering the right-hand hard shoulder at `00:03.4`).
   - Every alert records `track_id`, `class_name`, `timestamp`, `frame_idx`, estimated `speed_kmh` (matching the exact frame speed readout, or `null` when uncalibrated), and rule broken. Clicking any alert seeks the video directly to that frame and spotlights the vehicle on the canvas.

---

## Live vs. Precomputed & Measured vs. Estimated

The UI explicitly discloses both distinctions directly below the video player:

| Component | Execution Mode | Notes |
| --- | --- | --- |
| **YOLOv8 + ByteTrack detections** | **Precomputed cache on startup, re-runnable live on demand** | `data/tracks_cache.json` is generated by running `tracking.py` on `data/sample_traffic.mp4` for instant startup. Clicking **Re-run YOLOv8 Live** (or uploading a custom clip) runs YOLOv8 + ByteTrack live on the local CPU/GPU. |
| **Counting, Homography Speed & Alerts** | **Always live** | Recomputed live in Python (`POST /api/analyze`) whenever you move the line, adjust calibration points/dimensions, reshape the restricted polygon, or change thresholds. Measured latency on the 402-frame clip: **~71–76 ms** server compute (**~80–160 ms** HTTP round-trip depending on machine CPU). |

- **Measured (pixel/frame space)**: bounding boxes, persistent track IDs, frame timestamps, centroid line crossings (`A → B`, `B → A`), and restricted-polygon entries.
- **Estimated (model/geometry-derived)**: COCO class labels (YOLOv8 confidence) and vehicle speeds in km/h (geometric estimate from 4-point ground-plane homography; unverified against radar).

---

## Setup & Running Locally

### Prerequisites
- Python **3.11** (tested on 3.11 and 3.12).
- `ffmpeg` (optional; enables H.264 browser-compatible MP4 export in `export_demo.py`, falling back to OpenCV `mp4v` if unavailable).
- No internet access required at runtime once dependencies and local weights are present.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

*(On CPU-only machines, you may install the lighter CPU PyTorch wheel first: `pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision` before installing the remaining packages.)*

### 2. Model weights download (setup only — never at runtime)

`models/yolov8n.pt` is already included in this repository so `python app.py` runs out of the box with zero downloads. To re-download `yolov8n.pt` or switch to `yolov8s.pt`:

```bash
python download_model.py --model yolov8n.pt
# or for higher accuracy on distant vehicles (slower on CPU):
python download_model.py --model yolov8s.pt
```

To use `yolov8s.pt`, update `DEFAULT_WEIGHTS_PATH` in `tracking.py` to `models/yolov8s.pt` and click **Re-run YOLOv8 Live**.

### 3. Run the web application

```bash
python app.py
```

Open **http://127.0.0.1:8000** in your browser.

### 4. Run automated tests

```bash
python -m pytest -v
```

---

## Repository Structure

```text
.
├── app.py                     # FastAPI server & live analytics / export API
├── tracking.py                # Local YOLOv8 + ByteTrack pipeline (strictly offline)
├── counting.py                # Directional centroid line-crossing counter
├── calibration.py             # 4-point ground-plane homography & corridor speed estimator
├── alerts.py                  # Configurable 4-rule safety alerts engine
├── export_demo.py             # Annotated MP4 video exporter (CLI + /api/export)
├── export_web_bundle.py       # Exports compact docs/data/scene_data.json from Python source of truth
├── download_model.py          # Manual setup-only model weight downloader
├── Dockerfile                 # CPU-only container for Hugging Face Spaces (port 7860)
├── configs/
│   └── bytetrack.yaml         # Local tuned ByteTrack tracker parameters
├── data/
│   ├── sample_traffic.mp4     # 16s 720p fixed-camera dual-carriageway traffic clip
│   └── tracks_cache.json      # Real YOLOv8n + ByteTrack detections for sample clip
├── demo/
│   └── roadvision_demo.mp4    # Pre-rendered annotated HD MP4 ready to view/share
├── docs/                      # Standalone client-side app (GitHub Pages ready, zero deps)
│   ├── index.html
│   ├── styles.css
│   ├── analytics.js           # Exact JS port of counting.py & alerts.py (tested vs Python)
│   ├── app.js                 # requestAnimationFrame canvas viewer & live interactions
│   └── data/
│       ├── scene_data.json    # Compact precomputed detections + Python kinematics (371 KB)
│       └── sample_traffic.mp4
├── models/
│   └── yolov8n.pt             # Local YOLOv8n weights
├── static/
│   ├── index.html             # FastAPI full-stack web UI
│   ├── styles.css
│   └── app.js
├── tests/
│   ├── test_pipeline.py       # Unit, physics & FastAPI integration tests
│   └── test_web_parity.py     # Automated Node.js vs Python parity tests for docs/analytics.js
└── requirements.txt
```

---

## Sample Clip Attribution

`data/sample_traffic.mp4` is a 16-second 720p (25 fps) trimmed excerpt from a fixed-camera dual-carriageway traffic video on Pexels (Video #2103099, Pexels License — free for commercial and non-commercial redistribution). It includes two approaching lanes, a receding opposite carriageway behind a central guardrail, trucks/vans, and an emergency vehicle travelling along the right-hand hard shoulder.

---

## Known Limits

- **No radar ground truth**: Estimated speeds depend heavily on accurate placement of the 4 ground-plane corners and known road dimensions (`width_m`, `length_m`). Errors increase near the far edge of the calibration quad due to perspective foreshortening.
- **Planar assumption & vehicle height**: A 2D homography assumes all tracked points lie on a flat road plane. Using bounding-box bottom-center approximates tire contact, but tall vehicles viewed at shallow angles or partial occlusions can shift `y2` and introduce speed variance.
- **No true wrong-way event in sample clip**: Because the approaching carriageway in `sample_traffic.mp4` has only legal forward-flowing traffic and the separated opposite carriageway behind the central barrier is excluded by default (`corridor_only=True`), wrong-way alerts honestly read `0` on initial load. Flipping **Calibrated Dominant Travel Direction** to `Reverse` exercises the wrong-way detector live on the calibrated carriageway.
- **Class presence in sample clip**: The 16-second highway sample clip contains `car` and `truck` detections (`motorcycle`, `bus`, and `person` are supported by the model and UI table, and report `0` honestly for this clip).
- **CPU inference speed**: On a 4-core CPU without GPU acceleration, live YOLOv8n + ByteTrack runs at roughly 12–15 FPS (~28–30 s for the 402-frame sample clip). A CUDA GPU speeds this up substantially.
