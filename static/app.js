/* RoadVision — Interactive Frontend Controller (Plain ES6, zero build step, zero network CDNs) */
(() => {
  "use strict";

  const CLASS_COLORS = {
    car: "#38bdf8",
    truck: "#f59e0b",
    bus: "#fb923c",
    motorcycle: "#2dd4bf",
    person: "#a3e635",
  };

  const dom = {
    video: document.getElementById("video-player"),
    canvas: document.getElementById("overlay-canvas"),
    stage: document.getElementById("video-stage"),
    scrubber: document.getElementById("video-scrubber"),
    timeReadout: document.getElementById("time-readout"),
    alertTimelineMarkers: document.getElementById("alert-timeline-markers"),

    pillModel: document.getElementById("pill-model"),
    pillCompute: document.getElementById("pill-compute"),
    badgeDetSource: document.getElementById("badge-det-source"),
    textDetExecution: document.getElementById("text-det-execution"),

    hudFrameInfo: document.getElementById("hud-frame-info"),
    hudActiveObjects: document.getElementById("hud-active-objects"),
    hudSpeedMode: document.getElementById("hud-speed-mode"),

    btnPlayPause: document.getElementById("btn-play-pause"),
    btnFrameFirst: document.getElementById("btn-frame-first"),
    btnStepBack: document.getElementById("btn-step-back"),
    btnStepFwd: document.getElementById("btn-step-fwd"),
    selectRate: document.getElementById("select-rate"),

    modeButtons: Array.from(document.querySelectorAll(".mode-btn")),
    drawHint: document.getElementById("draw-hint"),
    btnFinishZone: document.getElementById("btn-finish-zone"),
    btnCancelDraw: document.getElementById("btn-cancel-draw"),
    btnResetDefaults: document.getElementById("btn-reset-defaults"),

    toggleBoxes: document.getElementById("toggle-boxes"),
    toggleTrails: document.getElementById("toggle-trails"),
    toggleLine: document.getElementById("toggle-line"),
    toggleCal: document.getElementById("toggle-cal"),
    toggleZone: document.getElementById("toggle-zone"),

    kpiAbLive: document.getElementById("kpi-ab-live"),
    kpiAbTotal: document.getElementById("kpi-ab-total"),
    kpiBaLive: document.getElementById("kpi-ba-live"),
    kpiBaTotal: document.getElementById("kpi-ba-total"),
    kpiTotalLive: document.getElementById("kpi-total-live"),
    kpiTotalClip: document.getElementById("kpi-total-clip"),
    countsTableBody: document.getElementById("counts-table-body"),

    calStatusBadge: document.getElementById("cal-status-badge"),
    speedActiveMedian: document.getElementById("speed-active-median"),
    speedClipSummary: document.getElementById("speed-clip-summary"),
    calReasonText: document.getElementById("cal-reason-text"),
    inputCalWidth: document.getElementById("input-cal-width"),
    inputCalLength: document.getElementById("input-cal-length"),
    selectDominantDir: document.getElementById("select-dominant-dir"),
    selectCorridorScope: document.getElementById("select-corridor-scope"),
    btnApplyCal: document.getElementById("btn-apply-cal"),
    btnRedrawCal: document.getElementById("btn-redraw-cal"),
    btnClearCal: document.getElementById("btn-clear-cal"),

    alertsTotalBadge: document.getElementById("alerts-total-badge"),
    inputSpeedLimit: document.getElementById("input-speed-limit"),
    inputExcessiveSpeed: document.getElementById("input-excessive-speed"),
    ruleSpeedLimit: document.getElementById("rule-speed-limit"),
    ruleExcessiveSpeed: document.getElementById("rule-excessive-speed"),
    ruleWrongWay: document.getElementById("rule-wrong-way"),
    ruleRestrictedZone: document.getElementById("rule-restricted-zone"),
    availSpeedLimit: document.getElementById("avail-speed-limit"),
    availExcessiveSpeed: document.getElementById("avail-excessive-speed"),
    availWrongWay: document.getElementById("avail-wrong-way"),
    availRestrictedZone: document.getElementById("avail-restricted-zone"),
    btnRedrawZone: document.getElementById("btn-redraw-zone"),
    btnClearZone: document.getElementById("btn-clear-zone"),
    filterButtons: Array.from(document.querySelectorAll(".filter-pill")),
    alertList: document.getElementById("alert-list"),

    inputConf: document.getElementById("input-conf"),
    btnRerunYolo: document.getElementById("btn-rerun-yolo"),
    btnExportMp4: document.getElementById("btn-export-mp4"),
    inputVideoUpload: document.getElementById("input-video-upload"),
    btnResetSample: document.getElementById("btn-reset-sample"),
    jobBanner: document.getElementById("job-banner"),
    jobStatusText: document.getElementById("job-status-text"),
    jobPercent: document.getElementById("job-percent"),
    jobProgressBar: document.getElementById("job-progress-bar"),
    errorBanner: document.getElementById("error-banner"),
    errorBannerText: document.getElementById("error-banner-text"),
    btnDismissError: document.getElementById("btn-dismiss-error"),
  };

  const ctx = dom.canvas.getContext("2d");

  const state = {
    video: { width: 1280, height: 720, fps: 25, frame_count: 1, duration_s: 0, filename: "" },
    classes: ["car", "motorcycle", "bus", "truck", "person"],
    pipeline: null,
    defaults: null,
    frames: [],
    trackTrails: new Map(), // track_id -> Array<{frame_idx, cx, cy}>

    // Interactive geometry (in video pixel coordinates)
    countingLine: { p1: [15, 265], p2: [945, 452] },
    calibration: {
      enabled: false,
      points: [],
      width_m: 7.3,
      length_m: 144.0,
      dominant_direction: "forward",
      corridor_only: true,
    },
    alertsConfig: {
      speed_limit_kmh: 55.0,
      excessive_speed_kmh: 70.0,
      restricted_polygon: [],
      enable_speed_limit: true,
      enable_excessive_speed: true,
      enable_wrong_way: true,
      enable_restricted_zone: true,
    },

    // Live backend analysis results
    analysis: null,

    // UI interaction state
    mode: "drag", // 'drag' | 'line' | 'calibration' | 'zone'
    draftPoints: [],
    dragTarget: null, // { type: 'line'|'cal'|'zone', index: number }
    hoverTarget: null,
    pointerVideoPos: null,

    alertFilter: "all",
    selectedAlertId: null,
    spotlightTrackId: null,
    spotlightUntilMs: 0,
    lastRenderedFrameIdx: -1,
    analyzeTimer: null,
    analyzeInFlight: false,
    analyzePending: false,
    pollTimer: null,
  };

  function showError(msg) {
    dom.errorBannerText.textContent = msg;
    dom.errorBanner.hidden = false;
  }

  function hideError() {
    dom.errorBanner.hidden = true;
  }

  function formatTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
  }

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  function buildTrailsIndex() {
    state.trackTrails.clear();
    for (const frame of state.frames) {
      const fidx = frame.frame_idx;
      for (const det of frame.detections) {
        let arr = state.trackTrails.get(det.track_id);
        if (!arr) {
          arr = [];
          state.trackTrails.set(det.track_id, arr);
        }
        arr.push({ f: fidx, x: det.centroid[0], y: det.centroid[1] });
      }
    }
  }

  function currentFrameIndex() {
    if (!state.frames.length) return 0;
    const fps = state.video.fps || 25;
    const idx = Math.round((dom.video.currentTime || 0) * fps);
    return clamp(idx, 0, state.frames.length - 1);
  }

  // Coordinate conversions between CSS canvas coords and native video pixel coords
  function getVideoRectOnCanvas() {
    const cw = dom.canvas.clientWidth || 1;
    const ch = dom.canvas.clientHeight || 1;
    const vw = state.video.width || 1280;
    const vh = state.video.height || 720;
    const scale = Math.min(cw / vw, ch / vh);
    const rw = vw * scale;
    const rh = vh * scale;
    const ox = (cw - rw) * 0.5;
    const oy = (ch - rh) * 0.5;
    return { ox, oy, rw, rh, scale, cw, ch };
  }

  function videoToCanvas(vx, vy) {
    const r = getVideoRectOnCanvas();
    return [r.ox + vx * r.scale, r.oy + vy * r.scale];
  }

  function canvasToVideo(cx, cy) {
    const r = getVideoRectOnCanvas();
    const vx = clamp((cx - r.ox) / r.scale, 0, state.video.width);
    const vy = clamp((cy - r.oy) / r.scale, 0, state.video.height);
    return [Math.round(vx * 10) / 10, Math.round(vy * 10) / 10];
  }

  function getEventCanvasPos(ev) {
    const rect = dom.canvas.getBoundingClientRect();
    return [ev.clientX - rect.left, ev.clientY - rect.top];
  }

  function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const cw = dom.canvas.clientWidth;
    const ch = dom.canvas.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    if (dom.canvas.width !== Math.round(cw * dpr) || dom.canvas.height !== Math.round(ch * dpr)) {
      dom.canvas.width = Math.round(cw * dpr);
      dom.canvas.height = Math.round(ch * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // ---- Backend Live Analysis ----
  function scheduleAnalyze(immediate = false) {
    if (state.analyzeTimer) {
      clearTimeout(state.analyzeTimer);
      state.analyzeTimer = null;
    }
    if (immediate) {
      runAnalyze();
    } else {
      state.analyzeTimer = setTimeout(runAnalyze, 90);
    }
  }

  async function runAnalyze() {
    if (state.analyzeInFlight) {
      state.analyzePending = true;
      return;
    }
    state.analyzeInFlight = true;
    state.analyzePending = false;

    const payload = {
      counting_line: state.countingLine,
      calibration: state.calibration,
      alerts: state.alertsConfig,
    };

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await resp.json();
      if (!resp.ok) {
        showError(body.detail || "Failed to analyze configuration.");
      } else {
        hideError();
        state.analysis = body;
        dom.pillCompute.textContent = `Analytics: Live (${body.compute_ms} ms)`;
        renderAllPanels();
        renderOverlay(currentFrameIndex());
      }
    } catch (err) {
      showError(`Network error talking to local backend: ${err.message}`);
    } finally {
      state.analyzeInFlight = false;
      if (state.analyzePending) {
        runAnalyze();
      }
    }
  }

  // ---- UI Panel Rendering ----
  function renderPipelineStatus() {
    const p = state.pipeline;
    if (!p) return;
    dom.pillModel.textContent = `Model: ${p.model} (${p.unique_tracks} tracks)`;
    const isPre = p.detection_source === "precomputed";
    dom.badgeDetSource.textContent = isPre ? "Precomputed" : "Live Session";
    dom.badgeDetSource.className = `tag ${isPre ? "tag-cache" : "tag-live"}`;
    dom.textDetExecution.textContent = p.execution_model.precomputed;
    dom.btnResetSample.hidden = state.video.filename === "sample_traffic.mp4";
  }

  function syncControlsFromState() {
    dom.inputCalWidth.value = state.calibration.width_m ?? 7.3;
    dom.inputCalLength.value = state.calibration.length_m ?? 120;
    dom.selectDominantDir.value = state.calibration.dominant_direction || "forward";
    dom.selectCorridorScope.value = state.calibration.corridor_only === false ? "full" : "corridor";

    dom.inputSpeedLimit.value = state.alertsConfig.speed_limit_kmh;
    dom.inputExcessiveSpeed.value = state.alertsConfig.excessive_speed_kmh;
    dom.ruleSpeedLimit.checked = state.alertsConfig.enable_speed_limit;
    dom.ruleExcessiveSpeed.checked = state.alertsConfig.enable_excessive_speed;
    dom.ruleWrongWay.checked = state.alertsConfig.enable_wrong_way;
    dom.ruleRestrictedZone.checked = state.alertsConfig.enable_restricted_zone;
  }

  function renderCountsPanel(fidx) {
    if (!state.analysis) return;
    const { totals, events } = state.analysis.counts;

    let liveAB = 0;
    let liveBA = 0;
    const liveByClass = {};
    for (const c of state.classes) {
      liveByClass[c] = { "A->B": 0, "B->A": 0, total: 0 };
    }

    for (const ev of events) {
      if (ev.frame_idx <= fidx) {
        if (ev.direction === "A->B") liveAB++;
        else liveBA++;
        if (!liveByClass[ev.class_name]) {
          liveByClass[ev.class_name] = { "A->B": 0, "B->A": 0, total: 0 };
        }
        liveByClass[ev.class_name][ev.direction]++;
        liveByClass[ev.class_name].total++;
      }
    }

    dom.kpiAbLive.textContent = String(liveAB);
    dom.kpiAbTotal.textContent = `/ ${totals["A->B"]} clip`;
    dom.kpiBaLive.textContent = String(liveBA);
    dom.kpiBaTotal.textContent = `/ ${totals["B->A"]} clip`;
    dom.kpiTotalLive.textContent = String(liveAB + liveBA);
    dom.kpiTotalClip.textContent = `/ ${totals.total} clip`;

    const rows = state.classes.map((cls) => {
      const clipRow = totals.by_class[cls] || { "A->B": 0, "B->A": 0, total: 0 };
      const liveRow = liveByClass[cls] || { "A->B": 0, "B->A": 0, total: 0 };
      const color = CLASS_COLORS[cls] || "#cbd5e1";
      return `
        <tr>
          <td><span class="class-swatch" style="background:${color}"></span>${cls}</td>
          <td class="num">${liveRow["A->B"]} <span class="kpi-sub">/ ${clipRow["A->B"]}</span></td>
          <td class="num">${liveRow["B->A"]} <span class="kpi-sub">/ ${clipRow["B->A"]}</span></td>
          <td class="num">${liveRow.total} <span class="kpi-sub">/ ${clipRow.total}</span></td>
        </tr>`;
    });
    dom.countsTableBody.innerHTML = rows.join("");
  }

  function renderCalibrationPanel(fidx) {
    if (!state.analysis) return;
    const cal = state.analysis.calibration;
    const frameSpeeds = state.analysis.frame_speeds || {};
    const trackSpeeds = state.analysis.track_speeds || {};

    if (!cal.enabled) {
      dom.calStatusBadge.textContent = "Uncalibrated";
      dom.calStatusBadge.className = "status-badge warn";
      dom.hudSpeedMode.textContent = "Speed: Unavailable (no calibration)";
      dom.speedActiveMedian.textContent = "Unavailable";
      dom.speedActiveMedian.className = "unavailable";
      dom.speedClipSummary.textContent = "Unavailable";
      dom.speedClipSummary.className = "unavailable";
      dom.calReasonText.textContent = cal.reason;
      return;
    }

    dom.calStatusBadge.textContent = "Calibrated (Est.)";
    dom.calStatusBadge.className = "status-badge ok";
    dom.calReasonText.textContent = cal.reason;
    dom.hudSpeedMode.textContent = `Speed: Estimated (${cal.width_m}m × ${cal.length_m}m)`;

    // Active frame estimated speeds
    const curFrameMap = frameSpeeds[String(fidx)] || {};
    const curVals = Object.values(curFrameMap).filter((v) => typeof v === "number");
    if (curVals.length > 0) {
      curVals.sort((a, b) => a - b);
      const med = curVals[Math.floor(curVals.length / 2)];
      dom.speedActiveMedian.textContent = `~${med.toFixed(1)} km/h est.`;
      dom.speedActiveMedian.className = "mono";
    } else {
      dom.speedActiveMedian.textContent = "No vehicle in zone";
      dom.speedActiveMedian.className = "unavailable";
    }

    // Clip-wide median & peak (estimated)
    const allMedians = [];
    const allPeaks = [];
    for (const info of Object.values(trackSpeeds)) {
      if (typeof info.median_speed_kmh === "number") allMedians.push(info.median_speed_kmh);
      if (typeof info.max_speed_kmh === "number") allPeaks.push(info.max_speed_kmh);
    }
    if (allMedians.length > 0) {
      allMedians.sort((a, b) => a - b);
      const clipMed = allMedians[Math.floor(allMedians.length / 2)];
      const clipPeak = Math.max(...allPeaks);
      dom.speedClipSummary.textContent = `~${clipMed.toFixed(1)} / ~${clipPeak.toFixed(1)} km/h`;
      dom.speedClipSummary.className = "mono";
    } else {
      dom.speedClipSummary.textContent = "No valid projections";
      dom.speedClipSummary.className = "unavailable";
    }
  }

  function renderAlertsPanel(fidx) {
    if (!state.analysis) return;
    const { alerts, summary, rule_availability } = state.analysis.alerts;
    const isCalibrated = state.analysis.calibration.enabled;

    dom.alertsTotalBadge.textContent = `${summary.total} alert${summary.total === 1 ? "" : "s"}`;

    // Show availability notes explicitly when any rule cannot be computed honestly
    dom.availSpeedLimit.textContent = rule_availability.speed_limit.reason || "";
    dom.availExcessiveSpeed.textContent = rule_availability.excessive_speed.reason || "";
    dom.availWrongWay.textContent = rule_availability.wrong_way.reason || "";
    dom.availRestrictedZone.textContent = rule_availability.restricted_zone.reason || "";

    document.getElementById("fcount-all").textContent = String(summary.total);
    for (const rule of ["speed_limit", "excessive_speed", "wrong_way", "restricted_zone"]) {
      const el = document.getElementById(`fcount-${rule}`);
      if (el) el.textContent = String(summary.by_rule[rule] || 0);
    }

    // Timeline markers
    const duration = Math.max(state.video.duration_s || 1, 0.1);
    dom.alertTimelineMarkers.innerHTML = alerts
      .map((a) => {
        const pct = clamp((a.timestamp / duration) * 100, 0, 100);
        return `<span class="timeline-marker ${a.rule}" style="left:${pct.toFixed(2)}%"></span>`;
      })
      .join("");

    // Filtered list
    const filtered = state.alertFilter === "all"
      ? alerts
      : alerts.filter((a) => a.rule === state.alertFilter);

    if (filtered.length === 0) {
      dom.alertList.innerHTML = `<div class="empty-state">No alerts match the active rules and filter.</div>`;
      return;
    }

    dom.alertList.innerHTML = filtered
      .map((a) => {
        const speedText =
          isCalibrated && a.speed_kmh !== null
            ? `~${a.speed_kmh.toFixed(1)} km/h est.`
            : "Speed unavailable";
        const stateCls = a.frame_idx <= fidx ? "passed" : "upcoming";
        const selCls = a.id === state.selectedAlertId ? "selected" : "";
        return `
          <button type="button" class="alert-item rule-${a.rule} ${stateCls} ${selCls}" data-alert-id="${a.id}" data-timestamp="${a.timestamp}" data-track-id="${a.track_id}" data-frame="${a.frame_idx}">
            <div class="alert-top">
              <span class="alert-rule ${a.rule}">${a.rule_label}</span>
              <span class="alert-time mono">${formatTime(a.timestamp)} (f${a.frame_idx})</span>
            </div>
            <div class="alert-meta mono">
              <span>Track #${a.track_id}</span>
              <span>&bull;</span>
              <span>${a.class_name}</span>
              <span>&bull;</span>
              <span>${speedText}</span>
            </div>
            <div class="alert-detail">${a.detail}</div>
          </button>`;
      })
      .join("");
  }

  function renderAllPanels() {
    const fidx = currentFrameIndex();
    renderCountsPanel(fidx);
    renderCalibrationPanel(fidx);
    renderAlertsPanel(fidx);
  }

  // ---- Canvas Overlay Rendering ----
  function drawHandle(cx, cy, label, fillColor, isHot) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, isHot ? 9 : 7, 0, Math.PI * 2);
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#0b0f16";
    ctx.stroke();

    if (label) {
      ctx.font = "600 10.5px ui-monospace, monospace";
      const tw = ctx.measureText(label).width;
      const bx = cx + 10;
      const by = cy - 9;
      ctx.fillStyle = "rgba(11, 15, 22, 0.85)";
      ctx.fillRect(bx - 3, by - 9, tw + 6, 14);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(label, bx, by + 1);
    }
    ctx.restore();
  }

  function renderOverlay(fidx) {
    resizeCanvas();
    const { cw, ch } = getVideoRectOnCanvas();
    ctx.clearRect(0, 0, cw, ch);

    const frame = state.frames[fidx];
    const isCalibrated = state.analysis ? state.analysis.calibration.enabled : false;
    const frameSpeeds = state.analysis && state.analysis.frame_speeds ? (state.analysis.frame_speeds[String(fidx)] || {}) : {};
    const alerts = state.analysis ? state.analysis.alerts.alerts : [];

    // Active alert track IDs around current frame (highlight within +-15 frames)
    const alertTracksNow = new Set();
    for (const a of alerts) {
      if (Math.abs(a.frame_idx - fidx) <= 15) {
        alertTracksNow.add(a.track_id);
      }
    }
    const spotlightActive = state.spotlightTrackId !== null && performance.now() < state.spotlightUntilMs;

    // 1. Calibration quad overlay
    if (dom.toggleCal.checked && state.calibration.enabled && state.calibration.points.length === 4) {
      const pts = state.calibration.points.map(([x, y]) => videoToCanvas(x, y));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(245, 158, 11, 0.08)";
      ctx.fill();
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw subtle homography grid lines (3x3 subdivisions)
      ctx.strokeStyle = "rgba(245, 158, 11, 0.25)";
      ctx.lineWidth = 1;
      for (const frac of [0.333, 0.667]) {
        const lx = pts[0][0] + (pts[3][0] - pts[0][0]) * frac;
        const ly = pts[0][1] + (pts[3][1] - pts[0][1]) * frac;
        const rx = pts[1][0] + (pts[2][0] - pts[1][0]) * frac;
        const ry = pts[1][1] + (pts[2][1] - pts[1][1]) * frac;
        ctx.beginPath();
        ctx.moveTo(lx, ly);
        ctx.lineTo(rx, ry);
        ctx.stroke();

        const tx = pts[0][0] + (pts[1][0] - pts[0][0]) * frac;
        const ty = pts[0][1] + (pts[1][1] - pts[0][1]) * frac;
        const bx = pts[3][0] + (pts[2][0] - pts[3][0]) * frac;
        const by = pts[3][1] + (pts[2][1] - pts[3][1]) * frac;
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(bx, by);
        ctx.stroke();
      }

      // Dominant travel direction arrow inside quad
      const topMid = [(pts[0][0] + pts[1][0]) * 0.5, (pts[0][1] + pts[1][1]) * 0.5];
      const botMid = [(pts[3][0] + pts[2][0]) * 0.5, (pts[3][1] + pts[2][1]) * 0.5];
      const start = state.calibration.dominant_direction === "forward" ? topMid : botMid;
      const end = state.calibration.dominant_direction === "forward" ? botMid : topMid;
      const a0 = [start[0] + (end[0] - start[0]) * 0.35, start[1] + (end[1] - start[1]) * 0.35];
      const a1 = [start[0] + (end[0] - start[0]) * 0.65, start[1] + (end[1] - start[1]) * 0.65];
      drawArrow(a0[0], a0[1], a1[0], a1[1], "rgba(251, 191, 36, 0.85)", 2.2);

      const cornerLabels = ["P1 TL", "P2 TR", "P3 BR", "P4 BL"];
      pts.forEach((p, idx) => {
        const isHot =
          (state.hoverTarget && state.hoverTarget.type === "cal" && state.hoverTarget.index === idx) ||
          (state.dragTarget && state.dragTarget.type === "cal" && state.dragTarget.index === idx);
        drawHandle(p[0], p[1], cornerLabels[idx], "#f59e0b", isHot);
      });
      ctx.restore();
    }

    // 2. Restricted zone polygon overlay
    if (dom.toggleZone.checked && state.alertsConfig.restricted_polygon.length >= 3) {
      const pts = state.alertsConfig.restricted_polygon.map(([x, y]) => videoToCanvas(x, y));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(244, 63, 94, 0.17)";
      ctx.fill();
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Label polygon centroid
      const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
      const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      ctx.font = "650 11px -apple-system, sans-serif";
      const lbl = "RESTRICTED ZONE";
      const tw = ctx.measureText(lbl).width;
      ctx.fillStyle = "rgba(136, 19, 55, 0.85)";
      ctx.fillRect(cx - tw / 2 - 5, cy - 9, tw + 10, 17);
      ctx.fillStyle = "#ffe4e6";
      ctx.fillText(lbl, cx - tw / 2, cy + 3);

      pts.forEach((p, idx) => {
        const isHot =
          (state.hoverTarget && state.hoverTarget.type === "zone" && state.hoverTarget.index === idx) ||
          (state.dragTarget && state.dragTarget.type === "zone" && state.dragTarget.index === idx);
        drawHandle(p[0], p[1], `Z${idx + 1}`, "#f43f5e", isHot);
      });
      ctx.restore();
    }

    // 3. Counting line overlay (distinct emerald green so it never blends with cyan car trails)
    if (dom.toggleLine.checked && state.countingLine) {
      const p1 = videoToCanvas(state.countingLine.p1[0], state.countingLine.p1[1]);
      const p2 = videoToCanvas(state.countingLine.p2[0], state.countingLine.p2[1]);
      const LINE_COLOR = "#10e691";
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = LINE_COLOR;
      ctx.lineWidth = 3.2;
      ctx.stroke();

      // Draw COUNT LINE badge + directional Side A / Side B tags along the line
      const mx = (p1[0] + p2[0]) * 0.5;
      const my = (p1[1] + p2[1]) * 0.5;
      const dx = p2[0] - p1[0];
      const dy = p2[1] - p1[1];
      const len = Math.hypot(dx, dy) || 1;
      // Normal pointing to Side B (positive signed distance: (-dy, dx))
      const nx = -dy / len;
      const ny = dx / len;

      // Clear "COUNT LINE" label positioned along the line at 66% (clear asphalt gap on sample clip)
      const lx = p1[0] + dx * 0.66;
      const ly = p1[1] + dy * 0.66;
      ctx.font = "700 11px -apple-system, sans-serif";
      const clText = "COUNT LINE";
      const clW = ctx.measureText(clText).width;
      const bx = lx - nx * 18 - clW / 2 - 7;
      const by = ly - ny * 18 - 10;
      ctx.fillStyle = "rgba(11, 15, 22, 0.92)";
      ctx.fillRect(bx, by, clW + 14, 19);
      ctx.strokeStyle = LINE_COLOR;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(bx, by, clW + 14, 19);
      ctx.fillStyle = LINE_COLOR;
      ctx.fillText(clText, bx + 7, by + 13);

      drawSideTag(mx - nx * 20, my - ny * 20, "Side A");
      drawSideTag(mx + nx * 20, my + ny * 20, "Side B");
      drawArrow(mx - nx * 10, my - ny * 10, mx + nx * 12, my + ny * 12, LINE_COLOR, 2);

      const hot0 = (state.hoverTarget && state.hoverTarget.type === "line" && state.hoverTarget.index === 0) ||
                   (state.dragTarget && state.dragTarget.type === "line" && state.dragTarget.index === 0);
      const hot1 = (state.hoverTarget && state.hoverTarget.type === "line" && state.hoverTarget.index === 1) ||
                   (state.dragTarget && state.dragTarget.type === "line" && state.dragTarget.index === 1);
      drawHandle(p1[0], p1[1], "Line A", LINE_COLOR, hot0);
      drawHandle(p2[0], p2[1], "Line B", LINE_COLOR, hot1);
      ctx.restore();
    }

    // 4. Draft drawing preview
    if (state.mode !== "drag" && state.draftPoints.length > 0) {
      const pts = state.draftPoints.map(([x, y]) => videoToCanvas(x, y));
      const color = state.mode === "line" ? "#10e691" : state.mode === "calibration" ? "#f59e0b" : "#f43f5e";
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      if (state.pointerVideoPos) {
        const cur = videoToCanvas(state.pointerVideoPos[0], state.pointerVideoPos[1]);
        ctx.lineTo(cur[0], cur[1]);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      pts.forEach((p, idx) => drawHandle(p[0], p[1], `${idx + 1}`, color, true));
      ctx.restore();
    }

    // 5. Vehicle tracks: trails + boxes + labels + IDs + estimated speeds
    const dets = frame ? frame.detections : [];
    dom.hudFrameInfo.textContent = `Frame ${fidx + 1} / ${state.frames.length}`;
    dom.hudActiveObjects.textContent = `${dets.length} tracked`;

    if (dom.toggleTrails.checked) {
      ctx.save();
      for (const det of dets) {
        const trail = state.trackTrails.get(det.track_id);
        if (!trail || trail.length < 2) continue;
        const recent = [];
        for (let i = trail.length - 1; i >= 0; i--) {
          if (trail[i].f <= fidx && trail[i].f >= fidx - 22) {
            recent.push(trail[i]);
          }
        }
        if (recent.length < 2) continue;
        recent.reverse();
        ctx.beginPath();
        const p0 = videoToCanvas(recent[0].x, recent[0].y);
        ctx.moveTo(p0[0], p0[1]);
        for (let i = 1; i < recent.length; i++) {
          const p = videoToCanvas(recent[i].x, recent[i].y);
          ctx.lineTo(p[0], p[1]);
        }
        ctx.strokeStyle = CLASS_COLORS[det.class_name] || "#38bdf8";
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.restore();
    }

    if (dom.toggleBoxes.checked) {
      for (const det of dets) {
        const [x1, y1, x2, y2] = det.bbox;
        const [cx1, cy1] = videoToCanvas(x1, y1);
        const [cx2, cy2] = videoToCanvas(x2, y2);
        const bw = cx2 - cx1;
        const bh = cy2 - cy1;

        const isSpotlight = spotlightActive && state.spotlightTrackId === det.track_id;
        const hasAlertNow = alertTracksNow.has(det.track_id);
        const baseColor = CLASS_COLORS[det.class_name] || "#38bdf8";
        const boxColor = isSpotlight ? "#fde047" : hasAlertNow ? "#ef4444" : baseColor;

        ctx.save();
        ctx.strokeStyle = boxColor;
        ctx.lineWidth = isSpotlight ? 3.5 : hasAlertNow ? 2.6 : 1.8;
        ctx.strokeRect(cx1, cy1, bw, bh);

        if (isSpotlight) {
          ctx.fillStyle = "rgba(253, 224, 71, 0.14)";
          ctx.fillRect(cx1, cy1, bw, bh);
        }

        // Centroid dot (used for line crossing)
        const [ccx, ccy] = videoToCanvas(det.centroid[0], det.centroid[1]);
        ctx.beginPath();
        ctx.arc(ccx, ccy, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = boxColor;
        ctx.fill();

        // Compact label pill: #ID class | ~speed km/h est. (omitted when uncalibrated)
        const spd = isCalibrated ? frameSpeeds[String(det.track_id)] : undefined;
        let label = `#${det.track_id} ${det.class_name}`;
        if (isCalibrated && typeof spd === "number") {
          label += ` · ~${Math.round(spd)} km/h est.`;
        }

        ctx.font = "600 10px ui-monospace, monospace";
        const tw = ctx.measureText(label).width;
        const lh = 15;
        const lx = cx1;
        const ly = Math.max(lh, cy1);

        ctx.fillStyle = isSpotlight
          ? "rgba(161, 98, 7, 0.95)"
          : hasAlertNow
          ? "rgba(153, 27, 27, 0.92)"
          : "rgba(11, 15, 22, 0.84)";
        ctx.fillRect(lx, ly - lh, tw + 7, lh);
        ctx.fillStyle = "#f8fafc";
        ctx.fillText(label, lx + 3.5, ly - 4);
        ctx.restore();
      }
    }
  }

  function drawSideTag(x, y, text) {
    ctx.save();
    ctx.font = "650 10px -apple-system, sans-serif";
    const tw = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(11, 15, 22, 0.85)";
    ctx.fillRect(x - tw / 2 - 4, y - 8, tw + 8, 15);
    ctx.fillStyle = "#6ee7b7";
    ctx.fillText(text, x - tw / 2, y + 3);
    ctx.restore();
  }

  function drawArrow(x1, y1, x2, y2, color, width) {
    const head = 8;
    const angle = Math.atan2(y2 - y1, x2 - x1);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // ---- Interactive Handle Hit-Testing & Drawing ----
  function hitTestHandles(cx, cy) {
    const HIT_R = 14;
    const candidates = [];

    if (dom.toggleLine.checked && state.countingLine) {
      const p1 = videoToCanvas(state.countingLine.p1[0], state.countingLine.p1[1]);
      const p2 = videoToCanvas(state.countingLine.p2[0], state.countingLine.p2[1]);
      candidates.push({ type: "line", index: 0, dist: Math.hypot(cx - p1[0], cy - p1[1]) });
      candidates.push({ type: "line", index: 1, dist: Math.hypot(cx - p2[0], cy - p2[1]) });
    }
    if (dom.toggleCal.checked && state.calibration.enabled && state.calibration.points.length === 4) {
      state.calibration.points.forEach(([x, y], idx) => {
        const p = videoToCanvas(x, y);
        candidates.push({ type: "cal", index: idx, dist: Math.hypot(cx - p[0], cy - p[1]) });
      });
    }
    if (dom.toggleZone.checked && state.alertsConfig.restricted_polygon.length >= 3) {
      state.alertsConfig.restricted_polygon.forEach(([x, y], idx) => {
        const p = videoToCanvas(x, y);
        candidates.push({ type: "zone", index: idx, dist: Math.hypot(cx - p[0], cy - p[1]) });
      });
    }

    candidates.sort((a, b) => a.dist - b.dist);
    return candidates.length && candidates[0].dist <= HIT_R ? candidates[0] : null;
  }

  function setMode(newMode) {
    state.mode = newMode;
    state.draftPoints = [];
    state.dragTarget = null;
    dom.modeButtons.forEach((b) => b.classList.toggle("active", b.dataset.mode === newMode));
    dom.canvas.classList.toggle("drawing", newMode !== "drag");
    dom.btnFinishZone.hidden = newMode !== "zone";
    dom.btnCancelDraw.hidden = newMode === "drag";

    if (newMode === "line") {
      dom.video.pause();
      updatePlayButton();
      dom.drawHint.textContent = "Counting Line: click Point A, then click Point B on the video frame.";
      dom.drawHint.hidden = false;
    } else if (newMode === "calibration") {
      dom.video.pause();
      updatePlayButton();
      dom.drawHint.textContent =
        "Perspective Calibration: click 4 ground-plane road corners clockwise — 1: Top-Left, 2: Top-Right, 3: Bottom-Right, 4: Bottom-Left.";
      dom.drawHint.hidden = false;
    } else if (newMode === "zone") {
      dom.video.pause();
      updatePlayButton();
      dom.drawHint.textContent =
        "Restricted Zone: click at least 3 corners on the video, then click 'Finish Zone' (or double-click).";
      dom.drawHint.hidden = false;
    } else {
      dom.drawHint.hidden = true;
    }
    renderOverlay(currentFrameIndex());
  }

  function finishZoneDraft() {
    if (state.draftPoints.length < 3) {
      showError("Click at least 3 points to create a restricted zone polygon.");
      return;
    }
    state.alertsConfig.restricted_polygon = state.draftPoints.map((p) => [...p]);
    state.alertsConfig.enable_restricted_zone = true;
    dom.ruleRestrictedZone.checked = true;
    setMode("drag");
    scheduleAnalyze(true);
  }

  dom.canvas.addEventListener("pointerdown", (ev) => {
    const [cx, cy] = getEventCanvasPos(ev);
    const vpt = canvasToVideo(cx, cy);

    if (state.mode === "drag") {
      const hit = hitTestHandles(cx, cy);
      if (hit) {
        state.dragTarget = { type: hit.type, index: hit.index };
        dom.canvas.classList.add("dragging");
        dom.canvas.setPointerCapture(ev.pointerId);
      }
      return;
    }

    if (state.mode === "line") {
      state.draftPoints.push(vpt);
      if (state.draftPoints.length === 2) {
        state.countingLine = { p1: state.draftPoints[0], p2: state.draftPoints[1] };
        setMode("drag");
        scheduleAnalyze(true);
      } else {
        dom.drawHint.textContent = "Counting Line: now click Point B to complete the line.";
        renderOverlay(currentFrameIndex());
      }
      return;
    }

    if (state.mode === "calibration") {
      state.draftPoints.push(vpt);
      const remaining = 4 - state.draftPoints.length;
      if (remaining === 0) {
        state.calibration.points = state.draftPoints.map((p) => [...p]);
        state.calibration.enabled = true;
        state.calibration.width_m = parseFloat(dom.inputCalWidth.value) || 7.3;
        state.calibration.length_m = parseFloat(dom.inputCalLength.value) || 60.0;
        state.calibration.dominant_direction = dom.selectDominantDir.value;
        setMode("drag");
        scheduleAnalyze(true);
      } else {
        const names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"];
        dom.drawHint.textContent = `Perspective Calibration: ${state.draftPoints.length}/4 set. Click ${names[state.draftPoints.length]}.`;
        renderOverlay(currentFrameIndex());
      }
      return;
    }

    if (state.mode === "zone") {
      state.draftPoints.push(vpt);
      dom.drawHint.textContent = `Restricted Zone: ${state.draftPoints.length} point${state.draftPoints.length === 1 ? "" : "s"} placed. Click more points or 'Finish Zone'.`;
      renderOverlay(currentFrameIndex());
    }
  });

  dom.canvas.addEventListener("dblclick", () => {
    if (state.mode === "zone" && state.draftPoints.length >= 3) {
      finishZoneDraft();
    }
  });

  dom.canvas.addEventListener("pointermove", (ev) => {
    const [cx, cy] = getEventCanvasPos(ev);
    const vpt = canvasToVideo(cx, cy);
    state.pointerVideoPos = vpt;

    if (state.dragTarget) {
      const { type, index } = state.dragTarget;
      if (type === "line") {
        if (index === 0) state.countingLine.p1 = vpt;
        else state.countingLine.p2 = vpt;
      } else if (type === "cal") {
        state.calibration.points[index] = vpt;
      } else if (type === "zone") {
        state.alertsConfig.restricted_polygon[index] = vpt;
      }
      renderOverlay(currentFrameIndex());
      scheduleAnalyze(false);
      return;
    }

    if (state.mode === "drag") {
      const hit = hitTestHandles(cx, cy);
      const changed =
        (hit && !state.hoverTarget) ||
        (!hit && state.hoverTarget) ||
        (hit && state.hoverTarget && (hit.type !== state.hoverTarget.type || hit.index !== state.hoverTarget.index));
      state.hoverTarget = hit;
      dom.canvas.style.cursor = hit ? "grab" : "default";
      if (changed) renderOverlay(currentFrameIndex());
    } else if (state.draftPoints.length > 0) {
      renderOverlay(currentFrameIndex());
    }
  });

  dom.canvas.addEventListener("pointerup", (ev) => {
    if (state.dragTarget) {
      state.dragTarget = null;
      dom.canvas.classList.remove("dragging");
      try {
        dom.canvas.releasePointerCapture(ev.pointerId);
      } catch (_) {}
      scheduleAnalyze(true);
    }
  });

  // ---- Playback Loop & Transport ----
  function updatePlayButton() {
    dom.btnPlayPause.textContent = dom.video.paused ? "Play" : "Pause";
  }

  function syncScrubberAndTime() {
    const dur = dom.video.duration || state.video.duration_s || 0;
    const cur = dom.video.currentTime || 0;
    if (dur > 0) {
      dom.scrubber.max = dur.toFixed(3);
      dom.scrubber.value = cur.toFixed(3);
    }
    dom.timeReadout.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  }

  function animationTick() {
    const fidx = currentFrameIndex();
    syncScrubberAndTime();
    if (fidx !== state.lastRenderedFrameIdx || !dom.video.paused || performance.now() < state.spotlightUntilMs) {
      state.lastRenderedFrameIdx = fidx;
      renderOverlay(fidx);
      renderCountsPanel(fidx);
      renderCalibrationPanel(fidx);
    }
    requestAnimationFrame(animationTick);
  }

  function seekToFrame(frameIdx) {
    const fps = state.video.fps || 25;
    const clamped = clamp(frameIdx, 0, Math.max(0, state.frames.length - 1));
    dom.video.currentTime = clamped / fps;
    state.lastRenderedFrameIdx = -1;
    renderOverlay(clamped);
    renderCountsPanel(clamped);
    renderCalibrationPanel(clamped);
  }

  // ---- Event Listeners ----
  dom.btnPlayPause.addEventListener("click", () => {
    if (dom.video.paused) dom.video.play();
    else dom.video.pause();
    updatePlayButton();
  });

  dom.video.addEventListener("play", updatePlayButton);
  dom.video.addEventListener("pause", updatePlayButton);
  dom.video.addEventListener("seeked", () => {
    const fidx = currentFrameIndex();
    state.lastRenderedFrameIdx = fidx;
    syncScrubberAndTime();
    renderOverlay(fidx);
    renderAllPanels();
  });

  dom.btnFrameFirst.addEventListener("click", () => {
    dom.video.pause();
    seekToFrame(0);
  });

  dom.btnStepBack.addEventListener("click", () => {
    dom.video.pause();
    seekToFrame(currentFrameIndex() - 1);
  });

  dom.btnStepFwd.addEventListener("click", () => {
    dom.video.pause();
    seekToFrame(currentFrameIndex() + 1);
  });

  dom.selectRate.addEventListener("change", () => {
    dom.video.playbackRate = parseFloat(dom.selectRate.value) || 1.0;
  });

  dom.scrubber.addEventListener("input", () => {
    dom.video.currentTime = parseFloat(dom.scrubber.value) || 0;
    const fidx = currentFrameIndex();
    renderOverlay(fidx);
    renderCountsPanel(fidx);
    renderCalibrationPanel(fidx);
  });

  dom.modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  dom.btnFinishZone.addEventListener("click", finishZoneDraft);
  dom.btnCancelDraw.addEventListener("click", () => setMode("drag"));

  for (const toggle of [dom.toggleBoxes, dom.toggleTrails, dom.toggleLine, dom.toggleCal, dom.toggleZone]) {
    toggle.addEventListener("change", () => renderOverlay(currentFrameIndex()));
  }

  dom.btnResetDefaults.addEventListener("click", () => {
    if (!state.defaults) return;
    state.countingLine = structuredClone(state.defaults.counting_line);
    state.calibration = structuredClone(state.defaults.calibration);
    state.alertsConfig = structuredClone(state.defaults.alerts);
    syncControlsFromState();
    setMode("drag");
    scheduleAnalyze(true);
  });

  // Calibration controls
  dom.btnApplyCal.addEventListener("click", () => {
    const w = parseFloat(dom.inputCalWidth.value);
    const l = parseFloat(dom.inputCalLength.value);
    if (!(w > 0) || !(l > 0)) {
      showError("Calibration width and length must be positive numbers.");
      return;
    }
    if (!state.calibration.points || state.calibration.points.length !== 4) {
      showError("Pick 4 ground-plane corner points on the video first.");
      setMode("calibration");
      return;
    }
    state.calibration.enabled = true;
    state.calibration.width_m = w;
    state.calibration.length_m = l;
    state.calibration.dominant_direction = dom.selectDominantDir.value;
    state.calibration.corridor_only = dom.selectCorridorScope.value !== "full";
    scheduleAnalyze(true);
  });

  dom.selectDominantDir.addEventListener("change", () => {
    state.calibration.dominant_direction = dom.selectDominantDir.value;
    if (state.calibration.enabled) scheduleAnalyze(true);
  });

  dom.selectCorridorScope.addEventListener("change", () => {
    state.calibration.corridor_only = dom.selectCorridorScope.value !== "full";
    if (state.calibration.enabled) scheduleAnalyze(true);
  });

  dom.btnRedrawCal.addEventListener("click", () => setMode("calibration"));

  dom.btnClearCal.addEventListener("click", () => {
    state.calibration.enabled = false;
    state.calibration.points = [];
    scheduleAnalyze(true);
  });

  // Alert rule controls
  function readAlertControlsAndAnalyze() {
    const sl = parseFloat(dom.inputSpeedLimit.value);
    const ex = parseFloat(dom.inputExcessiveSpeed.value);
    if (sl > 0) state.alertsConfig.speed_limit_kmh = sl;
    if (ex > 0) state.alertsConfig.excessive_speed_kmh = ex;
    state.alertsConfig.enable_speed_limit = dom.ruleSpeedLimit.checked;
    state.alertsConfig.enable_excessive_speed = dom.ruleExcessiveSpeed.checked;
    state.alertsConfig.enable_wrong_way = dom.ruleWrongWay.checked;
    state.alertsConfig.enable_restricted_zone = dom.ruleRestrictedZone.checked;
    scheduleAnalyze(false);
  }

  for (const el of [
    dom.inputSpeedLimit,
    dom.inputExcessiveSpeed,
    dom.ruleSpeedLimit,
    dom.ruleExcessiveSpeed,
    dom.ruleWrongWay,
    dom.ruleRestrictedZone,
  ]) {
    el.addEventListener("change", readAlertControlsAndAnalyze);
  }

  dom.btnRedrawZone.addEventListener("click", () => setMode("zone"));
  dom.btnClearZone.addEventListener("click", () => {
    state.alertsConfig.restricted_polygon = [];
    scheduleAnalyze(true);
  });

  dom.filterButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.alertFilter = btn.dataset.filter;
      dom.filterButtons.forEach((b) => b.classList.toggle("active", b === btn));
      renderAlertsPanel(currentFrameIndex());
    });
  });

  // Click alert -> seek video directly to that exact moment and spotlight the track
  dom.alertList.addEventListener("click", (ev) => {
    const item = ev.target.closest(".alert-item");
    if (!item) return;
    const fidx = parseInt(item.dataset.frame, 10);
    const tid = parseInt(item.dataset.trackId, 10);
    state.selectedAlertId = item.dataset.alertId;
    state.spotlightTrackId = tid;
    state.spotlightUntilMs = performance.now() + 4500;
    dom.video.pause();
    updatePlayButton();
    seekToFrame(fidx);
    renderAlertsPanel(fidx);
  });

  // Export annotated MP4 with current UI configuration
  dom.btnExportMp4.addEventListener("click", async () => {
    const origText = dom.btnExportMp4.textContent;
    dom.btnExportMp4.disabled = true;
    dom.btnExportMp4.textContent = "Rendering MP4…";
    hideError();
    try {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          counting_line: state.countingLine,
          calibration: state.calibration,
          alerts: state.alertsConfig,
        }),
      });
      if (!resp.ok) {
        let msg = `Export failed (HTTP ${resp.status})`;
        try {
          const errBody = await resp.json();
          if (errBody.detail) msg = errBody.detail;
        } catch (_) {}
        showError(msg);
        return;
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "roadvision_annotated.mp4";
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (err) {
      showError(`Export failed: ${err.message}`);
    } finally {
      dom.btnExportMp4.disabled = false;
      dom.btnExportMp4.textContent = origText;
    }
  });

  // Live YOLOv8 re-run & Video upload
  dom.btnRerunYolo.addEventListener("click", async () => {
    const conf = clamp(parseFloat(dom.inputConf.value) || 0.25, 0.1, 0.85);
    dom.btnRerunYolo.disabled = true;
    try {
      const resp = await fetch("/api/detect/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conf_threshold: conf }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.detail || "Failed to start live YOLOv8 detection.");
        dom.btnRerunYolo.disabled = false;
        return;
      }
      startJobPolling("Running live local YOLOv8 + ByteTrack…");
    } catch (err) {
      showError(err.message);
      dom.btnRerunYolo.disabled = false;
    }
  });

  dom.inputVideoUpload.addEventListener("change", async () => {
    const file = dom.inputVideoUpload.files && dom.inputVideoUpload.files[0];
    if (!file) return;
    const conf = clamp(parseFloat(dom.inputConf.value) || 0.25, 0.1, 0.85);
    const form = new FormData();
    form.append("file", file);
    dom.btnRerunYolo.disabled = true;
    try {
      const resp = await fetch(`/api/video/upload?conf_threshold=${encodeURIComponent(conf)}`, {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.detail || "Video upload failed.");
        dom.btnRerunYolo.disabled = false;
        return;
      }
      startJobPolling(`Running local YOLOv8 + ByteTrack on ${file.name}…`);
    } catch (err) {
      showError(err.message);
      dom.btnRerunYolo.disabled = false;
    } finally {
      dom.inputVideoUpload.value = "";
    }
  });

  dom.btnResetSample.addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/video/reset", { method: "POST" });
      if (!resp.ok) {
        const d = await resp.json();
        showError(d.detail || "Could not restore sample clip.");
        return;
      }
      await loadInitialState(true);
    } catch (err) {
      showError(err.message);
    }
  });

  function startJobPolling(label) {
    dom.jobBanner.hidden = false;
    dom.jobStatusText.textContent = label;
    dom.jobPercent.textContent = "0%";
    dom.jobProgressBar.style.width = "0%";
    if (state.pollTimer) clearInterval(state.pollTimer);

    state.pollTimer = setInterval(async () => {
      try {
        const resp = await fetch("/api/detect/status");
        const data = await resp.json();
        const job = data.job;
        const pct = job.percent || 0;
        dom.jobPercent.textContent = `${pct.toFixed(0)}% (${job.current_frame}/${job.total_frames})`;
        dom.jobProgressBar.style.width = `${pct}%`;

        if (!job.running) {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          dom.btnRerunYolo.disabled = false;
          if (job.error) {
            dom.jobBanner.hidden = true;
            showError(`YOLOv8 detection failed: ${job.error}`);
          } else {
            dom.jobStatusText.textContent = "Live YOLOv8 + ByteTrack complete. Refreshing tracks…";
            await loadInitialState(true);
            setTimeout(() => {
              dom.jobBanner.hidden = true;
            }, 900);
          }
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        dom.jobBanner.hidden = true;
        dom.btnRerunYolo.disabled = false;
        showError(err.message);
      }
    }, 500);
  }

  dom.btnDismissError.addEventListener("click", hideError);
  window.addEventListener("resize", () => renderOverlay(currentFrameIndex()));

  // ---- Initial Bootstrap ----
  async function loadInitialState(reloadVideo = false) {
    try {
      const resp = await fetch("/api/state");
      if (!resp.ok) {
        throw new Error(`Backend returned HTTP ${resp.status}`);
      }
      const data = await resp.json();
      state.video = data.video;
      state.classes = data.classes;
      state.pipeline = data.pipeline;
      state.defaults = data.defaults;
      state.frames = data.frames;
      state.analysis = data.initial_analysis;

      state.countingLine = structuredClone(data.defaults.counting_line);
      state.calibration = structuredClone(data.defaults.calibration);
      state.alertsConfig = structuredClone(data.defaults.alerts);

      buildTrailsIndex();
      renderPipelineStatus();
      syncControlsFromState();

      // Match video aspect ratio cleanly
      dom.stage.style.aspectRatio = `${state.video.width} / ${state.video.height}`;
      dom.pillCompute.textContent = `Analytics: Live (${state.analysis.compute_ms} ms)`;

      if (reloadVideo || !dom.video.getAttribute("src")) {
        dom.video.src = `/api/video?v=${Date.now()}`;
        dom.video.load();
      }

      renderAllPanels();
      renderOverlay(0);
    } catch (err) {
      showError(`Failed to initialize application: ${err.message}`);
    }
  }

  dom.video.addEventListener("loadeddata", () => {
    syncScrubberAndTime();
    renderOverlay(currentFrameIndex());
  });

  loadInitialState(true).then(() => {
    requestAnimationFrame(animationTick);
  });
})();
