/* RoadVision Client-Side Canvas & Interaction Controller
 * Uses docs/analytics.js (verified identical to Python).
 * Polish:
 * - Dragging counting line endpoints shows live total & split count in place.
 * - Hovering any alert highlights its vehicle track directly on the video canvas.
 * - COUNT LINE chip renders on the top z-layer with collision avoidance against vehicle labels.
 * - On mobile (< 640px), crowded per-vehicle ID labels auto-hide for video legibility.
 */
(() => {
  "use strict";

  const Analytics = window.RoadVisionAnalytics;

  const ACCENT_LINE = "#e5a03b";
  const ACCENT_BRIGHT = "#f2b85c";
  const ZONE_RED = "#d9535f";
  const WARN_AMBER = "#d89a38";
  const TRAIL_COLOR = "rgba(122, 174, 201, 0.52)";

  const CLASS_COLORS = {
    car: "#7aaec9",
    truck: "#c9986b",
    bus: "#6fb3a8",
    motorcycle: "#7ab896",
    person: "#a3b86c",
  };

  const RULE_SHORT = {
    speed_limit: "Speed",
    excessive_speed: "Excessive",
    wrong_way: "Wrong-way",
    restricted_zone: "Zone entry",
  };

  const dom = {
    video: document.getElementById("video-player"),
    canvas: document.getElementById("overlay-canvas"),
    stage: document.getElementById("video-stage"),
    scrubber: document.getElementById("video-scrubber"),
    timelineMarkers: document.getElementById("timeline-markers"),
    timeReadout: document.getElementById("time-readout"),

    errorBanner: document.getElementById("error-banner"),
    errorBannerText: document.getElementById("error-banner-text"),

    toggleBoxes: document.getElementById("toggle-boxes"),
    toggleIds: document.getElementById("toggle-ids"),
    toggleTrails: document.getElementById("toggle-trails"),
    toggleLine: document.getElementById("toggle-line"),
    toggleZone: document.getElementById("toggle-zone"),
    btnResetLine: document.getElementById("btn-reset-line"),

    btnPlayPause: document.getElementById("btn-play-pause"),
    btnStepBack: document.getElementById("btn-step-back"),
    btnStepFwd: document.getElementById("btn-step-fwd"),
    selectRate: document.getElementById("select-rate"),

    kpiTotalClip: document.getElementById("kpi-total-clip"),
    kpiTotalLiveLabel: document.getElementById("kpi-total-live-label"),
    kpiAbLive: document.getElementById("kpi-ab-live"),
    kpiAbClip: document.getElementById("kpi-ab-clip"),
    kpiBaLive: document.getElementById("kpi-ba-live"),
    kpiBaClip: document.getElementById("kpi-ba-clip"),
    classTableBody: document.getElementById("class-table-body"),

    speedActiveMedian: document.getElementById("speed-active-median"),
    speedActivePeak: document.getElementById("speed-active-peak"),
    speedClipMedian: document.getElementById("speed-clip-median"),
    speedClipPeak: document.getElementById("speed-clip-peak"),
    calWidth: document.getElementById("cal-width"),
    calLength: document.getElementById("cal-length"),
    calDirection: document.getElementById("cal-direction"),
    trackInspector: document.getElementById("track-inspector"),

    alertsProgressCount: document.getElementById("alerts-progress-count"),
    ruleTabs: Array.from(document.querySelectorAll(".rule-tab")),
    inputSpeedLimit: document.getElementById("input-speed-limit"),
    inputExcessiveSpeed: document.getElementById("input-excessive-speed"),
    inputMinDuration: document.getElementById("input-min-duration"),
    btnResetAlerts: document.getElementById("btn-reset-alerts"),
    alertList: document.getElementById("alert-list"),
  };

  const ctx = dom.canvas.getContext("2d");

  const state = {
    scene: null,
    trails: new Map(),
    clipSpeedSummary: { median: null, peak: null },

    countingLine: { p1: [15, 265], p2: [945, 452] },
    defaultLine: { p1: [15, 265], p2: [945, 452] },
    alertConfig: {
      speed_limit_kmh: 55,
      excessive_speed_kmh: 70,
      min_speed_frames: 8,
      min_zone_frames: 3,
      wrong_way_alignment_threshold: -0.55,
      restricted_polygon: [],
      enable_speed_limit: true,
      enable_excessive_speed: true,
      enable_wrong_way: true,
      enable_restricted_zone: true,
    },

    counts: null,
    alertsResult: null,
    alertFilter: "all",
    selectedAlertId: null,
    inspectedTrackId: null,
    hoveredAlertTrackId: null,
    spotlightTrackId: null,
    spotlightUntilMs: 0,

    userToggledIds: false,
    dragIndex: null,
    hoverIndex: null,
    lastRenderedFrame: -1,
    dirtyOverlay: true,
  };

  function showError(msg) {
    dom.errorBannerText.textContent = msg;
    dom.errorBanner.hidden = false;
  }

  function formatTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function isCompactMobile() {
    return window.innerWidth <= 640;
  }

  function syncMobileIdsToggle() {
    if (!state.userToggledIds) {
      dom.toggleIds.checked = !isCompactMobile();
    }
  }

  function currentFrameIdx() {
    if (!state.scene || !state.scene.frames.length) return 0;
    const fps = state.scene.video.fps || 25;
    const idx = Math.round((dom.video.currentTime || 0) * fps);
    return clamp(idx, 0, state.scene.frames.length - 1);
  }

  function getVideoRect() {
    const cw = dom.canvas.clientWidth || 1;
    const ch = dom.canvas.clientHeight || 1;
    const vw = state.scene ? state.scene.video.width : 1280;
    const vh = state.scene ? state.scene.video.height : 720;
    const scale = Math.min(cw / vw, ch / vh);
    const rw = vw * scale;
    const rh = vh * scale;
    return { ox: (cw - rw) * 0.5, oy: (ch - rh) * 0.5, rw, rh, scale, cw, ch };
  }

  function videoToCanvas(vx, vy) {
    const r = getVideoRect();
    return [r.ox + vx * r.scale, r.oy + vy * r.scale];
  }

  function canvasToVideo(cx, cy) {
    const r = getVideoRect();
    const vw = state.scene ? state.scene.video.width : 1280;
    const vh = state.scene ? state.scene.video.height : 720;
    const vx = clamp((cx - r.ox) / r.scale, 0, vw);
    const vy = clamp((cy - r.oy) / r.scale, 0, vh);
    return [Math.round(vx * 10) / 10, Math.round(vy * 10) / 10];
  }

  function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const cw = dom.canvas.clientWidth;
    const ch = dom.canvas.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    const tw = Math.round(cw * dpr);
    const th = Math.round(ch * dpr);
    if (dom.canvas.width !== tw || dom.canvas.height !== th) {
      dom.canvas.width = tw;
      dom.canvas.height = th;
      state.dirtyOverlay = true;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function isLineMoved() {
    return (
      Math.hypot(
        state.countingLine.p1[0] - state.defaultLine.p1[0],
        state.countingLine.p1[1] - state.defaultLine.p1[1]
      ) >= 0.5 ||
      Math.hypot(
        state.countingLine.p2[0] - state.defaultLine.p2[0],
        state.countingLine.p2[1] - state.defaultLine.p2[1]
      ) >= 0.5
    );
  }

  // ---- Live Client-Side Analytics (exact Python parity) ----
  function recomputeCounts() {
    if (!state.scene) return;
    state.counts = Analytics.countLineCrossings(
      state.scene.tracks,
      state.countingLine,
      state.scene.classes
    );
    dom.btnResetLine.hidden = !isLineMoved();
    renderCountsUI(currentFrameIdx());
    state.dirtyOverlay = true;
  }

  function recomputeAlerts() {
    if (!state.scene) return;
    state.alertsResult = Analytics.evaluateAlerts(
      state.scene.tracks,
      state.scene.kinematics,
      state.alertConfig
    );
    renderTimelineMarkers();
    renderAlertsUI(currentFrameIdx());
    state.dirtyOverlay = true;
  }

  // ---- Sidebar Rendering ----
  function renderCountsUI(fidx) {
    if (!state.counts || !state.scene) return;
    const { totals, events } = state.counts;

    let liveAB = 0;
    let liveBA = 0;
    const liveByClass = {};
    for (const c of state.scene.classes) {
      liveByClass[c] = { "A->B": 0, "B->A": 0, total: 0 };
    }

    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      if (ev.frame_idx <= fidx) {
        if (ev.direction === "A->B") liveAB++;
        else liveBA++;
        liveByClass[ev.class_name][ev.direction]++;
        liveByClass[ev.class_name].total++;
      }
    }

    dom.kpiTotalClip.textContent = String(totals.total);
    dom.kpiTotalLiveLabel.textContent = `${liveAB + liveBA} so far`;
    dom.kpiAbLive.textContent = String(liveAB);
    dom.kpiAbClip.textContent = String(totals["A->B"]);
    dom.kpiBaLive.textContent = String(liveBA);
    dom.kpiBaClip.textContent = String(totals["B->A"]);

    dom.classTableBody.innerHTML = state.scene.classes
      .map((cls) => {
        const live = liveByClass[cls];
        const clip = totals.by_class[cls] || { "A->B": 0, "B->A": 0, total: 0 };
        const zeroCls = clip.total === 0 ? "is-zero" : "";
        return `
          <tr class="${zeroCls}">
            <td>${cls}</td>
            <td class="num">${live["A->B"]}</td>
            <td class="num">${live["B->A"]}</td>
            <td class="num">${clip.total}</td>
          </tr>`;
      })
      .join("");
  }

  function renderSpeedUI(fidx) {
    if (!state.scene) return;
    const fMap = state.scene.frameSpeeds.get(fidx);
    if (fMap && fMap.size > 0) {
      const vals = Array.from(fMap.values()).sort((a, b) => a - b);
      const med = vals[Math.floor(vals.length / 2)];
      const peak = vals[vals.length - 1];
      dom.speedActiveMedian.textContent = `${med.toFixed(1)} km/h`;
      dom.speedActivePeak.textContent = `${peak.toFixed(1)} km/h`;
    } else {
      dom.speedActiveMedian.textContent = "—";
      dom.speedActivePeak.textContent = "—";
    }

    if (state.clipSpeedSummary.median !== null) {
      dom.speedClipMedian.textContent = `${state.clipSpeedSummary.median.toFixed(1)} km/h`;
      dom.speedClipPeak.textContent = `${state.clipSpeedSummary.peak.toFixed(1)} km/h`;
    }

    const activeTid = state.hoveredAlertTrackId !== null ? state.hoveredAlertTrackId : state.inspectedTrackId;
    if (activeTid !== null) {
      const k = state.scene.kinematics.get(activeTid);
      const obs = state.scene.tracks.get(activeTid);
      if (k && obs && obs.length) {
        const cls = obs[0].class_name;
        const medTxt = k.median_speed_kmh !== null ? `${k.median_speed_kmh.toFixed(1)} km/h` : "unavailable";
        const maxTxt = k.max_speed_kmh !== null ? `${k.max_speed_kmh.toFixed(1)} km/h` : "unavailable";
        dom.trackInspector.innerHTML = `<strong>Track #${activeTid}</strong> (${cls}) &middot; median ${medTxt} &middot; max ${maxTxt}`;
        dom.trackInspector.hidden = false;
      }
    } else {
      dom.trackInspector.hidden = true;
    }
  }

  function renderTimelineMarkers() {
    if (!state.alertsResult || !state.scene) return;
    const dur = Math.max(state.scene.video.duration_s || 1, 0.1);
    dom.timelineMarkers.innerHTML = state.alertsResult.alerts
      .map((a) => {
        const pct = clamp((a.timestamp / dur) * 100, 0, 100);
        return `<span class="timeline-marker ${a.rule}" style="left:${pct.toFixed(2)}%"></span>`;
      })
      .join("");
  }

  function renderAlertsUI(fidx) {
    if (!state.alertsResult) return;
    const { alerts, summary } = state.alertsResult;

    let triggered = 0;
    for (let i = 0; i < alerts.length; i++) {
      if (alerts[i].frame_idx <= fidx) triggered++;
    }
    dom.alertsProgressCount.textContent = `${triggered} / ${summary.total}`;

    document.getElementById("rcount-all").textContent = String(summary.total);
    for (const r of ["speed_limit", "excessive_speed", "wrong_way", "restricted_zone"]) {
      const el = document.getElementById(`rcount-${r}`);
      if (el) el.textContent = String(summary.by_rule[r] || 0);
    }

    const filtered = state.alertFilter === "all"
      ? alerts
      : alerts.filter((a) => a.rule === state.alertFilter);

    if (!filtered.length) {
      dom.alertList.innerHTML = `<div class="empty-state">No alerts match the current thresholds.</div>`;
      return;
    }

    dom.alertList.innerHTML = filtered
      .map((a) => {
        const valTxt = a.speed_kmh !== null ? `${a.speed_kmh.toFixed(1)} km/h` : "N/A";
        const clsState = a.frame_idx <= fidx ? "triggered" : "upcoming";
        const sel = a.id === state.selectedAlertId ? "selected" : "";
        const shortRule = RULE_SHORT[a.rule] || a.rule_label;
        return `
          <button type="button" class="alert-item ${clsState} ${sel}" data-alert-id="${a.id}" data-frame="${a.frame_idx}" data-track="${a.track_id}" title="${a.rule_label}: ${a.detail}">
            <span class="alert-left">
              <span class="state-dot ${a.rule}" aria-hidden="true"></span>
              <span class="alert-title">${shortRule}</span>
              <span class="alert-track tabular">#${a.track_id} ${a.class_name}</span>
            </span>
            <span class="alert-right tabular">
              <span class="alert-val">${valTxt}</span>
              <span class="alert-time">${formatTime(a.timestamp)}</span>
            </span>
          </button>`;
      })
      .join("");
  }

  // ---- Canvas Overlays ----
  function drawRoundedRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function drawArrow(x1, y1, x2, y2, color, width) {
    const head = 7;
    const ang = Math.atan2(y2 - y1, x2 - x1);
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
    ctx.lineTo(x2 - head * Math.cos(ang - Math.PI / 6), y2 - head * Math.sin(ang - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(ang + Math.PI / 6), y2 - head * Math.sin(ang + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function rectOverlapArea(a, b) {
    const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
    const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    return ix * iy;
  }

  function renderCanvas(fidx) {
    resizeCanvas();
    const rect = getVideoRect();
    ctx.clearRect(0, 0, rect.cw, rect.ch);
    if (!state.scene) return;

    const frame = state.scene.frames[fidx];
    const dets = frame ? frame.detections : [];
    const curSpeeds = state.scene.frameSpeeds.get(fidx);
    const alerts = state.alertsResult ? state.alertsResult.alerts : [];
    const crossingEvents = state.counts ? state.counts.events : [];
    const compactCanvas = rect.rw < 520;

    const warnTracks = new Set();
    const dangerTracks = new Set();
    for (let i = 0; i < alerts.length; i++) {
      const a = alerts[i];
      const windowFrames =
        a.rule === "restricted_zone"
          ? fidx >= a.frame_idx && fidx <= a.frame_idx + 95
          : Math.abs(a.frame_idx - fidx) <= 18;
      if (!windowFrames) continue;
      if (a.rule === "speed_limit") warnTracks.add(a.track_id);
      else dangerTracks.add(a.track_id);
    }

    const spotlightActive = state.spotlightTrackId !== null && performance.now() < state.spotlightUntilMs;
    const highlightedTid =
      state.hoveredAlertTrackId !== null
        ? state.hoveredAlertTrackId
        : spotlightActive
        ? state.spotlightTrackId
        : state.inspectedTrackId;

    // Track drawn label rectangles so the COUNT LINE chip avoids colliding with any vehicle speed label
    const drawnLabelRects = [];

    // 1. Subtle calibrated ground-plane outline
    const cal = state.scene.defaults.calibration;
    if (cal && cal.enabled && cal.points && cal.points.length === 4) {
      const pts = cal.points.map(([x, y]) => videoToCanvas(x, y));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
      ctx.lineWidth = 1;
      ctx.setLineDash([5, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // 2. Restricted-zone polygon (semantic muted red)
    const zonePts = state.alertConfig.restricted_polygon || [];
    if (dom.toggleZone.checked && zonePts.length >= 3) {
      const pts = zonePts.map(([x, y]) => videoToCanvas(x, y));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(217, 83, 95, 0.16)";
      ctx.fill();
      ctx.strokeStyle = "rgba(217, 83, 95, 0.85)";
      ctx.lineWidth = 1.75;
      ctx.stroke();

      if (!compactCanvas) {
        const zcx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
        const zcy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
        ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const zLbl = "RESTRICTED ZONE";
        const zw = ctx.measureText(zLbl).width;
        const zr = { x: zcx - zw / 2 - 7, y: zcy - 10, w: zw + 14, h: 19 };
        drawRoundedRect(zr.x, zr.y, zr.w, zr.h, 4);
        ctx.fillStyle = "rgba(17, 21, 28, 0.88)";
        ctx.fill();
        ctx.strokeStyle = "rgba(217, 83, 95, 0.55)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = "#f2a5ad";
        ctx.fillText(zLbl, zcx - zw / 2, zcy + 3);
        drawnLabelRects.push(zr);
      }
      ctx.restore();
    }

    // 3. 22-frame Trails (muted cyan)
    if (dom.toggleTrails.checked) {
      ctx.save();
      ctx.strokeStyle = TRAIL_COLOR;
      ctx.lineWidth = compactCanvas ? 1.4 : 1.75;
      for (let i = 0; i < dets.length; i++) {
        const trail = state.trails.get(dets[i].track_id);
        if (!trail || trail.length < 2) continue;
        let started = false;
        ctx.beginPath();
        for (let k = 0; k < trail.length; k++) {
          const pt = trail[k];
          if (pt.f < fidx - 22) continue;
          if (pt.f > fidx) break;
          const [cx, cy] = videoToCanvas(pt.x, pt.y);
          if (!started) {
            ctx.moveTo(cx, cy);
            started = true;
          } else {
            ctx.lineTo(cx, cy);
          }
        }
        if (started) ctx.stroke();
      }
      ctx.restore();
    }

    // 4. Counting Line stroke + direction arrow + ripples (COUNT LINE chip drawn LAST on top z-layer!)
    let lineGeom = null;
    if (dom.toggleLine.checked) {
      const p1 = videoToCanvas(state.countingLine.p1[0], state.countingLine.p1[1]);
      const p2 = videoToCanvas(state.countingLine.p2[0], state.countingLine.p2[1]);
      const isDragging = state.dragIndex !== null;
      const dx = p2[0] - p1[0];
      const dy = p2[1] - p1[1];
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;
      lineGeom = { p1, p2, dx, dy, nx, ny, isDragging };

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = "rgba(10, 12, 16, 0.65)";
      ctx.lineWidth = 6;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = isDragging ? ACCENT_BRIGHT : ACCENT_LINE;
      ctx.lineWidth = 3;
      ctx.stroke();

      const mx = (p1[0] + p2[0]) * 0.5;
      const my = (p1[1] + p2[1]) * 0.5;
      drawArrow(mx - nx * 8, my - ny * 8, mx + nx * 11, my + ny * 11, ACCENT_BRIGHT, 1.8);

      for (let i = 0; i < crossingEvents.length; i++) {
        const ev = crossingEvents[i];
        const age = fidx - ev.frame_idx;
        if (age >= 0 && age <= 10) {
          const [ex, ey] = videoToCanvas(ev.point[0], ev.point[1]);
          const rad = 7 + age * 2;
          ctx.beginPath();
          ctx.arc(ex, ey, rad, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(229, 160, 59, ${(1 - age / 11).toFixed(2)})`;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // 5. Vehicle boxes & ID labels (auto-hides crowded IDs on phones while keeping highlighted track legible)
    const showBoxes = dom.toggleBoxes.checked;
    const showAllIds = dom.toggleIds.checked;

    if (showBoxes || showAllIds || highlightedTid !== null) {
      const ordered = dets.slice().sort((a, b) => {
        const ah = a.track_id === highlightedTid ? 1 : 0;
        const bh = b.track_id === highlightedTid ? 1 : 0;
        return ah - bh;
      });

      for (let i = 0; i < ordered.length; i++) {
        const det = ordered[i];
        const [vx1, vy1, vx2, vy2] = det.bbox;
        const [cx1, cy1] = videoToCanvas(vx1, vy1);
        const [cx2, cy2] = videoToCanvas(vx2, vy2);

        const isHighlighted = det.track_id === highlightedTid;
        const isDanger = dangerTracks.has(det.track_id);
        const isWarn = warnTracks.has(det.track_id);
        const baseColor = CLASS_COLORS[det.class_name] || "#7aaec9";
        const boxColor = isHighlighted
          ? ACCENT_BRIGHT
          : isDanger
          ? ZONE_RED
          : isWarn
          ? WARN_AMBER
          : baseColor;

        ctx.save();
        if (showBoxes) {
          ctx.strokeStyle = boxColor;
          ctx.lineWidth = isHighlighted ? 2.8 : compactCanvas ? 1.4 : 1.75;
          ctx.strokeRect(cx1, cy1, cx2 - cx1, cy2 - cy1);

          if (isHighlighted) {
            ctx.fillStyle = "rgba(229, 160, 59, 0.14)";
            ctx.fillRect(cx1, cy1, cx2 - cx1, cy2 - cy1);
          }
        }

        // On compact phone widths, only show the single highlighted track's label unless user opted into IDs
        const drawThisLabel = showAllIds || isHighlighted;
        if (drawThisLabel) {
          const spd = curSpeeds ? curSpeeds.get(det.track_id) : undefined;
          let label = `#${det.track_id} ${det.class_name}`;
          if (typeof spd === "number") {
            label += ` · ~${Math.round(spd)} km/h est.`;
          }
          ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          const tw = ctx.measureText(label).width;
          const lh = 16;
          const lx = clamp(cx1, rect.ox + 8, rect.ox + rect.rw - tw - 16);
          const ly = Math.max(rect.oy + lh + 8, cy1);
          const lRect = { x: lx, y: ly - lh, w: tw + 8, h: lh };

          ctx.fillStyle = isHighlighted
            ? "rgba(229, 160, 59, 0.96)"
            : isDanger
            ? "rgba(120, 32, 42, 0.88)"
            : "rgba(10, 12, 16, 0.82)";
          drawRoundedRect(lRect.x, lRect.y, lRect.w, lRect.h, 3);
          ctx.fill();
          ctx.fillStyle = isHighlighted ? "#0a0c10" : "#eef2f7";
          ctx.fillText(label, lx + 4, ly - 4);
          drawnLabelRects.push(lRect);
        }
        ctx.restore();
      }
    }

    // 6. Quiet inset frame counter (recorded in drawnLabelRects to avoid overlap)
    const fps = state.scene.video.fps || 25;
    const ts = fidx / fps;
    const hudText = compactCanvas
      ? `${formatTime(ts)} · ${dets.length} tracked`
      : `Frame ${fidx + 1} / ${state.scene.frames.length} · ${formatTime(ts)} · ${dets.length} tracked`;
    ctx.save();
    ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
    const hw = ctx.measureText(hudText).width;
    const hudRect = { x: rect.ox + 12, y: rect.oy + 12, w: hw + 16, h: 24 };
    drawRoundedRect(hudRect.x, hudRect.y, hudRect.w, hudRect.h, 6);
    ctx.fillStyle = "rgba(10, 12, 16, 0.74)";
    ctx.fill();
    ctx.fillStyle = "#d5dbe6";
    ctx.fillText(hudText, hudRect.x + 8, hudRect.y + 16);
    drawnLabelRects.push(hudRect);
    ctx.restore();

    // 7. TOP Z-LAYER: Counting Line handles + collision-avoiding COUNT LINE chip
    if (lineGeom) {
      const { p1, p2, dx, dy, nx, ny, isDragging } = lineGeom;
      ctx.save();

      // Draggable endpoints A & B on top z-layer
      const handles = [
        { pos: p1, tag: "A", idx: 0 },
        { pos: p2, tag: "B", idx: 1 },
      ];
      for (const h of handles) {
        const hot = state.hoverIndex === h.idx || state.dragIndex === h.idx;
        const r = hot ? 10 : compactCanvas ? 7 : 8;
        ctx.beginPath();
        ctx.arc(h.pos[0], h.pos[1], r, 0, Math.PI * 2);
        ctx.fillStyle = hot ? "#f7ce86" : ACCENT_LINE;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#0a0c10";
        ctx.stroke();

        ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#0a0c10";
        const tw = ctx.measureText(h.tag).width;
        ctx.fillText(h.tag, h.pos[0] - tw / 2, h.pos[1] + 3.5);
      }

      // Build COUNT LINE chip text (in-place live count while dragging!)
      const totals = state.counts ? state.counts.totals : null;
      const badgeText =
        isDragging && totals
          ? `COUNT LINE · ${totals.total} (${totals["A->B"]} A→B · ${totals["B->A"]} B→A)`
          : isLineMoved() && totals
          ? `COUNT LINE · ${totals.total}`
          : "COUNT LINE";

      ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
      const bw = ctx.measureText(badgeText).width + 20;
      const bh = 24;

      // Candidate positions offset off the line & away from traffic lanes:
      // 1) Over the open grassy central median (t=0.27, offset below line -> almost always 0 overlap!)
      // 2) Over the open center dashed divider (t=0.66, offset above line)
      // 3) Grassy central median above line (t=0.27, offset above line)
      // 4) Center dashed divider below line (t=0.66, offset below line)
      // 5) Offset off endpoint B to the right/above
      const rawCandidates = [
        [p1[0] + dx * 0.27 + nx * 24, p1[1] + dy * 0.27 + ny * 24],
        [p1[0] + dx * 0.66 - nx * 24, p1[1] + dy * 0.66 - ny * 24],
        [p1[0] + dx * 0.27 - nx * 24, p1[1] + dy * 0.27 - ny * 24],
        [p1[0] + dx * 0.66 + nx * 24, p1[1] + dy * 0.66 + ny * 24],
        [p2[0] + 16 + bw / 2, p2[1] - 24],
      ];

      let bestRect = null;
      let bestOverlap = Infinity;
      for (const [cx, cy] of rawCandidates) {
        const rx = clamp(cx - bw / 2, rect.ox + 10, rect.ox + rect.rw - bw - 10);
        const ry = clamp(cy - bh / 2, rect.oy + 10, rect.oy + rect.rh - bh - 10);
        const cand = { x: rx, y: ry, w: bw, h: bh };
        let overlap = 0;
        for (let i = 0; i < drawnLabelRects.length; i++) {
          overlap += rectOverlapArea(cand, drawnLabelRects[i]);
        }
        if (overlap < bestOverlap) {
          bestOverlap = overlap;
          bestRect = cand;
          if (overlap === 0) break;
        }
      }

      if (bestRect) {
        // Subtle leader line connecting chip back to the counting line when offset
        const chipCx = bestRect.x + bestRect.w / 2;
        const chipCy = bestRect.y + bestRect.h / 2;
        const tProj = clamp(((chipCx - p1[0]) * dx + (chipCy - p1[1]) * dy) / (dx * dx + dy * dy || 1), 0.1, 0.9);
        const lx = p1[0] + dx * tProj;
        const ly = p1[1] + dy * tProj;
        ctx.beginPath();
        ctx.moveTo(lx, ly);
        ctx.lineTo(chipCx, chipCy);
        ctx.strokeStyle = "rgba(229, 160, 59, 0.55)";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.shadowColor = "rgba(0, 0, 0, 0.72)";
        ctx.shadowBlur = 10;
        ctx.shadowOffsetY = 2;
        drawRoundedRect(bestRect.x, bestRect.y, bestRect.w, bestRect.h, 6);
        ctx.fillStyle = "#0a0c10";
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.shadowOffsetY = 0;
        ctx.strokeStyle = ACCENT_LINE;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = ACCENT_BRIGHT;
        ctx.fillText(badgeText, bestRect.x + 10, bestRect.y + 15.5);
      }

      ctx.restore();
    }
  }

  // ---- Pointer Dragging (Counting Line A / B) & Track Click ----
  function getCanvasPos(ev) {
    const r = dom.canvas.getBoundingClientRect();
    return [ev.clientX - r.left, ev.clientY - r.top];
  }

  function hitTestLineHandle(cx, cy) {
    if (!dom.toggleLine.checked) return null;
    const HIT_R = 24;
    const p1 = videoToCanvas(state.countingLine.p1[0], state.countingLine.p1[1]);
    const p2 = videoToCanvas(state.countingLine.p2[0], state.countingLine.p2[1]);
    const d1 = Math.hypot(cx - p1[0], cy - p1[1]);
    const d2 = Math.hypot(cx - p2[0], cy - p2[1]);
    if (d1 <= HIT_R && d1 <= d2) return 0;
    if (d2 <= HIT_R) return 1;
    return null;
  }

  function hitTestTrackBox(cx, cy, fidx) {
    if (!state.scene) return null;
    const frame = state.scene.frames[fidx];
    if (!frame) return null;
    const [vx, vy] = canvasToVideo(cx, cy);
    let bestId = null;
    let bestArea = Infinity;
    for (const det of frame.detections) {
      const [x1, y1, x2, y2] = det.bbox;
      if (vx >= x1 && vx <= x2 && vy >= y1 && vy <= y2) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < bestArea) {
          bestArea = area;
          bestId = det.track_id;
        }
      }
    }
    return bestId;
  }

  dom.canvas.addEventListener("pointerdown", (ev) => {
    const [cx, cy] = getCanvasPos(ev);
    const hit = hitTestLineHandle(cx, cy);
    if (hit !== null) {
      state.dragIndex = hit;
      dom.canvas.classList.add("dragging");
      dom.canvas.setPointerCapture(ev.pointerId);
      state.dirtyOverlay = true;
      ev.preventDefault();
      return;
    }

    const tid = hitTestTrackBox(cx, cy, currentFrameIdx());
    if (tid !== null) {
      state.inspectedTrackId = tid;
      renderSpeedUI(currentFrameIdx());
      state.dirtyOverlay = true;
    }
  });

  dom.canvas.addEventListener("pointermove", (ev) => {
    const [cx, cy] = getCanvasPos(ev);
    if (state.dragIndex !== null) {
      const vpt = canvasToVideo(cx, cy);
      if (state.dragIndex === 0) state.countingLine.p1 = vpt;
      else state.countingLine.p2 = vpt;
      recomputeCounts();
      return;
    }

    const hit = hitTestLineHandle(cx, cy);
    if (hit !== state.hoverIndex) {
      state.hoverIndex = hit;
      dom.canvas.classList.toggle("hover-handle", hit !== null);
      state.dirtyOverlay = true;
    }
  });

  function endDrag(ev) {
    if (state.dragIndex !== null) {
      state.dragIndex = null;
      dom.canvas.classList.remove("dragging");
      try {
        dom.canvas.releasePointerCapture(ev.pointerId);
      } catch (_) {}
      recomputeCounts();
    }
  }

  dom.canvas.addEventListener("pointerup", endDrag);
  dom.canvas.addEventListener("pointercancel", endDrag);

  // ---- Transport Controls ----
  function updatePlayButton() {
    const playing = !dom.video.paused;
    dom.btnPlayPause.textContent = playing ? "Pause" : "Play";
    dom.btnPlayPause.classList.toggle("is-playing", playing);
  }

  function seekToFrame(fidx) {
    if (!state.scene) return;
    const clamped = clamp(fidx, 0, state.scene.frames.length - 1);
    const fps = state.scene.video.fps || 25;
    dom.video.currentTime = clamped / fps;
    state.lastRenderedFrame = -1;
    state.dirtyOverlay = true;
    renderCanvas(clamped);
    renderCountsUI(clamped);
    renderSpeedUI(clamped);
    renderAlertsUI(clamped);
  }

  dom.btnPlayPause.addEventListener("click", () => {
    if (dom.video.paused) dom.video.play();
    else dom.video.pause();
    updatePlayButton();
  });

  dom.video.addEventListener("play", updatePlayButton);
  dom.video.addEventListener("pause", updatePlayButton);
  dom.video.addEventListener("seeked", () => {
    const fidx = currentFrameIdx();
    state.lastRenderedFrame = fidx;
    state.dirtyOverlay = false;
    renderCanvas(fidx);
    renderCountsUI(fidx);
    renderSpeedUI(fidx);
    renderAlertsUI(fidx);
  });

  dom.btnStepBack.addEventListener("click", () => {
    dom.video.pause();
    seekToFrame(currentFrameIdx() - 1);
  });

  dom.btnStepFwd.addEventListener("click", () => {
    dom.video.pause();
    seekToFrame(currentFrameIdx() + 1);
  });

  dom.selectRate.addEventListener("change", () => {
    dom.video.playbackRate = parseFloat(dom.selectRate.value) || 1.0;
  });

  dom.scrubber.addEventListener("input", () => {
    dom.video.currentTime = parseFloat(dom.scrubber.value) || 0;
    const fidx = currentFrameIdx();
    state.dirtyOverlay = true;
    renderCountsUI(fidx);
    renderSpeedUI(fidx);
    renderAlertsUI(fidx);
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT")) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      if (dom.video.paused) dom.video.play();
      else dom.video.pause();
      updatePlayButton();
    } else if (ev.code === "ArrowLeft") {
      ev.preventDefault();
      dom.video.pause();
      seekToFrame(currentFrameIdx() - 1);
    } else if (ev.code === "ArrowRight") {
      ev.preventDefault();
      dom.video.pause();
      seekToFrame(currentFrameIdx() + 1);
    }
  });

  dom.toggleIds.addEventListener("change", () => {
    state.userToggledIds = true;
    state.dirtyOverlay = true;
  });

  for (const el of [dom.toggleBoxes, dom.toggleTrails, dom.toggleLine, dom.toggleZone]) {
    el.addEventListener("change", () => {
      state.dirtyOverlay = true;
    });
  }

  dom.btnResetLine.addEventListener("click", () => {
    state.countingLine = {
      p1: [...state.defaultLine.p1],
      p2: [...state.defaultLine.p2],
    };
    recomputeCounts();
  });

  function applyAlertInputs() {
    const sl = parseFloat(dom.inputSpeedLimit.value);
    const ex = parseFloat(dom.inputExcessiveSpeed.value);
    const durSec = parseFloat(dom.inputMinDuration.value);
    const fps = state.scene ? state.scene.video.fps : 25;

    if (sl > 0) state.alertConfig.speed_limit_kmh = sl;
    if (ex > 0) state.alertConfig.excessive_speed_kmh = Math.max(ex, state.alertConfig.speed_limit_kmh);
    if (durSec > 0) {
      state.alertConfig.min_speed_frames = Math.max(1, Math.round(durSec * fps));
    }
    recomputeAlerts();
  }

  for (const input of [dom.inputSpeedLimit, dom.inputExcessiveSpeed, dom.inputMinDuration]) {
    input.addEventListener("input", applyAlertInputs);
    input.addEventListener("change", applyAlertInputs);
  }

  dom.btnResetAlerts.addEventListener("click", () => {
    if (!state.scene) return;
    const defA = state.scene.defaults.alerts;
    const fps = state.scene.video.fps || 25;
    state.alertConfig.speed_limit_kmh = defA.speed_limit_kmh;
    state.alertConfig.excessive_speed_kmh = defA.excessive_speed_kmh;
    state.alertConfig.min_speed_frames = defA.min_speed_frames;
    dom.inputSpeedLimit.value = String(defA.speed_limit_kmh);
    dom.inputExcessiveSpeed.value = String(defA.excessive_speed_kmh);
    dom.inputMinDuration.value = (defA.min_speed_frames / fps).toFixed(2);
    recomputeAlerts();
  });

  dom.ruleTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.alertFilter = btn.dataset.filter;
      dom.ruleTabs.forEach((b) => b.classList.toggle("active", b === btn));
      renderAlertsUI(currentFrameIdx());
    });
  });

  dom.alertList.addEventListener("pointerover", (ev) => {
    const btn = ev.target.closest(".alert-item");
    if (!btn) return;
    const tid = parseInt(btn.dataset.track, 10);
    if (tid !== state.hoveredAlertTrackId) {
      state.hoveredAlertTrackId = tid;
      renderSpeedUI(currentFrameIdx());
      state.dirtyOverlay = true;
    }
  });

  dom.alertList.addEventListener("pointerleave", () => {
    if (state.hoveredAlertTrackId !== null) {
      state.hoveredAlertTrackId = null;
      renderSpeedUI(currentFrameIdx());
      state.dirtyOverlay = true;
    }
  });

  dom.alertList.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".alert-item");
    if (!btn) return;
    const fidx = parseInt(btn.dataset.frame, 10);
    const tid = parseInt(btn.dataset.track, 10);
    state.selectedAlertId = btn.dataset.alertId;
    state.inspectedTrackId = tid;
    state.spotlightTrackId = tid;
    state.spotlightUntilMs = performance.now() + 4500;
    dom.video.pause();
    updatePlayButton();
    seekToFrame(fidx);
  });

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      syncMobileIdsToggle();
      state.dirtyOverlay = true;
    }).observe(dom.stage);
  }
  window.addEventListener("resize", () => {
    syncMobileIdsToggle();
    state.dirtyOverlay = true;
  });

  // ---- Main requestAnimationFrame loop ----
  function tick() {
    if (state.scene) {
      const dur = dom.video.duration || state.scene.video.duration_s || 0;
      const cur = dom.video.currentTime || 0;
      if (dur > 0) {
        dom.scrubber.max = dur.toFixed(3);
        dom.scrubber.value = cur.toFixed(3);
      }
      dom.timeReadout.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;

      const fidx = currentFrameIdx();
      const spotlightRunning = performance.now() < state.spotlightUntilMs;
      if (fidx !== state.lastRenderedFrame || state.dirtyOverlay || !dom.video.paused || spotlightRunning) {
        const frameChanged = fidx !== state.lastRenderedFrame;
        state.lastRenderedFrame = fidx;
        state.dirtyOverlay = false;
        renderCanvas(fidx);
        if (frameChanged) {
          renderCountsUI(fidx);
          renderSpeedUI(fidx);
          renderAlertsUI(fidx);
        }
      }
    }
    requestAnimationFrame(tick);
  }

  // ---- Bootstrap ----
  async function init() {
    syncMobileIdsToggle();
    try {
      const resp = await fetch("./data/scene_data.json");
      if (!resp.ok) throw new Error(`Failed to load ./data/scene_data.json (HTTP ${resp.status})`);
      const bundle = await resp.json();
      const scene = Analytics.unpackSceneData(bundle);
      state.scene = scene;

      for (const frame of scene.frames) {
        for (const det of frame.detections) {
          let arr = state.trails.get(det.track_id);
          if (!arr) {
            arr = [];
            state.trails.set(det.track_id, arr);
          }
          arr.push({ f: frame.frame_idx, x: det.centroid[0], y: det.centroid[1] });
        }
      }

      state.clipSpeedSummary = Analytics.computeClipSpeedSummary(scene.kinematics);

      const defLine = scene.defaults.counting_line;
      state.defaultLine = { p1: [...defLine.p1], p2: [...defLine.p2] };
      state.countingLine = { p1: [...defLine.p1], p2: [...defLine.p2] };

      const defAlerts = scene.defaults.alerts;
      const fps = scene.video.fps || 25;
      state.alertConfig = {
        speed_limit_kmh: defAlerts.speed_limit_kmh,
        excessive_speed_kmh: defAlerts.excessive_speed_kmh,
        min_speed_frames: defAlerts.min_speed_frames,
        min_zone_frames: defAlerts.min_zone_frames,
        wrong_way_alignment_threshold: defAlerts.wrong_way_alignment_threshold,
        restricted_polygon: defAlerts.restricted_polygon.map((p) => [...p]),
        enable_speed_limit: defAlerts.enable_speed_limit,
        enable_excessive_speed: defAlerts.enable_excessive_speed,
        enable_wrong_way: defAlerts.enable_wrong_way,
        enable_restricted_zone: defAlerts.enable_restricted_zone,
      };

      dom.inputSpeedLimit.value = String(defAlerts.speed_limit_kmh);
      dom.inputExcessiveSpeed.value = String(defAlerts.excessive_speed_kmh);
      dom.inputMinDuration.value = (defAlerts.min_speed_frames / fps).toFixed(2);
      dom.stage.style.aspectRatio = `${scene.video.width} / ${scene.video.height}`;

      const defCal = scene.defaults.calibration;
      if (defCal && defCal.enabled) {
        dom.calWidth.textContent = `${defCal.width_m} m`;
        dom.calLength.textContent = `${defCal.length_m} m`;
        dom.calDirection.textContent =
          defCal.dominant_direction === "reverse" ? "Reverse" : "Forward";
      }

      // Render dashboard counts, alerts, speeds, and canvas immediately
      recomputeCounts();
      recomputeAlerts();
      renderSpeedUI(0);
      renderCanvas(0);
      requestAnimationFrame(tick);

      // Stream video directly (GitHub Pages supports Range requests).
      // Only on local static hosts lacking Range support, upgrade to Blob asynchronously.
      const videoUrl = "./data/sample_traffic.mp4";
      dom.video.src = videoUrl;
      dom.video.load();

      const host = window.location.hostname;
      const isLocalHost =
        window.location.protocol === "file:" ||
        host === "localhost" ||
        host === "127.0.0.1" ||
        host === "[::1]";
      if (isLocalHost) {
        fetch(videoUrl)
          .then((r) => (r.ok ? r.blob() : null))
          .then((blob) => {
            if (!blob) return;
            const prevTime = dom.video.currentTime || 0;
            const wasPlaying = !dom.video.paused;
            dom.video.src = URL.createObjectURL(blob);
            dom.video.load();
            dom.video.addEventListener(
              "loadedmetadata",
              () => {
                if (prevTime > 0) dom.video.currentTime = prevTime;
                if (wasPlaying) dom.video.play().catch(() => {});
              },
              { once: true }
            );
          })
          .catch(() => {});
      }
    } catch (err) {
      showError(
        `Unable to load precomputed scene data: ${err.message}. Serve docs/ locally with: python3 -m http.server 8080 -d docs`
      );
    }
  }

  dom.video.addEventListener("loadeddata", () => {
    state.dirtyOverlay = true;
    renderCanvas(currentFrameIdx());
  });

  init();
})();
