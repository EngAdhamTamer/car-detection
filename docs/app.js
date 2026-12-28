/* RoadVision Client-Side Interactive Canvas Viewer
 * Renders precomputed YOLOv8n + ByteTrack detections on <canvas> via requestAnimationFrame,
 * with live JS counting-line dragging and live alert recomputation matching Python identically.
 */
(() => {
  "use strict";

  const Analytics = window.RoadVisionAnalytics;

  // Clear visual hierarchy matching the user brief:
  // - Trails: cyan (#38bdf8)
  // - Counting line: amber (#f59e0b) with visible "COUNT LINE" label
  // - Restricted zone: red (#f43f5e)
  const TRAIL_COLOR = "#38bdf8";
  const LINE_COLOR = "#f59e0b";
  const LINE_BRIGHT = "#fbbf24";
  const ZONE_COLOR = "#f43f5e";

  const CLASS_COLORS = {
    car: "#38bdf8",
    truck: "#fb923c",
    bus: "#2dd4bf",
    motorcycle: "#34d399",
    person: "#a3e635",
  };

  const dom = {
    video: document.getElementById("video-player"),
    canvas: document.getElementById("overlay-canvas"),
    stage: document.getElementById("video-stage"),
    scrubber: document.getElementById("video-scrubber"),
    timelineMarkers: document.getElementById("timeline-markers"),
    timeReadout: document.getElementById("time-readout"),

    pillTracks: document.getElementById("pill-tracks"),
    pillEngine: document.getElementById("pill-engine"),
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

    kpiAbLive: document.getElementById("kpi-ab-live"),
    kpiAbClip: document.getElementById("kpi-ab-clip"),
    kpiBaLive: document.getElementById("kpi-ba-live"),
    kpiBaClip: document.getElementById("kpi-ba-clip"),
    kpiTotalLive: document.getElementById("kpi-total-live"),
    kpiTotalClip: document.getElementById("kpi-total-clip"),
    classTableBody: document.getElementById("class-table-body"),

    speedActiveMedian: document.getElementById("speed-active-median"),
    speedActivePeak: document.getElementById("speed-active-peak"),
    speedClipMedian: document.getElementById("speed-clip-median"),
    speedClipPeak: document.getElementById("speed-clip-peak"),
    trackInspector: document.getElementById("track-inspector"),

    alertsProgressCount: document.getElementById("alerts-progress-count"),
    rulePills: Array.from(document.querySelectorAll(".rule-pill")),
    inputSpeedLimit: document.getElementById("input-speed-limit"),
    inputExcessiveSpeed: document.getElementById("input-excessive-speed"),
    inputMinDuration: document.getElementById("input-min-duration"),
    btnResetAlerts: document.getElementById("btn-reset-alerts"),
    alertList: document.getElementById("alert-list"),
  };

  const ctx = dom.canvas.getContext("2d");

  const state = {
    scene: null,
    trails: new Map(), // track_id -> Array<{ f, x, y }>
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
    spotlightTrackId: null,
    spotlightUntilMs: 0,

    // Dragging state for counting line endpoints
    dragIndex: null, // 0 for p1 (A), 1 for p2 (B)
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

  // ---- Live Client-Side Recompute ----
  function recomputeCounts() {
    if (!state.scene) return;
    const t0 = performance.now();
    state.counts = Analytics.countLineCrossings(
      state.scene.tracks,
      state.countingLine,
      state.scene.classes
    );
    const ms = (performance.now() - t0).toFixed(1);
    dom.pillEngine.textContent = `Client-Side JS: ${ms} ms`;

    const isDefault =
      Math.hypot(
        state.countingLine.p1[0] - state.defaultLine.p1[0],
        state.countingLine.p1[1] - state.defaultLine.p1[1]
      ) < 0.5 &&
      Math.hypot(
        state.countingLine.p2[0] - state.defaultLine.p2[0],
        state.countingLine.p2[1] - state.defaultLine.p2[1]
      ) < 0.5;
    dom.btnResetLine.hidden = isDefault;

    renderCountsUI(currentFrameIdx());
    state.dirtyOverlay = true;
  }

  function recomputeAlerts() {
    if (!state.scene) return;
    const t0 = performance.now();
    state.alertsResult = Analytics.evaluateAlerts(
      state.scene.tracks,
      state.scene.kinematics,
      state.alertConfig
    );
    const ms = (performance.now() - t0).toFixed(1);
    dom.pillEngine.textContent = `Client-Side JS: ${ms} ms`;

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

    dom.kpiAbLive.textContent = String(liveAB);
    dom.kpiAbClip.textContent = `/ ${totals["A->B"]}`;
    dom.kpiBaLive.textContent = String(liveBA);
    dom.kpiBaClip.textContent = `/ ${totals["B->A"]}`;
    dom.kpiTotalLive.textContent = String(liveAB + liveBA);
    dom.kpiTotalClip.textContent = `/ ${totals.total}`;

    dom.classTableBody.innerHTML = state.scene.classes
      .map((cls) => {
        const live = liveByClass[cls];
        const clip = totals.by_class[cls] || { "A->B": 0, "B->A": 0, total: 0 };
        const color = CLASS_COLORS[cls] || "#cbd5e1";
        return `
          <tr>
            <td><span class="swatch" style="background:${color}"></span>${cls}</td>
            <td class="num">${live["A->B"]}</td>
            <td class="num">${live["B->A"]}</td>
            <td class="num">${live.total} <span class="kpi-clip">/ ${clip.total}</span></td>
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
      dom.speedActiveMedian.textContent = `~${med.toFixed(1)} km/h est.`;
      dom.speedActivePeak.textContent = `~${peak.toFixed(1)} km/h est.`;
    } else {
      dom.speedActiveMedian.textContent = "No vehicle in quad";
      dom.speedActivePeak.textContent = "--";
    }

    if (state.clipSpeedSummary.median !== null) {
      dom.speedClipMedian.textContent = `~${state.clipSpeedSummary.median.toFixed(1)} km/h est.`;
      dom.speedClipPeak.textContent = `~${state.clipSpeedSummary.peak.toFixed(1)} km/h est.`;
    }

    if (state.inspectedTrackId !== null) {
      const k = state.scene.kinematics.get(state.inspectedTrackId);
      const obs = state.scene.tracks.get(state.inspectedTrackId);
      if (k && obs && obs.length) {
        const cls = obs[0].class_name;
        const medTxt = k.median_speed_kmh !== null ? `${k.median_speed_kmh.toFixed(1)} km/h` : "N/A";
        const maxTxt = k.max_speed_kmh !== null ? `${k.max_speed_kmh.toFixed(1)} km/h` : "N/A";
        dom.trackInspector.textContent = `Track #${state.inspectedTrackId} (${cls}) · Median ${medTxt} · Max ${maxTxt} (est.)`;
        dom.trackInspector.hidden = false;
      }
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

    let triggeredCount = 0;
    for (let i = 0; i < alerts.length; i++) {
      if (alerts[i].frame_idx <= fidx) triggeredCount++;
    }
    dom.alertsProgressCount.textContent = `${triggeredCount} / ${summary.total}`;

    document.getElementById("rcount-all").textContent = String(summary.total);
    for (const r of ["speed_limit", "excessive_speed", "wrong_way", "restricted_zone"]) {
      const el = document.getElementById(`rcount-${r}`);
      if (el) el.textContent = String(summary.by_rule[r] || 0);
    }

    const filtered = state.alertFilter === "all"
      ? alerts
      : alerts.filter((a) => a.rule === state.alertFilter);

    if (!filtered.length) {
      dom.alertList.innerHTML = `<div class="empty-state">No alerts match the current thresholds and filter.</div>`;
      return;
    }

    dom.alertList.innerHTML = filtered
      .map((a) => {
        const valTxt = a.speed_kmh !== null ? `~${a.speed_kmh.toFixed(1)} km/h est.` : "Speed N/A";
        const clsState = a.frame_idx <= fidx ? "triggered" : "upcoming";
        const sel = a.id === state.selectedAlertId ? "selected" : "";
        return `
          <button type="button" class="alert-item rule-${a.rule} ${clsState} ${sel}" data-alert-id="${a.id}" data-frame="${a.frame_idx}" data-track="${a.track_id}">
            <div class="alert-row-top">
              <span class="alert-type ${a.rule}">${a.rule_label}</span>
              <span class="alert-time mono">${formatTime(a.timestamp)}</span>
            </div>
            <div class="alert-row-meta mono">
              <span>#${a.track_id} ${a.class_name}</span>
              <span>${valTxt}</span>
            </div>
          </button>`;
      })
      .join("");
  }

  // ---- Canvas Drawing (mirrors demo/roadvision_demo.mp4) ----
  function drawArrow(x1, y1, x2, y2, color, width) {
    const head = 8;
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

    // Active alert highlights around current frame
    const alertTracksNow = new Set();
    const zoneSpotlight = new Set();
    for (let i = 0; i < alerts.length; i++) {
      const a = alerts[i];
      if (Math.abs(a.frame_idx - fidx) <= 18) alertTracksNow.add(a.track_id);
      if (a.rule === "restricted_zone" && fidx - a.frame_idx >= 0 && fidx - a.frame_idx <= 95) {
        zoneSpotlight.add(a.track_id);
      }
    }
    const spotlightActive = state.spotlightTrackId !== null && performance.now() < state.spotlightUntilMs;

    // 1. Subtle calibrated ground-plane reference quad (kept faint so amber COUNT LINE dominates)
    const cal = state.scene.defaults.calibration;
    if (cal && cal.enabled && cal.points && cal.points.length === 4) {
      const pts = cal.points.map(([x, y]) => videoToCanvas(x, y));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(226, 232, 240, 0.03)";
      ctx.fill();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.28)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([6, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // 2. Restricted-zone polygon (RED)
    const zonePts = state.alertConfig.restricted_polygon || [];
    if (dom.toggleZone.checked && zonePts.length >= 3) {
      const pts = zonePts.map(([x, y]) => videoToCanvas(x, y));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(244, 63, 94, 0.20)";
      ctx.fill();
      ctx.strokeStyle = ZONE_COLOR;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      const zcx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
      const zcy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      ctx.font = "700 10.5px -apple-system, sans-serif";
      const zLbl = "RESTRICTED ZONE";
      const zw = ctx.measureText(zLbl).width;
      drawRoundedRect(zcx - zw / 2 - 7, zcy - 10, zw + 14, 19, 4);
      ctx.fillStyle = "rgba(136, 19, 55, 0.88)";
      ctx.fill();
      ctx.fillStyle = "#ffe4e6";
      ctx.fillText(zLbl, zcx - zw / 2, zcy + 3);
      ctx.restore();
    }

    // 3. 22-frame Trails (CYAN — clearly distinct from amber COUNT LINE and red ZONE)
    if (dom.toggleTrails.checked) {
      ctx.save();
      ctx.strokeStyle = TRAIL_COLOR;
      ctx.globalAlpha = 0.62;
      ctx.lineWidth = 2;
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

    // 4. Counting Line (AMBER with visible "COUNT LINE" label & draggable endpoints A / B)
    if (dom.toggleLine.checked) {
      const p1 = videoToCanvas(state.countingLine.p1[0], state.countingLine.p1[1]);
      const p2 = videoToCanvas(state.countingLine.p2[0], state.countingLine.p2[1]);
      ctx.save();

      // Subtle dark halo behind line so amber pops even over bright headlights
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = "rgba(11, 15, 22, 0.65)";
      ctx.lineWidth = 6.5;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = LINE_COLOR;
      ctx.lineWidth = 3.5;
      ctx.stroke();

      // Normal vector & "COUNT LINE" badge
      const dx = p2[0] - p1[0];
      const dy = p2[1] - p1[1];
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;

      const lx = p1[0] + dx * 0.66 - nx * 19;
      const ly = p1[1] + dy * 0.66 - ny * 19;
      ctx.font = "700 11.5px -apple-system, sans-serif";
      const clText = "COUNT LINE";
      const clW = ctx.measureText(clText).width;
      drawRoundedRect(lx - clW / 2 - 8, ly - 10, clW + 16, 20, 4);
      ctx.fillStyle = "rgba(11, 15, 22, 0.94)";
      ctx.fill();
      ctx.strokeStyle = LINE_BRIGHT;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.fillStyle = LINE_BRIGHT;
      ctx.fillText(clText, lx - clW / 2, ly + 4);

      // Direction arrow A -> B at midpoint
      const mx = (p1[0] + p2[0]) * 0.5;
      const my = (p1[1] + p2[1]) * 0.5;
      drawArrow(mx - nx * 9, my - ny * 9, mx + nx * 12, my + ny * 12, LINE_BRIGHT, 2);

      // Crossing ripples
      for (let i = 0; i < crossingEvents.length; i++) {
        const ev = crossingEvents[i];
        const age = fidx - ev.frame_idx;
        if (age >= 0 && age <= 10) {
          const [ex, ey] = videoToCanvas(ev.point[0], ev.point[1]);
          const rad = 7 + age * 2.2;
          ctx.beginPath();
          ctx.arc(ex, ey, rad, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(251, 191, 36, ${(1 - age / 11).toFixed(2)})`;
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }
      }

      // Draggable endpoint handles A and B
      const handles = [
        { pos: p1, tag: "A", idx: 0 },
        { pos: p2, tag: "B", idx: 1 },
      ];
      for (const h of handles) {
        const hot = state.hoverIndex === h.idx || state.dragIndex === h.idx;
        const r = hot ? 10 : 8;
        ctx.beginPath();
        ctx.arc(h.pos[0], h.pos[1], r, 0, Math.PI * 2);
        ctx.fillStyle = hot ? "#fde68a" : LINE_BRIGHT;
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = "#0b0f16";
        ctx.stroke();

        ctx.font = "700 10px ui-monospace, monospace";
        ctx.fillStyle = "#0b0f16";
        const tw = ctx.measureText(h.tag).width;
        ctx.fillText(h.tag, h.pos[0] - tw / 2, h.pos[1] + 3.5);
      }
      ctx.restore();
    }

    // 5. Vehicle Boxes & Track ID Labels
    const showBoxes = dom.toggleBoxes.checked;
    const showIds = dom.toggleIds.checked;

    if (showBoxes || showIds) {
      for (let i = 0; i < dets.length; i++) {
        const det = dets[i];
        const [vx1, vy1, vx2, vy2] = det.bbox;
        const [cx1, cy1] = videoToCanvas(vx1, vy1);
        const [cx2, cy2] = videoToCanvas(vx2, vy2);

        const isSpotlight =
          (spotlightActive && state.spotlightTrackId === det.track_id) ||
          state.inspectedTrackId === det.track_id;
        const isZoneHit = zoneSpotlight.has(det.track_id);
        const hasAlert = alertTracksNow.has(det.track_id);
        const baseColor = CLASS_COLORS[det.class_name] || TRAIL_COLOR;
        const boxColor = isSpotlight || isZoneHit ? "#fde047" : hasAlert ? "#ef4444" : baseColor;

        ctx.save();
        if (showBoxes) {
          ctx.strokeStyle = boxColor;
          ctx.lineWidth = isSpotlight || isZoneHit ? 3 : 2;
          ctx.strokeRect(cx1, cy1, cx2 - cx1, cy2 - cy1);

          if (isSpotlight || isZoneHit) {
            ctx.fillStyle = "rgba(253, 224, 71, 0.14)";
            ctx.fillRect(cx1, cy1, cx2 - cx1, cy2 - cy1);
          }

          const [ccx, ccy] = videoToCanvas(det.centroid[0], det.centroid[1]);
          ctx.beginPath();
          ctx.arc(ccx, ccy, 2.5, 0, Math.PI * 2);
          ctx.fillStyle = boxColor;
          ctx.fill();
        }

        if (showIds) {
          const spd = curSpeeds ? curSpeeds.get(det.track_id) : undefined;
          let label = `#${det.track_id} ${det.class_name}`;
          if (typeof spd === "number") {
            label += ` · ~${Math.round(spd)} km/h est.`;
          }
          ctx.font = "600 10.5px ui-monospace, monospace";
          const tw = ctx.measureText(label).width;
          const lh = 16;
          const lx = Math.max(rect.ox + 2, cx1);
          const ly = Math.max(rect.oy + lh, cy1);

          ctx.fillStyle = isSpotlight || isZoneHit
            ? "rgba(161, 98, 7, 0.94)"
            : hasAlert
            ? "rgba(153, 27, 27, 0.90)"
            : "rgba(11, 15, 22, 0.84)";
          ctx.fillRect(lx, ly - lh, tw + 8, lh);
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(label, lx + 4, ly - 4);
        }
        ctx.restore();
      }
    }

    // 6. Top-left HUD chips mirroring demo/roadvision_demo.mp4
    const fps = state.scene.video.fps || 25;
    const dur = state.scene.video.duration_s || 0;
    const ts = fidx / fps;
    const chips = [
      `Frame ${String(fidx + 1).padStart(3, "0")} / ${state.scene.frames.length} (${formatTime(ts)} / ${formatTime(dur)})`,
      `${dets.length} tracked`,
      "Speed: Estimated (7.3m × 144m)",
    ];
    ctx.save();
    ctx.font = "600 11px ui-monospace, monospace";
    let hx = rect.ox + 10;
    const hy = rect.oy + 10;
    for (const chip of chips) {
      const tw = ctx.measureText(chip).width;
      if (hx + tw + 16 > rect.ox + rect.rw - 6) break;
      drawRoundedRect(hx, hy, tw + 14, 21, 5);
      ctx.fillStyle = "rgba(11, 15, 22, 0.80)";
      ctx.fill();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.18)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(chip, hx + 7, hy + 14);
      hx += tw + 20;
    }
    ctx.restore();
  }

  // ---- Pointer Dragging (Counting Line Endpoints A & B + Track Click Inspection) ----
  function getCanvasPos(ev) {
    const r = dom.canvas.getBoundingClientRect();
    return [ev.clientX - r.left, ev.clientY - r.top];
  }

  function hitTestLineHandle(cx, cy) {
    if (!dom.toggleLine.checked) return null;
    const HIT_R = 18;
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
    // Prefer smallest enclosing box when boxes overlap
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
      ev.preventDefault();
      return;
    }

    // Otherwise, clicking a vehicle inspects its exact median & max estimated speed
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

  // ---- Transport & Controls ----
  function updatePlayButton() {
    dom.btnPlayPause.textContent = dom.video.paused ? "Play" : "Pause";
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

  // Keyboard shortcuts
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

  for (const el of [dom.toggleBoxes, dom.toggleIds, dom.toggleTrails, dom.toggleLine, dom.toggleZone]) {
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

  // Alert rule threshold & duration inputs (live recompute)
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

  dom.rulePills.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.alertFilter = btn.dataset.filter;
      dom.rulePills.forEach((b) => b.classList.toggle("active", b === btn));
      renderAlertsUI(currentFrameIdx());
    });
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

  // Auto-collapse lower sidebar panels on small mobile viewports for compact first paint
  function applyMobilePanelDefaults() {
    if (window.innerWidth <= 640) {
      const panels = document.querySelectorAll(".sidebar details.panel-collapsible");
      panels.forEach((p, idx) => {
        if (idx > 0) p.removeAttribute("open");
      });
    }
  }

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      state.dirtyOverlay = true;
    }).observe(dom.stage);
  }
  window.addEventListener("resize", () => {
    state.dirtyOverlay = true;
  });

  // ---- Main requestAnimationFrame Loop (never blocks UI) ----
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

  // ---- Bootstrap from local precomputed bundle ----
  async function init() {
    applyMobilePanelDefaults();
    try {
      const resp = await fetch("./data/scene_data.json");
      if (!resp.ok) throw new Error(`Failed to load ./data/scene_data.json (HTTP ${resp.status})`);
      const bundle = await resp.json();
      const scene = Analytics.unpackSceneData(bundle);
      state.scene = scene;

      // Build 22-frame trail index once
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

      // Initialize line and alert config from Python defaults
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

      dom.pillTracks.textContent = `${scene.pipeline.model} · ${scene.pipeline.unique_tracks} tracks`;
      dom.stage.style.aspectRatio = `${scene.video.width} / ${scene.video.height}`;

      // Fetch the 3.1 MB local MP4 into a Blob URL so frame-accurate seeking works
      // instantaneously even on simple static servers (like python3 -m http.server)
      // that do not implement HTTP Range requests.
      try {
        const vResp = await fetch("./data/sample_traffic.mp4");
        if (vResp.ok) {
          const vBlob = await vResp.blob();
          dom.video.src = URL.createObjectURL(vBlob);
        } else {
          dom.video.src = "./data/sample_traffic.mp4";
        }
      } catch (_) {
        dom.video.src = "./data/sample_traffic.mp4";
      }
      dom.video.load();

      recomputeCounts();
      recomputeAlerts();
      renderSpeedUI(0);
      renderCanvas(0);

      // Expose read-only state hook for automated browser verification
      window.__roadVisionState = () => ({
        totals: state.counts ? state.counts.totals : null,
        alertsSummary: state.alertsResult ? state.alertsResult.summary : null,
        line: state.countingLine,
        track104: state.scene.kinematics.get(104),
      });

      requestAnimationFrame(tick);
    } catch (err) {
      showError(
        `Unable to load precomputed scene data: ${err.message}. Serve docs/ over HTTP (e.g. python3 -m http.server 8080 -d docs).`
      );
    }
  }

  dom.video.addEventListener("loadeddata", () => {
    state.dirtyOverlay = true;
    renderCanvas(currentFrameIdx());
  });

  init();
})();
