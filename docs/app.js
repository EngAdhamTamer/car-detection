/*
 * RoadVision — static, browser-only demo.
 *
 * Detections come precomputed from the committed YOLOv8 + ByteTrack cache
 * (docs/data/demo.json, produced by tools/export_site_data.py). Everything a
 * visitor can change — the counting line and the alert thresholds — is
 * recomputed here in JavaScript, using a port of counting.py and alerts.py.
 */
(function () {
  "use strict";

  var A = window.RoadVisionAnalytics;
  var CLASS_COLORS = {
    car: "#38bdf8",
    truck: "#f59e0b",
    bus: "#fb923c",
    motorcycle: "#2dd4bf",
    person: "#a3e635",
  };
  var DATA = null;
  var FPS = 25;
  var FRAME_COUNT = 0;
  var DURATION = 0;

  var tracks = new Map();     // trackId -> [{frame_idx, timestamp, centroid, bbox, class_name}]
  var speeds = new Map();     // trackId -> Map(frame -> km/h)
  var kinematics = new Map(); // trackId -> {alignment, net_m, median_kmh, max_kmh, first_moving_frame, first_moving_ts}
  var trackClass = new Map();

  var state = {
    line: null,
    thresholds: null,
    counts: null,
    alerts: null,
    frame: 0,
    filter: "all",
    selectedAlertId: null,
    drag: null,
    lastComputeMs: 0,
  };

  var dom = {};
  var ctx = null;
  var rafId = null;

  // ---------- helpers ----------
  function $(id) { return document.getElementById(id); }
  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }
  function formatTime(seconds) {
    var s = Math.max(0, Number(seconds) || 0);
    var m = Math.floor(s / 60);
    var rest = s - m * 60;
    return String(m).padStart(2, "0") + ":" + rest.toFixed(1).padStart(4, "0");
  }
  function median(values) {
    if (!values.length) return null;
    var sorted = values.slice().sort(function (a, b) { return a - b; });
    var mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }
  function showError(message) {
    dom.errorText.textContent = message;
    dom.errorBanner.hidden = false;
  }

  // ---------- data ----------
  function buildStructures(payload) {
    DATA = payload;
    FPS = Number(payload.video.fps) || 25;
    FRAME_COUNT = payload.frames.length;
    DURATION = Number(payload.video.duration_s) || FRAME_COUNT / FPS;

    payload.tracks.forEach(function (t) {
      kinematics.set(t.id, {
        alignment: t.alignment,
        net_m: t.net_m,
        median_kmh: t.median_kmh,
        max_kmh: t.max_kmh,
        first_moving_frame: t.first_moving_frame,
        first_moving_ts: t.first_moving_ts,
      });
      trackClass.set(t.id, t.class);
    });

    payload.frames.forEach(function (row, fidx) {
      row.forEach(function (d) {
        var tid = d[0];
        if (!tracks.has(tid)) tracks.set(tid, []);
        tracks.get(tid).push({
          frame_idx: fidx,
          timestamp: fidx / FPS,
          centroid: [d[5], d[6]],
          bbox: [d[1], d[2], d[3], d[4]],
          class_name: trackClass.get(tid) || "car",
        });
        if (d[7] !== null && d[7] !== undefined) {
          if (!speeds.has(tid)) speeds.set(tid, new Map());
          speeds.get(tid).set(fidx, d[7]);
        }
      });
    });
  }

  // ---------- analytics ----------
  function recomputeLine() {
    var t0 = performance.now();
    state.counts = A.countLineCrossings(tracks, state.line, DATA.classes);
    state.lastComputeMs = performance.now() - t0;
    renderCounts(state.frame);
    renderTimelineMarkers();
    updateComputePill();
  }

  function recomputeAlerts() {
    var t0 = performance.now();
    state.alerts = A.evaluateAlerts(tracks, kinematics, speeds, state.thresholds, DATA.classes);
    state.lastComputeMs = performance.now() - t0;
    renderAlerts(state.frame);
    renderTimelineMarkers();
    renderRuleAvailability();
    updateComputePill();
  }

  function updateComputePill() {
    dom.pillCompute.textContent = "Analytics: " + state.lastComputeMs.toFixed(1) + " ms in browser";
  }

  // ---------- panels ----------
  function renderCounts(fidx) {
    var totals = state.counts.totals;
    var live = { "A->B": 0, "B->A": 0, total: 0 };
    var liveByClass = {};
    state.counts.events.forEach(function (e) {
      if (e.frame_idx > fidx) return;
      live[e.direction] += 1;
      live.total += 1;
      if (!liveByClass[e.class_name]) liveByClass[e.class_name] = 0;
      liveByClass[e.class_name] += 1;
    });

    dom.kpiAB.textContent = String(live["A->B"]);
    dom.kpiABTotal.textContent = "/ " + totals["A->B"] + " clip";
    dom.kpiBA.textContent = String(live["B->A"]);
    dom.kpiBATotal.textContent = "/ " + totals["B->A"] + " clip";
    dom.kpiTotal.textContent = String(live.total);
    dom.kpiTotalClip.textContent = "/ " + totals.total + " clip";

    var rows = "";
    DATA.classes.forEach(function (cls) {
      var c = totals.by_class[cls] || { "A->B": 0, "B->A": 0, total: 0 };
      var color = CLASS_COLORS[cls] || "#cbd5e1";
      var liveAB = 0;
      var liveBA = 0;
      var liveTotal = 0;
      state.counts.events.forEach(function (e) {
        if (e.frame_idx > fidx || e.class_name !== cls) return;
        if (e.direction === "A->B") liveAB += 1;
        else liveBA += 1;
        liveTotal += 1;
      });
      rows +=
        '<tr><td><span class="class-swatch" style="background:' + color + '"></span>' + cls + "</td>" +
        '<td class="num">' + liveAB + ' <span class="kpi-sub">/ ' + c["A->B"] + "</span></td>" +
        '<td class="num">' + liveBA + ' <span class="kpi-sub">/ ' + c["B->A"] + "</span></td>" +
        '<td class="num">' + liveTotal + ' <span class="kpi-sub">/ ' + c.total + "</span></td></tr>";
    });
    dom.countsTableBody.innerHTML = rows;
  }

  function renderCalibration(fidx) {
    var active = DATA.frames[fidx] || [];
    var activeSpeeds = [];
    active.forEach(function (d) {
      if (d[7] !== null && d[7] !== undefined) activeSpeeds.push(d[7]);
    });
    var activeMedian = median(activeSpeeds);
    dom.speedActiveMedian.textContent = activeMedian === null ? "Unavailable" : "~" + activeMedian.toFixed(1) + " km/h est.";

    var medians = [];
    var peaks = [];
    kinematics.forEach(function (k) {
      if (k.median_kmh !== null && k.median_kmh !== undefined) medians.push(k.median_kmh);
      if (k.max_kmh !== null && k.max_kmh !== undefined) peaks.push(k.max_kmh);
    });
    var clipMedian = median(medians);
    var clipPeak = peaks.length ? Math.max.apply(null, peaks) : null;
    dom.speedClipSummary.textContent =
      clipMedian === null ? "Unavailable" : "~" + clipMedian.toFixed(1) + " / ~" + clipPeak.toFixed(1) + " km/h est.";

    dom.calStatus.textContent = "Calibrated";
    dom.calReason.textContent =
      "Ground-plane scale: " + DATA.defaults.calibration.width_m + " m wide × " + DATA.defaults.calibration.length_m +
      " m long, dominant direction " + DATA.defaults.calibration.dominant_direction + ", calibrated carriageway only.";
  }

  function renderRuleAvailability() {
    var avail = state.alerts.rule_availability;
    var map = {
      "speed_limit": dom.availSpeedLimit,
      "excessive_speed": dom.availExcessive,
      "wrong_way": dom.availWrongWay,
      "restricted_zone": dom.availZone,
    };
    Object.keys(map).forEach(function (rule) {
      var el = map[rule];
      if (!el) return;
      var info = avail[rule];
      el.textContent = info.available ? "" : info.reason || "Unavailable";
      el.classList.toggle("rule-note-off", !info.available);
    });
  }

  function renderAlerts(fidx) {
    var alerts = state.alerts.alerts;
    var counts = { all: alerts.length, speed_limit: 0, excessive_speed: 0, wrong_way: 0, restricted_zone: 0 };
    alerts.forEach(function (a) { counts[a.rule] += 1; });

    dom.fcountAll.textContent = String(counts.all);
    dom.fcountSpeed.textContent = String(counts.speed_limit);
    dom.fcountExcessive.textContent = String(counts.excessive_speed);
    dom.fcountWrong.textContent = String(counts.wrong_way);
    dom.fcountZone.textContent = String(counts.restricted_zone);
    dom.alertsTotalBadge.textContent = alerts.length + (alerts.length === 1 ? " alert" : " alerts");

    var visible = alerts.filter(function (a) {
      return state.filter === "all" || a.rule === state.filter;
    });

    if (!visible.length) {
      dom.alertList.innerHTML = '<p class="helper-text">No alerts match this filter.</p>';
      return;
    }

    dom.alertList.innerHTML = visible
      .map(function (a) {
        var stateCls = a.frame_idx <= fidx ? "passed" : "upcoming";
        var selCls = state.selectedAlertId === a.id ? "selected" : "";
        var speedText = a.speed_kmh === null || a.speed_kmh === undefined ? "speed n/a" : "~" + a.speed_kmh.toFixed(1) + " km/h est.";
        return (
          '<button type="button" class="alert-item rule-' + a.rule + " " + stateCls + " " + selCls + '" data-alert-id="' + a.id + '" data-frame="' + a.frame_idx + '">' +
          '<div class="alert-top">' +
          '<span class="alert-rule ' + a.rule + '">' + a.rule_label + "</span>" +
          '<span class="alert-time mono">' + formatTime(a.timestamp) + " (f" + a.frame_idx + ")</span>" +
          "</div>" +
          '<div class="alert-meta mono"><span>Track #' + a.track_id + "</span><span>&bull;</span><span>" + a.class_name + "</span><span>&bull;</span><span>" + speedText + "</span></div>" +
          '<div class="alert-detail">' + a.detail + "</div>" +
          "</button>"
        );
      })
      .join("");
  }

  function renderTimelineMarkers() {
    if (!state.alerts) return;
    var html = state.alerts.alerts
      .map(function (a) {
        var left = clamp((a.timestamp / DURATION) * 100, 0, 100);
        return '<span class="timeline-marker ' + a.rule + '" style="left:' + left.toFixed(2) + '%" title="' + a.rule_label + " · " + formatTime(a.timestamp) + '"></span>';
      })
      .join("");
    dom.timelineMarkers.innerHTML = html;
  }

  function renderHud(fidx) {
    var row = DATA.frames[fidx] || [];
    dom.hudFrameInfo.textContent = "Frame " + String(fidx + 1).padStart(3, "0") + " / " + FRAME_COUNT + "  (" + formatTime(fidx / FPS) + " / " + formatTime(DURATION) + ")";
    dom.hudActive.textContent = row.length + " tracked";
    dom.timeReadout.textContent = formatTime(fidx / FPS) + " / " + formatTime(DURATION);
  }

  // ---------- canvas ----------
  function resizeCanvas() {
    var video = dom.video;
    var rect = video.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    var dpr = window.devicePixelRatio || 1;
    dom.canvas.width = Math.round(rect.width * dpr);
    dom.canvas.height = Math.round(rect.height * dpr);
    dom.canvas.style.width = rect.width + "px";
    dom.canvas.style.height = rect.height + "px";
    draw();
  }

  function sx() { return dom.canvas.width / DATA.video.width; }
  function sy() { return dom.canvas.height / DATA.video.height; }

  function drawChip(text, x, y, opts) {
    var o = opts || {};
    ctx.font = (o.bold === false ? "500 " : "600 ") + (o.size || 11) + "px ui-monospace, SFMono-Regular, Menlo, monospace";
    var padX = 5;
    var h = (o.size || 11) + 7;
    var w = ctx.measureText(text).width + padX * 2;
    var bx = clamp(x, 2, dom.canvas.width - w - 2);
    var by = Math.max(2, y - h);
    ctx.fillStyle = o.bg || "rgba(9, 14, 22, 0.82)";
    ctx.strokeStyle = o.border || "rgba(56, 189, 248, 0.55)";
    ctx.lineWidth = 1;
    if (ctx.roundRect) {
      ctx.beginPath();
      ctx.roundRect(bx, by, w, h, 3);
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.fillRect(bx, by, w, h);
      ctx.strokeRect(bx, by, w, h);
    }
    ctx.fillStyle = o.color || "#e8eef7";
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + padX, by + h / 2 + 0.5);
    return { x: bx, y: by, w: w, h: h };
  }

  function draw() {
    if (!DATA || !ctx) return;
    var W = dom.canvas.width;
    var H = dom.canvas.height;
    var scaleX = sx();
    var scaleY = sy();
    ctx.clearRect(0, 0, W, H);

    var fidx = state.frame;
    var row = DATA.frames[fidx] || [];

    // trails first so boxes sit on top
    if (dom.toggleTrails.checked) {
      row.forEach(function (d) {
        var tid = d[0];
        var obs = tracks.get(tid);
        if (!obs) return;
        var idx = obs.findIndex(function (o) { return o.frame_idx === fidx; });
        if (idx < 1) return;
        var start = Math.max(0, idx - 14);
        ctx.beginPath();
        for (var i = start; i <= idx; i += 1) {
          var p = obs[i].centroid;
          var px = p[0] * scaleX;
          var py = p[1] * scaleY;
          if (i === start) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // arrow head at the newest point
        if (idx > start) {
          var a = obs[idx - 1].centroid;
          var b = obs[idx].centroid;
          var ax = a[0] * scaleX;
          var ay = a[1] * scaleY;
          var bx2 = b[0] * scaleX;
          var by2 = b[1] * scaleY;
          var ang = Math.atan2(by2 - ay, bx2 - ax);
          ctx.beginPath();
          ctx.moveTo(bx2, by2);
          ctx.lineTo(bx2 - 7 * Math.cos(ang - 0.4), by2 - 7 * Math.sin(ang - 0.4));
          ctx.lineTo(bx2 - 7 * Math.cos(ang + 0.4), by2 - 7 * Math.sin(ang + 0.4));
          ctx.closePath();
          ctx.fillStyle = "rgba(56, 189, 248, 0.75)";
          ctx.fill();
        }
      });
    }

    // calibration quad
    if (dom.toggleCal.checked && DATA.defaults.calibration && DATA.defaults.calibration.points && DATA.defaults.calibration.points.length === 4) {
      var pts = DATA.defaults.calibration.points;
      ctx.beginPath();
      pts.forEach(function (p, i) {
        var px = p[0] * scaleX;
        var py = p[1] * scaleY;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.strokeStyle = "rgba(34, 211, 238, 0.85)";
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.fillStyle = "rgba(34, 211, 238, 0.08)";
      ctx.fill();
      pts.forEach(function (p) {
        ctx.beginPath();
        ctx.arc(p[0] * scaleX, p[1] * scaleY, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#22d3ee";
        ctx.fill();
      });
      drawChip(
        DATA.defaults.calibration.width_m + " m × " + DATA.defaults.calibration.length_m + " m (est. scale)",
        pts[0][0] * scaleX + 6,
        pts[0][1] * scaleY - 4,
        { border: "rgba(34, 211, 238, 0.5)", color: "#a5f3fc" }
      );
    }

    // restricted zone
    if (dom.toggleZone.checked && state.thresholds.restricted_polygon && state.thresholds.restricted_polygon.length >= 3) {
      var poly = state.thresholds.restricted_polygon;
      ctx.beginPath();
      poly.forEach(function (p, i) {
        var px = p[0] * scaleX;
        var py = p[1] * scaleY;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
      ctx.fill();
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2;
      ctx.stroke();
      var cxSum = 0;
      var topY = Infinity;
      poly.forEach(function (p) { cxSum += p[0]; if (p[1] < topY) topY = p[1]; });
      drawChip("RESTRICTED ZONE", (cxSum / poly.length) * scaleX - 46, topY * scaleY - 2, {
        border: "rgba(244, 63, 94, 0.6)",
        color: "#fecdd3",
      });
    }

    // boxes
    if (dom.toggleBoxes.checked) {
      row.forEach(function (d) {
        var tid = d[0];
        var x1 = d[1] * scaleX;
        var y1 = d[2] * scaleY;
        var x2 = d[3] * scaleX;
        var y2 = d[4] * scaleY;
        var cls = trackClass.get(tid) || "car";
        ctx.strokeStyle = CLASS_COLORS[cls] || "#38bdf8";
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

        var label = "#" + tid + " " + cls;
        if (d[7] !== null && d[7] !== undefined) label += " · ~" + Number(d[7]).toFixed(0) + " km/h est.";
        drawChip(label, x1, y1 - 1, { border: "rgba(56, 189, 248, 0.5)" });
      });
    }

    // counting line (emerald, so it never blends with the cyan vehicle trails)
    if (dom.toggleLine.checked && state.line) {
      var LINE_COLOR = "#10e691";
      var p1 = state.line.p1;
      var p2 = state.line.p2;
      var lp1x = p1[0] * scaleX;
      var lp1y = p1[1] * scaleY;
      var lp2x = p2[0] * scaleX;
      var lp2y = p2[1] * scaleY;

      ctx.beginPath();
      ctx.moveTo(lp1x, lp1y);
      ctx.lineTo(lp2x, lp2y);
      ctx.strokeStyle = LINE_COLOR;
      ctx.lineWidth = 3.2;
      ctx.stroke();

      var dx = lp2x - lp1x;
      var dy = lp2y - lp1y;
      var len = Math.hypot(dx, dy) || 1;
      var nx = -dy / len;
      var ny = dx / len;
      var mx = (lp1x + lp2x) * 0.5;
      var my = (lp1y + lp2y) * 0.5;

      drawChip("COUNT LINE", lp1x + dx * 0.66 - 40, lp1y + dy * 0.66 - ny * 18 - 6, {
        border: LINE_COLOR,
        color: LINE_COLOR,
      });

      drawChip("Side A", mx - nx * 26 - 20, my - ny * 26 + 12, { border: "rgba(16, 230, 145, 0.5)", color: "#a7f3d0" });
      drawChip("Side B", mx + nx * 26 - 20, my + ny * 26 + 12, { border: "rgba(16, 230, 145, 0.5)", color: "#a7f3d0" });

      // direction arrow (A -> B) across the line
      var ang = Math.atan2(ny, nx);
      ctx.save();
      ctx.translate(mx, my);
      ctx.rotate(ang);
      ctx.beginPath();
      ctx.moveTo(14, 0);
      ctx.lineTo(-2, -7);
      ctx.lineTo(-2, 7);
      ctx.closePath();
      ctx.fillStyle = LINE_COLOR;
      ctx.fill();
      ctx.restore();

      [[p1, "A", lp1x, lp1y], [p2, "B", lp2x, lp2y]].forEach(function (pair) {
        var px = pair[2];
        var py = pair[3];
        ctx.beginPath();
        ctx.arc(px, py, 8, 0, Math.PI * 2);
        ctx.fillStyle = LINE_COLOR;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#0b0f16";
        ctx.stroke();
        ctx.fillStyle = "#04120c";
        ctx.font = "700 10px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(pair[1], px, py + 0.5);
        ctx.textAlign = "left";
      });
    }

    // crossing points that have already happened
    if (state.counts && dom.toggleLine.checked) {
      state.counts.events.forEach(function (e) {
        if (e.frame_idx > fidx) return;
        var px = e.point[0] * scaleX;
        var py = e.point[1] * scaleY;
        ctx.beginPath();
        ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.fillStyle = e.direction === "A->B" ? "#34d399" : "#f472b6";
        ctx.fill();
      });
    }
  }

  // ---------- frame sync ----------
  function currentFrameFromVideo() {
    if (!DATA) return 0;
    return clamp(Math.round(dom.video.currentTime * FPS), 0, FRAME_COUNT - 1);
  }

  function setFrame(fidx) {
    var f = clamp(fidx, 0, FRAME_COUNT - 1);
    state.frame = f;
    renderHud(f);
    renderCounts(f);
    renderCalibration(f);
    renderAlerts(f);
    draw();
    dom.scrubber.value = String((f / Math.max(1, FRAME_COUNT - 1)) * 100);
  }

  function tick() {
    if (!dom.video.paused && !dom.video.ended) {
      var f = currentFrameFromVideo();
      if (f !== state.frame) setFrame(f);
    }
    rafId = requestAnimationFrame(tick);
  }

  // ---------- interaction ----------
  function videoPoint(evt) {
    var rect = dom.canvas.getBoundingClientRect();
    return [
      (evt.clientX - rect.left) * (DATA.video.width / rect.width),
      (evt.clientY - rect.top) * (DATA.video.height / rect.height),
    ];
  }

  function distanceToSegment(p, a, b) {
    var vx = b[0] - a[0];
    var vy = b[1] - a[1];
    var wx = p[0] - a[0];
    var wy = p[1] - a[1];
    var lenSq = vx * vx + vy * vy;
    if (lenSq < 1e-9) return Math.hypot(wx, wy);
    var t = clamp((wx * vx + wy * vy) / lenSq, 0, 1);
    return Math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy));
  }

  function onPointerDown(evt) {
    if (!state.line) return;
    var p = videoPoint(evt);
    var tol = 22;
    var d1 = Math.hypot(p[0] - state.line.p1[0], p[1] - state.line.p1[1]);
    var d2 = Math.hypot(p[0] - state.line.p2[0], p[1] - state.line.p2[1]);

    if (d1 <= tol) state.drag = { kind: "p1" };
    else if (d2 <= tol) state.drag = { kind: "p2" };
    else if (distanceToSegment(p, state.line.p1, state.line.p2) <= 14) {
      state.drag = { kind: "line", start: p, origin: { p1: state.line.p1.slice(), p2: state.line.p2.slice() } };
    } else return;

    dom.canvas.setPointerCapture(evt.pointerId);
    dom.canvas.style.cursor = "grabbing";
    evt.preventDefault();
  }

  function onPointerMove(evt) {
    if (!state.line) return;
    var p = videoPoint(evt);

    if (!state.drag) {
      var d1 = Math.hypot(p[0] - state.line.p1[0], p[1] - state.line.p1[1]);
      var d2 = Math.hypot(p[0] - state.line.p2[0], p[1] - state.line.p2[1]);
      dom.canvas.style.cursor =
        d1 <= 22 || d2 <= 22 ? "grab" : distanceToSegment(p, state.line.p1, state.line.p2) <= 14 ? "grab" : "default";
      return;
    }

    if (state.drag.kind === "p1") {
      state.line.p1 = [clamp(p[0], 0, DATA.video.width), clamp(p[1], 0, DATA.video.height)];
    } else if (state.drag.kind === "p2") {
      state.line.p2 = [clamp(p[0], 0, DATA.video.width), clamp(p[1], 0, DATA.video.height)];
    } else {
      var dx = p[0] - state.drag.start[0];
      var dy = p[1] - state.drag.start[1];
      state.line.p1 = [
        clamp(state.drag.origin.p1[0] + dx, 0, DATA.video.width),
        clamp(state.drag.origin.p1[1] + dy, 0, DATA.video.height),
      ];
      state.line.p2 = [
        clamp(state.drag.origin.p2[0] + dx, 0, DATA.video.width),
        clamp(state.drag.origin.p2[1] + dy, 0, DATA.video.height),
      ];
    }

    var len = Math.hypot(state.line.p2[0] - state.line.p1[0], state.line.p2[1] - state.line.p1[1]);
    if (len >= 4) {
      recomputeLine();
      draw();
    }
    evt.preventDefault();
  }

  function onPointerUp() {
    if (!state.drag) return;
    state.drag = null;
    dom.canvas.style.cursor = "default";
    recomputeLine();
    draw();
  }

  // ---------- wiring ----------
  function cacheDom() {
    dom.video = $("video-player");
    dom.canvas = $("overlay-canvas");
    dom.stage = $("video-stage");
    dom.hudFrameInfo = $("hud-frame-info");
    dom.hudActive = $("hud-active-objects");
    dom.timeReadout = $("time-readout");
    dom.scrubber = $("video-scrubber");
    dom.timelineMarkers = $("alert-timeline-markers");
    dom.btnPlay = $("btn-play-pause");
    dom.btnFirst = $("btn-frame-first");
    dom.btnBack = $("btn-step-back");
    dom.btnFwd = $("btn-step-fwd");
    dom.selectRate = $("select-rate");
    dom.kpiAB = $("kpi-ab-live");
    dom.kpiABTotal = $("kpi-ab-total");
    dom.kpiBA = $("kpi-ba-live");
    dom.kpiBATotal = $("kpi-ba-total");
    dom.kpiTotal = $("kpi-total-live");
    dom.kpiTotalClip = $("kpi-total-clip");
    dom.countsTableBody = $("counts-table-body");
    dom.speedActiveMedian = $("speed-active-median");
    dom.speedClipSummary = $("speed-clip-summary");
    dom.calStatus = $("cal-status-badge");
    dom.calReason = $("cal-reason-text");
    dom.alertList = $("alert-list");
    dom.alertsTotalBadge = $("alerts-total-badge");
    dom.fcountAll = $("fcount-all");
    dom.fcountSpeed = $("fcount-speed_limit");
    dom.fcountExcessive = $("fcount-excessive_speed");
    dom.fcountWrong = $("fcount-wrong_way");
    dom.fcountZone = $("fcount-restricted_zone");
    dom.availSpeedLimit = $("avail-speed-limit");
    dom.availExcessive = $("avail-excessive-speed");
    dom.availWrongWay = $("avail-wrong-way");
    dom.availZone = $("avail-restricted-zone");
    dom.inputSpeedLimit = $("input-speed-limit");
    dom.inputExcessive = $("input-excessive-speed");
    dom.ruleSpeedLimit = $("rule-speed-limit");
    dom.ruleExcessive = $("rule-excessive-speed");
    dom.ruleWrongWay = $("rule-wrong-way");
    dom.ruleZone = $("rule-restricted-zone");
    dom.toggleBoxes = $("toggle-boxes");
    dom.toggleTrails = $("toggle-trails");
    dom.toggleLine = $("toggle-line");
    dom.toggleCal = $("toggle-cal");
    dom.toggleZone = $("toggle-zone");
    dom.btnReset = $("btn-reset-defaults");
    dom.pillCompute = $("pill-compute");
    dom.detExecution = $("text-det-execution");
    dom.errorBanner = $("error-banner");
    dom.errorText = $("error-banner-text");
    dom.btnDismissError = $("btn-dismiss-error");
    dom.filterBar = document.querySelector(".filter-bar");
  }

  function readThresholdInputs() {
    var limit = parseFloat(dom.inputSpeedLimit.value);
    var excessive = parseFloat(dom.inputExcessive.value);
    if (!isFinite(limit) || limit <= 0) limit = 55;
    if (!isFinite(excessive) || excessive <= 0) excessive = 70;
    if (excessive < limit) excessive = limit;
    return {
      speed_limit_kmh: limit,
      excessive_speed_kmh: excessive,
      restricted_polygon: DATA.defaults.alerts.restricted_polygon,
      enable_speed_limit: dom.ruleSpeedLimit.checked,
      enable_excessive_speed: dom.ruleExcessive.checked,
      enable_wrong_way: dom.ruleWrongWay.checked,
      enable_restricted_zone: dom.ruleZone.checked,
    };
  }

  function wire() {
    dom.btnPlay.addEventListener("click", function () {
      if (dom.video.paused) dom.video.play();
      else dom.video.pause();
    });
    dom.video.addEventListener("play", function () { dom.btnPlay.textContent = "Pause"; });
    dom.video.addEventListener("pause", function () { dom.btnPlay.textContent = "Play"; });

    dom.btnFirst.addEventListener("click", function () {
      dom.video.pause();
      dom.video.currentTime = 0;
      setFrame(0);
    });
    dom.btnBack.addEventListener("click", function () {
      dom.video.pause();
      var f = clamp(state.frame - 1, 0, FRAME_COUNT - 1);
      dom.video.currentTime = f / FPS;
      setFrame(f);
    });
    dom.btnFwd.addEventListener("click", function () {
      dom.video.pause();
      var f = clamp(state.frame + 1, 0, FRAME_COUNT - 1);
      dom.video.currentTime = f / FPS;
      setFrame(f);
    });
    dom.selectRate.addEventListener("change", function () {
      dom.video.playbackRate = parseFloat(dom.selectRate.value) || 1;
    });
    dom.scrubber.addEventListener("input", function () {
      var pct = parseFloat(dom.scrubber.value) / 100;
      var t = pct * DURATION;
      dom.video.currentTime = t;
      setFrame(Math.round(t * FPS));
    });

    dom.video.addEventListener("seeked", function () { setFrame(currentFrameFromVideo()); });
    dom.video.addEventListener("loadedmetadata", function () {
      DURATION = dom.video.duration || DURATION;
      resizeCanvas();
    });

    dom.canvas.addEventListener("pointerdown", onPointerDown);
    dom.canvas.addEventListener("pointermove", onPointerMove);
    dom.canvas.addEventListener("pointerup", onPointerUp);
    dom.canvas.addEventListener("pointercancel", onPointerUp);

    [dom.toggleBoxes, dom.toggleTrails, dom.toggleLine, dom.toggleCal, dom.toggleZone].forEach(function (el) {
      el.addEventListener("change", draw);
    });

    dom.inputSpeedLimit.addEventListener("input", function () {
      state.thresholds = readThresholdInputs();
      recomputeAlerts();
      draw();
    });
    dom.inputExcessive.addEventListener("input", function () {
      state.thresholds = readThresholdInputs();
      recomputeAlerts();
      draw();
    });
    [dom.ruleSpeedLimit, dom.ruleExcessive, dom.ruleWrongWay, dom.ruleZone].forEach(function (el) {
      el.addEventListener("change", function () {
        state.thresholds = readThresholdInputs();
        recomputeAlerts();
        draw();
      });
    });

    dom.btnReset.addEventListener("click", function () {
      state.line = {
        p1: DATA.defaults.counting_line.p1.slice(),
        p2: DATA.defaults.counting_line.p2.slice(),
      };
      dom.inputSpeedLimit.value = String(DATA.defaults.alerts.speed_limit_kmh);
      dom.inputExcessive.value = String(DATA.defaults.alerts.excessive_speed_kmh);
      state.thresholds = readThresholdInputs();
      recomputeLine();
      recomputeAlerts();
      draw();
    });

    dom.filterBar.addEventListener("click", function (evt) {
      var btn = evt.target.closest(".filter-pill");
      if (!btn) return;
      state.filter = btn.getAttribute("data-filter");
      Array.prototype.forEach.call(dom.filterBar.querySelectorAll(".filter-pill"), function (el) {
        el.classList.toggle("active", el === btn);
      });
      renderAlerts(state.frame);
    });

    dom.alertList.addEventListener("click", function (evt) {
      var item = evt.target.closest(".alert-item");
      if (!item) return;
      var frame = parseInt(item.getAttribute("data-frame"), 10);
      state.selectedAlertId = item.getAttribute("data-alert-id");
      dom.video.pause();
      dom.video.currentTime = frame / FPS;
      setFrame(frame);
    });

    dom.btnDismissError.addEventListener("click", function () { dom.errorBanner.hidden = true; });

    window.addEventListener("resize", resizeCanvas);
    if (window.ResizeObserver) new ResizeObserver(resizeCanvas).observe(dom.stage);

    document.addEventListener("keydown", function (evt) {
      if (evt.target && /INPUT|SELECT|TEXTAREA/.test(evt.target.tagName)) return;
      if (evt.code === "Space") { evt.preventDefault(); dom.btnPlay.click(); }
      else if (evt.code === "ArrowRight") { evt.preventDefault(); dom.btnFwd.click(); }
      else if (evt.code === "ArrowLeft") { evt.preventDefault(); dom.btnBack.click(); }
    });
  }

  function start() {
    cacheDom();
    ctx = dom.canvas.getContext("2d");
    wire();

    fetch("data/demo.json")
      .then(function (r) {
        if (!r.ok) throw new Error("Could not load demo.json (" + r.status + ")");
        return r.json();
      })
      .then(function (payload) {
        buildStructures(payload);
        state.line = {
          p1: payload.defaults.counting_line.p1.slice(),
          p2: payload.defaults.counting_line.p2.slice(),
        };
        state.thresholds = {
          speed_limit_kmh: payload.defaults.alerts.speed_limit_kmh,
          excessive_speed_kmh: payload.defaults.alerts.excessive_speed_kmh,
          restricted_polygon: payload.defaults.alerts.restricted_polygon,
          enable_speed_limit: true,
          enable_excessive_speed: true,
          enable_wrong_way: true,
          enable_restricted_zone: true,
        };
        dom.inputSpeedLimit.value = String(state.thresholds.speed_limit_kmh);
        dom.inputExcessive.value = String(state.thresholds.excessive_speed_kmh);
        dom.detExecution.textContent =
          "Loaded from the committed YOLOv8n + ByteTrack cache: " + payload.video.frame_count + " frames, " +
          payload.tracks.length + " unique tracks, " + (payload.pipeline && payload.pipeline.unique_tracks ? "" : "") +
          "tracked offline once and replayed here frame by frame.";

        dom.video.src = "media/sample_traffic.mp4";
        recomputeLine();
        recomputeAlerts();
        setFrame(0);
        tick();
      })
      .catch(function (err) {
        showError("Failed to load the demo data: " + err.message);
      });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
