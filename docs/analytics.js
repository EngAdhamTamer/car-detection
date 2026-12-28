/* RoadVision Client-Side Analytics Engine (exact JS port of counting.py & alerts.py).
 * Zero external dependencies. Runs identically in browsers (window.RoadVisionAnalytics)
 * and Node.js (module.exports) for automated parity verification against Python.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.RoadVisionAnalytics = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  /**
   * Expand compact scene_data.json into fast in-memory structures:
   * - frames: [{ frame_idx, timestamp, detections: [{ track_id, class_name, bbox, centroid }] }]
   * - tracks: Map<track_id, Array<{ frame_idx, timestamp, class_name, bbox, centroid }>>
   * - kinematics: Map<track_id, { median_speed_kmh, max_speed_kmh, direction_alignment,
   *                               net_displacement_m, first_moving_frame, first_moving_timestamp,
   *                               frame_speeds: Map<frame_idx, speed_kmh> }>
   * - frameSpeeds: Map<frame_idx, Map<track_id, speed_kmh>>
   */
  function unpackSceneData(bundle) {
    const classes = bundle.classes || ["car", "motorcycle", "bus", "truck", "person"];
    const frames = [];
    const tracks = new Map();

    for (const rawFrame of bundle.frames) {
      const fidx = rawFrame[0];
      const ts = rawFrame[1];
      const rawDets = rawFrame[2];
      const detections = new Array(rawDets.length);

      for (let i = 0; i < rawDets.length; i++) {
        const d = rawDets[i];
        const tid = d[0];
        const clsName = classes[d[1]];
        const det = {
          track_id: tid,
          class_name: clsName,
          bbox: [d[2], d[3], d[4], d[5]],
          centroid: [d[6], d[7]],
        };
        detections[i] = det;

        let arr = tracks.get(tid);
        if (!arr) {
          arr = [];
          tracks.set(tid, arr);
        }
        arr.push({
          frame_idx: fidx,
          timestamp: ts,
          class_name: clsName,
          bbox: det.bbox,
          centroid: det.centroid,
        });
      }

      frames.push({ frame_idx: fidx, timestamp: ts, detections });
    }

    const kinematics = new Map();
    const frameSpeeds = new Map();
    const rawKin = bundle.kinematics || {};
    for (const tidStr of Object.keys(rawKin)) {
      const tid = Number(tidStr);
      const k = rawKin[tidStr];
      const fsMap = new Map();
      if (Array.isArray(k.fs)) {
        for (let i = 0; i < k.fs.length; i++) {
          const fidx = k.fs[i][0];
          const spd = k.fs[i][1];
          fsMap.set(fidx, spd);
          let fMap = frameSpeeds.get(fidx);
          if (!fMap) {
            fMap = new Map();
            frameSpeeds.set(fidx, fMap);
          }
          fMap.set(tid, spd);
        }
      }
      kinematics.set(tid, {
        median_speed_kmh: k.med,
        max_speed_kmh: k.max,
        direction_alignment: k.align,
        net_displacement_m: k.disp,
        first_moving_frame: k.f_mov,
        first_moving_timestamp: k.t_mov,
        frame_speeds: fsMap,
      });
    }

    return {
      video: bundle.video,
      classes,
      pipeline: bundle.pipeline,
      defaults: bundle.defaults,
      reference: bundle.reference || null,
      frames,
      tracks,
      kinematics,
      frameSpeeds,
    };
  }

  // ---- Exact port of counting.py ----

  function signedDistanceToLine(pt, p1, p2) {
    const lx = p2[0] - p1[0];
    const ly = p2[1] - p1[1];
    const length = Math.hypot(lx, ly);
    if (length < 1e-9) return 0.0;
    const cross = lx * (pt[1] - p1[1]) - ly * (pt[0] - p1[0]);
    return cross / length;
  }

  function segmentsIntersect(a1, a2, b1, b2, endpointMargin) {
    const margin = endpointMargin === undefined ? 0.02 : endpointMargin;
    const ax = a2[0] - a1[0];
    const ay = a2[1] - a1[1];
    const bx = b2[0] - b1[0];
    const by = b2[1] - b1[1];
    const denom = ax * by - ay * bx;
    if (Math.abs(denom) < 1e-9) return null;

    const cx = b1[0] - a1[0];
    const cy = b1[1] - a1[1];
    const t = (cx * by - cy * bx) / denom;
    const u = (cx * ay - cy * ax) / denom;

    if (t >= -1e-6 && t <= 1.0 + 1e-6 && u >= -margin && u <= 1.0 + margin) {
      const ix = Math.round((a1[0] + t * ax) * 10) / 10;
      const iy = Math.round((a1[1] + t * ay) * 10) / 10;
      return [ix, iy];
    }
    return null;
  }

  function countLineCrossings(tracks, line, classes, deadbandPx) {
    const deadband = deadbandPx === undefined ? 3.0 : deadbandPx;
    const classList = classes || ["car", "motorcycle", "bus", "truck", "person"];
    const p1 = line.p1;
    const p2 = line.p2;

    const events = [];
    const byClass = {};
    for (const c of classList) {
      byClass[c] = { "A->B": 0, "B->A": 0, total: 0 };
    }
    let totalAB = 0;
    let totalBA = 0;

    for (const [trackId, obs] of tracks.entries()) {
      if (obs.length < 2) continue;

      const countedDirs = new Set();
      let lastConfirmedSide = null;
      let lastConfirmedPt = null;

      for (let i = 0; i < obs.length; i++) {
        const item = obs[i];
        const pt = item.centroid;
        const dist = signedDistanceToLine(pt, p1, p2);

        let curSide = null;
        if (dist <= -deadband) curSide = "A";
        else if (dist >= deadband) curSide = "B";
        if (curSide === null) continue;

        if (lastConfirmedSide !== null && curSide !== lastConfirmedSide && lastConfirmedPt !== null) {
          const hit = segmentsIntersect(lastConfirmedPt, pt, p1, p2, 0.02);
          if (hit !== null) {
            const direction = lastConfirmedSide === "A" ? "A->B" : "B->A";
            if (!countedDirs.has(direction)) {
              countedDirs.add(direction);
              const clsName = item.class_name;
              if (!byClass[clsName]) {
                byClass[clsName] = { "A->B": 0, "B->A": 0, total: 0 };
              }
              byClass[clsName][direction] += 1;
              byClass[clsName].total += 1;
              if (direction === "A->B") totalAB += 1;
              else totalBA += 1;

              events.push({
                track_id: trackId,
                class_name: clsName,
                direction,
                frame_idx: item.frame_idx,
                timestamp: Math.round(item.timestamp * 1000) / 1000,
                point: hit,
              });
            }
          }
        }

        lastConfirmedSide = curSide;
        lastConfirmedPt = pt;
      }
    }

    events.sort((a, b) => a.frame_idx - b.frame_idx || a.track_id - b.track_id);

    return {
      line: { p1: [p1[0], p1[1]], p2: [p2[0], p2[1]] },
      totals: {
        "A->B": totalAB,
        "B->A": totalBA,
        total: totalAB + totalBA,
        by_class: byClass,
      },
      events,
    };
  }

  // ---- Exact port of alerts.py (including cv2.pointPolygonTest >= 0 semantics) ----

  function pointOnSegment(px, py, ax, ay, bx, by) {
    const cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    if (Math.abs(cross) > 1e-6) return false;
    const minX = Math.min(ax, bx) - 1e-6;
    const maxX = Math.max(ax, bx) + 1e-6;
    const minY = Math.min(ay, by) - 1e-6;
    const maxY = Math.max(ay, by) + 1e-6;
    return px >= minX && px <= maxX && py >= minY && py <= maxY;
  }

  function pointInPolygonInclusive(px, py, polygon) {
    const n = polygon.length;
    if (n < 3) return false;
    let inside = false;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = polygon[i][0], yi = polygon[i][1];
      const xj = polygon[j][0], yj = polygon[j][1];
      if (pointOnSegment(px, py, xi, yi, xj, yj)) return true;
      const intersect = ((yi > py) !== (yj > py)) &&
        (px < ((xj - xi) * (py - yi)) / (yj - yi) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function formatCompactNumber(v) {
    // Mirrors Python's {:g} formatting for clean threshold display
    return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(6)));
  }

  function evaluateAlerts(tracks, kinematics, config) {
    const speedLimit = Number(config.speed_limit_kmh);
    const excessiveLimit = Number(config.excessive_speed_kmh);
    const polygon = config.restricted_polygon || [];
    const enableSpeed = config.enable_speed_limit !== false;
    const enableExcessive = config.enable_excessive_speed !== false;
    const enableWrongWay = config.enable_wrong_way !== false;
    const enableZone = config.enable_restricted_zone !== false;
    const minSpeedFrames = Math.max(1, Number(config.min_speed_frames ?? 8));
    const minZoneFrames = Math.max(1, Number(config.min_zone_frames ?? 3));
    const wrongWayThresh = Number(config.wrong_way_alignment_threshold ?? -0.55);

    const hasPoly = enableZone && polygon.length >= 3;
    let minPx = Infinity, maxPx = -Infinity, minPy = Infinity, maxPy = -Infinity;
    if (hasPoly) {
      for (const p of polygon) {
        if (p[0] < minPx) minPx = p[0];
        if (p[0] > maxPx) maxPx = p[0];
        if (p[1] < minPy) minPy = p[1];
        if (p[1] > maxPy) maxPy = p[1];
      }
    }

    const alerts = [];

    for (const [trackId, obs] of tracks.entries()) {
      if (!obs.length) continue;
      const clsName = obs[0].class_name;
      const kin = kinematics ? kinematics.get(trackId) : null;
      const frameSpeeds = kin ? kin.frame_speeds : null;

      // Rules 1 & 2: Speed limit & Excessive speed
      if (kin && frameSpeeds) {
        const overLimit = [];
        const overExcessive = [];

        for (let i = 0; i < obs.length; i++) {
          const item = obs[i];
          const spd = frameSpeeds.get(item.frame_idx);
          if (spd === undefined || spd === null) continue;
          if (spd > excessiveLimit) {
            overExcessive.push([item.frame_idx, item.timestamp, spd]);
          }
          if (spd > speedLimit) {
            overLimit.push([item.frame_idx, item.timestamp, spd]);
          }
        }

        if (enableExcessive && overExcessive.length >= minSpeedFrames) {
          let peak = overExcessive[0];
          for (let i = 1; i < overExcessive.length; i++) {
            if (overExcessive[i][2] > peak[2]) peak = overExcessive[i];
          }
          const peakSpd = Math.round(peak[2] * 10) / 10;
          alerts.push({
            id: `excessive_speed-${trackId}-${peak[0]}`,
            rule: "excessive_speed",
            rule_label: "Excessive Speed",
            severity: "critical",
            track_id: trackId,
            class_name: clsName,
            frame_idx: peak[0],
            timestamp: Math.round(peak[1] * 1000) / 1000,
            speed_kmh: peakSpd,
            speed_is_estimated: true,
            detail: `Est. ${peakSpd.toFixed(1)} km/h exceeded excessive limit (${formatCompactNumber(excessiveLimit)} km/h)`,
          });
        } else if (enableSpeed && overLimit.length >= minSpeedFrames) {
          let peak = overLimit[0];
          for (let i = 1; i < overLimit.length; i++) {
            if (overLimit[i][2] > peak[2]) peak = overLimit[i];
          }
          const peakSpd = Math.round(peak[2] * 10) / 10;
          alerts.push({
            id: `speed_limit-${trackId}-${peak[0]}`,
            rule: "speed_limit",
            rule_label: "Speed Limit Exceeded",
            severity: "warning",
            track_id: trackId,
            class_name: clsName,
            frame_idx: peak[0],
            timestamp: Math.round(peak[1] * 1000) / 1000,
            speed_kmh: peakSpd,
            speed_is_estimated: true,
            detail: `Est. ${peakSpd.toFixed(1)} km/h exceeded speed limit (${formatCompactNumber(speedLimit)} km/h)`,
          });
        }

        // Rule 3: Wrong-way travel against calibrated dominant direction
        const alignment = kin.direction_alignment;
        if (enableWrongWay && alignment !== null && alignment !== undefined && alignment < wrongWayThresh) {
          let triggerFrame = kin.first_moving_frame;
          let triggerTs = kin.first_moving_timestamp;
          if (triggerFrame === null || triggerFrame === undefined || triggerTs === null || triggerTs === undefined) {
            const mid = obs[Math.floor(obs.length / 2)];
            triggerFrame = mid.frame_idx;
            triggerTs = mid.timestamp;
          }
          let spdAtFrame = frameSpeeds.get(triggerFrame);
          if (spdAtFrame === undefined || spdAtFrame === null) {
            spdAtFrame = kin.median_speed_kmh;
          }
          const hasSpd = spdAtFrame !== null && spdAtFrame !== undefined;
          alerts.push({
            id: `wrong_way-${trackId}-${triggerFrame}`,
            rule: "wrong_way",
            rule_label: "Wrong-Way Travel",
            severity: "critical",
            track_id: trackId,
            class_name: clsName,
            frame_idx: triggerFrame,
            timestamp: Math.round(triggerTs * 1000) / 1000,
            speed_kmh: hasSpd ? Math.round(spdAtFrame * 10) / 10 : null,
            speed_is_estimated: hasSpd,
            detail: `Sustained movement (${Number(kin.net_displacement_m || 0).toFixed(1)} m) against calibrated dominant direction`,
          });
        }
      }

      // Rule 4: Restricted zone polygon entry
      if (hasPoly) {
        let consecutiveInside = 0;
        let entryObs = null;
        for (let i = 0; i < obs.length; i++) {
          const item = obs[i];
          const b = item.bbox;
          const gx = 0.5 * (b[0] + b[2]);
          const gy = b[3];
          const inside =
            gx >= minPx &&
            gx <= maxPx &&
            gy >= minPy &&
            gy <= maxPy &&
            pointInPolygonInclusive(gx, gy, polygon);

          if (inside) {
            consecutiveInside += 1;
            if (entryObs === null) entryObs = item;
            if (consecutiveInside >= minZoneFrames) {
              const eFidx = entryObs.frame_idx;
              const eTs = entryObs.timestamp;
              let eSpd = frameSpeeds ? frameSpeeds.get(eFidx) : null;
              if ((eSpd === undefined || eSpd === null) && kin) {
                eSpd = kin.median_speed_kmh;
              }
              const hasSpd = eSpd !== null && eSpd !== undefined;
              alerts.push({
                id: `restricted_zone-${trackId}-${eFidx}`,
                rule: "restricted_zone",
                rule_label: "Restricted Zone Entry",
                severity: "high",
                track_id: trackId,
                class_name: clsName,
                frame_idx: eFidx,
                timestamp: Math.round(eTs * 1000) / 1000,
                speed_kmh: hasSpd ? Math.round(eSpd * 10) / 10 : null,
                speed_is_estimated: hasSpd,
                detail: "Road-contact point entered user-defined restricted polygon",
              });
              break;
            }
          } else {
            consecutiveInside = 0;
            entryObs = null;
          }
        }
      }
    }

    alerts.sort((a, b) => {
      if (a.frame_idx !== b.frame_idx) return a.frame_idx - b.frame_idx;
      if (a.track_id !== b.track_id) return a.track_id - b.track_id;
      return a.rule < b.rule ? -1 : a.rule > b.rule ? 1 : 0;
    });

    const byRule = {
      speed_limit: 0,
      excessive_speed: 0,
      wrong_way: 0,
      restricted_zone: 0,
    };
    for (const a of alerts) {
      if (byRule[a.rule] !== undefined) byRule[a.rule] += 1;
    }

    return {
      alerts,
      summary: {
        total: alerts.length,
        by_rule: byRule,
      },
    };
  }

  function computeClipSpeedSummary(kinematics) {
    const medians = [];
    const peaks = [];
    for (const k of kinematics.values()) {
      if (typeof k.median_speed_kmh === "number") medians.push(k.median_speed_kmh);
      if (typeof k.max_speed_kmh === "number") peaks.push(k.max_speed_kmh);
    }
    if (!medians.length) return { median: null, peak: null };
    medians.sort((a, b) => a - b);
    const clipMed = medians[Math.floor(medians.length / 2)];
    const clipPeak = Math.max.apply(null, peaks);
    return {
      median: Math.round(clipMed * 10) / 10,
      peak: Math.round(clipPeak * 10) / 10,
    };
  }

  return {
    unpackSceneData,
    countLineCrossings,
    evaluateAlerts,
    computeClipSpeedSummary,
  };
});
