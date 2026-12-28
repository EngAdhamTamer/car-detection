/*
 * RoadVision analytics — a faithful JavaScript port of the Python modules
 * counting.py and alerts.py, so the static page reproduces the server's numbers
 * exactly (verified against the exported reference values in demo.json).
 */
(function (global) {
  "use strict";

  function signedDistanceToLine(pt, p1, p2) {
    const lx = p2[0] - p1[0];
    const ly = p2[1] - p1[1];
    const length = Math.sqrt(lx * lx + ly * ly);
    if (length < 1e-9) return 0;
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
      return [Math.round((a1[0] + t * ax) * 10) / 10, Math.round((a1[1] + t * ay) * 10) / 10];
    }
    return null;
  }

  /**
   * Directional line-crossing counter (port of counting.count_line_crossings).
   * tracks: Map<trackId, Array<{frame_idx, centroid:[x,y], class_name}>>
   */
  function countLineCrossings(tracks, line, classes, deadbandPx) {
    const deadband = deadbandPx === undefined ? 3.0 : deadbandPx;
    const p1 = line.p1;
    const p2 = line.p2;
    const events = [];

    const byClass = {};
    (classes || []).forEach(function (name) {
      byClass[name] = { "A->B": 0, "B->A": 0, total: 0 };
    });

    let totalAB = 0;
    let totalBA = 0;

    tracks.forEach(function (obs, trackId) {
      if (!obs || obs.length < 2) return;

      const countedDirs = new Set();
      let lastConfirmedSide = null;
      let lastConfirmedPt = null;

      for (let i = 0; i < obs.length; i += 1) {
        const item = obs[i];
        const pt = [Number(item.centroid[0]), Number(item.centroid[1])];
        const dist = signedDistanceToLine(pt, p1, p2);

        let curSide = null;
        if (dist <= -deadband) curSide = "A";
        else if (dist >= deadband) curSide = "B";

        if (curSide === null) continue;

        if (lastConfirmedSide !== null && curSide !== lastConfirmedSide && lastConfirmedPt !== null) {
          const hit = segmentsIntersect(lastConfirmedPt, pt, p1, p2);
          if (hit !== null) {
            const direction = lastConfirmedSide === "A" ? "A->B" : "B->A";
            if (!countedDirs.has(direction)) {
              countedDirs.add(direction);
              const clsName = String(item.class_name);
              if (!byClass[clsName]) byClass[clsName] = { "A->B": 0, "B->A": 0, total: 0 };
              byClass[clsName][direction] += 1;
              byClass[clsName].total += 1;
              if (direction === "A->B") totalAB += 1;
              else totalBA += 1;

              events.push({
                track_id: Number(trackId),
                class_name: clsName,
                direction: direction,
                frame_idx: Number(item.frame_idx),
                timestamp: Math.round(Number(item.timestamp) * 1000) / 1000,
                point: hit,
              });
            }
          }
        }

        lastConfirmedSide = curSide;
        lastConfirmedPt = pt;
      }
    });

    events.sort(function (a, b) {
      return a.frame_idx - b.frame_idx || a.track_id - b.track_id;
    });

    return {
      line: { p1: [p1[0], p1[1]], p2: [p2[0], p2[1]] },
      totals: { "A->B": totalAB, "B->A": totalBA, total: totalAB + totalBA, by_class: byClass },
      events: events,
    };
  }

  function pointInPolygon(pt, polygon) {
    const x = pt[0];
    const y = pt[1];
    let inside = false;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
      const xi = polygon[i][0];
      const yi = polygon[i][1];
      const xj = polygon[j][0];
      const yj = polygon[j][1];
      const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
      if (intersect) inside = !inside;
    }
    if (inside) return true;

    // Treat points on an edge as inside, matching cv2.pointPolygonTest(...) >= 0.
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
      const ax = polygon[j][0];
      const ay = polygon[j][1];
      const bx = polygon[i][0];
      const by = polygon[i][1];
      const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
      if (Math.abs(cross) > 0.5) continue;
      const dot = (x - ax) * (bx - ax) + (y - ay) * (by - ay);
      if (dot < 0) continue;
      const lenSq = (bx - ax) * (bx - ax) + (by - ay) * (by - ay);
      if (dot > lenSq) continue;
      return true;
    }
    return false;
  }

  /**
   * Safety rules engine (port of alerts.evaluate_alerts).
   * tracks: Map<id, obs[]>; kinematics: Map<id, {alignment, net_m, median_kmh, max_kmh, first_moving_frame, first_moving_ts}>;
   * speeds: Map<id, Map<frame, kmh>>  (per-frame calibrated speed)
   */
  function evaluateAlerts(tracks, kinematics, speeds, thresholds, classes) {
    const opts = thresholds || {};
    const speedLimit = Number(opts.speed_limit_kmh !== undefined ? opts.speed_limit_kmh : 55);
    const excessive = Number(opts.excessive_speed_kmh !== undefined ? opts.excessive_speed_kmh : 70);
    const polygon = opts.restricted_polygon || [];
    const enableSpeedLimit = opts.enable_speed_limit !== false;
    const enableExcessive = opts.enable_excessive_speed !== false;
    const enableWrongWay = opts.enable_wrong_way !== false;
    const enableZone = opts.enable_restricted_zone !== false;

    const minZoneFrames = 3;
    const minSpeedFrames = 8;
    const wrongWayThreshold = -0.55;

    const isCalibrated = kinematics !== null && kinematics !== undefined;
    const hasPolygon = polygon.length >= 3;

    const ruleAvailability = {
      speed_limit: {
        available: isCalibrated && enableSpeedLimit,
        reason: isCalibrated && enableSpeedLimit ? null : enableSpeedLimit ? "Unavailable: requires 4-point perspective calibration." : "Disabled by user.",
      },
      excessive_speed: {
        available: isCalibrated && enableExcessive,
        reason: isCalibrated && enableExcessive ? null : enableExcessive ? "Unavailable: requires 4-point perspective calibration." : "Disabled by user.",
      },
      wrong_way: {
        available: isCalibrated && enableWrongWay,
        reason: isCalibrated && enableWrongWay ? null : enableWrongWay ? "Unavailable: requires perspective calibration to define dominant travel direction." : "Disabled by user.",
      },
      restricted_zone: {
        available: hasPolygon && enableZone,
        reason: hasPolygon && enableZone ? null : enableZone ? "No restricted polygon drawn." : "Disabled by user.",
      },
    };

    let polyBounds = null;
    if (hasPolygon && enableZone) {
      const xs = polygon.map(function (p) { return p[0]; });
      const ys = polygon.map(function (p) { return p[1]; });
      polyBounds = [Math.min.apply(null, xs), Math.max.apply(null, xs), Math.min.apply(null, ys), Math.max.apply(null, ys)];
    }

    const alerts = [];

    tracks.forEach(function (obs, trackId) {
      if (!obs || !obs.length) return;
      const clsName = String(obs[0].class_name);
      const kin = isCalibrated ? kinematics.get(Number(trackId)) || null : null;
      const frameSpeeds = (kin && speeds.get(Number(trackId))) || null;

      if (isCalibrated && kin) {
        const overLimit = [];
        const overExcessive = [];

        for (let i = 0; i < obs.length; i += 1) {
          const item = obs[i];
          const fidx = Number(item.frame_idx);
          const spd = frameSpeeds ? frameSpeeds.get(fidx) : undefined;
          if (spd === undefined || spd === null) continue;
          if (spd > excessive) overExcessive.push([fidx, Number(item.timestamp), spd]);
          if (spd > speedLimit) overLimit.push([fidx, Number(item.timestamp), spd]);
        }

        function peakOf(list) {
          let best = list[0];
          for (let i = 1; i < list.length; i += 1) if (list[i][2] > best[2]) best = list[i];
          return best;
        }

        if (enableExcessive && overExcessive.length >= minSpeedFrames) {
          const peak = peakOf(overExcessive);
          alerts.push({
            id: "excessive_speed-" + trackId + "-" + peak[0],
            rule: "excessive_speed",
            rule_label: "Excessive Speed",
            severity: "critical",
            track_id: Number(trackId),
            class_name: clsName,
            frame_idx: peak[0],
            timestamp: Math.round(peak[1] * 1000) / 1000,
            speed_kmh: Math.round(peak[2] * 10) / 10,
            detail: "Est. " + peak[2].toFixed(1) + " km/h exceeded excessive limit (" + fmtNum(excessive) + " km/h)",
          });
        } else if (enableSpeedLimit && overLimit.length >= minSpeedFrames) {
          const peak = peakOf(overLimit);
          alerts.push({
            id: "speed_limit-" + trackId + "-" + peak[0],
            rule: "speed_limit",
            rule_label: "Speed Limit Exceeded",
            severity: "warning",
            track_id: Number(trackId),
            class_name: clsName,
            frame_idx: peak[0],
            timestamp: Math.round(peak[1] * 1000) / 1000,
            speed_kmh: Math.round(peak[2] * 10) / 10,
            detail: "Est. " + peak[2].toFixed(1) + " km/h exceeded speed limit (" + fmtNum(speedLimit) + " km/h)",
          });
        }

        const alignment = kin.alignment;
        if (enableWrongWay && alignment !== null && alignment !== undefined && alignment < wrongWayThreshold) {
          let triggerFrame = kin.first_moving_frame;
          let triggerTs = kin.first_moving_ts;
          if (triggerFrame === null || triggerFrame === undefined || triggerTs === null || triggerTs === undefined) {
            const mid = obs[Math.floor(obs.length / 2)];
            triggerFrame = Number(mid.frame_idx);
            triggerTs = Number(mid.timestamp);
          }
          let spdAtFrame = frameSpeeds ? frameSpeeds.get(Number(triggerFrame)) : undefined;
          if (spdAtFrame === undefined || spdAtFrame === null) spdAtFrame = kin.median_kmh;
          alerts.push({
            id: "wrong_way-" + trackId + "-" + triggerFrame,
            rule: "wrong_way",
            rule_label: "Wrong-Way Travel",
            severity: "critical",
            track_id: Number(trackId),
            class_name: clsName,
            frame_idx: Number(triggerFrame),
            timestamp: Math.round(Number(triggerTs) * 1000) / 1000,
            speed_kmh: spdAtFrame === null || spdAtFrame === undefined ? null : Math.round(spdAtFrame * 10) / 10,
            detail: "Sustained movement (" + Number(kin.net_m || 0).toFixed(1) + " m) against calibrated dominant direction",
          });
        }
      }

      if (polyBounds !== null) {
        const minPx = polyBounds[0];
        const maxPx = polyBounds[1];
        const minPy = polyBounds[2];
        const maxPy = polyBounds[3];
        let consecutiveInside = 0;
        let entryObs = null;

        for (let i = 0; i < obs.length; i += 1) {
          const item = obs[i];
          const bbox = item.bbox;
          const gx = 0.5 * (bbox[0] + bbox[2]);
          const gy = bbox[3];
          const inside =
            gx >= minPx && gx <= maxPx && gy >= minPy && gy <= maxPy && pointInPolygon([gx, gy], polygon);

          if (inside) {
            consecutiveInside += 1;
            if (entryObs === null) entryObs = item;
            if (consecutiveInside >= minZoneFrames) {
              const eFidx = Number(entryObs.frame_idx);
              const eTs = Number(entryObs.timestamp);
              let eSpd = isCalibrated && frameSpeeds ? frameSpeeds.get(eFidx) : undefined;
              if ((eSpd === undefined || eSpd === null) && isCalibrated && kin) eSpd = kin.median_kmh;
              alerts.push({
                id: "restricted_zone-" + trackId + "-" + eFidx,
                rule: "restricted_zone",
                rule_label: "Restricted Zone Entry",
                severity: "high",
                track_id: Number(trackId),
                class_name: clsName,
                frame_idx: eFidx,
                timestamp: Math.round(eTs * 1000) / 1000,
                speed_kmh: eSpd === null || eSpd === undefined ? null : Math.round(eSpd * 10) / 10,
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
    });

    alerts.sort(function (a, b) {
      if (a.frame_idx !== b.frame_idx) return a.frame_idx - b.frame_idx;
      if (a.track_id !== b.track_id) return a.track_id - b.track_id;
      return a.rule < b.rule ? -1 : a.rule > b.rule ? 1 : 0;
    });

    const byRule = { speed_limit: 0, excessive_speed: 0, wrong_way: 0, restricted_zone: 0 };
    alerts.forEach(function (a) {
      byRule[a.rule] = (byRule[a.rule] || 0) + 1;
    });

    return {
      alerts: alerts,
      summary: { total: alerts.length, by_rule: byRule },
      rule_availability: ruleAvailability,
      thresholds: {
        speed_limit_kmh: speedLimit,
        excessive_speed_kmh: excessive,
        restricted_polygon: polygon,
        enable_speed_limit: enableSpeedLimit,
        enable_excessive_speed: enableExcessive,
        enable_wrong_way: enableWrongWay,
        enable_restricted_zone: enableZone,
      },
    };
  }

  function fmtNum(value) {
    const n = Number(value);
    return Number.isInteger(n) ? String(n) : String(n);
  }

  const api = {
    signedDistanceToLine: signedDistanceToLine,
    segmentsIntersect: segmentsIntersect,
    countLineCrossings: countLineCrossings,
    pointInPolygon: pointInPolygon,
    evaluateAlerts: evaluateAlerts,
  };

  global.RoadVisionAnalytics = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
