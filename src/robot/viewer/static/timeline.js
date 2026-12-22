// The timeline: every time-based signal in one canvas, on one shared axis, with one playhead.
// Lanes appear only when the sequence has the data. Wheel zooms, shift+wheel or the strip pans.
import { S, CHUNK, COLOR, fmt, fmtDuration, hasMod, runName } from "./state.js?v=7";
import { HAND_SIDES, contactAt } from "./render.js?v=7";
import { loadedErrors, predValuesAt } from "./data.js?v=7";

const GUTTER = 92;
const PAD_R = 12;
const MAX_ACTION_ROWS = 3;
export const MAX_VISIBLE_CHUNKS = 8; // load annotations for the whole view up to this many chunks
const IMU_AXES = [["x", "axisX"], ["y", "axisY"], ["z", "axisZ"]];

export function createTimeline(root, { onSeek, onViewChange }) {
  const cv = root.querySelector("canvas"), tip = root.querySelector(".tl-tip");
  const base = document.createElement("canvas"); // everything except the playhead
  let lanes = [], theme = {}, W = 0, H = 0, dpr = 1;
  let view = [0, 1], stale = true, actionRows = [], errors = [], errTop = 1, hover = null;

  // ── geometry ──
  const total = () => S.seq?.meta.num_frames || 1;
  const plotW = () => Math.max(1, W - GUTTER - PAD_R);
  const X = (f) => GUTTER + ((f - view[0]) / (view[1] - view[0])) * plotW();
  const frameAt = (x) => view[0] + ((x - GUTTER) / plotW()) * (view[1] - view[0]);
  const lane = (id) => lanes.find((l) => l.id === id);

  function readTheme() {
    const cs = getComputedStyle(document.documentElement);
    const v = (n) => cs.getPropertyValue(n).trim();
    theme = {
      ink: v("--ink"), soft: v("--ink-2"), dim: v("--ink-3"), line: v("--line"), wash: v("--wash"),
      block: v("--block"), panel: v("--panel"),
      right: v("--d-right"), left: v("--d-left"), object: v("--d-object"), contact: v("--d-contact"),
      model: v("--d-model"), mask: v("--d-mask"), key: v("--d-key"),
      axisX: v("--d-contact"), axisY: v("--d-object"), axisZ: v("--d-left"),
    };
  }

  // ── lanes ──
  function buildLanes() {
    const { meta: m, actions, polygons } = S.seq;
    actionRows = packActions(actions, m.fps);
    errors = loadedErrors();
    errTop = niceTop(errors.reduce((a, e) => Math.max(a, e[1]), 0));

    const out = [{ id: "ruler", h: 22 }];
    if (actions.length) out.push({ id: "actions", label: "Actions", h: 22 * actionRows.length });
    if (S.keyframes.length) out.push({ id: "keys", label: "Key frames", h: 16 });
    if (m.has_hand_pose || hasMod(m, "hand_box")) {
      const sides = Array.isArray(m.tags?.hands) && m.tags.hands.length ? m.tags.hands : ["right", "left"];
      for (const s of ["right", "left"]) if (sides.includes(s)) out.push({ id: s, label: s === "right" ? "Right hand" : "Left hand", h: 14 });
    }
    if (m.has_object_pose || hasMod(m, "object_box")) out.push({ id: "object", label: "Object", h: 14 });
    if (hasMod(m, "contact")) out.push({ id: "contact", label: "Contact", h: 14 });
    if (polygons) out.push({ id: "visor", label: "Masks", h: 16 });
    if (S.pred) {
      out.push({ id: "model", label: "Model output", h: 14 });
      if (errors.length || (S.pred.truncated && m.has_hand_pose)) out.push({ id: "error", label: "Error", h: 58 });
    }
    if (S.imu?.t?.length) {
      out.push({ id: "accel", label: "Acceleration", h: 38 }, { id: "gyro", label: "Rotation", h: 38 });
    }
    out.push({ id: "strip", h: 14 });
    let y = 0;
    lanes = out.map((l) => { const r = { ...l, y }; y += l.h; return r; });
    H = y;
  }

  // ── painting ──
  function paintBase() {
    readTheme();
    buildLanes();
    W = root.clientWidth;
    dpr = window.devicePixelRatio || 1;
    cv.style.height = `${H}px`;
    for (const c of [cv, base]) { c.width = Math.max(1, Math.round(W * dpr)); c.height = Math.max(1, Math.round(H * dpr)); }
    const ctx = base.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.textBaseline = "middle";
    for (const l of lanes) {
      if (l.id !== "ruler" && l.id !== "strip") {
        ctx.fillStyle = theme.line;
        ctx.fillRect(0, l.y, W, 1);
      }
      if (l.label) {
        ctx.fillStyle = theme.soft;
        ctx.font = font(12);
        ctx.fillText(l.label, 14, l.y + Math.min(l.h, 22) / 2 + 0.5);
      }
      ctx.save();
      ctx.beginPath();
      ctx.rect(GUTTER, l.y, plotW(), l.h);
      ctx.clip();
      painters[l.id]?.(ctx, l);
      ctx.restore();
    }
    paintErrorAxis(ctx);
    paintLoadHint(ctx);
    stale = false;
  }

  const font = (px, w = 400) => `${w} ${px}px "Plex Sans", system-ui, sans-serif`;

  // Bars narrower than a pixel still get drawn, so short windows in long videos stay findable.
  function bar(ctx, l, f0, f1, color, inset = 4) {
    const x0 = X(f0), x1 = X(f1);
    if (x1 < GUTTER || x0 > W) return;
    ctx.fillStyle = color;
    ctx.fillRect(x0, l.y + inset, Math.max(x1 - x0, 1.5), l.h - inset * 2 + 1);
  }

  function chunkLane(ctx, l, key, color) {
    for (const ch of S.chunks.values()) {
      bar(ctx, l, ch.start, ch.end, theme.wash);
      for (const [a, b] of validRuns(ch)[key]) bar(ctx, l, ch.start + a, ch.start + b, color);
    }
  }

  const painters = {
    ruler(ctx, l) {
      const fps = S.seq.meta.fps, span = (view[1] - view[0]) / fps;
      const step = niceStep((span / plotW()) * 90);
      ctx.font = font(11);
      for (let t = Math.ceil(view[0] / fps / step) * step; t <= view[1] / fps + 1e-6; t += step) {
        const x = X(t * fps);
        ctx.fillStyle = theme.dim;
        ctx.fillRect(x, l.y + l.h - 5, 1, 5);
        ctx.fillText(clock(t, step), x + 5, l.y + l.h / 2);
      }
    },
    actions(ctx, l) {
      ctx.font = font(12);
      actionRows.forEach((row, r) => {
        let edge = -Infinity; // overlapping blocks on the last row are drawn as one, not stacked
        row.forEach((a, i) => {
          const x0 = X(a.f0), x1 = X(a.f1);
          if (x1 < GUTTER || x0 > W) return;
          const y = l.y + r * 22 + 3, from = Math.max(x0, edge), w = Math.max(x1 - x0 - 1, 1) - (from - x0);
          if (w > 0) {
            ctx.fillStyle = theme.block;
            ctx.fillRect(from, y, w, 17);
            edge = from + w;
          }
          // The last row can hold overlapping actions; each label stops where the next one starts.
          const tx = Math.max(x0, GUTTER) + 6, end = Math.min(x1, i + 1 < row.length ? X(row[i + 1].f0) : x1);
          if (end - tx > 24 && !(i > 0 && row[i - 1].f1 > a.f0 + 0.5)) {
            ctx.fillStyle = theme.ink;
            ctx.fillText(ellipsis(ctx, a.label, end - tx - 6), tx, y + 9);
          }
        });
      });
    },
    keys(ctx, l) {
      for (const k of S.keyframes) {
        const x = X(k.f + 0.5), y = l.y + l.h / 2 + 0.5;
        if (x < GUTTER - 4 || x > W) continue;
        ctx.fillStyle = k.color === COLOR.contact ? theme.contact : theme.key;
        ctx.beginPath();
        ctx.moveTo(x, y - 5); ctx.lineTo(x + 4, y); ctx.lineTo(x, y + 5); ctx.lineTo(x - 4, y);
        ctx.fill();
      }
    },
    right: (ctx, l) => chunkLane(ctx, l, "right", theme.right),
    left: (ctx, l) => chunkLane(ctx, l, "left", theme.left),
    object: (ctx, l) => chunkLane(ctx, l, "object", theme.object),
    contact: (ctx, l) => chunkLane(ctx, l, "contact", theme.contact),
    visor(ctx, l) {
      const P = S.seq.polygons;
      ctx.globalAlpha = 0.4;
      for (const [a, b] of P.interpolated) bar(ctx, l, a, b + 1, theme.mask, 5);
      ctx.globalAlpha = 1;
      for (const f of P.manual) bar(ctx, l, f, f + 1, theme.mask, 2);
    },
    model(ctx, l) {
      for (const [a, b] of coverageRuns(S.pred)) bar(ctx, l, a, b, theme.model);
    },
    error(ctx, l) {
      const y = (v) => l.y + l.h - 5 - (v / errTop) * (l.h - 14);
      ctx.fillStyle = theme.line;
      ctx.fillRect(GUTTER, y(errTop / 2), plotW(), 1);
      if (!errors.length) return;
      // Break the line where the run skipped more frames than its usual stride.
      const stride = errors.length > 1 ? Math.max(1, errors[1][0] - errors[0][0]) : 1;
      const segs = [];
      errors.forEach((e, i) => {
        if (i === 0 || e[0] - errors[i - 1][0] > stride * 2) segs.push([]);
        segs.at(-1).push(e);
      });
      for (const seg of segs) {
        ctx.beginPath();
        seg.forEach((e, i) => ctx[i ? "lineTo" : "moveTo"](X(e[0] + 0.5), y(e[1])));
        ctx.strokeStyle = theme.model;
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.stroke();
        ctx.lineTo(X(seg.at(-1)[0] + 0.5), y(0));
        ctx.lineTo(X(seg[0][0] + 0.5), y(0));
        ctx.globalAlpha = 0.12;
        ctx.fillStyle = theme.model;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
    },
    accel: (ctx, l) => imuLane(ctx, l, S.imu.accel),
    gyro: (ctx, l) => imuLane(ctx, l, S.imu.gyro),
    strip(ctx, l) {
      if (!isZoomed()) return;
      const x = (f) => GUTTER + (f / total()) * plotW();
      ctx.fillStyle = theme.wash;
      ctx.fillRect(GUTTER, l.y + 5, plotW(), 5);
      ctx.fillStyle = theme.dim;
      ctx.fillRect(x(view[0]), l.y + 5, Math.max(x(view[1]) - x(view[0]), 12), 5);
    },
  };

  function paintErrorAxis(ctx) {
    const l = lane("error");
    if (!l) return;
    ctx.font = font(11);
    ctx.fillStyle = theme.dim;
    ctx.textAlign = "right";
    ctx.fillText(`${errTop} mm`, GUTTER - 6, l.y + 11);
    ctx.fillText("0", GUTTER - 6, l.y + l.h - 7);
    ctx.textAlign = "left";
  }

  // Long videos load per-frame annotations only for the part in view. Say so, or the lanes look empty.
  function paintLoadHint(ctx) {
    const l = ["right", "left", "object", "contact"].map(lane).find(Boolean);
    const a = Math.floor(view[0] / CHUNK), b = Math.ceil(view[1] / CHUNK);
    if (!l || b - a <= MAX_VISIBLE_CHUNKS) return;
    ctx.font = font(12);
    ctx.fillStyle = theme.dim;
    const text = "Zoom in to load these lanes", x = GUTTER + (plotW() - ctx.measureText(text).width) / 2;
    ctx.fillText(text, x, l.y + l.h / 2 + 0.5);
  }

  function imuLane(ctx, l, rows) {
    const { t } = S.imu, fps = S.seq.meta.fps;
    let lo = Infinity, hi = -Infinity;
    for (const r of rows) for (const v of r) if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!(hi > lo)) return;
    IMU_AXES.forEach(([, c], k) => {
      ctx.strokeStyle = theme[c];
      ctx.lineWidth = 1;
      ctx.beginPath();
      let pen = false;
      for (let j = 0; j < t.length; j++) {
        const v = rows[j][k];
        if (v === null) { pen = false; continue; }
        const y = l.y + l.h - 4 - ((v - lo) / (hi - lo)) * (l.h - 8);
        ctx[pen ? "lineTo" : "moveTo"](X(t[j] * fps), y);
        pen = true;
      }
      ctx.stroke();
    });
  }

  function draw() {
    if (!S.seq || !root.clientWidth) return;
    if (stale || W !== root.clientWidth) paintBase();
    const ctx = cv.getContext("2d"), f = S.frame;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(base, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (hover !== null) {
      ctx.fillStyle = theme.dim;
      ctx.fillRect(X(hover + 0.5), 0, 1, H - 14);
    }
    const x = X(f + 0.5);
    root.setAttribute("aria-valuenow", f);
    root.setAttribute("aria-valuetext", `Frame ${f}`);
    const visible = x >= GUTTER - 1 && x <= W - PAD_R + 1;
    if (visible) {
      ctx.fillStyle = theme.ink;
      ctx.fillRect(x - 0.75, 6, 1.5, H - 20);
      ctx.beginPath();
      ctx.moveTo(x - 5, 0); ctx.lineTo(x + 5, 0); ctx.lineTo(x + 5, 6); ctx.lineTo(x, 12); ctx.lineTo(x - 5, 6);
      ctx.fill();
    }
    paintActiveActions(ctx, f); // over the playhead, so the line never crosses the current label
    if (!visible) return;
    const l = lane("error"), v = l && !S.predHidden ? predValuesAt(f)?.mpjpe : null;
    if (v != null) {
      ctx.beginPath();
      ctx.arc(x, l.y + l.h - 5 - (v / errTop) * (l.h - 14), 4, 0, Math.PI * 2);
      ctx.fillStyle = theme.model;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = theme.panel;
      ctx.stroke();
    }
  }

  function paintActiveActions(ctx, f) {
    const l = lane("actions");
    if (!l) return;
    ctx.save();
    ctx.beginPath();
    ctx.rect(GUTTER, l.y, plotW(), l.h);
    ctx.clip();
    ctx.font = font(12, 500);
    ctx.textBaseline = "middle";
    actionRows.forEach((row, r) => {
      const a = row.findLast((e) => e.f0 <= f && f < e.f1);
      if (!a) return;
      const x0 = X(a.f0), x1 = X(a.f1), y = l.y + r * 22 + 3;
      ctx.fillStyle = theme.ink;
      ctx.fillRect(x0, y, Math.max(x1 - x0 - 1, 1.5), 17);
      const tx = Math.max(x0, GUTTER) + 6;
      if (x1 - tx > 24) {
        ctx.fillStyle = theme.panel;
        ctx.fillText(ellipsis(ctx, a.label, x1 - tx - 6), tx, y + 9);
      }
    });
    ctx.restore();
  }

  // ── view ──
  const isZoomed = () => view[1] - view[0] < total() - 0.5;

  function setView(a, b, notify = true) {
    const n = total(), minSpan = Math.min(n, 12);
    const span = Math.max(minSpan, Math.min(n, b - a));
    const start = Math.max(0, Math.min(n - span, a));
    view = [start, start + span];
    stale = true;
    draw();
    if (notify) onViewChange?.({ start, end: start + span, zoomed: isZoomed() });
  }

  function zoomBy(k, center = S.frame) {
    const c = center >= view[0] && center <= view[1] ? center : (view[0] + view[1]) / 2;
    setView(c - (c - view[0]) * k, c + (view[1] - c) * k);
  }

  // Page along while playing, and bring an off-screen seek into view.
  function follow() {
    if (!isZoomed() || (S.frame >= view[0] && S.frame < view[1])) return;
    const span = view[1] - view[0];
    setView(S.frame - span * 0.1, S.frame + span * 0.9);
  }

  // Widen a model window so that it fills about half of the plot.
  function zoomToRun() {
    const runs = coverageRuns(S.pred);
    if (!runs.length) return;
    const a = runs[0][0], b = runs.at(-1)[1], pad = Math.max(8, (b - a) * 0.5);
    setView(a - pad, b + pad);
  }

  const runIsTiny = () => {
    const runs = coverageRuns(S.pred);
    return runs.length > 0 && ((runs.at(-1)[1] - runs[0][0]) / total()) * plotW() < 60;
  };

  // ── pointer ──
  let mode = null;
  const pos = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const clampFrame = (f) => Math.max(0, Math.min(total() - 1, Math.floor(f)));

  cv.addEventListener("pointerdown", (e) => {
    if (!S.seq || e.button !== 0) return;
    const [x, y] = pos(e);
    if (x < GUTTER - 6) return;
    cv.setPointerCapture(e.pointerId);
    mode = isZoomed() && y > H - 14 ? "pan" : "scrub";
    move(e);
  });
  cv.addEventListener("pointermove", move);
  cv.addEventListener("pointerup", () => { mode = null; });
  cv.addEventListener("pointercancel", () => { mode = null; });
  cv.addEventListener("pointerleave", () => { hover = null; tip.hidden = true; draw(); });

  function move(e) {
    if (!S.seq) return;
    const [x] = pos(e);
    if (mode === "pan") {
      const span = view[1] - view[0], c = ((x - GUTTER) / plotW()) * total();
      setView(c - span / 2, c + span / 2);
      return;
    }
    if (x < GUTTER && mode !== "scrub") { hover = null; tip.hidden = true; draw(); return; }
    hover = clampFrame(frameAt(x));
    if (mode === "scrub") onSeek(hover);
    else draw();
    showTip(x);
  }

  function showTip(x) {
    const { fps } = S.seq.meta, f = hover;
    const acts = actionRows.flatMap((r) => r.filter((a) => a.f0 <= f && f < a.f1).map((a) => a.label));
    const lines = [`Frame ${fmt(f)}, ${(f / fps).toFixed(2)} s`, ...acts.slice(0, 3)];
    const key = S.keyframes.find((k) => Math.abs(X(k.f + 0.5) - x) < 5);
    if (key) lines.push(`${key.name}: ${key.label}`);
    const err = S.pred?.frameSet.has(f) && errors.find((e) => e[0] === f);
    if (err) lines.push(`${runName(S.pred).name}: ${err[1].toFixed(1)} mm`);
    tip.replaceChildren(...lines.map((t) => { const d = document.createElement("div"); d.textContent = t; return d; }));
    tip.hidden = false;
    tip.style.left = `${Math.max(4, Math.min(x + 12, W - tip.offsetWidth - 4))}px`;
  }

  cv.addEventListener("wheel", (e) => {
    if (!S.seq) return;
    const pan = e.shiftKey ? e.deltaY || e.deltaX : Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : 0;
    if (!pan && e.deltaY > 0 && !isZoomed()) return; // let the page scroll when there is nothing to zoom out of
    e.preventDefault();
    if (pan) {
      const d = (pan / plotW()) * (view[1] - view[0]);
      setView(view[0] + d, view[1] + d);
    } else {
      zoomBy(Math.exp(e.deltaY * (e.deltaMode ? 0.05 : 0.002)), frameAt(Math.max(GUTTER, pos(e)[0])));
    }
  }, { passive: false });
  cv.addEventListener("dblclick", () => setView(0, total()));

  return {
    draw, follow, zoomBy, zoomToRun, runIsTiny,
    fit: () => setView(0, total()),
    invalidate() { stale = true; },
    reset() { view = [0, total()]; hover = null; tip.hidden = true; root.setAttribute("aria-valuemax", total() - 1); stale = true; },
    visible: () => view,
  };
}

// ── pure helpers ──
function toRuns(n, test) {
  const out = [];
  let a = -1;
  for (let i = 0; i <= n; i++) {
    const on = i < n && test(i);
    if (on && a < 0) a = i;
    if (!on && a >= 0) { out.push([a, i]); a = -1; }
  }
  return out;
}

function validRuns(ch) {
  if (ch._runs) return ch._runs;
  const n = Math.min(CHUNK, ch.end - ch.start);
  const hand = (side) => toRuns(n, (i) => !!(ch.hands[side]?.valid[i] || ch.hands[side]?.bbox_2d?.[i]?.[0] != null));
  ch._runs = {
    right: hand("right"), left: hand("left"),
    object: toRuns(n, (i) => ch.objects.some((o) => o.valid[i])),
    contact: toRuns(n, (i) => HAND_SIDES.some((s) => contactAt(ch, s, i))),
  };
  return ch._runs;
}

function coverageRuns(p) {
  if (!p) return [];
  if (p._cover) return p._cover;
  const fi = p.frame_indices || [];
  const stride = fi.length > 1 ? Math.max(1, fi[1] - fi[0]) : 1;
  const out = [];
  for (const f of fi) {
    if (out.length && f - out.at(-1)[1] < stride) out.at(-1)[1] = f + 1;
    else out.push([f, f + 1]);
  }
  p._cover = out;
  return out;
}

// Overlapping actions go on up to three rows; anything beyond that shares the last row.
function packActions(actions, fps) {
  const rows = [];
  const list = actions
    .map((a) => ({ label: a.label, f0: a.start_s * fps, f1: Math.max(a.end_s * fps, a.start_s * fps + 1) }))
    .sort((a, b) => a.f0 - b.f0);
  for (const a of list) {
    let r = rows.findIndex((row) => row.at(-1).f1 <= a.f0 + 0.5);
    if (r < 0) r = rows.length < MAX_ACTION_ROWS ? rows.push([]) - 1 : MAX_ACTION_ROWS - 1;
    rows[r].push(a);
  }
  return rows;
}

function ellipsis(ctx, text, w) {
  if (ctx.measureText(text).width <= w) return text;
  let lo = 0, hi = text.length;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ctx.measureText(`${text.slice(0, mid)}…`).width <= w) lo = mid;
    else hi = mid - 1;
  }
  return lo > 1 ? `${text.slice(0, lo).trimEnd()}…` : "";
}

function niceStep(raw) {
  const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600];
  return steps.find((s) => s >= raw) || 7200;
}
const niceTop = (v) => [10, 20, 40, 60, 80, 100, 150, 200, 300, 500, 1000].find((t) => t >= v) || Math.ceil(v / 1000) * 1000;
const clock = (t, step) => (t < 60 ? `${step < 1 ? t.toFixed(1) : Math.round(t)} s` : fmtDuration(t));
