// Pure canvas helpers for the stage overlay. Everything here draws in screen pixels: callers pass
// already-projected points, or a scale `s` plus the current pan offset through the canvas transform.
import { COLOR } from "./state.js?v=7";

export const MANO_V = 778;
export const HAND_SIDES = ["left", "right"];
export const ERR_JOINTS = [0, 4, 8, 12, 16, 20]; // wrist + 5 fingertips
const HALO = "rgba(12, 13, 14, 0.8)";

export const hue = (s) => {
  let h = 0;
  for (const c of String(s)) h = (h * 31 + c.charCodeAt(0)) % 360;
  return h;
};
export const isHandName = (nm) => /hand|glove/.test(nm);
export const maskColor = (nm) =>
  /left (hand|glove)/.test(nm) ? COLOR.gtLeft
  : /right (hand|glove)/.test(nm) ? COLOR.gtRight
  : `hsl(${hue(nm.toLowerCase())} 60% 62%)`;

// ── labels ──
// Labels are queued while drawing and placed together at the end, so that two labels anchored
// to the same wrist stack instead of printing over each other.
let labels = [];

export function queueLabel(text, [x, y], color) {
  labels.push({ text, x, y, color });
}

export function flushLabels(ctx, { x: ox, y: oy }, dpr, show = true) {
  const queued = labels;
  labels = [];
  if (!show) return;
  const H = Math.round(18 * dpr), padX = 6 * dpr, dot = 7 * dpr, gap = 2 * dpr, edge = 4 * dpr;
  ctx.font = `500 ${Math.round(12 * dpr)}px "Plex Sans", system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  const placed = [];
  for (const l of queued) {
    const ax = l.x + ox, ay = l.y + oy;
    if (ax < 0 || ay < 0 || ax > ctx.canvas.width || ay > ctx.canvas.height + H) continue;
    const w = ctx.measureText(l.text).width + padX * 2 + dot + 4 * dpr;
    const x = Math.max(edge, Math.min(ax, ctx.canvas.width - w - edge));
    const clampY = (v) => Math.max(edge, Math.min(v, ctx.canvas.height - H - edge));
    const hits = (y) => placed.some((p) => x < p.x + p.w && x + w > p.x && y < p.y + H + gap && y + H + gap > p.y);
    const base = clampY(ay - H);
    let y = base;
    for (let step = 1; hits(y) && step < 24; step++) {
      y = clampY(base + Math.ceil(step / 2) * (H + gap) * (step % 2 ? 1 : -1));
    }
    placed.push({ x, y, w });
    ctx.fillStyle = "rgba(18, 19, 20, 0.84)";
    ctx.beginPath();
    ctx.roundRect(x, y, w, H, 3 * dpr);
    ctx.fill();
    ctx.fillStyle = l.color;
    ctx.beginPath();
    ctx.arc(x + padX + dot / 2, y + H / 2, dot / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f3f3f1";
    ctx.fillText(l.text, x + padX + dot + 4 * dpr, y + H / 2 + 0.5 * dpr);
  }
}

// ── hands ──
function bonePath(ctx, pts, parents) {
  ctx.beginPath();
  for (let j = 0; j < parents.length; j++) {
    const p = parents[j];
    if (p >= 0 && pts[j]?.[0] != null && pts[p]?.[0] != null) {
      ctx.moveTo(pts[p][0], pts[p][1]);
      ctx.lineTo(pts[j][0], pts[j][1]);
    }
  }
}

// Ground truth: solid bones, filled joints. Model: dashed bones, hollow joints.
export function drawSkeleton(ctx, pts, parents, color, lw, dpr, model = false) {
  ctx.save();
  bonePath(ctx, pts, parents);
  ctx.strokeStyle = HALO;
  ctx.lineWidth = lw + 2 * dpr;
  ctx.stroke();
  if (model) ctx.setLineDash([5 * dpr, 4 * dpr]);
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineWidth = 1.5 * dpr;
  for (let j = 0; j < pts.length; j++) {
    if (pts[j]?.[0] == null) continue;
    ctx.beginPath();
    ctx.arc(pts[j][0], pts[j][1], (j % 4 === 0 ? 3.4 : 2.4) * dpr, 0, Math.PI * 2);
    ctx.fillStyle = model ? "#121314" : color;
    ctx.fill();
    if (model) ctx.stroke();
  }
  ctx.restore();
}

export function contactAt(ch, side, i) {
  const D = ch?.contact?.dist?.[side];
  if (!D) return null;
  let best = null;
  for (let o = 0; o < D.length; o++) {
    const d = D[o][i];
    if (d !== null && d < ch.contact.threshold && (!best || d < best.d)) best = { o, d };
  }
  return best;
}

export function pushTris(tris, X, faces, K, s, h, sat) {
  const n = X.length / 3;
  const U = new Float32Array(n * 2);
  for (let k = 0; k < n; k++) {
    const z = X[3 * k + 2];
    U[2 * k] = (K[0][0] * X[3 * k] / z + K[0][2]) * s;
    U[2 * k + 1] = (K[1][1] * X[3 * k + 1] / z + K[1][2]) * s;
  }
  for (let j = 0; j < faces.length / 3; j++) {
    const a = faces[3 * j], b = faces[3 * j + 1], c = faces[3 * j + 2];
    const p = 3 * a, q = 3 * b, r = 3 * c;
    if (X[p + 2] < 0.02 || X[q + 2] < 0.02 || X[r + 2] < 0.02) continue;
    const ux = X[q] - X[p], uy = X[q + 1] - X[p + 1], uz = X[q + 2] - X[p + 2];
    const vx = X[r] - X[p], vy = X[r + 1] - X[p + 1], vz = X[r + 2] - X[p + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const cx = (X[p] + X[q] + X[r]) / 3, cy = (X[p + 1] + X[q + 1] + X[r + 1]) / 3, cz = (X[p + 2] + X[q + 2] + X[r + 2]) / 3;
    const nn = Math.hypot(nx, ny, nz) * Math.hypot(cx, cy, cz) || 1;
    tris.push({ d: cz, sh: Math.abs(nx * cx + ny * cy + nz * cz) / nn, U, a, b, c, h, sat });
  }
}

export function paintTris(ctx, tris) {
  ctx.lineWidth = 0.6;
  tris.sort((x, y) => y.d - x.d);
  for (const t of tris) {
    const U = t.U;
    ctx.fillStyle = ctx.strokeStyle = `hsl(${t.h} ${t.sat}% ${Math.round(25 + 50 * t.sh)}%)`;
    ctx.beginPath();
    ctx.moveTo(U[2 * t.a], U[2 * t.a + 1]);
    ctx.lineTo(U[2 * t.b], U[2 * t.b + 1]);
    ctx.lineTo(U[2 * t.c], U[2 * t.c + 1]);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
}

export function hslRgb(h, sat, l) {
  const k = (n) => (n + h / 30) % 12;
  const a = sat * Math.min(l, 1 - l);
  const f = (n) => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
  return [f(0), f(8), f(4)];
}

export function drawSceneCloud(ctx, sc, bufRef, Tc, K, s, off) {
  if (!sc || typeof sc === "string" || !Tc || Tc[0][0] === null) return;
  const cv = ctx.canvas;
  const W = Math.max(1, Math.ceil(cv.width / 2));
  const H = Math.max(1, Math.ceil(cv.height / 2));
  let B = bufRef.buf;
  if (!B || B.W !== W || B.H !== H) {
    const cloud = document.createElement("canvas");
    cloud.width = W;
    cloud.height = H;
    B = bufRef.buf = { W, H, cloud, img: new ImageData(W, H), z: new Float32Array(W * H) };
  }
  B.z.fill(Infinity);
  B.img.data.fill(0);
  const f = s / 2, ox = off.x / 2, oy = off.y / 2, X = sc.xyz, D = B.img.data, Z = B.z;
  for (let k = 0; k < sc.N; k++) {
    const a = X[3 * k], b = X[3 * k + 1], c = X[3 * k + 2];
    const z = Tc[2][0] * a + Tc[2][1] * b + Tc[2][2] * c + Tc[2][3];
    if (z < 0.05) continue;
    const x = Tc[0][0] * a + Tc[0][1] * b + Tc[0][2] * c + Tc[0][3];
    const y = Tc[1][0] * a + Tc[1][1] * b + Tc[1][2] * c + Tc[1][3];
    const u = Math.floor((K[0][0] * x / z + K[0][2]) * f + ox);
    const v = Math.floor((K[1][1] * y / z + K[1][2]) * f + oy);
    for (let dv = 0; dv < 2; dv++) {
      for (let du = 0; du < 2; du++) {
        const uu = u + du, vv = v + dv;
        if (uu < 0 || vv < 0 || uu >= W || vv >= H) continue;
        const p = vv * W + uu;
        if (z >= Z[p]) continue;
        Z[p] = z;
        D[4 * p] = sc.color[3 * k];
        D[4 * p + 1] = sc.color[3 * k + 1];
        D[4 * p + 2] = sc.color[3 * k + 2];
        D[4 * p + 3] = 255;
      }
    }
  }
  B.cloud.getContext("2d").putImageData(B.img, 0, 0);
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 0.52;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(B.cloud, 0, 0, cv.width, cv.height);
  ctx.restore();
}

export function drawPolygons(ctx, ch, i, polyMeta, s, dpr, showMasks, showLabels) {
  if (!showMasks || !ch?.polygons || !polyMeta) return null;
  const idx = ch._poly || (ch._poly = new Map(ch.polygons.map((e) => [e[0], e])));
  const e = idx.get(i);
  if (!e) return null;
  const [, manual, masks] = e;
  const { names, contact_codes: CC } = polyMeta;
  const touched = new Set(masks.filter((mk) => mk[1] >= 0).map((mk) => mk[1]));
  const order = [...masks].sort((a, b) => isHandName(names[a[0]]) - isHandName(names[b[0]]));
  const lw = Math.max(1, 1.4 * dpr);
  for (const [ent, c, ...polys] of order) {
    const nm = names[ent];
    const col = maskColor(nm);
    const hot = c >= 0 || touched.has(ent);
    ctx.beginPath();
    let top = null;
    for (const p of polys) {
      ctx.moveTo(p[0] * s, p[1] * s);
      for (let k = 2; k < p.length; k += 2) ctx.lineTo(p[k] * s, p[k + 1] * s);
      ctx.closePath();
      for (let k = 0; k < p.length; k += 2) if (!top || p[k + 1] < top[1]) top = [p[k], p[k + 1]];
    }
    ctx.save();
    ctx.globalAlpha = isHandName(nm) ? 0.45 : 0.34;
    ctx.fillStyle = col;
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = hot ? COLOR.contact : col;
    ctx.lineWidth = hot ? lw * 2 : lw;
    ctx.stroke();
    if (!top) continue;
    let text = nm;
    if (c >= 0) text += ` touching ${names[c]}`;
    else if (c === CC.none) text += ", no contact";
    else if (c === CC.unsegmented) text += " touching something unmasked";
    else if (c === CC.unsure) text += ", contact unsure";
    if (showLabels) queueLabel(text, [top[0] * s, top[1] * s - 4 * dpr], c >= 0 ? COLOR.contact : col);
  }
  return manual ? "Hand-drawn mask" : "Interpolated mask";
}

export function drawGaze(ctx, g, s, dpr) {
  if (!g || g[0] === null) return;
  ctx.save();
  ctx.strokeStyle = COLOR.gaze;
  ctx.lineWidth = 2.4 * dpr;
  ctx.beginPath();
  ctx.arc(g[0] * s, g[1] * s, 14 * dpr, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(g[0] * s, g[1] * s, 3 * dpr, 0, Math.PI * 2);
  ctx.fillStyle = COLOR.gaze;
  ctx.fill();
  ctx.restore();
}
