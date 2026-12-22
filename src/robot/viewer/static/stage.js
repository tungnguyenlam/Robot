// Draws the current frame's overlays and handles zoom, pan and the depth / segmentation images.
import { $, S, COLOR, hasMod, seqPath } from "./state.js?v=5";
import {
  ERR_JOINTS, HAND_SIDES, MANO_V, contactAt, drawGaze, drawPolygons, drawSceneCloud, drawSkeleton,
  flushLabels, paintTris, pushTris, queueLabel,
} from "./render.js?v=5";
import { chunkStart, ensureChunk, gtHandMesh, objectMesh, predChunkAt, predHandMesh, sceneCloud } from "./data.js?v=5";

const MESH_HUE = { gt: { right: [26, 92], left: [207, 90] }, model: { right: [326, 88], left: [254, 80] }, touch: [358, 88] };
const cloudBuf = { buf: null };
let meshCanvas = null;

const cap = (s) => s[0].toUpperCase() + s.slice(1);
// Ego4D nouns read like "mold_(mold,_molder,_mould)"; keep the first word.
const objectName = (o) => o.label.replace(/_?\(.*$/, "").replaceAll("_", " ") || o.label;

// Returns short notes about the frame (mask type, nearby key frames) for the caption line.
export function drawStage() {
  const cv = $("#overlay"), m = S.seq.meta, f = S.frame;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }

  const ctx = cv.getContext("2d");
  const off = { x: S.zoom.x * dpr, y: S.zoom.y * dpr };
  // Marks shrink a little on small stages (phone, split view) so they do not hide the hand.
  const u = dpr * Math.max(0.55, Math.min(1, cv.clientWidth / 700));
  const view = { ctx, m, f, dpr, u, off, s: (w / m.width) * S.zoom.k, lw: 2 * u };
  view.P = (p) => [p[0] * view.s, p[1] * view.s];
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.setTransform(1, 0, 0, 1, off.x, off.y);
  ctx.lineCap = ctx.lineJoin = "round";

  const ch = S.chunks.get(chunkStart(f));
  if (!ch) ensureChunk(f);
  else if (f + 60 >= ch.start + 300) ensureChunk(ch.start + 300);

  const notes = [];
  if (ch) drawTruth(view, ch, f - ch.start, notes);
  if (S.pred && !S.predHidden) drawModel(view, ch, ch ? f - ch.start : -1);

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  flushLabels(ctx, off, dpr);

  if (S.layers.keyframes) {
    for (const k of S.keyframes) {
      const d = k.f - f;
      if (Math.abs(d) <= 2) notes.push(d === 0 ? k.name : `${k.name} ${d > 0 ? `in ${d}` : `${-d} ago`}`);
    }
  }
  return notes;
}

function paintMesh({ ctx, off }, tris, alpha) {
  if (!tris.length) return;
  const mc = meshCanvas || (meshCanvas = document.createElement("canvas"));
  mc.width = ctx.canvas.width; // also clears
  mc.height = ctx.canvas.height;
  const mctx = mc.getContext("2d");
  mctx.setTransform(1, 0, 0, 1, off.x, off.y);
  paintTris(mctx, tris);
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = alpha;
  ctx.drawImage(mc, 0, 0);
  ctx.restore();
}

// ── ground truth ──
function drawTruth(view, ch, i, notes) {
  const { ctx, m, s, dpr, u, lw, P } = view;
  const L = S.layers;
  const touch = Object.fromEntries(HAND_SIDES.map((sd) => [sd, L.contact ? contactAt(ch, sd, i) : null]));
  const touched = new Set(Object.values(touch).filter(Boolean).map((c) => c.o));

  if (L.scene && hasMod(m, "scene") && m.intrinsics) drawSceneCloud(ctx, sceneCloud(), cloudBuf, ch.T_cam_world?.[i], m.intrinsics, s, view.off);
  if (m.intrinsics) {
    const tris = [];
    if (L.mesh) for (const o of ch.objects) objectTris(tris, o, i, m, s);
    if (L.handmesh && m.has_hand_pose) {
      const V = gtHandMesh(ch);
      if (V) handTris(tris, V, i, m.intrinsics, s, (side) => (touch[side] ? MESH_HUE.touch : MESH_HUE.gt[side]));
    }
    paintMesh(view, tris, 0.6);
  }

  const mask = drawPolygons(ctx, ch, i, S.seq.polygons, s, dpr, L.visor, L.visorlabels);
  if (mask) notes.push(mask);

  ch.objects.forEach((o, oi) => { if (o.valid[i]) drawObject(view, o, i, touched.has(oi)); });

  for (const [side, h] of Object.entries(ch.hands)) {
    const color = side === "left" ? COLOR.gtLeft : COLOR.gtRight;
    const box = h.bbox_2d?.[i];
    if (L.handbox && box && box[0] !== null) {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.strokeRect(box[0] * s, box[1] * s, (box[2] - box[0]) * s, (box[3] - box[1]) * s);
      queueLabel(`${cap(side)} hand`, [box[0] * s, box[1] * s - 4 * dpr], color);
    }
    if (!h.valid[i]) continue;
    const pts = h.joints_2d[i].map(P);
    if (L.hands) drawSkeleton(ctx, pts, S.seq.hand_parents, color, lw, u);
    if (L.mano && h.mano_2d && h.mano_2d[i][0][0] !== null) {
      drawSkeleton(ctx, h.mano_2d[i].map(P), S.seq.hand_parents, "#ffd0a8", lw * 0.6, u * 0.7);
    }
    const c = touch[side];
    if (c && pts[0][0] != null) {
      const cm = Math.max(0, c.d * 100);
      queueLabel(`Touching ${objectName(ch.objects[c.o])}${cm >= 0.1 ? `, ${cm.toFixed(1)} cm` : ""}`, [pts[0][0] + 12 * dpr, pts[0][1] + 24 * dpr], COLOR.contact);
    }
  }
  if (L.gaze) drawGaze(ctx, ch.gaze_2d?.[i], s, dpr);
}

function drawObject({ ctx, s, dpr, lw, P }, o, i, touched) {
  const L = S.layers;
  const box = o.bbox_2d[i], hasBox = box[0] !== null;
  const corners = o.corners_2d[i], hasCorners = corners[0][0] !== null;
  if (L.box3d && hasCorners) strokeEdges(ctx, corners.map(P), touched ? COLOR.contact : COLOR.gtObject, lw);
  if (L.axes && o.axes_2d[i][0][0] !== null) {
    const ax = o.axes_2d[i].map(P);
    ["#ff5a5f", "#8fd14f", "#4fb0ff"].forEach((c, k) => {
      ctx.strokeStyle = c;
      ctx.lineWidth = lw * 1.3;
      ctx.beginPath();
      ctx.moveTo(...ax[0]);
      ctx.lineTo(...ax[k + 1]);
      ctx.stroke();
    });
  }
  if (L.bbox && hasBox) {
    ctx.strokeStyle = "#cfd3d6";
    ctx.lineWidth = lw * 0.75;
    ctx.strokeRect(box[0] * s, box[1] * s, (box[2] - box[0]) * s, (box[3] - box[1]) * s);
  }
  if (!(L.bbox && hasBox) && !(L.box3d && hasCorners)) return;
  const at = L.box3d && hasCorners
    ? corners.reduce((a, c) => (c[1] !== null && c[1] < a[1] ? c : a))
    : [box[0], box[1]];
  queueLabel(`${objectName(o)}${o.depth[i] ? `, ${o.depth[i].toFixed(2)} m` : ""}`, [at[0] * s, at[1] * s - 6 * dpr], COLOR.gtObject);
}

function strokeEdges(ctx, pts, color, lw, dash = []) {
  ctx.save();
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.beginPath();
  for (const [a, b] of S.seq.box_edges) {
    if (pts[a]?.[0] == null || pts[b]?.[0] == null) continue;
    ctx.moveTo(...pts[a]);
    ctx.lineTo(...pts[b]);
  }
  ctx.stroke();
  ctx.restore();
}

function objectTris(tris, o, i, m, s) {
  if (!o.valid[i] || !o.mesh_path || o.T_cam_obj?.[i]?.[0]?.[0] == null) return;
  const mesh = objectMesh(o.mesh_path);
  if (!mesh) return;
  const T = o.T_cam_obj[i], n = mesh.v.length / 3, X = new Float32Array(n * 3);
  for (let k = 0; k < n; k++) {
    const a = mesh.v[3 * k], b = mesh.v[3 * k + 1], c = mesh.v[3 * k + 2];
    for (let r = 0; r < 3; r++) X[3 * k + r] = T[r][0] * a + T[r][1] * b + T[r][2] * c + T[r][3];
  }
  pushTris(tris, X, mesh.f, m.intrinsics, s, 95, 45);
}

function handTris(tris, V, t, K, s, colorOf) {
  const T = V.length / (2 * MANO_V * 3);
  if (!(t >= 0 && t < T)) return;
  HAND_SIDES.forEach((side, si) => {
    const at = (si * T + t) * MANO_V * 3;
    if (V[at] === -32768) return;
    const X = new Float32Array(MANO_V * 3);
    for (let k = 0; k < X.length; k++) X[k] = V[at + k] * 1e-4;
    pushTris(tris, X, S.handFaces[side], K, s, ...colorOf(side));
  });
}

// ── model output ──
function drawModel(view, ch, i) {
  const { ctx, m, f, s, dpr, u, lw } = view;
  const pc = predChunkAt(f);
  const pi = pc?.frameMap.get(f);
  if (pi === undefined || !pc) return;
  const L = S.layers;
  const P = (p) => (p && p[0] !== null ? view.P(p) : [null, null]);
  const K = m.intrinsics || S.pred.K;

  if (L.pred_mesh && K && S.pred.has_mano) {
    const V = predHandMesh(f);
    if (V) {
      const start = chunkStart(f), tris = [];
      const t = pc.frame_indices.filter((x) => x >= start && x < f).length;
      handTris(tris, V, t, K, s, (side) => MESH_HUE.model[side]);
      paintMesh(view, tris, 0.5);
    }
  }
  if (L.pred_objects) {
    for (const o of pc.objects || []) {
      if (!o.valid[pi] || o.corners_2d?.[pi]?.[0]?.[0] == null) continue;
      const pts = o.corners_2d[pi].map(P);
      strokeEdges(ctx, pts, COLOR.modelObject, lw, [6 * dpr, 4 * dpr]);
      const low = pts.reduce((a, c) => (c[1] !== null && c[1] > a[1] ? c : a));
      queueLabel(`Model ${objectName(o)}`, [low[0], low[1] + 22 * dpr], COLOR.modelObject);
    }
  }
  if (!L.pred_hands) return;
  if (L.pred_err && ch) drawOffsets(ctx, pc, pi, ch, i, P, lw);
  for (const [side, h] of Object.entries(pc.hands || {})) {
    if (!h.valid[pi]) continue;
    const pts = h.joints_2d[pi].map(P), color = side === "left" ? COLOR.modelLeft : COLOR.modelRight;
    drawSkeleton(ctx, pts, S.seq.hand_parents, color, lw, u, true);
    if (pts[0][0] === null) continue;
    const err = pc.per_frame?.mpjpe_mm?.[pi];
    queueLabel(err != null ? `Model ${side}, ${err.toFixed(1)} mm off` : `Model ${side}`, [pts[0][0] + 12 * dpr, pts[0][1] + 4 * dpr], color);
  }
}

function drawOffsets(ctx, pc, pi, ch, i, P, lw) {
  ctx.strokeStyle = "#f3f3f1";
  ctx.lineWidth = lw * 0.75;
  ctx.beginPath();
  for (const side of HAND_SIDES) {
    const ph = pc.hands?.[side], gh = ch.hands?.[side];
    if (!ph?.valid[pi] || !gh?.valid[i]) continue;
    for (const j of ERR_JOINTS) {
      const a = P(gh.joints_2d[i][j]), b = P(ph.joints_2d[pi][j]);
      if (a[0] !== null && b[0] !== null) { ctx.moveTo(...a); ctx.lineTo(...b); }
    }
  }
  ctx.stroke();
}

// ── zoom and pan (CSS transform for the media, canvas transform for the overlay) ──
export function applyZoom() {
  const { k, x, y } = S.zoom;
  $("#media").style.transform = k === 1 ? "" : `translate(${x}px, ${y}px) scale(${k})`;
  $("#zoom-reset").hidden = k === 1;
  $("#zoom-reset").textContent = `${k.toFixed(1)}×, reset`;
  $("#stage").classList.toggle("zoomed", k > 1);
}

function clampZoom(z, el) {
  z.k = Math.max(1, Math.min(12, z.k));
  z.x = Math.min(0, Math.max(el.clientWidth * (1 - z.k), z.x));
  z.y = Math.min(0, Math.max(el.clientHeight * (1 - z.k), z.y));
}

export function bindZoom(stage, { redraw, click }) {
  const change = () => { clampZoom(S.zoom, stage); applyZoom(); redraw(); };
  stage.addEventListener("wheel", (e) => {
    if (!S.seq) return;
    e.preventDefault();
    const r = stage.getBoundingClientRect(), z = S.zoom;
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const k = Math.max(1, Math.min(12, z.k * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0018))));
    z.x = px - ((px - z.x) * k) / z.k;
    z.y = py - ((py - z.y) * k) / z.k;
    z.k = k;
    change();
  }, { passive: false });

  let drag = null;
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("button")) return;
    drag = { x: e.clientX, y: e.clientY, zx: S.zoom.x, zy: S.zoom.y, moved: false };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (drag.moved && S.zoom.k > 1) { S.zoom.x = drag.zx + dx; S.zoom.y = drag.zy + dy; change(); }
  });
  stage.addEventListener("pointerup", () => { if (drag && !drag.moved) click(); drag = null; });
  stage.addEventListener("pointercancel", () => { drag = null; });
  $("#zoom-reset").addEventListener("click", () => { S.zoom = { k: 1, x: 0, y: 0 }; change(); });
}

// ── depth / segmentation images (paused only; each is decoded per frame on the server) ──
const slots = { over: { key: null, timer: 0 }, side: { key: null, timer: 0 } };

export function updateModalityImages(paused) {
  const m = S.seq.meta;
  const on = (k) => S.layers[k] && hasMod(m, k);
  let over = on("seg") ? "seg" : on("depth") ? "depth" : null;
  let side = null;
  if (S.split) {
    // The second pane always has something to show, without switching the overlay itself on.
    side = on("depth") ? "depth" : over || ["depth", "seg"].find((k) => hasMod(m, k));
    if (over === side) over = null;
  }
  showImage($("#mod-img"), slots.over, over, paused, 960);
  showImage($("#side-img"), slots.side, side, paused, 1280);
  if (!S.split) return;
  $("#side-note").textContent = !side ? "This sequence has no depth or segmentation."
    : !paused ? `Pause to see ${side === "depth" ? "depth" : "segmentation"}.` : "";
  $("#side-legend").hidden = !(side === "depth" && paused);
}

function showImage(img, slot, kind, paused, width) {
  const m = S.seq.meta;
  const key = kind && paused ? `${m.sequence_id}:${kind}:${S.frame}` : null;
  if (slot.key === key) return;
  slot.key = key;
  clearTimeout(slot.timer);
  if (!key) { img.hidden = true; return; }
  slot.timer = setTimeout(() => {
    img.onload = () => { if (slot.key === key) img.hidden = false; };
    img.onerror = () => { if (slot.key === key) img.hidden = true; };
    img.src = `/api/modality/${seqPath(m)}/${kind}/${S.frame}.png?w=${width}`;
  }, 110);
}
