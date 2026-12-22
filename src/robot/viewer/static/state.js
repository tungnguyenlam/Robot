// Shared state, constants and small helpers. No DOM layout knowledge lives here.

export const $ = (s, root = document) => root.querySelector(s);

export function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(3)) {
    if (c === null || c === undefined || c === false) continue;
    n.append(c.nodeType ? c : document.createTextNode(c));
  }
  return n;
}

export async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export async function apiBuffer(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(String(r.status));
  return r.arrayBuffer();
}

export const enc = encodeURIComponent;
export const seqPath = (m) => `${enc(m.dataset)}/${enc(m.sequence_id)}`;

export const fmt = (n, d = 0) =>
  n === null || n === undefined
    ? "–"
    : Number(n).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });

export function fmtDuration(s) {
  if (s === null || s === undefined) return "–";
  if (s < 60) return `${fmt(s, 1)} s`;
  const t = Math.round(s);
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}` : `${m}:${String(sec).padStart(2, "0")}`;
}

export const plural = (n, one, many = `${one}s`) => `${fmt(n)} ${n === 1 ? one : many}`;
export const hasMod = (m, k) => (m.modalities || []).includes(k);

// One frame<->time mapping for hover, seek, pause and playback, so they never drift by a frame.
export const frameFromTime = (t, fps, numFrames) =>
  Math.max(0, Math.min(Math.max(0, numFrames - 1), Math.floor(t * fps + 1e-4)));

export const CHUNK = 300; // frames per annotation / prediction request
const STALE_RUN_MS = 5 * 60 * 1000;

// Colour belongs to the data. Ground truth: orange, blue, green. Model output: pink, violet, yellow.
export const COLOR = {
  gtRight: "#ff9a4d",
  gtLeft: "#4fb0ff",
  gtObject: "#8fd14f",
  contact: "#ff5a5f",
  modelRight: "#ff6ec7",
  modelLeft: "#b8a1ff",
  modelObject: "#ffd84d",
  mask: "#c08bff",
  gaze: "#ffffff",
};

export const KEYFRAME_KINDS = {
  contact_frame: { name: "Contact onset", color: COLOR.contact },
  pnr_frame: { name: "State change (PNR)", color: COLOR.modelObject },
};

export const MODALITY_NAMES = {
  rgb: "Video", depth: "Depth", seg: "Segmentation", seg_sparse: "VISOR masks", audio: "Audio",
  imu: "IMU", gaze: "Gaze", scene: "Scene point cloud", intrinsics: "Camera intrinsics",
  camera_pose: "Camera pose", hand_pose: "Hand pose", hand_box: "Hand boxes",
  object_pose: "Object pose", object_box: "Object boxes", mesh: "Object CAD mesh",
  contact: "Contact", keyframes: "Key frames", actions: "Actions",
};
export const modName = (k) => MODALITY_NAMES[k] || k.replaceAll("_", " ");

export const LAYER_GROUPS = [
  { id: "model", label: "Model" },
  { id: "truth", label: "Truth" },
  { id: "hands", label: "Hands" },
  { id: "object", label: "Object" },
  { id: "scene", label: "Scene" },
];

export const LAYERS = [
  { key: "pred_hands", group: "model", label: "Hand joints", color: COLOR.modelRight, on: true },
  { key: "pred_err", group: "model", label: "Offset to truth", color: "var(--ink)", on: true },
  { key: "pred_mesh", group: "model", label: "Hand mesh", color: COLOR.modelLeft, on: false },
  { key: "pred_objects", group: "model", label: "Object box", color: COLOR.modelObject, on: true },

  { key: "hands", group: "hands", label: "Joints", color: COLOR.gtRight, on: true, needs: "has_hand_pose" },
  { key: "handmesh", group: "hands", label: "Mesh", color: COLOR.gtRight, on: false, needs: "has_hand_pose" },
  { key: "mano", group: "hands", label: "MANO joints", color: "#ffd0a8", on: false, needs: "has_hand_pose" },
  { key: "handbox", group: "hands", label: "Box", color: COLOR.gtRight, on: true, mod: "hand_box" },

  { key: "box3d", group: "object", label: "3D box", color: COLOR.gtObject, on: true, needs: "has_object_pose" },
  { key: "mesh", group: "object", label: "CAD mesh", color: COLOR.gtObject, on: false, mod: "mesh" },
  { key: "bbox", group: "object", label: "2D box", color: "#cfd3d6", on: true, mod: "object_box" },
  { key: "axes", group: "object", label: "Axes", color: "#cfd3d6", on: false, needs: "has_object_pose" },

  { key: "contact", group: "scene", label: "Contact", color: COLOR.contact, on: true, mod: "contact" },
  { key: "keyframes", group: "scene", label: "Key frames", color: COLOR.modelObject, on: true, mod: "keyframes" },
  { key: "visor", group: "scene", label: "VISOR masks", color: COLOR.mask, on: true, mod: "seg_sparse" },
  { key: "visorlabels", group: "scene", label: "Mask names", color: COLOR.mask, on: true, mod: "seg_sparse" },
  { key: "gaze", group: "scene", label: "Gaze", color: "#cfd3d6", on: true, mod: "gaze" },
  { key: "scene", group: "scene", label: "Point cloud", color: "#8fa3b0", on: false, mod: "scene" },
  { key: "depth", group: "scene", label: "Depth", color: "#5fc7c2", on: false, mod: "depth", paused: true },
  { key: "seg", group: "scene", label: "Segmentation", color: COLOR.mask, on: false, mod: "seg", paused: true },

  // The 3D view has its own switches; `is3d` keeps the two sets apart.
  { key: "v3_model_hand", is3d: true, group: "model", label: "Hand", color: COLOR.modelRight, on: true },
  { key: "v3_model_object", is3d: true, group: "model", label: "Object", color: COLOR.modelObject, on: true },
  { key: "v3_hand", is3d: true, group: "truth", label: "Hand", color: COLOR.gtRight, on: true, needs: "has_hand_pose" },
  { key: "v3_object", is3d: true, group: "truth", label: "Object", color: COLOR.gtObject, on: true, mod: "mesh" },
  { key: "v3_surface", is3d: true, group: "scene", label: "Filmed scene", color: "#8fa3b0", on: true, mod: "depth" },
  { key: "v3_picture", is3d: true, group: "scene", label: "Video", color: "#8fa3b0", on: true, without: "depth" },
  { key: "v3_cloud", is3d: true, group: "scene", label: "Room scan", color: "#8fa3b0", on: false, mod: "scene" },
  { key: "v3_contact", is3d: true, group: "scene", label: "Contact", color: COLOR.contact, on: true, mod: "mesh", hand: true },
  { key: "v3_path", is3d: true, group: "scene", label: "Hand path", color: COLOR.gtRight, on: false, mod: "camera_pose", hand: true },
  { key: "v3_camera", is3d: true, group: "scene", label: "Head camera", color: "#8fa3b0", on: true },
  { key: "v3_grid", is3d: true, group: "scene", label: "10 cm grid", color: "#8fa3b0", on: true },
];

// ── per-viewer preferences (best effort) ──
const PREF = "robot-viewer:";
export const pref = {
  get(k, fallback) {
    try {
      const v = localStorage.getItem(PREF + k);
      return v === null ? fallback : JSON.parse(v);
    } catch { return fallback; }
  },
  set(k, v) { try { localStorage.setItem(PREF + k, JSON.stringify(v)); } catch { /* private mode */ } },
};
export const layerPrefs = pref.get("layers", {});

export const S = {
  config: null, loadedAt: null, datasets: [], ds: null,

  // browser
  q: "", hasPred: false, require: new Set(), mods: new Set(), tags: {},
  offset: 0, total: 0, items: [],

  // open sequence
  seq: null, frame: 0, keyframes: [], imu: null, trajXY: null,
  chunks: new Map(), pending: new Set(),
  meshes: new Map(), handMesh: new Map(), handFaces: null, scene: null,

  // model run
  runs: [], runId: "", lastRun: "", pred: null, predHidden: false,
  predChunks: new Map(), predPending: new Set(), predHandMesh: new Map(),

  // stage
  layers: Object.fromEntries(LAYERS.map((l) => [l.key, layerPrefs[l.key] ?? l.on])),
  zoom: { k: 1, x: 0, y: 0 }, split: false, hideVideo: false,
  want3d: false, view3d: false, // asked for, and actually showing (not every sequence has 3D data)

  // request tokens: a response is dropped when its token is no longer current
  listToken: 0, seqToken: 0, predToken: 0,
};

export function resetPrediction() {
  S.predToken++;
  Object.assign(S, {
    runId: "", pred: null, predHidden: false,
    predChunks: new Map(), predPending: new Set(), predHandMesh: new Map(),
  });
}

export function resetSequence(seq) {
  resetPrediction();
  for (const a of seq.actions) a.label = a.label.replace(/\.$/, ""); // Ego4D narrations are sentences
  Object.assign(S, {
    seq, frame: 0, runs: [], imu: null, trajXY: null, scene: null,
    chunks: new Map(), pending: new Set(), handMesh: new Map(), zoom: { k: 1, x: 0, y: 0 },
  });
  S.keyframes = seq.actions
    .flatMap((a) =>
      Object.entries(KEYFRAME_KINDS).flatMap(([k, d]) => {
        const f = a.extra?.critical_frames?.[k];
        return f === undefined || f === null ? [] : [{ f, ...d, label: a.label }];
      })
    )
    .sort((a, b) => a.f - b.f);
}

export function layerAvailable(l, m) {
  if (l.group === "model") {
    const p = S.pred;
    if (!p) return false;
    const hands = (p.has_hands?.length || 0) > 0;
    if (l.key === "pred_hands") return hands;
    if (l.key === "pred_mesh") return !!p.has_mano && !!(m.intrinsics || p.K);
    if (l.key === "v3_model_hand") return !!p.has_mano && !!(m.intrinsics || p.K);
    if (l.key === "pred_objects" || l.key === "v3_model_object") return !!p.has_objects;
    return hands && !!m.has_hand_pose;
  }
  if (l.needs) return !!m[l.needs];
  if (l.hand && !m.has_hand_pose && !S.pred?.has_mano) return false;
  if (l.without) return !hasMod(m, l.without);
  return l.mod ? hasMod(m, l.mod) : true;
}

// Something to stand around: poses from the dataset, or a hand mesh from the selected run.
export const has3d = (m) =>
  (!!m.intrinsics && (m.has_hand_pose || (m.has_object_pose && hasMod(m, "mesh")))) || (!!S.pred?.has_mano && !!(m.intrinsics || S.pred.K));

// ── names ──

// HOI4D and Ego4D ids are opaque, so lead with what is in the video and keep the id underneath.
export function seqTitle(m) {
  const t = m.tags || {};
  const name = t.category_name || t.scenario;
  if (!name) return m.sequence_id;
  return name === "?" ? "Unlabelled scenario" : (name[0].toUpperCase() + name.slice(1)).replace(/\s+/g, " ");
}

// "20261222-155743-wilor-hoi4d-val-5060ti" -> { name: "wilor 5060ti", date: "22 Dec" }
export function runName(run) {
  const id = run.run_id;
  const m = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})\d{2}-(.+)$/.exec(id);
  if (!m) return { name: id, date: "", time: "" };
  const [, y, mo, d, hh, mm, slug] = m;
  const sid = S.seq?.meta.sequence_id;
  let name = slug.replace(/^infer-/, "");
  if (sid) name = name.replace(`-${sid}`, "");
  name = name.replace(/-(hoi4d|epic[-_]kitchens|epic|ego4d)(?=-|$)/, "").replace(/-(val|qual)(?=-|$)/, "");
  name = name.replace("wilor-stablehand", "wilor+stablehand").replace("fp-plus-", "fp+");
  const date = new Date(Number(y), Number(mo) - 1, Number(d)).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
  return { name: name.replaceAll("-", " "), date, time: `${hh}:${mm}` };
}

export function runStatus(r) {
  if (!r.status || r.status === "done") return null;
  if (r.status !== "running") return { text: r.status === "failed" ? "Failed" : "Interrupted", bad: true };
  const upd = r.updated_at ? Date.parse(r.updated_at) : NaN;
  const done = r.overall?.num_clips, total = r.overall?.num_windows_total;
  const prog = done != null && total != null ? `, ${done} of ${total} windows` : "";
  return Number.isFinite(upd) && Date.now() - upd > STALE_RUN_MS
    ? { text: `Stalled${prog}`, bad: true }
    : { text: `Running${prog}`, bad: false };
}

// ── toasts ──
export function toast(msg, kind = "info", ms = 3200) {
  const node = el("div", { class: `toast ${kind}`, role: kind === "err" ? "alert" : "status" }, msg);
  $("#toasts").append(node);
  setTimeout(() => node.remove(), kind === "err" ? Math.max(ms, 6000) : ms);
}

export async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* fall through to the selection-based copy used over plain http */ }
  const host = document.querySelector("dialog[open]") || document.body; // a modal makes the rest inert
  const ta = el("textarea", { style: "position:fixed;opacity:0", "aria-hidden": "true" });
  ta.value = text;
  host.append(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { ok = false; }
  ta.remove();
  return ok;
}

// Set by app.js. Data loaders call these when something arrives; they never touch the UI directly.
export const hooks = {
  redraw() {},        // repaint the current frame
  dataChanged() {},   // annotation or prediction coverage changed: rebuild the timeline too
};
