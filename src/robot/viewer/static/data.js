// Lazy, chunked loading of annotations, meshes, point clouds and model output.
import { S, CHUNK, api, apiBuffer, enc, hasMod, hooks, seqPath, toast } from "./state.js?v=7";
import { hslRgb } from "./render.js?v=7";

export const chunkStart = (f) => Math.floor(f / CHUNK) * CHUNK;

// Ego4D nouns read like "mold_(mold,_molder,_mould)"; keep the first word.
export const objectName = (o) => o.label.replace(/_?\(.*$/, "").replaceAll("_", " ") || o.label;

const hasFrameAnnotations = (m) =>
  m.has_hand_pose || m.has_object_pose || ["hand_box", "object_box", "gaze", "seg_sparse"].some((k) => hasMod(m, k));

// ── ground truth ──
export async function ensureChunk(frame) {
  const m = S.seq?.meta;
  const start = chunkStart(frame);
  if (!m || start < 0 || start >= m.num_frames || !hasFrameAnnotations(m)) return;
  if (S.chunks.has(start) || S.pending.has(start)) return;
  const { pending, chunks, seqToken } = S;
  pending.add(start);
  try {
    const ch = await api(`/api/sequence/${seqPath(m)}/annotations?start=${start}&end=${start + CHUNK}`);
    if (seqToken !== S.seqToken) return;
    chunks.set(start, ch);
    hooks.dataChanged();
  } catch (e) {
    if (seqToken === S.seqToken) toast(`Could not load annotations for frames ${start}–${start + CHUNK - 1}: ${e.message}`, "err");
  } finally {
    // Keep failed chunks marked, so a broken range is reported once instead of on every frame.
    if (chunks.has(start)) pending.delete(start);
  }
}

// ── model output ──
export async function loadPrediction(runId) {
  const m = S.seq.meta;
  const pred = await api(`/api/prediction/${enc(runId)}/${seqPath(m)}?v=${enc(S.loadedAt || "")}`);
  indexFrames(pred);
  pred.frameSet = new Set(pred.frame_indices || []);
  return pred;
}

const indexFrames = (p) => { p.frameMap = new Map((p.frame_indices || []).map((f, i) => [f, i])); };

// Runs above the server's per-request limit arrive as a summary first, then chunk by chunk.
export function predChunkAt(f) {
  const p = S.pred;
  if (!p?.frameSet.has(f)) return null;
  if (!p.truncated) return p;
  const start = chunkStart(f);
  const hit = S.predChunks.get(start);
  if (!hit) ensurePredChunk(start);
  return hit || null;
}

export async function ensurePredChunk(start) {
  const p = S.pred, m = S.seq?.meta;
  if (!p?.truncated || !m || S.predChunks.has(start) || S.predPending.has(start)) return;
  let any = false;
  for (let f = start; f < start + CHUNK && !any; f++) any = p.frameSet.has(f);
  if (!any) return;
  const { predPending, predChunks, predToken } = S;
  predPending.add(start);
  try {
    const ch = await api(`/api/prediction/${enc(p.run_id)}/${seqPath(m)}?start=${start}&end=${start + CHUNK}&v=${enc(S.loadedAt || "")}`);
    if (predToken !== S.predToken) return;
    indexFrames(ch);
    predChunks.set(start, ch);
    predPending.delete(start);
    hooks.dataChanged();
  } catch (e) {
    if (predToken === S.predToken) toast(`Could not load model output for frames ${start}–${start + CHUNK - 1}: ${e.message}`, "err");
  }
}

// Per-frame values at f, or null when they are not loaded.
export function predValuesAt(f) {
  const ch = predChunkAt(f);
  const i = ch?.frameMap.get(f);
  if (i === undefined || !ch) return null;
  return { mpjpe: ch.per_frame?.mpjpe_mm?.[i] ?? null, rte: ch.per_frame?.rte_mm?.[i] ?? null };
}

// [frame, mm] pairs for everything loaded so far.
export function loadedErrors() {
  const p = S.pred;
  if (!p) return [];
  const parts = p.truncated ? [...S.predChunks.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]) : [p];
  return parts.flatMap((c) =>
    c.frame_indices.map((f, i) => [f, c.per_frame?.mpjpe_mm?.[i]]).filter((e) => Number.isFinite(e[1]))
  );
}

// ── hand meshes ──
async function ensureFaces() {
  if (S.handFaces) return;
  const r = await api("/api/hand_faces");
  S.handFaces = { left: Uint32Array.from(r.left), right: Uint32Array.from(r.right) };
}

function meshFrom(cache, start, url) {
  const hit = cache.get(start);
  if (hit !== undefined) return typeof hit === "string" ? null : hit;
  cache.set(start, "pending");
  ensureFaces()
    .then(() => apiBuffer(url))
    .then((b) => { cache.set(start, new Int16Array(b)); hooks.redraw(); })
    .catch(() => cache.set(start, "missing"));
  return null;
}

export const gtHandMesh = (ch) =>
  meshFrom(S.handMesh, ch.start, `/api/sequence/${seqPath(S.seq.meta)}/handmesh?start=${ch.start}&end=${ch.end}`);

export function predHandMesh(frame) {
  const start = chunkStart(frame);
  return meshFrom(S.predHandMesh, start,
    `/api/prediction/${enc(S.pred.run_id)}/${seqPath(S.seq.meta)}/handmesh?start=${start}&end=${start + CHUNK}&v=${enc(S.loadedAt || "")}`);
}

export function objectMesh(path) {
  const ds = S.seq.meta.dataset, key = `${ds}:${path}`;
  const hit = S.meshes.get(key);
  if (hit !== undefined) return typeof hit === "string" ? null : hit;
  S.meshes.set(key, "pending");
  api(`/api/mesh/${enc(ds)}?path=${enc(path)}`)
    .then((r) => { S.meshes.set(key, { v: Float32Array.from(r.vertices), f: Uint32Array.from(r.faces) }); hooks.redraw(); })
    .catch(() => S.meshes.set(key, "missing"));
  return null;
}

// ── scene cloud ──
export function sceneCloud() {
  if (S.scene) return typeof S.scene === "string" ? null : S.scene;
  S.scene = "pending";
  const token = S.seqToken;
  apiBuffer(`/api/scene/${seqPath(S.seq.meta)}?n=60000`)
    .then((b) => {
      if (token !== S.seqToken) return;
      const N = new Uint32Array(b, 0, 1)[0];
      const sc = { N, xyz: new Float32Array(b, 4, 3 * N), label: new Int16Array(b, 4 + 12 * N, N), rgb: new Uint8Array(b, 4 + 14 * N, 3 * N), color: new Uint8Array(3 * N) };
      for (let k = 0; k < N; k++) sc.color.set(hslRgb((sc.label[k] * 137.508) % 360, 0.6, 0.6), 3 * k);
      S.scene = sc;
      hooks.redraw();
    })
    .catch(() => { if (token === S.seqToken) S.scene = "missing"; });
  return null;
}
