// Dataset viewer entry point: opening sequences and runs, playback, keyboard, reload.
import {
  $, S, api, el, enc, fmt, fmtDuration, frameFromTime, has3d, hasMod, hooks, copyText, layerPrefs, pref, CHUNK,
  resetPrediction, resetSequence, runName, seqPath, seqTitle, toast,
} from "./state.js?v=7";
import { ensureChunk, ensurePredChunk, chunkStart, loadPrediction } from "./data.js?v=7";
import { applyZoom, bindZoom, drawStage, updateModalityImages } from "./stage.js?v=7";
import { createTimeline, MAX_VISIBLE_CHUNKS } from "./timeline.js?v=7";
import { bindBrowser, loadSequences, markOpen, renderOverview, renderTabs, selectDataset } from "./browser.js?v=7";
import {
  bindInspector, markRun, renderActions, renderDetails, renderLayers, renderResult, renderRuns,
  updateActions, updateTrajectory,
} from "./inspector.js?v=7";
import { bindCommand, openCommand } from "./terminal.js?v=7";

const narrow = matchMedia("(max-width: 900px)");
const video = $("#video");
const timeline = createTimeline($("#timeline"), { onSeek: seekFrame, onViewChange: viewChanged });

// ── painting ──
let queued = false;
function redraw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; paint(); });
}
hooks.redraw = redraw;
hooks.dataChanged = () => {
  timeline.invalidate();
  if (S.pred?.truncated) renderResult();
  redraw();
};

function paint() {
  if (!S.seq) return;
  const { fps } = S.seq.meta, f = S.frame, t = f / fps;
  const notes = drawStage();
  if (S.view3d) view3d.update(f);
  updateModalityImages(isPaused());
  timeline.follow();
  timeline.draw();
  updateTrajectory(f);

  if (document.activeElement !== $("#frame")) $("#frame").value = f;
  $("#time").textContent = t < 60 ? `${t.toFixed(2)} s` : `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, "0")}`;
  const labels = updateActions(t);
  const sig = `${labels.join("|")}#${notes.join("|")}`, cap = $("#caption");
  if (cap.dataset.sig !== sig) {
    cap.dataset.sig = sig;
    cap.title = labels.join(", ");
    cap.replaceChildren(labels.join(", "), ...notes.map((n) => el("span", {}, n)));
  }
  updateStageNote(f);
}

// ── messages on the video ──
let mediaNote = "";
function updateStageNote(f) {
  const box = $("#stage-note"), p = S.pred;
  let sig = "", make = null;
  if (mediaNote) { sig = mediaNote; make = () => [mediaNote]; }
  else if (p && !S.predHidden && !p.frameSet.has(f)) {
    const next = nearestCovered(f);
    sig = `gap:${next}`;
    make = () => ["The model was not run on this frame.", el("button", { onclick: () => seekFrame(next) }, `Go to frame ${fmt(next)}`)];
  } else if (p && S.predHidden) { sig = "hidden"; make = () => ["Model overlay hidden. Press G to show it."]; }
  box.hidden = !sig;
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  if (make) box.replaceChildren(...make());
}

function nearestCovered(f) {
  const fi = S.pred.frame_indices;
  let lo = 0, hi = fi.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (fi[mid] < f) lo = mid + 1; else hi = mid; }
  return lo > 0 && Math.abs(fi[lo - 1] - f) < Math.abs(fi[lo] - f) ? fi[lo - 1] : fi[lo];
}

// ── routing: #dataset/sequence/frame ──
function parseHash() {
  const [dataset = "", sid = "", frame = ""] = location.hash.slice(1).split("/").map((p) => {
    try { return decodeURIComponent(p); } catch { return p; }
  });
  return { dataset, sid, frame: Math.max(0, Number(frame) || 0) };
}
let hashTimer;
function writeHash(dataset, sid = "", frame = 0) {
  clearTimeout(hashTimer);
  // Browsers throttle replaceState, so scrubbing only writes the address once it settles.
  hashTimer = setTimeout(() => {
    history.replaceState(null, "", `#${enc(dataset)}${sid ? `/${enc(sid)}${frame ? `/${frame}` : ""}` : ""}`);
  }, 150);
}

// ── opening things ──
function setView(open) {
  $("#app").dataset.view = open ? "player" : "overview";
  $("#overview").hidden = open;
  $("#player").hidden = $("#inspector").hidden = !open;
}

function closeSequence() {
  S.seqToken++;
  resetPrediction();
  video.pause();
  video.removeAttribute("src");
  video.load();
  S.seq = null;
  sync3d();
  setView(false);
}

async function openDataset(name) {
  closeSequence();
  writeHash(name);
  await selectDataset(name);
}

async function openSequence(dataset, sid, startFrame = 0) {
  const token = ++S.seqToken;
  if (narrow.matches) $("#app").classList.add("no-list");
  let seq;
  try {
    seq = await api(`/api/sequence/${enc(dataset)}/${enc(sid)}`);
  } catch (e) {
    if (token === S.seqToken) toast(`Could not open ${sid}: ${e.message}`, "err");
    return;
  }
  if (token !== S.seqToken) return;
  resetSequence(seq);
  const m = seq.meta;
  S.frame = Math.min(startFrame, m.num_frames - 1);
  // The 2D box repeats what the 3D box shows, so start with it only where it is all there is.
  if (layerPrefs.bbox === undefined) S.layers.bbox = !m.has_object_pose;

  setView(true);
  const title = seqTitle(m);
  document.title = `${title}, Robot dataset viewer`;
  $("#seq-title").textContent = title;
  $("#seq-title").title = title;
  $("#seq-id").textContent = m.sequence_id;
  $("#copy-id").hidden = title === m.sequence_id;
  $("#seq-specs").textContent = `${m.width} × ${m.height}, ${fmt(m.fps, m.fps % 1 ? 2 : 0)} fps, ${fmtDuration(m.duration_s)}`;
  $("#frame-total").textContent = `of ${fmt(m.num_frames - 1)}`;
  $("#frame").max = m.num_frames - 1;
  $("#stage-area").style.setProperty("--ar", m.width / m.height);
  $("#split").hidden = !hasMod(m, "depth") && !hasMod(m, "seg");
  if ($("#split").hidden) setSplit(false);
  $("#action-search").value = "";

  applyZoom();
  sync3d();
  renderRuns();
  renderResult();
  renderLayers();
  renderActions();
  renderDetails();
  markOpen();
  timeline.reset();
  $("#tl-run").hidden = true;
  startMedia(token);
  writeHash(dataset, sid, S.frame);
  redraw();
  loadImu(token);
  await loadRuns();
  // Stay on the same run while moving through the list.
  if (token === S.seqToken && S.runs.some((r) => r.run_id === S.lastRun)) await selectRun(S.lastRun, { jump: !startFrame });
}

async function loadRuns() {
  const m = S.seq.meta, token = S.seqToken;
  try {
    const runs = await api(`/api/runs?dataset=${enc(m.dataset)}&sequence_id=${enc(m.sequence_id)}`);
    if (token !== S.seqToken) return;
    S.runs = runs;
    renderRuns();
  } catch (e) {
    if (token === S.seqToken) toast(`Could not list model runs: ${e.message}`, "err");
  }
}

async function selectRun(id, { jump = true } = {}) {
  resetPrediction();
  S.runId = id;
  markRun();
  const token = S.predToken;
  if (id) {
    try {
      const pred = await loadPrediction(id);
      if (token !== S.predToken) return;
      S.pred = pred;
    } catch (e) {
      if (token !== S.predToken) return;
      S.runId = "";
      markRun();
      toast(`Could not load this run: ${e.message}`, "err");
    }
  }
  sync3d();
  renderResult();
  renderLayers();
  timeline.invalidate();
  const covered = S.pred?.frame_indices.length > 0;
  $("#tl-run").hidden = !covered;
  if (covered && jump) {
    if (!S.pred.frameSet.has(S.frame)) seekFrame(nearestCovered(S.frame));
    if (timeline.runIsTiny()) timeline.zoomToRun();
  }
  redraw();
}

async function loadImu(token) {
  const m = S.seq.meta;
  if (!hasMod(m, "imu")) return;
  try {
    const d = await api(`/api/sequence/${seqPath(m)}/imu?points=1200`);
    if (token !== S.seqToken) return;
    S.imu = d;
    timeline.invalidate();
    redraw();
  } catch (e) {
    if (token === S.seqToken) toast(`Could not read the IMU track: ${e.message}`, "err");
  }
}

// Fill in annotations for the visible part of the timeline once it is short enough to be cheap.
function viewChanged({ start, end }) {
  const a = chunkStart(start), b = Math.min(end, S.seq.meta.num_frames);
  if ((b - a) / CHUNK > MAX_VISIBLE_CHUNKS) return;
  for (let s = a; s < b; s += CHUNK) { ensureChunk(s); ensurePredChunk(s); }
}

// ── playback ──
// When the browser cannot decode the codec (HEVC on many Linux builds) the audio clock still runs
// but no picture arrives. `still` mode then shows server-decoded frames instead.
let still = false;
let stillClock = null; // {t0, f0} while playing without a working video clock
let stillBusy = false, stillShown = -1;

const isPaused = () => (still ? !stillClock : video.paused);

function startMedia(token) {
  still = false;
  stillClock = null;
  stillShown = -1;
  mediaNote = "";
  $("#still").hidden = true;
  setPlaying(false);
  video.src = S.seq.video_url;
  video.playbackRate = Number($("#rate").value);
  video.onloadedmetadata = () => {
    if (token !== S.seqToken) return;
    if (!video.videoWidth) useStills();
    else video.currentTime = (S.frame + 0.5) / S.seq.meta.fps;
  };
  video.onerror = () => { if (token === S.seqToken && S.seq) useStills(); };
}

function useStills() {
  if (still) return;
  still = true;
  video.pause();
  $("#still").hidden = false;
  toast("This browser cannot play the video's format, so the viewer is showing still frames. Playback may skip.", "info", 6000);
  showStill();
}

function showStill() {
  if (!still || !S.seq || stillBusy || stillShown === S.frame) return;
  const f = S.frame, token = S.seqToken, img = $("#still");
  const next = new Image();
  stillBusy = true;
  const done = (ok) => {
    stillBusy = false;
    if (token !== S.seqToken) return showStill();
    stillShown = f;
    mediaNote = ok ? "" : "This frame could not be read. Check that the video file exists on amdserver.";
    if (ok) img.src = next.src;
    redraw();
    showStill(); // catch up when the playhead moved meanwhile
  };
  next.onload = () => done(true);
  next.onerror = () => done(false);
  next.src = `/api/frame/${seqPath(S.seq.meta)}/${f}.webp?w=1280`;
}

function setPlaying(on) {
  $("#play use").setAttribute("href", on ? "#i-pause" : "#i-play");
  $("#play").setAttribute("aria-label", on ? "Pause" : "Play");
}

function pause() {
  if (still) { stillClock = null; setPlaying(false); redraw(); } else video.pause();
}

function togglePlay() {
  if (!S.seq) return;
  if (!isPaused()) return pause();
  if (still) {
    if (S.frame >= S.seq.meta.num_frames - 1) S.frame = 0;
    stillClock = { t0: performance.now(), f0: S.frame };
    setPlaying(true);
    requestAnimationFrame(stillTick);
  } else video.play().catch((e) => toast(`Could not play the video: ${e.message}`, "err"));
}

function stillTick(now) {
  if (!stillClock || !S.seq) return;
  const { fps, num_frames: n } = S.seq.meta;
  S.frame = Math.min(n - 1, stillClock.f0 + Math.floor(((now - stillClock.t0) / 1000) * fps * Number($("#rate").value)));
  showStill();
  paint();
  if (S.frame >= n - 1) pause();
  else requestAnimationFrame(stillTick);
}

function seekFrame(f) {
  if (!S.seq) return;
  const m = S.seq.meta;
  pause();
  S.frame = Math.max(0, Math.min(m.num_frames - 1, Math.round(f)));
  writeHash(m.dataset, m.sequence_id, S.frame);
  if (still) showStill();
  else video.currentTime = (S.frame + 0.5) / m.fps;
  redraw();
}
const seekTime = (t) => seekFrame(frameFromTime(t, S.seq.meta.fps, S.seq.meta.num_frames));
const second = () => Math.round(S.seq.meta.fps);

function syncFromVideo(time) {
  if (!S.seq || still) return;
  S.frame = frameFromTime(time, S.seq.meta.fps, S.seq.meta.num_frames);
}

function bindVideo() {
  const onFrame = (_, md) => {
    if (S.seq && !video.paused) { syncFromVideo(md.mediaTime); paint(); }
    video.requestVideoFrameCallback(onFrame);
  };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame);
  else video.addEventListener("timeupdate", () => { if (!video.paused) { syncFromVideo(video.currentTime); redraw(); } });
  video.addEventListener("play", () => setPlaying(true));
  video.addEventListener("pause", () => {
    if (still || !S.seq) return;
    setPlaying(false);
    if (!video.seeking) syncFromVideo(video.currentTime);
    writeHash(S.seq.meta.dataset, S.seq.meta.sequence_id, S.frame);
    redraw();
  });
  // Seeks are issued from S.frame, so the picture catches up with the overlay, never the reverse.
  video.addEventListener("seeked", redraw);
}

// ── 3D view (three.js is only fetched the first time it is opened) ──
let view3d = null;

async function set3d(on) {
  S.want3d = on;
  await sync3d();
}

// Shows the 3D view when it was asked for and this sequence has something to put in it.
async function sync3d() {
  const m = S.seq?.meta, can = !!m && has3d(m), btn = $("#toggle-3d");
  btn.disabled = !can;
  btn.title = can ? "Walk around the hand and the object in 3D (3)"
    : "3D needs hand or object poses. Select a run that has a hand mesh.";
  if (S.want3d && can && !view3d) {
    try {
      view3d = await import("./view3d.js?v=7");
      view3d.show();
    } catch (e) {
      view3d = null;
      S.want3d = false;
      toast(`Could not start the 3D view: ${e.message}`, "err");
    }
  }
  const on = S.want3d && can && !!view3d && S.seq?.meta === m;
  if (on === S.view3d) return;
  S.view3d = on;
  if (on) {
    setSplit(false);
    S.zoom = { k: 1, x: 0, y: 0 };
    applyZoom();
  }
  $("#stage-area").classList.toggle("three", on);
  $("#view3d").hidden = !on;
  btn.setAttribute("aria-pressed", String(on));
  (on ? $("#v3-foot") : $("#stage")).append($("#stage-note"));
  if (on) view3d.show();
  if (S.seq) renderLayers();
  redraw();
}

function setSplit(on) {
  if (on && S.view3d) set3d(false);
  S.split = on;
  $("#side").hidden = !on;
  $("#stage-area").classList.toggle("split", on);
  $("#split").setAttribute("aria-pressed", String(on));
  redraw();
}

function toggleVideo() {
  S.hideVideo = !S.hideVideo;
  $("#stage").classList.toggle("no-video", S.hideVideo);
  $("#video-toggle").setAttribute("aria-pressed", String(!S.hideVideo));
}

function toggleModel() {
  if (!S.pred) return;
  S.predHidden = !S.predHidden;
  redraw();
}

function stepAction(dir) {
  const t = S.frame / S.seq.meta.fps, acts = S.seq.actions;
  const a = dir > 0 ? acts.find((x) => x.start_s > t + 0.05) : acts.findLast((x) => x.start_s < t - 0.3);
  if (a) seekTime(a.start_s + 0.001);
}

function stepDrawnMask(dir) {
  const fs = S.seq.polygons?.manual || [];
  const f = dir > 0 ? fs.find((x) => x > S.frame) : fs.findLast((x) => x < S.frame);
  if (f !== undefined) seekFrame(f);
}

// ── reload ──
let reloading = false;
async function reload() {
  if (reloading) return;
  reloading = true;
  const btn = $("#reload");
  btn.disabled = true;
  btn.classList.add("busy");
  try {
    const res = await api("/api/reload", { method: "POST" });
    [S.datasets, S.config] = await Promise.all([api("/api/datasets"), api("/api/viewer/config").catch(() => S.config)]);
    S.loadedAt = res.reloaded_at || String(Date.now());
    S.ds = S.datasets.find((d) => d.name === S.ds?.name) || S.datasets[0];
    renderTabs();
    showLoaded(res.reloaded_at, res.runs_count);
    const list = $("#seq-list"), top = list.scrollTop;
    await loadSequences(true, Math.max(150, Math.min(500, S.items.length)));
    list.scrollTop = top;
    const fresh = S.seq ? await reloadOpenSequence() : (renderOverview(), null);
    toast(fresh ? `Found a new run on this video: ${runName(fresh).name}`
      : res.new_runs_count > 0 ? `Found ${res.new_runs_count} new ${res.new_runs_count === 1 ? "run" : "runs"}` : "No new runs");
  } catch (e) {
    toast(`Reload failed: ${e.message}`, "err");
  } finally {
    reloading = false;
    btn.disabled = false;
    btn.classList.remove("busy");
  }
}

// Returns the run that appeared since the last look, if any, after switching to it.
async function reloadOpenSequence() {
  const before = new Set(S.runs.map((r) => r.run_id)), selected = S.runId;
  S.chunks.clear();
  S.pending.clear();
  S.handMesh.clear();
  await loadRuns();
  const fresh = S.runs.find((r) => !before.has(r.run_id));
  if (fresh) await selectRun(fresh.run_id);
  else await selectRun(S.runs.some((r) => r.run_id === selected) ? selected : "", { jump: false });
  return fresh;
}

function showLoaded(iso, runs) {
  const d = new Date(iso);
  const at = Number.isNaN(d.getTime()) ? "" : `, read at ${d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`;
  $("#runs-meta").textContent = runs == null ? "" : `${runs} model runs${at}`;
}

// ── wiring ──
function bindControls() {
  $("#play").onclick = togglePlay;
  $("#prev").onclick = () => seekFrame(S.frame - 1);
  $("#next").onclick = () => seekFrame(S.frame + 1);
  $("#back").onclick = () => seekFrame(S.frame - second());
  $("#fwd").onclick = () => seekFrame(S.frame + second());
  $("#rate").onchange = (e) => {
    video.playbackRate = Number(e.target.value);
    if (stillClock) stillClock = { t0: performance.now(), f0: S.frame };
  };
  $("#frame").addEventListener("change", (e) => seekFrame(Number(e.target.value) || 0));
  $("#frame").addEventListener("keydown", (e) => { if (e.key === "Enter") e.target.blur(); });
  $("#video-toggle").onclick = toggleVideo;
  $("#toggle-3d").onclick = () => set3d(!S.want3d);
  $("#split").onclick = () => setSplit(!S.split);
  $("#visor-prev").onclick = () => stepDrawnMask(-1);
  $("#visor-next").onclick = () => stepDrawnMask(1);
  $("#tl-fit").onclick = () => timeline.fit();
  $("#tl-run").onclick = () => timeline.zoomToRun();
  $("#tl-in").onclick = () => timeline.zoomBy(0.5);
  $("#tl-out").onclick = () => timeline.zoomBy(2);
  $("#open-command").onclick = openCommand;
  $("#reload").onclick = reload;
  $("#help-open").onclick = () => $("#help").showModal();
  $("#copy-id").onclick = async () => {
    const id = S.seq.meta.sequence_id;
    toast((await copyText(id)) ? "Copied the sequence id" : `Could not copy. The id is ${id}`);
  };
  $("#sidebar-toggle").onclick = () => $("#app").classList.toggle("no-list");
  $("#theme").onclick = () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    pref.set("theme", root.dataset.theme);
    repaintAll();
  };
  // After a mouse click, hand the keyboard back to the player so Space and the arrows keep working.
  $("#app").addEventListener("click", (e) => {
    if (e.detail > 0) e.target.closest("button, input[type=checkbox], input[type=radio]")?.blur();
  });
  for (const d of document.querySelectorAll("dialog")) {
    d.addEventListener("click", (e) => { if (e.target === d || e.target.closest("[data-close]")) d.close(); });
  }
}

const KEYS = {
  " ": togglePlay,
  ArrowRight: (e) => seekFrame(S.frame + (e.shiftKey ? second() : 1)),
  ArrowLeft: (e) => seekFrame(S.frame - (e.shiftKey ? second() : 1)),
  "]": () => stepAction(1), "[": () => stepAction(-1),
  ".": () => stepDrawnMask(1), ",": () => stepDrawnMask(-1),
  "+": () => timeline.zoomBy(0.5), "=": () => timeline.zoomBy(0.5), "-": () => timeline.zoomBy(2), 0: () => timeline.fit(),
  g: toggleModel, b: toggleVideo, c: openCommand,
  3: () => { if (!$("#toggle-3d").disabled) set3d(!S.view3d); },
  v: () => { if (!$("#split").hidden) setSplit(!S.split); },
};

function onKey(e) {
  if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
  const t = e.target;
  if (t.matches("select, textarea, input:not([type=checkbox], [type=radio])")) return;
  if (e.key === "?") return void $("#help").showModal();
  if (e.key === "R" && e.shiftKey) return void reload();
  // Space keeps its own meaning on a control reached with Tab. Up and down still move between runs.
  if (e.key === " " && t.closest("button, input, summary")) return;
  const run = S.seq && KEYS[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (!run) return;
  e.preventDefault();
  run(e);
}

function repaintAll() {
  timeline.invalidate();
  redraw();
}

async function init() {
  [S.datasets, S.config] = await Promise.all([api("/api/datasets"), api("/api/viewer/config").catch(() => null)]);
  S.loadedAt = S.config?.loaded_at || String(Date.now());
  showLoaded(S.config?.loaded_at, S.config?.num_runs);
  bindBrowser({ open: openSequence, dataset: openDataset });
  bindInspector({ select: (id) => { S.lastRun = id; return selectRun(id); }, seek: seekFrame, seekTime, redraw });
  bindCommand();
  bindControls();
  bindVideo();
  bindZoom($("#stage"), { redraw, click: togglePlay });
  document.addEventListener("keydown", onKey);
  new ResizeObserver(repaintAll).observe($("#stage-area"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaintAll);
  document.fonts.ready.then(repaintAll); // canvas text needs the font before its first use
  document.fonts.load('12px "Plex Sans"').then(repaintAll);
  addEventListener("hashchange", () => {
    const h = parseHash();
    if (h.sid && h.sid !== S.seq?.meta.sequence_id) followHash(h);
    else if (h.sid && S.seq) seekFrame(h.frame);
  });
  if (narrow.matches) $("#app").classList.add("no-list");
  await followHash(parseHash());
}

async function followHash(h) {
  const ds = S.datasets.find((d) => d.name === h.dataset) || S.datasets.find((d) => d.with_pred) || S.datasets.find((d) => d.indexed) || S.datasets[0];
  if (ds.name !== S.ds?.name) await selectDataset(ds.name);
  if (h.sid) await openSequence(ds.name, h.sid, h.frame);
}

init().catch((e) => {
  console.error(e);
  $("#overview").replaceChildren(el("h1", {}, "The viewer could not start"), el("p", { class: "lead" }, `The server did not answer: ${e.message}. Check scripts/viewer.sh status on amdserver.`));
});
