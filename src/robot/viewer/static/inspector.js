// Right-hand panel: model runs and metrics, overlay switches, action list, sequence details.
import {
  $, S, LAYERS, LAYER_GROUPS, api, el, fmt, fmtDuration, hasMod, layerAvailable, layerPrefs, modName,
  plural, pref, runName, runStatus, seqPath,
} from "./state.js?v=6";
import { maskColor } from "./render.js?v=6";
import { loadedErrors } from "./data.js?v=6";

// The server rounds run metrics to a whole millimetre, so do not show decimals it does not have.
const mm = (v) => (v == null ? null : `${(v * 1000).toFixed(0)} mm`);
const pct = (v) => (v == null ? null : `${(v * 100).toFixed(0)}%`);
const num = (d) => (v) => (v == null ? null : Number(v).toFixed(d));

const METRICS = [
  ["mpjpe_m", "Joint error (MPJPE)", mm, "Mean distance between model and true joints"],
  ["pa_mpjpe_m", "Pose only (PA-MPJPE)", mm, "Joint error after aligning position, rotation and scale"],
  ["rte_m", "Wrist position (RTE)", mm, "Distance between model and true wrist"],
  ["obj_trans_err_m", "Object position", mm, "Object translation error"],
  ["obj_rot_err_deg", "Object rotation", (v) => (v == null ? null : `${Number(v).toFixed(1)}°`), "Object rotation error"],
  ["penetration_depth_m", "Penetration depth", mm, "How far the hand sinks into the object"],
  ["contact_f1", "Contact F1", pct, "Agreement with true contact frames"],
  ["hand_recall", "Hands found", pct, "Share of true hands the model found"],
  ["acc_err_mps2", "Acceleration error, m/s²", num(2), "Difference in joint acceleration"],
  ["jitter_mps2", "Jitter, m/s²", num(2), "Mean joint acceleration of the model output"],
];

let actions = { select() {}, seek() {}, redraw() {} };

// ── runs ──
export function renderRuns() {
  const box = $("#runs");
  if (!S.runs.length) {
    box.replaceChildren(el("p", { class: "note" }, "No model has been run on this video yet."));
    return;
  }
  // Compare on joint error where there is ground truth, otherwise on jitter.
  const has = (k) => S.runs.some((r) => r.sequence_metrics?.[k] != null);
  const [key, head, show] = has("mpjpe_m") ? ["mpjpe_m", "Error, mm", (v) => (v == null ? null : (v * 1000).toFixed(0))] : has("jitter_mps2") ? ["jitter_mps2", "Jitter, m/s²", num(1)] : [null, "", () => ""];
  const names = S.runs.map((r) => runName(r));
  const row = (id, name, value, when, title, sub) => {
    const radio = el("input", { type: "radio", name: "run", value: id });
    radio.checked = id === S.runId;
    radio.addEventListener("change", () => actions.select(id));
    const tr = el("tr", { "data-run": id, class: id === S.runId ? "on" : "", title },
      el("td", {}, el("label", {}, radio, el("span", {}, name, sub ? el("small", { class: sub.bad ? "bad" : "" }, sub.text) : null))),
      el("td", {}, value), el("td", {}, when));
    tr.addEventListener("click", (e) => { if (!e.target.closest("label")) radio.click(); });
    return tr;
  };
  box.replaceChildren(el("table", { class: "runs-table" },
    el("thead", {}, el("tr", {}, el("th", {}, "Run"), el("th", {}, head), el("th", {}, "Date"))),
    el("tbody", {},
      row("", S.seq.meta.has_hand_pose || S.seq.meta.has_object_pose ? "None, ground truth only" : "None", "", "", ""),
      S.runs.map((r, i) => {
        // Same name on the same day: add the time so the rows can be told apart.
        const twin = names.some((n, j) => j !== i && n.name === names[i].name && n.date === names[i].date);
        return row(r.run_id, names[i].name, (key && show(r.sequence_metrics?.[key])) || "–", twin ? `${names[i].date} ${names[i].time}` : names[i].date, r.run_id, runStatus(r));
      }))));
}

export function markRun() {
  for (const tr of document.querySelectorAll("#runs tr[data-run]")) {
    const on = tr.dataset.run === S.runId;
    tr.classList.toggle("on", on);
    tr.querySelector("input").checked = on;
  }
}

export function renderResult() {
  const box = $("#result"), p = S.pred;
  box.hidden = !p;
  if (!p) return;
  const sm = p.sequence_metrics || {}, n = p.frame_indices.length;
  const shown = METRICS.map(([k, label, f, tip]) => [label, f(sm[k]), tip]).filter((r) => r[1] !== null);
  const errs = loadedErrors();
  const worst = errs.length ? errs.reduce((a, b) => (b[1] > a[1] ? b : a)) : null;
  const wins = p.windows || [];
  box.replaceChildren(
    el("h2", {}, "Result on this video"),
    el("p", { class: "note" }, `Covers ${plural(n, "frame")} of ${fmt(S.seq.meta.num_frames)}. `,
      p.error ? el("span", { class: "bad" }, p.error) : null,
      p.gt_error ? el("span", { class: "bad" }, `Could not compare with ground truth: ${p.gt_error}`) : null),
    shown.length
      ? el("dl", { class: "metrics" }, shown.map(([l, v, tip], i) => [el("dt", { title: tip, class: i ? "" : "lead" }, l), el("dd", { class: i ? "" : "lead" }, v)]))
      : el("p", { class: "note" }, "This run has no metrics for this video."),
    el("div", { class: "jumps" },
      worst ? el("button", { class: "btn", onclick: () => actions.seek(worst[0]) }, `Worst${p.truncated ? " loaded" : ""} frame, ${worst[1].toFixed(0)} mm`) : null,
      wins.slice(0, 8).map(([a, b]) => el("button", { class: "btn", title: `Go to frame ${a}`, onclick: () => actions.seek(a) }, wins.length > 1 ? `${fmt(a)}–${fmt(b)}` : "Start of run")),
      wins.length > 8 ? el("span", { class: "note" }, `and ${wins.length - 8} more windows`) : null));
}

// ── overlay switches ──
export function renderLayers() {
  const m = S.seq.meta;
  const groups = LAYER_GROUPS.map((g) => [g, LAYERS.filter((l) => l.group === g.id && !!l.is3d === S.view3d && layerAvailable(l, m))]).filter(([, ls]) => ls.length);
  const key = S.view3d
    ? (S.pred && m.has_hand_pose ? el("p", { class: "note" }, "Solid is ground truth, see-through is the model.") : "")
    : S.pred && m.has_hand_pose
    ? el("p", { class: "layer-key" },
        el("span", {}, line(false), "Ground truth"), el("span", {}, line(true), "Model"))
    : "";
  $("#layers").replaceChildren(key, ...groups.map(([g, ls]) => el("div", { class: "layer-group" }, el("h3", {}, g.label), ls.map(layerSwitch))));
  if (!groups.length) $("#layers").replaceChildren(el("p", { class: "note" }, "This sequence has no annotations to draw on the video."));
}

function line(dashed) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg"), l = document.createElementNS(ns, "path");
  svg.setAttribute("viewBox", "0 0 26 10");
  l.setAttribute("d", "M1 5h24");
  if (dashed) l.setAttribute("stroke-dasharray", "5 4");
  svg.append(l);
  return svg;
}

function layerSwitch(l) {
  const box = el("input", { type: "checkbox", style: `--c:${l.color}`, "data-layer": l.key });
  box.checked = S.layers[l.key];
  box.addEventListener("change", () => setLayer(l.key, box.checked));
  return el("label", { class: "check", title: l.paused ? "Shown while paused" : undefined }, box, l.label);
}

export function setLayer(key, on) {
  S.layers[key] = layerPrefs[key] = on;
  pref.set("layers", layerPrefs);
  const box = $(`[data-layer="${key}"]`);
  if (box) box.checked = on;
  actions.redraw();
}

// ── actions ──
let actionNodes = [];
let current = new Set();

export function renderActions(filter = "") {
  const q = filter.trim().toLowerCase();
  const acts = S.seq.actions;
  actionNodes = [];
  current = new Set();
  const items = acts.flatMap((a, i) => {
    if (q && !a.label.toLowerCase().includes(q)) return [];
    const b = el("button", { onclick: () => actions.seekTime(a.start_s + 0.001) }, el("time", {}, fmtDuration(a.start_s)), el("span", {}, a.label));
    actionNodes.push([i, b]);
    return [el("li", {}, b)];
  });
  $("#action-list").replaceChildren(...(items.length ? items : [el("li", { class: "none" }, acts.length ? "No action matches." : "This sequence has no action labels.")]));
  $("#action-search").hidden = acts.length < 12;
}

// Returns the labels active at time t and highlights them in the list.
export function updateActions(t) {
  const active = new Set(), labels = [];
  S.seq.actions.forEach((a, i) => { if (a.start_s <= t && t <= a.end_s) { active.add(i); labels.push(a.label); } });
  if (active.size !== current.size || [...active].some((i) => !current.has(i))) {
    current = active;
    let first = null;
    for (const [i, node] of actionNodes) {
      const on = active.has(i);
      node.classList.toggle("now", on);
      if (on && !first) first = node;
    }
    const list = $("#action-list");
    if (first && !$("#pane-actions").hidden && !list.matches(":hover")) list.scrollTop = first.offsetTop - list.offsetTop - list.clientHeight / 3;
  }
  return labels;
}

// ── details ──
export function renderDetails() {
  const m = S.seq.meta, K = m.intrinsics;
  const known = { rel: 1, num_actions: 1 };
  const facts = [
    ["Id", m.sequence_id], ["Size", `${m.width} × ${m.height}`], ["Frame rate", `${fmt(m.fps, 2)} fps`],
    ["Length", `${fmtDuration(m.duration_s)}, ${plural(m.num_frames, "frame")}`],
    ["Focal length", K ? `${fmt(K[0][0], 1)}, ${fmt(K[1][1], 1)} px` : "Not calibrated"],
    K ? ["Centre", `${fmt(K[0][2], 1)}, ${fmt(K[1][2], 1)} px`] : null,
    ["Contains", (m.modalities || []).map(modName).join(", ")],
    ...Object.entries(m.tags || {}).filter(([k]) => !known[k]).map(([k, v]) => [k[0].toUpperCase() + k.slice(1).replaceAll("_", " "), Array.isArray(v) ? v.join(", ") || "–" : String(v)]),
    ["File", m.video_path],
  ].filter(Boolean);
  $("#facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  $("#clip-out").replaceChildren();
  renderTrajectory();
  renderVisor();
}

function renderVisor() {
  const P = S.seq.polygons;
  $("#visor-section").hidden = !P;
  if (!P) return;
  const interp = P.interpolated.reduce((t, [a, b]) => t + b - a + 1, 0);
  $("#visor-note").textContent = `${plural(P.manual.length, "hand-drawn frame")}, ${fmt(interp)} interpolated.`;
  $("#visor-names").replaceChildren(...P.names.map((n) => el("li", {}, el("i", { style: `background:${maskColor(n)}` }), n)));
}

const TW = 288, TH = 180, TPAD = 18;
function renderTrajectory() {
  const svg = $("#traj"), traj = S.seq.camera_trajectory;
  $("#traj-section").hidden = !traj?.length;
  svg.replaceChildren();
  S.trajXY = null;
  if (!traj?.length) return;
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (const p of traj) { x0 = Math.min(x0, p[1]); x1 = Math.max(x1, p[1]); z0 = Math.min(z0, p[3]); z1 = Math.max(z1, p[3]); }
  const span = Math.max(x1 - x0, ((z1 - z0) * (TW - 2 * TPAD)) / (TH - 2 * TPAD), 0.05);
  const s = (TW - 2 * TPAD) / span;
  S.trajXY = traj.map((p) => [TW / 2 + (p[1] - (x0 + x1) / 2) * s, TH / 2 - (p[3] - (z0 + z1) / 2) * s]);
  const mk = (tag, attrs) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const [sx, sy] = S.trajXY[0];
  svg.append(
    mk("polyline", { points: S.trajXY.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" "), fill: "none", stroke: "var(--ink-3)", "stroke-width": 1.5 }),
    mk("circle", { cx: sx, cy: sy, r: 3.5, fill: "var(--panel)", stroke: "var(--ink-3)", "stroke-width": 1.5 }),
    mk("circle", { id: "traj-dot", r: 5, fill: "var(--ink)" }));
  $("#traj-note").textContent = `Moves ${Math.max(x1 - x0, z1 - z0).toFixed(2)} m. Open circle is the start. Click to go to that moment.`;
}

export function updateTrajectory(f) {
  if (!S.trajXY) return;
  const tr = S.seq.camera_trajectory;
  let k = tr.findIndex((p) => p[0] >= f);
  if (k < 0) k = tr.length - 1;
  $("#traj-dot").setAttribute("cx", S.trajXY[k][0]);
  $("#traj-dot").setAttribute("cy", S.trajXY[k][1]);
}

async function loadClip() {
  const m = S.seq.meta, out = $("#clip-out"), token = S.seqToken;
  const p = new URLSearchParams({ start_s: (S.frame / m.fps).toFixed(3), num: Number($("#clip-num").value) || 8 });
  if ($("#clip-fps").value) p.set("fps", $("#clip-fps").value);
  out.replaceChildren(el("p", { class: "note" }, "Loading…"));
  try {
    const c = await api(`/api/sequence/${seqPath(m)}/clip?${p}`);
    if (token !== S.seqToken) return;
    out.replaceChildren(
      el("div", { class: "clip-strip" }, c.frame_indices.map((f, i) =>
        el("button", { title: `Go to frame ${f}`, onclick: () => actions.seek(f) },
          el("img", { src: `/api/frame/${seqPath(m)}/${f}.webp?w=160`, alt: `Frame ${f}`, loading: "lazy" }), el("span", {}, `${c.timestamps[i].toFixed(2)} s`)))),
      el("table", { class: "tensors" }, el("tbody", {}, Object.entries(c.arrays).map(([k, a]) => {
        const total = Math.max(1, a.shape.reduce((x, y) => x * y, 1));
        return el("tr", {}, el("td", {}, k), el("td", {}, a.shape.join(" × ")), el("td", {}, a.finite === null ? a.dtype : a.finite === 0 ? "empty" : `${Math.round((100 * a.finite) / total)}% filled`));
      }))));
  } catch (e) {
    if (token === S.seqToken) out.replaceChildren(el("p", { class: "bad" }, `Could not load the clip: ${e.message}`));
  }
}

// ── tabs ──
export function showTab(id) {
  for (const b of document.querySelectorAll(".tabs [role=tab]")) {
    const on = b.id === `tab-${id}`;
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
    $(`#${b.getAttribute("aria-controls")}`).hidden = !on;
  }
}

export function bindInspector(handlers) {
  actions = handlers;
  const tabs = [...document.querySelectorAll(".tabs [role=tab]")];
  tabs.forEach((b, i) => {
    b.addEventListener("click", () => showTab(b.id.slice(4)));
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      e.stopPropagation();
      const next = tabs[(i + d + tabs.length) % tabs.length];
      next.click();
      next.focus();
    });
  });
  showTab("compare");
  $("#action-search").addEventListener("input", (e) => renderActions(e.target.value));
  $("#clip-run").addEventListener("click", loadClip);
  $("#traj").addEventListener("click", (e) => {
    if (!S.trajXY) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * TW, y = ((e.clientY - r.top) / r.height) * TH;
    let best = 0, d = Infinity;
    S.trajXY.forEach(([a, b], i) => { const q = (a - x) ** 2 + (b - y) ** 2; if (q < d) { d = q; best = i; } });
    actions.seek(S.seq.camera_trajectory[best][0]);
  });
}
