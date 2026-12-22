// Dataset tabs, sequence list with filters, and the dataset overview page.
import { $, S, api, el, enc, fmt, fmtDuration, modName, plural, seqTitle, toast } from "./state.js?v=6";

const PAGE = 150;
const POSE_FLAGS = [
  ["has_hand_pose", "Hand pose"], ["has_object_pose", "Object pose"],
  ["has_camera_pose", "Camera pose"], ["has_actions", "Actions"],
];
const countKey = (flag) => `with_${flag.slice(4)}`;

let openSequence = () => {};
let leaveSequence = () => {};
let loading = false;

export function renderTabs() {
  $("#datasets").replaceChildren(
    ...S.datasets.map((d) =>
      el("button", { "aria-current": String(d.name === S.ds?.name), onclick: () => leaveSequence(d.name) }, d.display_name)
    )
  );
  $("#datasets [aria-current=true]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

export async function selectDataset(name) {
  S.ds = S.datasets.find((d) => d.name === name) || S.datasets[0];
  Object.assign(S, { q: "", require: new Set(), mods: new Set(), tags: {} });
  $("#search").value = "";
  renderTabs();
  renderFilters();
  renderOverview();
  await loadSequences(true);
}

// ── filters ──
// Only offer a filter when it would actually split the dataset.
const splits = (n) => n > 0 && n < S.ds.sequences;

function filterBox(set, key, label) {
  const box = el("input", { type: "checkbox" });
  box.checked = set.has(key);
  box.addEventListener("change", () => { box.checked ? set.add(key) : set.delete(key); filtersChanged(); });
  return el("label", { class: "check" }, box, label);
}

function renderFilters() {
  const flags = POSE_FLAGS.filter(([k]) => splits(S.ds[countKey(k)])).map(([k, label]) => filterBox(S.require, k, label));
  const covered = ["hand_pose", "object_pose", "camera_pose", "actions"];
  const mods = (S.ds.modalities || [])
    .filter(([k, n]) => splits(n) && !covered.includes(k))
    .map(([k]) => filterBox(S.mods, k, modName(k)));
  const facets = Object.entries(S.ds.facets || {}).filter(([, v]) => v.length > 1).map(([tag, values]) => facetSelect(tag, values));
  $("#filters").replaceChildren(...flags, ...mods, ...facets);
  $("#filters-toggle").hidden = !$("#filters").children.length;
  labelFilters();
}

function facetSelect(tag, values) {
  const name = tag.replace("_name", "");
  const sel = el("select", { "aria-label": name },
    el("option", { value: "" }, `Any ${name}`),
    [...values]
      .sort((a, b) => String(a[0]).localeCompare(String(b[0]), undefined, { numeric: true }))
      .map(([v, n]) => el("option", { value: v }, `${v === "?" ? "Unlabelled" : v} (${n})`)));
  sel.addEventListener("change", () => {
    if (sel.value) S.tags[tag] = sel.value; else delete S.tags[tag];
    filtersChanged();
  });
  return sel;
}

function labelFilters() {
  const n = S.require.size + S.mods.size + Object.keys(S.tags).length;
  $("#filters-toggle").textContent = n ? `Filters (${n})` : "Filters";
}

function filtersChanged() {
  labelFilters();
  loadSequences(true);
}

// ── list ──
export async function loadSequences(reset, limit = PAGE) {
  const list = $("#seq-list");
  if (!reset && (loading || S.offset >= S.total)) return;
  const token = ++S.listToken;
  if (reset) S.offset = 0;
  if (!S.ds?.indexed) {
    list.replaceChildren();
    $("#seq-count").textContent = "Not indexed yet";
    return;
  }
  const p = new URLSearchParams({ dataset: S.ds.name, offset: S.offset, limit });
  if (S.q) p.set("q", S.q);
  if (S.hasPred) p.set("has_pred", "true");
  S.require.forEach((r) => p.append("require", r));
  S.mods.forEach((r) => p.append("modality", r));
  Object.entries(S.tags).forEach(([k, v]) => p.append("tag", `${k}:${v}`));
  loading = true;
  try {
    const res = await api(`/api/sequences?${p}`);
    if (token !== S.listToken) return;
    if (reset) { S.items = []; list.replaceChildren(); list.scrollTop = 0; }
    S.total = res.total;
    S.offset += res.items.length;
    S.items.push(...res.items);
    $("#seq-count").textContent = res.total === S.ds.sequences ? plural(res.total, "sequence") : `${fmt(res.total)} of ${plural(S.ds.sequences, "sequence")}`;
    list.append(...res.items.map(seqItem));
    if (!S.items.length) list.append(el("li", { class: "none", role: "presentation" }, "No sequence matches. Clear the search or a filter."));
    markOpen();
  } catch (e) {
    if (token === S.listToken) toast(`Could not load the sequence list: ${e.message}`, "err");
  } finally {
    if (token === S.listToken) loading = false;
  }
}

function seqItem(m) {
  const t = m.tags || {}, title = seqTitle(m), models = m.pred_models?.length || 0;
  const missing = POSE_FLAGS.filter(([k]) => !m[k] && splits(S.ds[countKey(k)])).map(([, l]) => `no ${l.toLowerCase()}`);
  const sub = [title === m.sequence_id ? null : m.sequence_id, t.num_actions !== undefined && title === m.sequence_id ? plural(t.num_actions, "action") : null, ...missing];
  return el("li", {
    role: "option", tabindex: "0", "data-id": m.sequence_id, title: `${title}\n${m.sequence_id}`,
    onclick: () => openSequence(m.dataset, m.sequence_id),
    onkeydown: listKeys,
  },
    el("span", { class: "name" }, title),
    el("span", { class: "len" }, models ? el("span", { class: "runs", title: `Model output from ${m.pred_models.join(", ")}` }) : null, fmtDuration(m.duration_s)),
    el("span", { class: "sub" }, sub.filter(Boolean).join(", ")));
}

function listKeys(e) {
  const li = e.currentTarget;
  if (e.key === "Enter" || e.key === " ") li.click();
  else if (e.key === "ArrowDown") li.nextElementSibling?.focus();
  else if (e.key === "ArrowUp") li.previousElementSibling?.focus();
  else return;
  e.preventDefault();
  e.stopPropagation();
}

export function markOpen() {
  const id = S.seq?.meta.sequence_id;
  for (const li of $("#seq-list").children) li.setAttribute("aria-selected", String(!!id && li.dataset.id === id));
}

// ── overview ──
export function renderOverview() {
  const d = S.ds, root = $("#overview");
  const head = [el("h1", {}, d.display_name), el("p", { class: "lead" }, d.description)];
  if (!d.indexed) {
    const cmd = `uv run robot index --dataset ${d.name}`;
    root.replaceChildren(...head, el("p", { class: "callout" },
      d.status?.available ? ["The files are here but not indexed. Run ", el("code", {}, cmd), " on amdserver, then press Reload."] : d.status?.note || "This dataset is not on the server."));
    return;
  }
  const rows = (d.modalities || []).map(([k, n]) =>
    el("tr", {}, el("td", {}, modName(k)),
      el("td", { class: "track", "aria-hidden": "true" }, el("i", { style: `width:${(100 * n) / d.sequences}%` })),
      el("td", {}, n === d.sequences ? "All" : fmt(n))));
  const runList = el("div", { class: "open-list" }, el("p", { class: "note" }, d.with_pred ? "Loading…" : "None yet. Open a sequence and choose Run a model on this video."));
  root.replaceChildren(...head,
    el("p", { class: "lead" }, `${plural(d.sequences, "sequence")}, ${fmt(d.hours, 1)} hours of video.`),
    d.status?.note ? el("p", { class: "callout" }, d.status.note) : "",
    el("div", { class: "cols" },
      el("section", {}, el("h2", {}, "Sequences with model runs"), runList),
      el("section", {}, el("h2", {}, "What is annotated"), el("table", { class: "coverage" }, el("tbody", {}, rows)))));
  if (d.with_pred) fillRunList(d, runList);
}

async function fillRunList(d, box) {
  try {
    const res = await api(`/api/sequences?dataset=${enc(d.name)}&has_pred=true&limit=8`);
    if (S.ds !== d) return;
    box.replaceChildren(
      ...res.items.map((m) => {
        const title = seqTitle(m), models = m.pred_models || [];
        return el("button", { onclick: () => openSequence(m.dataset, m.sequence_id) },
          el("span", { class: "t" }, title), el("span", { class: "n" }, plural(models.length, "model")),
          title === m.sequence_id ? null : el("span", { class: "s" }, m.sequence_id));
      }),
      res.total > res.items.length
        ? el("p", { style: "padding-top:10px" }, el("button", { class: "link", style: "display:inline;padding:0;border:0;width:auto", onclick: showOnlyRuns }, `List all ${res.total}`))
        : "");
  } catch (e) {
    box.replaceChildren(el("p", { class: "note" }, `Could not load the list: ${e.message}`));
  }
}

function showOnlyRuns() {
  S.hasPred = $("#only-runs").checked = true;
  $("#app").classList.remove("no-list");
  loadSequences(true);
}

export function bindBrowser(handlers) {
  openSequence = handlers.open;
  leaveSequence = handlers.dataset;
  let timer;
  $("#search").addEventListener("input", (e) => {
    clearTimeout(timer);
    timer = setTimeout(() => { S.q = e.target.value.trim(); loadSequences(true); }, 180);
  });
  $("#only-runs").addEventListener("change", (e) => { S.hasPred = e.target.checked; loadSequences(true); });
  $("#filters-toggle").addEventListener("click", (e) => {
    const box = $("#filters");
    box.hidden = !box.hidden;
    e.currentTarget.setAttribute("aria-expanded", String(!box.hidden));
  });
  $("#seq-list").addEventListener("scroll", (e) => {
    const n = e.currentTarget;
    if (n.scrollTop + n.clientHeight > n.scrollHeight - 600) loadSequences(false);
  }, { passive: true });
}
