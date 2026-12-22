// Builds the `robot infer` command. Inference runs in the user's terminal, never in the viewer.
import { $, S, copyText, el, fmt, fmtDuration, plural, toast } from "./state.js?v=7";

const MODELS = {
  wilor_stablehand_wrist: ["WiLoR hand + StableHand wrist", "WiLoR's hand shape on a smoothed wrist path, with lost frames filled in."],
  wilor_stablehand: ["WiLoR + StableHand", "Smooths the whole hand. Smoothest motion, less accurate fingers."],
  wilor: ["WiLoR", "Each frame on its own. Fastest, but jittery."],
  stablehand: ["StableHand", "Starts from the true hand poses, so it needs a sequence that has them."],
};
const SCOPES = [["64", "64 here"], ["128", "128 here"], ["300", "300 here"], ["full", "Whole video"]];
const LONG_RUN = 1500;

let scope = "128";
let model = null;
let picked = false;  // once the user picks a model, keep it across sequences

// Safe in both bash and fish: \\ and \' mean the same thing in each when left unquoted.
export function shellArg(value) {
  const s = String(value);
  if (/^[A-Za-z0-9_./:=+-]+$/.test(s)) return s;
  return `'${s.replace(/[\\']/g, (ch) => (ch === "\\" ? "'\\\\'" : `'\\''`))}'`;
}

const int = (node, min, fallback) => {
  const v = Math.floor(Number(node.value));
  return node.value.trim() === "" || !Number.isFinite(v) ? fallback : Math.max(min, v);
};

function readForm() {
  const m = S.seq.meta;
  const start = Math.min(m.num_frames - 1, int($("#cmd-start"), 0, 0));
  const count = int($("#cmd-count"), 1, null);
  const stride = int($("#cmd-stride"), 1, 1);
  const chunk = int($("#cmd-chunk"), 0, S.config?.default_chunk_size ?? 128);
  const end = count === null ? m.num_frames : Math.min(m.num_frames, start + count);
  const frames = Math.max(1, Math.ceil((end - start) / stride));
  return {
    m, start, count, stride, chunk, frames, seconds: (end - start) / m.fps,
    windows: chunk ? Math.ceil(frames / chunk) : 1,
    camera: $("#cmd-camera").value,
    device: $("#cmd-device").value.replace(/[^A-Za-z0-9:_-]/g, "") || "cuda:0",
    background: $("#cmd-bg").checked,
  };
}

function inferCommand(o) {
  const root = S.config?.repo_root;
  const parts = [
    root ? `uv run --project ${shellArg(root)} robot infer` : "uv run robot infer",
    `--dataset ${shellArg(o.m.dataset)}`, `--sequence ${shellArg(o.m.sequence_id)}`, `--extractor ${shellArg(model)}`,
  ];
  if (o.start > 0) parts.push(`--start ${o.start}`);
  if (o.count !== null) parts.push(`--max-frames ${o.count}`);
  if (o.stride > 1) parts.push(`--stride ${o.stride}`);
  if (o.chunk !== (S.config?.default_chunk_size ?? 128)) parts.push(`--chunk-size ${o.chunk}`);
  if (o.camera !== "auto") parts.push(`--camera-mode ${o.camera}`);
  if (o.device !== "cuda:0") parts.push(`--device ${shellArg(o.device)}`);
  const cmd = parts.join(" ");
  return o.background ? `nohup ${cmd} > ${shellArg(`${root ? `${root}/` : ""}runs/infer.log`)} 2>&1 &` : cmd;
}

function batchCommand({ m }) {
  const root = S.config?.repo_root;
  const py = root ? `uv run --project ${shellArg(root)} python ${shellArg(`${root}/scripts`)}` : "uv run python scripts";
  if (m.dataset === "hoi4d") return `${py}/eval_baseline.py --extractor ${shellArg(model)} --split hoi4d_val`;
  return `${py}/run_qualitative_sweep.py --splits ${m.dataset === "epic_kitchens" ? "epic_qual" : "ego4d_qual"}`;
}

function warningsFor(o) {
  const out = [];
  if (o.chunk === 0 && o.frames > LONG_RUN) out.push("With 0 frames per window, all frames are decoded into memory at once. Set it to 128 for a run this long.");
  else if (o.frames > LONG_RUN) out.push(`This is a long run: ${fmt(o.frames)} frames. Try a short range first, or use every 2nd to 5th frame.`);
  if (model === "stablehand" && !o.m.has_hand_pose) out.push("This sequence has no true hand poses, so StableHand on its own will not work. Pick one of the WiLoR options.");
  if (o.camera === "oracle" && !o.m.has_camera_pose) out.push("This sequence has no camera poses. Choose another camera option.");
  if (model !== "wilor" && o.windows > 1) out.push("StableHand treats each window separately, so motion can jump slightly where windows meet.");
  return out;
}

// One span per word, so lines wrap between arguments. The text content stays the exact command.
function showCommand(pre, cmd) {
  pre.replaceChildren(...cmd.split(" ").flatMap((w, i) => (i ? [" ", el("span", {}, w)] : [el("span", {}, w)])));
}

function update() {
  const o = readForm();
  showCommand($("#cmd-out"), inferCommand(o));
  showCommand($("#cmd-batch"), batchCommand(o));
  $("#cmd-size").textContent = `${plural(o.frames, "frame")}, ${fmtDuration(o.seconds)} of video, ${plural(o.windows, "window")}`;
  const warn = warningsFor(o);
  $("#cmd-warn").hidden = !warn.length;
  $("#cmd-warn").replaceChildren(...warn.map((w) => el("li", {}, w)));
  for (const b of $("#cmd-scopes").children) b.setAttribute("aria-pressed", String(b.dataset.scope === scope));
}

function applyScope(next) {
  scope = next;
  const n = S.seq.meta.num_frames;
  if (scope === "full") { $("#cmd-start").value = 0; $("#cmd-count").value = ""; }
  else if (scope !== "custom") {
    const len = Math.min(Number(scope), n);
    const start = Math.max(0, Math.min(n - len, S.frame - Math.floor(len / 2)));
    $("#cmd-start").value = start;
    $("#cmd-count").value = len;
  }
  update();
}

function renderModels() {
  const list = S.config?.extractors || Object.keys(MODELS);
  if (!picked) model = S.config?.dataset_default_extractor?.[S.seq.meta.dataset] ?? S.config?.default_extractor;
  if (!list.includes(model)) model = list[0];
  const order = [...list].sort((a, b) => Object.keys(MODELS).indexOf(a) - Object.keys(MODELS).indexOf(b));
  $("#cmd-models").replaceChildren(el("legend", {}, "Model"), ...order.map((id) => {
    const radio = el("input", { type: "radio", name: "cmd-model", value: id });
    radio.checked = id === model;
    radio.addEventListener("change", () => { model = id; picked = true; update(); });
    const [name, about] = MODELS[id] || [id, ""];
    return el("label", {}, radio, el("span", {}, name), el("small", {}, about));
  }));
}

export function openCommand() {
  if (!S.seq) return;
  renderModels();
  applyScope(scope === "custom" ? "128" : scope);
  $("#command").showModal();
  $("#cmd-copy").focus();
}

async function copyFrom(pre, button, label) {
  if (!(await copyText(pre.textContent))) {
    getSelection().selectAllChildren(pre);
    button.textContent = "Press Ctrl+C";
    toast("The browser blocked copying. The command is selected, press Ctrl+C.", "err");
  } else button.textContent = "Copied";
  setTimeout(() => { button.textContent = label; }, 1800);
}

export function bindCommand() {
  $("#cmd-scopes").replaceChildren(...SCOPES.map(([id, label]) =>
    el("button", { type: "button", "data-scope": id, title: id === "full" ? "" : `${id} frames around the playhead`, onclick: () => applyScope(id) }, label)));
  if (S.config?.default_chunk_size) $("#cmd-chunk").value = S.config.default_chunk_size;
  for (const id of ["cmd-start", "cmd-count"]) $(`#${id}`).addEventListener("input", () => { scope = "custom"; update(); });
  for (const id of ["cmd-stride", "cmd-chunk", "cmd-camera", "cmd-device", "cmd-bg"]) $(`#${id}`).addEventListener("input", update);
  $("#cmd-copy").addEventListener("click", (e) => copyFrom($("#cmd-out"), e.currentTarget, "Copy command"));
  $("#cmd-copy-batch").addEventListener("click", (e) => copyFrom($("#cmd-batch"), e.currentTarget, "Copy"));
}
