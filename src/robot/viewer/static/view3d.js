// Interactive 3D view: hands, held object and the filmed scene at real scale, in metres.
// Everything sits in the head camera's frame (`rig`), which moves through a gravity-aligned room (`room`).
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { $, S, COLOR, CHUNK, api, apiBuffer, el, hasMod, hooks, seqPath } from "./state.js?v=6";
import { HAND_SIDES, MANO_V } from "./render.js?v=6";
import { chunkStart, gtHandMesh, objectMesh, objectName, predChunkAt, predHandMesh, sceneCloud } from "./data.js?v=6";

const DEPTH_BLOCK = 15, DEPTH_STEP = 3, DEPTH_BLOCKS_KEPT = 10;
const NEAR_M = 0.008;         // the hand starts turning red this close to the object
const TOUCH_M = 0.005;        // and counts as touching here
const FREE_FOV = 40;
const PATH_FRAMES = 30;
const GUESSED_UP = [0, -0.82, -0.57]; // head camera looking about 35 degrees down

const cap = (s) => s[0].toUpperCase() + s.slice(1);
const mm = (m) => `${Math.round(m * 1000)} mm`;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

let R = null;    // renderer and the scene graph, created on first use
let Q = null;    // everything that belongs to the open sequence

// ── set-up ──
function create() {
  const box = $("#view3d"), canvas = $("#view3d canvas");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(FREE_FOV, 1, 0.01, 60);
  const key = new THREE.DirectionalLight(0xffffff, 1.9);
  key.position.set(-0.4, 0.8, 0.6);
  camera.add(key);
  scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x5c6064, 1.15));

  const room = new THREE.Group(), rig = new THREE.Group();
  rig.matrixAutoUpdate = false;
  room.add(rig);
  scene.add(room);

  const controls = new OrbitControls(camera, canvas);
  controls.minDistance = 0.05;
  controls.maxDistance = 8;
  controls.addEventListener("start", leavePreset);
  controls.addEventListener("change", render);

  R = { box, renderer, scene, camera, controls, room, rig, grid: null, gridColor: "", tween: 0, preset: "", held: new Set() };
  R.surface = makeSurface();
  R.headCamera = makeHeadCamera();
  R.picture = makePicture();
  rig.add(R.surface.mesh, R.headCamera, R.picture);
  new ResizeObserver(resize).observe(box);
  $("#v3-views").addEventListener("click", (e) => {
    const b = e.target.closest("[data-view3d]");
    if (b && Q?.placed) goTo(b.dataset.view3d);
  });
  document.addEventListener("keydown", (e) => moveKey(e, true));
  document.addEventListener("keyup", (e) => moveKey(e, false));
  addEventListener("blur", () => R.held.clear());
}

function resize() {
  const w = R.box.clientWidth, h = R.box.clientHeight;
  if (!w || !h) return;
  R.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  R.renderer.setSize(w, h, false);
  R.camera.aspect = w / h;
  R.camera.updateProjectionMatrix();
  if (R.preset === "head") applyView(viewOf("head"));
  render();
}

function render() {
  if (S.view3d && R.box.clientWidth) R.renderer.render(R.scene, R.camera);
}

const disposeTree = (o) => o.traverse((n) => { n.geometry?.dispose(); n.material?.dispose(); });

function openSequence() {
  if (Q) {
    for (const o of Q.nodes) { o.removeFromParent(); disposeTree(o); }
    R.surface.reset();
  }
  cancelAnimationFrame(R.tween);
  R.controls.enabled = true;
  R.preset = "";
  const m = S.seq.meta;
  const q = Q = {
    token: S.seqToken, world: null, placed: false, nodes: new Set(), hands: {}, objects: new Map(),
    fields: new Map(), depth: new Map(), depthFailed: false, cloud: null, paths: {}, poseOk: true, focus: new THREE.Vector3(),
  };
  const moving = hasMod(m, "camera_pose");
  const guess = { up: moving ? [0, -1, 0] : GUESSED_UP, ground: null, source: "camera" };
  const ready = (w) => { if (Q === q) { q.world = w; alignRoom(w); hooks.redraw(); } };
  if (hasMod(m, "scene") && moving) api(`/api/world/${seqPath(m)}`).then(ready).catch(() => ready(guess));
  else ready(guess);
}

function alignRoom({ up, ground }) {
  R.room.quaternion.setFromUnitVectors(new THREE.Vector3(...up).normalize(), new THREE.Vector3(0, 1, 0));
  R.room.position.set(0, -(ground ?? 0), 0);
}

const keep = (node, parent) => { Q.nodes.add(node); parent.add(node); return node; };

// ── the filmed scene: depth turned into a surface and coloured with the video frame ──
function makeSurface() {
  const material = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      depth: { value: null }, picture: { value: null }, K: { value: new THREE.Vector4() },
      size: { value: new THREE.Vector2() }, stride: { value: DEPTH_STEP },
    },
    vertexShader: `
      precision highp usampler2D;
      uniform usampler2D depth; uniform vec4 K; uniform vec2 size; uniform float stride;
      varying vec2 vUv; varying float vSolid;
      float at(ivec2 p) { return float(texelFetch(depth, clamp(p, ivec2(0), textureSize(depth, 0) - 1), 0).r) * 0.001; }
      void main() {
        ivec2 p = ivec2(position.xy);
        float z = at(p);
        // Do not stretch a skin between a near edge and whatever is behind it.
        float jump = max(max(abs(z - at(p + ivec2(1, 0))), abs(z - at(p - ivec2(1, 0)))),
                         max(abs(z - at(p + ivec2(0, 1))), abs(z - at(p - ivec2(0, 1)))));
        vSolid = z > 0.1 && jump < 0.004 + 0.009 * z ? 1.0 : 0.0;
        vec2 px = position.xy * stride;
        vUv = vec2((px.x + 0.5) / size.x, 1.0 - (px.y + 0.5) / size.y);
        gl_Position = projectionMatrix * modelViewMatrix * vec4((px - K.zw) / K.xy * z, z, 1.0);
      }`,
    fragmentShader: `
      uniform sampler2D picture; varying vec2 vUv; varying float vSolid;
      void main() {
        if (vSolid < 0.99999) discard; // only triangles whose three corners are all solid
        gl_FragColor = vec4(texture2D(picture, vUv).rgb, 1.0);
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
  mesh.frustumCulled = false; // the real extent is only known to the shader
  mesh.visible = false;
  const u = material.uniforms;
  let w = 0, h = 0;

  return {
    mesh, frame: -1,
    show(block, frame) {
      if (block.w !== w || block.h !== h) {
        ({ w, h } = block);
        mesh.geometry.dispose();
        mesh.geometry = gridGeometry(w, h);
        u.depth.value?.dispose();
        const t = u.depth.value = new THREE.DataTexture(new Uint16Array(w * h), w, h, THREE.RedIntegerFormat, THREE.UnsignedShortType);
        t.internalFormat = "R16UI";
        t.unpackAlignment = 2;
      }
      if (this.frame !== frame) {
        const at = (frame - block.start) * w * h;
        u.depth.value.image.data.set(block.mm.subarray(at, at + w * h));
        u.depth.value.needsUpdate = true;
        this.frame = frame;
      }
      const m = S.seq.meta, K = m.intrinsics;
      u.K.value.set(K[0][0], K[1][1], K[0][2], K[1][2]);
      u.size.value.set(m.width, m.height);
      u.stride.value = block.step;
      mesh.visible = refreshPicture(u.picture);
    },
    reset() { this.frame = -1; mesh.visible = false; },
  };
}

function gridGeometry(w, h) {
  const pos = new Float32Array(w * h * 3), idx = new Uint32Array((w - 1) * (h - 1) * 6);
  for (let y = 0, k = 0; y < h; y++) for (let x = 0; x < w; x++, k += 3) { pos[k] = x; pos[k + 1] = y; }
  for (let y = 0, k = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      const a = y * w + x;
      idx[k++] = a; idx[k++] = a + w; idx[k++] = a + 1;
      idx[k++] = a + 1; idx[k++] = a + w; idx[k++] = a + w + 1;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}

// Copies the picture now on screen into a texture. Returns false while there is none.
function refreshPicture(slot) {
  const still = $("#still"), src = still.hidden ? $("#video") : still;
  const w = src.videoWidth || src.naturalWidth, h = src.videoHeight || src.naturalHeight;
  if (!w || (src.readyState !== undefined && src.readyState < 2)) return !!slot.value;
  const t = slot.value;
  if (!t || t.image !== src || t.userData.w !== w || t.userData.h !== h) {
    t?.dispose();
    slot.value = new THREE.Texture(src);
    slot.value.generateMipmaps = false;
    slot.value.minFilter = THREE.LinearFilter;
    slot.value.userData = { w, h };
    if (src === $("#video")) {
      // Upload like a video, but only when asked: VideoTexture would run ahead of the depth frame.
      slot.value.isVideoTexture = true;
      slot.value.update = () => {};
    }
  }
  slot.value.needsUpdate = true;
  return true;
}

function depthBlock(frame) {
  const start = Math.floor(frame / DEPTH_BLOCK) * DEPTH_BLOCK, q = Q;
  const hit = q.depth.get(start);
  if (hit) {
    if (hit !== "pending") { q.depth.delete(start); q.depth.set(start, hit); } // most recently used last
    return hit === "pending" ? null : hit;
  }
  if (q.depthFailed || frame >= S.seq.meta.num_frames) return null;
  q.depth.set(start, "pending");
  apiBuffer(`/api/depth/${seqPath(S.seq.meta)}?start=${start}&end=${start + DEPTH_BLOCK}&step=${DEPTH_STEP}`)
    .then((b) => {
      const [n, h, w, step] = new Uint32Array(b, 0, 4);
      q.depth.delete(start);
      q.depth.set(start, { start, n, h, w, step, mm: new Uint16Array(b, 16) });
      for (const k of q.depth.keys()) {
        if (q.depth.size <= DEPTH_BLOCKS_KEPT) break;
        if (q.depth.get(k) !== "pending") q.depth.delete(k);
      }
      if (Q === q) hooks.redraw();
    })
    .catch(() => { q.depth.delete(start); q.depthFailed = true; if (Q === q) hooks.redraw(); });
  return null;
}

// Returns a status line while depth is on its way.
function updateSurface(f) {
  const s = R.surface;
  if (!S.layers.v3_surface || !hasMod(S.seq.meta, "depth") || !S.seq.meta.intrinsics) { s.mesh.visible = false; return ""; }
  const block = depthBlock(f);
  if (block) depthBlock(block.start + DEPTH_BLOCK);
  // While the video seeks, its picture belongs to another frame; keep the last matching pair.
  if (block && !(s.frame !== f && $("#still").hidden && $("#video").seeking)) s.show(block, f);
  if (Q.depthFailed) { s.mesh.visible = false; return "Depth could not be read for this sequence."; }
  return block ? "" : "Loading depth…";
}

// ── head camera outline, and the flat picture used where there is no depth ──
function makeHeadCamera() {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(8 * 2 * 3), 3));
  const n = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x8a8e92 }));
  n.frustumCulled = false;
  return n;
}

function makePicture() {
  const n = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false }));
  n.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));
  n.geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2));
  n.geometry.setIndex([0, 1, 2, 0, 2, 3]);
  n.frustumCulled = false;
  n.visible = false;
  return n;
}

const intrinsics = () => S.seq.meta.intrinsics || S.pred?.K;

function cornersAt(z) {
  const { width: w, height: h } = S.seq.meta, K = intrinsics();
  return [[0, 0], [w, 0], [w, h], [0, h]].map(([x, y]) => [((x - K[0][2]) / K[0][0]) * z, ((y - K[1][2]) / K[1][1]) * z, z]);
}

function updateHeadCamera(focusZ) {
  R.headCamera.visible = S.layers.v3_camera && R.preset !== "head";
  const c = cornersAt(0.09), pos = R.headCamera.geometry.attributes.position;
  pos.array.set(c.flatMap((p, k) => [0, 0, 0, ...p, ...p, ...c[(k + 1) % 4]]));
  pos.needsUpdate = true;

  const flat = !hasMod(S.seq.meta, "depth") && S.layers.v3_picture;
  R.picture.visible = false;
  if (!flat || !focusZ) return;
  const slot = { value: R.picture.material.map };
  if (!refreshPicture(slot)) return;
  if (slot.value !== R.picture.material.map) {
    slot.value.colorSpace = THREE.SRGBColorSpace;
    R.picture.material.map = slot.value;
    R.picture.material.needsUpdate = true;
  }
  const p = R.picture.geometry.attributes.position;
  p.array.set(cornersAt(focusZ + 0.25).flat());
  p.needsUpdate = true;
  R.picture.visible = true;
}

// ── hands ──
function handNode(kind, side) {
  const id = `${kind}-${side}`;
  if (Q.hands[id]) return Q.hands[id];
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MANO_V * 3), 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MANO_V * 3), 3));
  g.setIndex(new THREE.BufferAttribute(S.handFaces[side], 1));
  const node = new THREE.Mesh(g, meshMaterial(0xffffff, kind === "model", { vertexColors: true }));
  node.frustumCulled = false;
  node.renderOrder = kind === "model" ? 2 : 0;
  return (Q.hands[id] = keep(node, R.rig));
}

const meshMaterial = (color, model, extra = {}) => new THREE.MeshStandardMaterial({
  color, roughness: 0.75, metalness: 0, side: THREE.DoubleSide,
  transparent: model, opacity: model ? 0.62 : 1, ...extra,
});

const HAND_COLOR = {
  truth: { right: new THREE.Color(COLOR.gtRight), left: new THREE.Color(COLOR.gtLeft) },
  model: { right: new THREE.Color(COLOR.modelRight), left: new THREE.Color(COLOR.modelLeft) },
};
const TOUCH_COLOR = new THREE.Color("#e02030");

// Vertices of one hand at time t in metres, or null. `V` is int16 [side, time, vertex, xyz] in 0.1 mm.
function handAt(V, side, t) {
  const T = V.length / (2 * MANO_V * 3), at = (HAND_SIDES.indexOf(side) * T + t) * MANO_V * 3;
  if (!(t >= 0 && t < T) || V[at] === -32768) return null;
  const X = new Float32Array(MANO_V * 3);
  for (let k = 0; k < X.length; k++) X[k] = V[at + k] * 1e-4;
  return X;
}

function centroid(X) {
  const c = [0, 0, 0];
  for (let k = 0; k < X.length; k++) c[k % 3] += X[k];
  return c.map((v) => v / (X.length / 3));
}

function drawHand(kind, side, X, touching) {
  const id = `${kind}-${side}`;
  if (!X) { if (Q.hands[id]) Q.hands[id].visible = false; return; }
  const node = handNode(kind, side), { position, color } = node.geometry.attributes;
  position.array.set(X);
  position.needsUpdate = true;
  node.geometry.computeVertexNormals();
  const base = HAND_COLOR[kind][side], c = new THREE.Color(), dots = [];
  for (let k = 0; k < MANO_V; k++) {
    const d = touching.length ? Math.min(...touching.map((o) => o.field.distance(o.T, X, 3 * k))) : Infinity;
    // Fades in, so it reads as "how close" and not as a hard yes or no.
    c.copy(base).lerp(TOUCH_COLOR, Math.max(0, Math.min(1, 1.5 * (1 - d / NEAR_M))));
    c.toArray(color.array, 3 * k);
    if (d < TOUCH_M) dots.push(X[3 * k], X[3 * k + 1], X[3 * k + 2]);
  }
  drawTouch(node, dots);
  color.needsUpdate = true;
  node.visible = true;
}

// Touching skin faces the object, so nothing of it is visible. These dots show through both.
function drawTouch(node, dots) {
  let n = node.children[0];
  if (!n) {
    n = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 0.0055, color: TOUCH_COLOR, depthTest: false, transparent: true }));
    n.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MANO_V * 3), 3));
    n.frustumCulled = false;
    n.renderOrder = 3;
    node.add(n);
  }
  n.geometry.attributes.position.array.set(dots);
  n.geometry.attributes.position.needsUpdate = true;
  n.geometry.setDrawRange(0, dots.length / 3);
}

// Smallest distance from a hand to an object's surface, in metres.
function gapBetween(X, { T, field }) {
  let best = Infinity;
  for (let k = 0; k < X.length; k += 3) best = Math.min(best, field.distance(T, X, k));
  if (best < Infinity) return best;
  const P = field.points; // further away than the voxel grid reaches: compare with surface samples
  for (let j = 0; j < P.length; j += 3) {
    const o = [0, 1, 2].map((r) => T[r][0] * P[j] + T[r][1] * P[j + 1] + T[r][2] * P[j + 2] + T[r][3]);
    for (let k = 0; k < X.length; k += 6) {
      const d = (X[k] - o[0]) ** 2 + (X[k + 1] - o[1]) ** 2 + (X[k + 2] - o[2]) ** 2;
      if (d < best) best = d;
    }
  }
  return Math.sqrt(best);
}

// ── objects ──
const validPose = (T) => T && T[0]?.[0] != null && T[2]?.[3] != null;
const toMatrix = (T) => new THREE.Matrix4().set(...T[0], ...T[1], ...T[2], 0, 0, 0, 1);

function drawObjects(kind, list, i, on) {
  const shown = [];
  for (const o of list) {
    const T = o.valid[i] ? o.T_cam_obj?.[i] : null, id = `${kind}-${o.object_id}`;
    let node = Q.objects.get(id);
    const mesh = validPose(T) && o.mesh_path ? objectMesh(o.mesh_path) : null;
    if (mesh && !node) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(mesh.v, 3));
      g.setIndex(new THREE.BufferAttribute(mesh.f, 1));
      node = keep(new THREE.Mesh(g, meshMaterial(kind === "model" ? COLOR.modelObject : COLOR.gtObject, kind === "model", { flatShading: true })), R.rig);
      node.matrixAutoUpdate = false;
      node.renderOrder = kind === "model" ? 1 : 0;
      Q.objects.set(id, node);
    }
    if (node) node.visible = !!mesh && on;
    if (!mesh) continue;
    node.matrix.copy(toMatrix(T));
    node.matrixWorldNeedsUpdate = true;
    if (!Q.fields.has(o.mesh_path)) Q.fields.set(o.mesh_path, distanceField(mesh));
    shown.push({ id: o.object_id, label: o.label, T, field: Q.fields.get(o.mesh_path) });
  }
  return shown;
}

// Distance to an object's surface on a small voxel grid, so colouring a hand costs one lookup per vertex.
function distanceField({ v, f }) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < v.length; k++) { const a = k % 3; if (v[k] < lo[a]) lo[a] = v[k]; if (v[k] > hi[a]) hi[a] = v[k]; }
  const reach = 0.012, cell = Math.max(0.004, Math.max(...hi.map((h, a) => h - lo[a])) / 110);
  const org = lo.map((x) => x - reach - cell), n = hi.map((h, a) => Math.ceil((h + reach + cell - org[a]) / cell) + 1);
  const D = new Float32Array(n[0] * n[1] * n[2]).fill(Infinity), r = Math.ceil(reach / cell);

  const stamp = (x, y, z) => {
    const p = [(x - org[0]) / cell, (y - org[1]) / cell, (z - org[2]) / cell], q = p.map(Math.round);
    for (let c = Math.max(0, q[2] - r); c <= Math.min(n[2] - 1, q[2] + r); c++) {
      for (let b = Math.max(0, q[1] - r); b <= Math.min(n[1] - 1, q[1] + r); b++) {
        for (let a = Math.max(0, q[0] - r); a <= Math.min(n[0] - 1, q[0] + r); a++) {
          const d = Math.hypot(a - p[0], b - p[1], c - p[2]) * cell, k = (c * n[1] + b) * n[0] + a;
          if (d < D[k]) D[k] = d;
        }
      }
    }
  };

  // Spread samples over every triangle, at most half a voxel apart unless the object is huge.
  let area = 0;
  const tri = new THREE.Triangle(), P = new THREE.Vector3();
  const load = (k) => { tri.a.fromArray(v, 3 * f[k]); tri.b.fromArray(v, 3 * f[k + 1]); tri.c.fromArray(v, 3 * f[k + 2]); };
  for (let k = 0; k < f.length; k += 3) { load(k); area += tri.getArea(); }
  const gap = Math.max(cell * 0.75, Math.sqrt(area / 60000)), points = [];
  for (let k = 0; k < f.length; k += 3) {
    load(k);
    const long = Math.max(tri.a.distanceTo(tri.b), tri.b.distanceTo(tri.c), tri.c.distanceTo(tri.a)), m = Math.max(1, Math.ceil(long / gap));
    for (let a = 0; a <= m; a++) {
      for (let b = 0; b <= m - a; b++) {
        P.set(0, 0, 0).addScaledVector(tri.a, a / m).addScaledVector(tri.b, b / m).addScaledVector(tri.c, (m - a - b) / m);
        stamp(P.x, P.y, P.z);
        points.push(P.x, P.y, P.z);
      }
    }
  }
  const every = Math.max(1, Math.ceil(points.length / 3 / 1500));
  return {
    points: points.filter((_, k) => Math.floor(k / 3) % every === 0),
    distance(T, X, k) {
      const x = X[k] - T[0][3], y = X[k + 1] - T[1][3], z = X[k + 2] - T[2][3];
      const q = [0, 1, 2].map((a) => Math.round((T[0][a] * x + T[1][a] * y + T[2][a] * z - org[a]) / cell));
      return q.every((c, a) => c >= 0 && c < n[a]) ? D[(q[2] * n[1] + q[1]) * n[0] + q[0]] : Infinity;
    },
  };
}

// ── room scan ──
function updateCloud() {
  const on = S.layers.v3_cloud && hasMod(S.seq.meta, "scene");
  if (on && !Q.cloud) {
    const sc = sceneCloud();
    if (sc) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(sc.xyz, 3));
      g.setAttribute("color", new THREE.BufferAttribute(sc.rgb, 3, true));
      const material = new THREE.PointsMaterial({ size: 0.007, vertexColors: true });
      // Scan colours are display values already; stop three.js from brightening them again.
      material.onBeforeCompile = (s) => { s.fragmentShader = s.fragmentShader.replace("#include <colorspace_fragment>", ""); };
      Q.cloud = keep(new THREE.Points(g, material), R.room);
      Q.cloud.frustumCulled = false;
    }
  }
  if (Q.cloud) Q.cloud.visible = on;
}

// ── path of each hand through the room, one second or two either way ──
function drawPath(id, color, points) {
  let node = Q.paths[id];
  if (points.length < 2) { if (node) node.visible = false; return; }
  if (!node) {
    node = Q.paths[id] = keep(new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color })), R.room);
    node.frustumCulled = false;
  }
  node.geometry.dispose();
  node.geometry = new THREE.BufferGeometry().setFromPoints(points);
  node.visible = true;
}

function pathPoints(f, ch, side, handOf) {
  const out = [];
  for (let g = Math.max(ch.start, f - PATH_FRAMES); g <= Math.min(ch.end - 1, f + PATH_FRAMES); g++) {
    const X = handOf(g, side), T = ch.T_cam_world?.[g - ch.start];
    if (X && validPose(T)) out.push(new THREE.Vector3(...centroid(X)).applyMatrix4(toMatrix(T).invert()));
  }
  return out;
}

// ── model hands: the mesh request covers one chunk and only the frames the model ran on ──
function modelHands(f) {
  const pc = predChunkAt(f);
  if (!pc || !S.pred.has_mano || !intrinsics()) return () => null;
  const V = predHandMesh(f), start = chunkStart(f);
  if (!V) return () => null;
  const order = new Map(pc.frame_indices.filter((x) => x >= start && x < start + CHUNK).map((x, k) => [x, k]));
  return (g, side) => (order.has(g) ? handAt(V, side, order.get(g)) : null);
}

// ── one frame ──
export function update(f) {
  if (!R) create();
  if (!Q || Q.token !== S.seqToken) openSequence();
  if (!Q.world) return;
  const m = S.seq.meta, L = S.layers, ch = S.chunks.get(chunkStart(f)), i = ch ? f - ch.start : -1;
  if ((m.has_hand_pose || m.has_object_pose) && !ch) return; // drawStage has asked for it

  const T = ch?.T_cam_world?.[i];
  Q.poseOk = !hasMod(m, "camera_pose") || validPose(T);
  if (validPose(T)) { R.rig.matrix.copy(toMatrix(T)).invert(); R.rig.matrixWorldNeedsUpdate = true; }
  R.room.updateMatrixWorld(true);

  const truthV = ch && m.has_hand_pose && m.intrinsics ? gtHandMesh(ch) : null;
  const truthHand = (g, side) => (truthV ? handAt(truthV, side, g - ch.start) : null);
  const modelOn = S.pred && !S.predHidden, modelHand = modelOn ? modelHands(f) : () => null;
  const pc = modelOn ? predChunkAt(f) : null, pi = pc?.frameMap.get(f) ?? -1;

  const truthObjects = ch ? drawObjects("truth", ch.objects, i, L.v3_object) : [];
  const meshOf = (o) => o.mesh_path || ch?.objects.find((t) => t.object_id === o.object_id || t.label === o.label)?.mesh_path;
  const modelObjects = drawObjects("model", pi >= 0 ? pc.objects.map((o) => ({ ...o, mesh_path: meshOf(o) })) : [], pi, L.v3_model_object);
  if (pi < 0) for (const [id, n] of Q.objects) if (id.startsWith("model-")) n.visible = false;

  const hands = {}, touch = (objects) => (L.v3_contact ? objects : []);
  for (const side of HAND_SIDES) {
    hands[side] = { truth: truthHand(f, side), model: modelHand(f, side) };
    drawHand("truth", side, L.v3_hand ? hands[side].truth : null, touch(truthObjects));
    drawHand("model", side, L.v3_model_hand ? hands[side].model : null, touch(modelObjects.length ? modelObjects : truthObjects));
    const path = (kind, on, of) => drawPath(`${kind}-${side}`, HAND_COLOR[kind][side], L.v3_path && on && ch ? pathPoints(f, ch, side, of) : []);
    path("truth", L.v3_hand, truthHand);
    path("model", L.v3_model_hand, modelHand);
  }

  const status = updateSurface(f);
  updateCloud();
  // Placing the camera waits for the hand mesh, so the view is centred on the hand from the start.
  const waiting = (m.has_hand_pose && !truthV && S.handMesh.get(ch?.start) !== "missing")
    || (!m.has_hand_pose && !m.has_object_pose && !Object.values(hands).some((h) => h.model));
  const focus = focusPoint(hands, truthObjects.length ? truthObjects : modelObjects);
  updateHeadCamera(focus?.z);
  if (focus) Q.focus.copy(focus).applyMatrix4(R.rig.matrixWorld);
  updateGrid();
  if (!Q.placed && !waiting) placeCamera(focus);
  else if (R.preset === "head" && !R.tween) applyView(viewOf("head"));
  readout(hands, truthObjects, modelObjects, status);
  render();
}

// The hand and what it holds, in the head camera's frame.
function focusPoint(hands, objects) {
  const palms = Object.values(hands).map((h) => h.truth || h.model).filter(Boolean).map((X) => new THREE.Vector3(...centroid(X)));
  const things = objects.map((o) => new THREE.Vector3(o.T[0][3], o.T[1][3], o.T[2][3]));
  if (!palms.length) palms.push(...things.splice(0, 1));
  if (!palms.length) return null;
  const c = palms.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(palms.length);
  const held = things.sort((a, b) => a.distanceTo(c) - b.distanceTo(c))[0];
  return held && held.distanceTo(c) < 0.35 ? c.lerp(held, 0.5) : c;
}

function updateGrid() {
  const color = getComputedStyle(R.box).getPropertyValue("--grid").trim();
  if (color !== R.gridColor) {
    if (R.grid) { R.grid.removeFromParent(); disposeTree(R.grid); }
    R.grid = new THREE.GridHelper(2, 20, color, color);
    R.gridColor = color;
    R.scene.add(R.grid);
  }
  R.grid.visible = S.layers.v3_grid;
  const snap = (x) => Math.round(x * 10) / 10;
  if (!Q.placed) R.grid.position.set(snap(Q.focus.x), Q.world.ground === null ? Q.focus.y - 0.12 : -0.004, snap(Q.focus.z));
}

// ── viewpoints ──
function viewOf(name) {
  const rig = R.rig.matrixWorld, eye = new THREE.Vector3().setFromMatrixPosition(rig);
  const depth = Math.max(0.2, Q.focus.distanceTo(eye));
  if (name === "head") {
    const { width: w, height: h } = S.seq.meta, K = intrinsics();
    const x = rig.elements; // columns: right, down, forward of the head camera
    const basis = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(x[0], x[1], x[2]), new THREE.Vector3(-x[4], -x[5], -x[6]), new THREE.Vector3(-x[8], -x[9], -x[10]));
    // Fit the whole picture, whichever side is tighter.
    const tall = Math.max(h / K[1][1], w / K[0][0] / R.camera.aspect);
    return {
      pos: eye, quat: new THREE.Quaternion().setFromRotationMatrix(basis), fov: THREE.MathUtils.radToDeg(2 * Math.atan(tall / 2)),
      target: eye.clone().add(new THREE.Vector3(x[8], x[9], x[10]).multiplyScalar(depth)),
    };
  }
  const back = eye.clone().sub(Q.focus).setY(0);
  if (back.lengthSq() < 1e-6) back.set(0, 0, 1);
  back.normalize();
  const turn = (deg, lift) => back.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(deg)).setY(lift).normalize();
  const dir = { start: turn(38, 0.62), side: turn(90, 0.16), top: turn(0, 14) }[name];
  const reach = 0.78 * Math.max(1, 1.25 / R.camera.aspect);
  const pos = Q.focus.clone().addScaledVector(dir, reach), target = Q.focus.clone();
  const quat = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(pos, target, new THREE.Vector3(0, 1, 0)));
  return { pos, quat, fov: FREE_FOV, target };
}

function applyView({ pos, quat, fov, target }) {
  R.camera.position.copy(pos);
  R.camera.quaternion.copy(quat);
  R.camera.fov = fov;
  R.camera.updateProjectionMatrix();
  R.controls.target.copy(target);
}

function placeCamera(focus) {
  if (!focus) Q.focus.set(0, 0, 0.6).applyMatrix4(R.rig.matrixWorld);
  Q.placed = true;
  updateGrid();
  // Begin where the video was filmed from, then step aside: it shows how the two views relate.
  applyView(viewOf("head"));
  goTo("start");
}

function markPreset(name) {
  R.preset = name;
  for (const b of $("#v3-views").querySelectorAll("[data-view3d]")) b.setAttribute("aria-pressed", String(b.dataset.view3d === name));
}

function goTo(name) {
  cancelAnimationFrame(R.tween);
  markPreset(name);
  R.headCamera.visible = S.layers.v3_camera && name !== "head";
  const a = { pos: R.camera.position.clone(), quat: R.camera.quaternion.clone(), fov: R.camera.fov }, b = viewOf(name);
  const t0 = performance.now(), ms = reducedMotion.matches ? 0 : 650;
  R.controls.enabled = false;
  const tick = (now) => {
    const t = ms ? Math.min(1, Math.max(0, (now - t0) / ms)) : 1, e = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
    applyView({ pos: a.pos.clone().lerp(b.pos, e), quat: a.quat.clone().slerp(b.quat, e), fov: a.fov + (b.fov - a.fov) * e, target: b.target });
    render();
    R.tween = t < 1 ? requestAnimationFrame(tick) : 0;
    if (t === 1) R.controls.enabled = true;
  };
  R.tween = requestAnimationFrame(tick);
}

function leavePreset() {
  if (!R.preset) return;
  markPreset("");
  R.headCamera.visible = S.layers.v3_camera;
}

// ── walking with W A S D, and Q E for down and up ──
const WALK = { w: [0, 0, 1], s: [0, 0, -1], a: [-1, 0, 0], d: [1, 0, 0], e: [0, 1, 0], q: [0, -1, 0] };

function moveKey(e, down) {
  const k = e.key.toLowerCase();
  if (!WALK[k]) return;
  if (!down) return void R.held.delete(k);
  if (!S.view3d || !Q?.placed || R.tween || e.ctrlKey || e.metaKey || e.altKey) return;
  if (document.querySelector("dialog[open]") || e.target.matches("select, textarea, input:not([type=checkbox], [type=radio])")) return;
  leavePreset();
  const idle = !R.held.size;
  R.held.add(k);
  if (idle) requestAnimationFrame((t) => walk(t, t));
}

function walk(now, last) {
  if (!R.held.size || !S.view3d) return;
  const ahead = R.controls.target.clone().sub(R.camera.position).setY(0);
  if (ahead.lengthSq() < 1e-8) ahead.set(0, 1, 0).applyQuaternion(R.camera.quaternion).setY(0);
  ahead.normalize();
  const right = new THREE.Vector3().crossVectors(ahead, new THREE.Vector3(0, 1, 0)), step = new THREE.Vector3();
  for (const k of R.held) { const [x, y, z] = WALK[k]; step.addScaledVector(right, x).addScaledVector(ahead, z).add(new THREE.Vector3(0, y, 0)); }
  step.multiplyScalar(0.6 * Math.min(0.05, (now - last) / 1000));
  R.camera.position.add(step);
  R.controls.target.add(step);
  R.controls.update();
  render();
  requestAnimationFrame((t) => walk(t, now));
}

// ── numbers the flat video cannot show ──
function readout(hands, truthObjects, modelObjects, status) {
  const lines = [];
  for (const side of HAND_SIDES) {
    const { truth, model } = hands[side];
    if (truth) lines.push(...gapLine(`${cap(side)} hand`, truth, truthObjects));
    if (model) lines.push(...gapLine(`Model ${side} hand`, model, modelObjects.length ? modelObjects : truthObjects));
    if (truth && model) lines.push(`Model ${side} hand is ${offset(truth, model)}`);
  }
  for (const o of modelObjects) {
    const t = truthObjects.find((x) => x.id === o.id || x.label === o.label);
    if (!t) continue;
    const off = Math.hypot(...[0, 1, 2].map((r) => o.T[r][3] - t.T[r][3]));
    let trace = 0;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) trace += o.T[r][c] * t.T[r][c];
    const deg = THREE.MathUtils.radToDeg(Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2))));
    lines.push(`Model ${objectName(o)} is ${mm(off)} off, turned ${Math.round(deg)}°`);
  }
  const m = S.seq.meta;
  if (!Q.poseOk) lines.push("No camera pose on this frame, so the last one is used.");
  if (!hasMod(m, "depth") && !hasMod(m, "camera_pose")) lines.push("This dataset has no depth or camera pose. Only the model's hand is in 3D; the video is a flat backdrop.");
  if (status) lines.push(status);
  const box = $("#v3-read"), sig = lines.join("\n");
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  box.hidden = !lines.length;
  box.replaceChildren(...lines.map((text) => el("p", {}, text)));
}

function gapLine(who, X, objects) {
  const near = objects.map((o) => ({ o, d: gapBetween(X, o) })).sort((a, b) => a.d - b.d)[0];
  if (!near) return [];
  return [`${who} ${near.d < TOUCH_M ? "touches" : `is ${mm(near.d)} from`} ${objectName(near.o)}`];
}

// Splits the error into distance from the camera, which the video hides, and sideways shift, which it shows.
function offset(truth, model) {
  const a = centroid(truth), b = centroid(model), len = Math.hypot(...a);
  const d = a.map((x, k) => b[k] - x), along = d.reduce((s, x, k) => s + (x * a[k]) / len, 0);
  const across = Math.hypot(...d.map((x, k) => x - (along * a[k]) / len));
  return `${mm(Math.abs(along))} too ${along > 0 ? "far" : "near"}, ${mm(across)} sideways`;
}

export function show() {
  if (!R) create();
  resize();
}
