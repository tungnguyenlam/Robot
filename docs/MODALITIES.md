# Modalities: what the core papers need and what the loader gives

The loader supports every input modality used by the three Month 2 baselines in
`user-work/core-papers` (**StableHand**, **EgoGrasp**, **WHOLE**), insofar as our
local datasets (**HOI4D**, **EPIC-KITCHENS-100**, **Ego4D**) provide them.

- **Code registry:** [`src/robot/data/modalities.py`](../src/robot/data/modalities.py)
- **In-memory & on-disk schema:** [DATA_FORMAT.md](DATA_FORMAT.md)
- **Dataset download details:** [DATASETS_GUIDE.md](DATASETS_GUIDE.md)

**Contents:**
[1. What each paper consumes](#1-what-each-paper-consumes) ·
[2. Coverage per dataset](#2-coverage-per-dataset) ·
[3. Sources, conventions and checks](#3-sources-conventions-and-checks) ·
[4. Using them](#4-using-them) ·
[5. In the viewer](#5-in-the-viewer)

---

## 1. What each paper consumes

| Modality | StableHand | EgoGrasp | WHOLE | Month 3 graph |
|---|---|---|---|---|
| RGB video | ✓ | ✓ | ✓ | ✓ |
| Depth | – | ✓ (Depth-Anything3) | – | object / scene geometry |
| Intrinsics | ✓ | ✓ (predicted by DA3) | ✓ | ✓ |
| Camera trajectory | ✓ (DROID-SLAM) | ✓ (predicted extrinsics) | ✓ (metric SLAM) | world-frame nodes |
| Gravity / IMU | ✓ (gravity-aligned world frame) | – | ✓ (gravity-aware frame) | world "up" |
| 2D masks | – | ✓ (SAM2 hands + object) | ✓ (2D object & hand masks) | – |
| Object mesh / template | – | ✓ (SAM3D templates) | ✓ (given templates) | object nodes |
| 2D / cam-frame hand pose | ✓ (WiLoR / HaMeR) | ✓ (WiLoR) | ✓ (rough hand trajectory) | – |
| 3D hand pose (MANO) | output / supervision | output | output | hand nodes |
| Object 6-DoF | – | output | output | object nodes |
| Hand–object contact | – | ✓ (contact loss) | ✓ (VLM guidance + binary output) | contact edges |
| Action / narration | – | – | – | conditioning |
| Audio, gaze | – | – | – | optional cues (unused by baselines) |

> **Note on evaluation datasets:** The primary benchmarks of these papers
> (**HOT3D**, **ARCTIC**, **H2O**) are **not downloaded**. **HOI4D** overlaps
> with EgoGrasp and serves as our 3D ground-truth dataset.

---

## 2. Coverage per dataset

Run `robot modalities` for live counts. Verified against the local indexes on **2026-11-28**:

| Modality | Load mode | HOI4D (2,973) | EPIC-KITCHENS (156) | Ego4D (831 downloaded) |
|---|---|---|---|---|
| `rgb` | on-request | 2,973 (all) | 156 (all) | 831 (all) |
| `depth` | on-request | 2,973 (all) | – | – |
| `seg` | on-request | 2,972 *(1 missing)* | – *(see `seg_sparse`)* | – |
| `seg_sparse` | adapter / viewer | – | 53 *(VISOR manual + interp)* | – |
| `audio` | on-request | – *(silent videos)* | 156 (all) | 541 |
| `imu` | on-request | – | 142 *(GoPro, camera frame)* | 67 *(device frame)* |
| `gaze` | on-request\* | – | – | 1 |
| `scene` | on-request | 2,973 (all) | – | – |
| `mesh` | on-request | 2,967 *(CAD; rigid + articulated)* | – | – |
| `contact` *(derived)* | on-request | 1,685 | – *(GT in `seg_sparse` manual frames)* | – |
| `keyframes` | on-request | – | – | 587 *(FHO contact / PNR)* |
| `hand_pose` | always | 1,685 | – | – |
| `hand_box` | always | – | – *(detections not downloaded)* | 586 *(FHO key frames)* |
| `object_pose` | always | 2,973 (all) | – | – |
| `object_box` | always | 2,973 (all) | – *(detections not downloaded)* | 586 *(FHO key frames)* |
| `camera_pose` | always | 2,973 (all) | – | – |
| `intrinsics` | always | 2,973 (all) | – | – |
| `actions` | always | 2,973 (all) | 156 (all) | 807 *(narrations and/or FHO)* |

\* `gaze` is loaded eagerly onto `clip.annotations.gaze_2d` by `Ego4DAdapter.load_annotations`,
but must still be listed in `data.modalities` to appear in `EgoClipDataset` tensors (see [section 4](#4-using-them)).

### Status & remaining gaps

- **HOI4D CAD (`mesh`):** Extracted under `data/HOI4D/HOI4D_CAD_Model_for_release/` and loaded via the `mesh` modality (2,967/2,973 sequences).
- **EPIC VISOR (`seg_sparse`):** Manual + interpolated polygon masks and hand-contact labels for 53 local videos; available in the adapter (`load_polygon_masks`) and viewer, not yet emitted as training tensors.
- **Not available / not downloaded:** EPIC Mask R-CNN hand-object detections, and Ego4D `fho_hands` train/val annotations (absent from v2).

### Project priority (from `user-work/TOPIC_PLAN.md`)

Policy: **real labels only** — we do not pseudo-label missing modalities to fill dataset gaps.

| Tier | Modalities | Role in project |
|---|---|---|
| **Core** | RGB + timestamps, intrinsics, camera trajectory, 3D hand joints, object 6-DoF + boxes, object meshes, hand–object contact, action/narration text | World-frame graph nodes/edges (Month 3), penetration & contact losses (Month 4), VLA language conditioning (Month 5), simulation (Month 6). All 3D ground truth comes from HOI4D. |
| **Secondary** | Gravity / IMU (world "up"), 2D hand/object boxes, depth, 2D masks | Month 2 baseline inputs & evaluation. |
| **Not used** | Audio, gaze | Retained in the loader, disabled by default. |

### Ego4D FHO selection & download

Ego4D supplies in-the-wild RGB, narrations, and FHO contact timing + 2D boxes. To stay within storage limits, we download only FHO videos that carry bounding boxes: `scripts/ego4d_select_fho.py` ranks candidate videos by boxed actions per GB and writes `configs/data/ego4d_fho_uids.txt` (150 GB budget: **586 videos**, 64k of 106k boxed actions).

```bash
lab22 download ego4d -o data/Ego4D --parts full_scale --uid-file configs/data/ego4d_fho_uids.txt --no-metadata
robot index --dataset ego4d
```

---

## 3. Sources, conventions and checks

All per-sequence disk caches live under `$EGO_CACHE_ROOT/<dataset>/` (default: `$EGO_INDEX_ROOT/cache/<dataset>/`; see `src/robot/paths.py`).

### HOI4D

#### Depth (`depth`)
- **Source:** `HOI4D_depth_video/<rel>/align_depth/depth_video.avi` — FFV1 `gray16le`, 1920×1080, 15 fps, encoded in millimetres and pre-aligned to RGB pixels.
- **Loader output:** `float32` metres (`0` = no reading).
- **Check:** Depth sampled at 2D hand keypoints agrees with 3D joint depth within a few centimetres (`tests/test_datasets.py::test_hoi4d_depth_seg_scene`).

#### 2D Masks (`seg`)
- **Source:** `HOI4D_annotations/<rel>/2Dseg/mask/*.png` (palette PNG) or `2Dseg/shift_mask/*.png` (RGB PNG), both using the PASCAL VOC palette. One sequence (`ZY20210800004-H4-C5-N15-S56-s02-T1`) lacks `2Dseg`.
- **Conventions:** `mask_ids` maps both formats to `uint8` VOC indices (`255` for colours outside the palette). IDs are **per sequence**, not global semantic classes: typically `1` = main object, `2` = right hand, `3` = left hand in two-hand sequences, while articulated parts also use `3–5`. Always interpret IDs alongside the sequence's object list.

#### Scene Point Cloud (`scene`)
- **Source:** `HOI4D_annotations/<rel>/3Dseg/label.pcd` (~150k points: `xyz`, `rgb`, `label`, `ID`), expressed in the same world frame as `T_world_cam` (`3Dseg/output.log`).
- **Check & caveat:** Projected into camera views, points agree with the depth map with a median gap of **0.4–4 cm** in 20 of 25 random sequences. However, **~1 in 5 sequences** (e.g. `ZY20210800001-H1-C1-N19-S100-s02-T1`, two Lamp sequences) have a constant **10–60 cm** misregistration in the source data (neither a frame offset nor a scale error). Treat the static scene cloud as approximate for those sequences; per-frame depth is unaffected.

#### Object Meshes (`mesh`)
- **Source:** Under `data/HOI4D/HOI4D_CAD_Model_for_release/` (1.5 GB zip / 5.3 GB extracted):
  - **Rigid:** `rigid/<Category>/<NNN>.obj` where `NNN` matches the sequence instance ID (`N12` → `012`).
  - **Articulated:** `articulated/<Category>/<NNN>/objs/new-<k>-align.obj` per part, named in `result.json`.
- **Conventions:** All meshes are in metres in the `T_cam_obj` frame, centred on the annotated 3D box. Rigid mesh extents match box `dimensions` to a few millimetres. Articulated parts are paired with annotated part labels (`Laptopdisplay`, `Safedoor`, …) by `_match_parts` in the HOI4D adapter using box-size gap assignment plus a keyword check (`PART_WORDS`).
- **Caching:** Raw `.obj` files (50k–100k triangles) are parsed once by `robot/data/mesh.py` into `$EGO_CACHE_ROOT/hoi4d/meshes/*.npz` (217 MB total for all 1,140 meshes), storing:
  1. a ~3k-face simplified mesh for rendering, and
  2. 8,192 area-weighted surface points with normals sampled from the full mesh (for penetration and contact losses).
  Run `robot prepare --dataset hoi4d` once to pre-build all mesh caches.
- **Checks & gaps:**
  - Rigid mesh silhouettes vs. 2D masks: median IoU **0.65–0.80** (Knife: 0.40, thin).
  - Identity orientation beats 180° flips; mug and kettle handles land on the correct side (`results/mesh_check/hoi4d_mesh_orientation.jpg`).
  - Articulated part overlays land on the correct parts (`results/mesh_check/hoi4d_articulated_parts.jpg`). Across ~1,600 articulated sequences, median box-vs-mesh extent gap is **0.3–2 cm** per part type (Lockers and TrashCans run 3–5 cm due to loose part boxes, but each has one mesh per part so pairing is unambiguous).
  - **Missing:** 6 sequences (5 Lamp, 1 Pliers) whose instance lacks a CAD folder, plus 10 Pliers parts without a `-align` file.

---

### EPIC-KITCHENS-100

#### Audio (`audio`)
- **Source:** Stereo AAC at 48 kHz embedded in each MP4.
- **Loader output:** `read_audio` resamples to 16 kHz mono by default and aligns to the clip's first frame timestamp: a clip covering frames `[t0, tN]` receives audio over `[t0, tN + one frame period)`.

#### GoPro IMU (`imu`)
- **Source:** Embedded GoPro `gpmd` telemetry track (GPMF: `ACCL` and `GYRO` at ~200 Hz), parsed by `robot/data/gpmf.py`.
- **Conventions:** Channels are reordered using `ORIN` (`"YxZ"` on Hero7; Hero5 omits `ORIN` and defaults to `"ZXY"`), then mapped to the OpenCV camera frame via `(x, -y, -z)`.
- **Check:** Across 10 videos, mean accelerometer specific force is `(0, -8.3, -4.8)` m/s² in OpenCV axes — world "up" along `-y` with a ~30° downward head tilt, confirming alignment with the camera frame.
- **Caching:** First access scans the whole MP4 (seconds per video). Run `robot prepare --dataset epic_kitchens` once to cache parsed tracks under `$EGO_CACHE_ROOT/epic_kitchens/imu/`.

#### VISOR Polygon Masks & Hand Contact (`seg_sparse`)
- **Source:** Manual + interpolated polygon masks from [VISOR](https://github.com/epic-kitchens/VISOR) (data.bris DOI `2v6cgv1x04ol22qp9rm9x2j6a7`, CC BY-NC 4.0) under `data/epic_kitchens/VISOR/` (4.1 GB; all files listed in `MANIFEST.txt`). Covers **53 of our 156 local EPIC videos** (45 train, 8 val); 9 additional downloaded P01–P05 VISOR files (0.6 GB) have no local video and are unused.
  - `GroundTruth-SparseAnnotations/annotations/{train,val}/<vid>.json`: manual masks on ~2 frames per action (**14,214 frames**, 73,191 masks across our 53 videos; 1920×1080 pixels). Each mask has an open-vocabulary `name`, an EPIC noun `class_id` (`EPIC_100_noun_classes_v2.csv` adds left/right hand and glove), and hand masks include **ground-truth contact** (`in_contact_object`: touched mask ID on **18,588 hand masks**, `hand-not-in-contact`, `none-of-the-above`, or `inconclusive`).
  - `Interpolations-DenseAnnotations/{train,val}/<vid>_interpolations.zip`: interpolated masks between manual frames (854×480 pixels; up to 1.4 GB JSON per video), retained only for high-J&F runs, without contact labels.
- **Frame mapping:** VISOR frame `n` (1-based) was extracted at constant `R = round(nominal fps)` (60 for 59.94 fps EPIC-55 videos, 50 for 50 fps videos) as the last video frame with timestamp `< n / R` s. `visor.frame_map` computes the exact `VideoReader` index from packet timestamps. A closed-form `ceil(n · fps / R) - 1` drifts by 1 frame after a timestamp gap (e.g., `P05_08` after `n ≈ 35k`). Duplicate landings (60 fps sampling of 59.94 fps video) deduplicate in favour of manual frames. `frame_mapping.json` targets the older `rgb_frames` release and is unused.
- **Check:** Compared against VISOR's own JPEGs (not kept locally), mapped frames match **52/52** sampled frames across `P01_03`, `P05_08`, and `P01_103` (mean absolute pixel error 1–2 vs. 5–30 for neighbours), and overlays align cleanly late in `P05_08`.
- **Loading & caching:** `adapter.load_polygon_masks(meta)` returns a `PolygonMasks` object (`schema.py`) with stable per-video entity names, sorted frame indices, manual flags, contact codes (`CONTACT_*` or entity ID), and `int16` polygons at video resolution. Polygons are Douglas–Peucker simplified (~1.7 px at 1080p, ~4× fewer points; uses `cv2.approxPolyDP` when installed, else a NumPy fallback). `robot prepare --dataset epic_kitchens` builds `$EGO_CACHE_ROOT/epic_kitchens/visor/*.npz` (**662 MB** for all 53 videos: 14,214 manual + 866,904 interpolated frames).
- **Current limitations:**
  - Not yet wired into `Clip` or `EgoClipDataset` tensors (`seg_valid` would need to become per-frame).
  - In the viewer, browser playback computes frame numbers from `mediaTime × meta.fps` (or `currentTime × meta.fps`), which can differ from the packet-mapped reader index by 1 frame near the end of videos with a timestamp gap.

---

### Ego4D

#### IMU (`imu`)
- **Source:** `v2/imu/<uid>.csv`, using `canonical_timestamp_ms` on the full-scale video timeline.
- **Conventions:** Axes are in the recording device's own frame (`ImuTrack.frame == "device"`). Because the device-to-camera rotation is unknown, `gravity_cam` is always zero for Ego4D clips.

#### Gaze (`gaze`)
- **Source:** `v2/gaze/<uid>.csv` (Pupil Invisible), using `canonical_timestamp_s`, `norm_pos_x/y`, and `confidence`.
- **Conventions:** Origin is bottom-left (`y` up), converted to image pixels as `u = x · W`, `v = (1 - y) · H`. Rows with `confidence < 0.6` are dropped, and frames farther than 0.1 s from the nearest sample become `NaN`.
- **Check:** Visual inspection on 3 frames of the single video with gaze confirms flipped points land on the attended person/cards while unflipped points do not.

#### Narrations & FHO Boxes (`actions`, `hand_box`, `object_box`)
- **Source & caching:** At index time (`robot index --dataset ego4d`), `narration.json` (both annotation passes) and `fho_main.json` are split per video into `$EGO_CACHE_ROOT/ego4d/ann/<uid>.json`.
- **Conventions:**
  - Narrations become 1 s segments centred on each timestamp (`[max(t - 0.5, 0), t + 0.5]`).
  - FHO actions keep critical frames (`pre_45`, `pre_30`, `pre_15`, `pre_frame`, `contact_frame`, `pnr_frame`, `post_frame`) and boxes; rejected or invalid actions are skipped.
  - FHO frame numbers index the full-scale video, and boxes are stored as `xywh` pixels at full resolution (converted to `xyxy` on load; verified on two videos where overlays sit directly on the hands). Because boxes exist only on key frames, each box is placed on the clip frame with the exact matching source index and left `NaN` elsewhere.

#### Contact Timing & Key Frames (`keyframes`)
- **Source:** Real human labels from `fho_main.json`: `contact_frame` (first hand-object contact, present on ~half of FHO actions) and `pnr_frame` (point of no return / state change, present on all of them).
- **Conventions:** `fho_keyframes` (`robot/data/contact.py`) maps each critical frame to the nearest clip frame within half a frame step, emitting `keyframe` of shape `(2, T)` (`[contact onset, PNR]`). `keyframe_valid` is `False` when no overlapping action has critical frames, distinguishing "unknown" from "no contact".
- **Why `fho_oscc-pnr_*.json` is skipped:** Across our 831 videos, its 65k state-change clips duplicate `fho_main`'s PNR frames (98% exact match); only its 12k negative ("no state change") clips are new.

---

### Derived Contact (`contact`)

Only EPIC VISOR ships direct hand–object contact labels (on its `seg_sparse` manual frames). For HOI4D, `robot/data/contact.py` derives a 3D geometric proxy:

- **Definition:** Minimum signed distance from a hand's 21 3D joints to each object's oriented 3D bounding box; `contact = distance < 0.01 m` (1 cm).
- **Calibration:** Threshold verified on 40 rigid HOI4D sequences against action labels: **98–99%** in contact for carry / pick-up / put-down, **92%** grasp, **26%** reach-out, **32%** stop, **0%** rest.
- **Caveat:** Boxes are amodal and skeletal joints sit inside the skin, so treat this as a proxy rather than ground truth.

---

## 4. Using them

### Direct loading (`EgoLoader`)

```python
from robot.data import EgoLoader

L = EgoLoader(modalities=["rgb", "depth", "seg", "audio", "imu", "gaze", "scene", "mesh"])
clip = L.load_clip("hoi4d", seq_id, frame_indices)

# HOI4D on-request modalities (None on datasets that lack them)
clip.depth                 # (T, H, W) float32 metres (0 = no reading)
clip.seg                   # (T, H, W) uint8 VOC instance ids
clip.scene                 # ScenePoints(xyz, rgb, label, instance)
clip.meshes                # {object_id: ObjectMesh(vertices, faces, points, normals, source)}

# EPIC / Ego4D modalities (populated when loading from those datasets)
clip.audio, clip.audio_sr  # (S, C) float32, sample rate in Hz
clip.annotations.imu       # ImuTrack(t, accel, gyro, frame); .at(timestamps) -> ((T, 6), valid)
clip.annotations.gaze_2d   # (T, 2) pixels, NaN when missing
clip.annotations.hands["right"].bbox_2d  # (T, 4) xyxy pixels (Ego4D FHO key frames)
```

- **Always loaded vs. on-request:** Label modalities (`hand_pose`, `hand_box`, `object_pose`, `object_box`, `camera_pose`, `intrinsics`, `actions`) always load and are always present in training batches. On-request modalities (`rgb`, `depth`, `seg`, `audio`, `imu`, `gaze`, `scene`, `mesh`, `contact`, `keyframes`) must be requested in `modalities` (note: `Ego4DAdapter.load_annotations` populates `clip.annotations.gaze_2d` eagerly, but `EgoClipDataset` still requires `"gaze"` in `data.modalities` to emit gaze tensors).
- **Missing modalities:** Any requested modality that a sequence lacks is `None` on the `Clip`.
- **Transforms:** `Resize` and `CenterCrop` resample `depth` and `seg` with nearest-neighbour interpolation and transform `K`, 2D keypoints, hand/object boxes, and `gaze_2d` consistently.

### Training batches (`EgoClipDataset`)

Set `data.modalities` in your experiment YAML (see [`configs/experiment/all_modalities.yaml`](../configs/experiment/all_modalities.yaml)), and optionally filter sources with `require_modalities: [depth]`. `EgoClipDataset` emits fixed-shape tensors across datasets so default PyTorch collation works on mixed batches.

In addition to the always-present label tensors documented in [DATA_FORMAT.md](DATA_FORMAT.md#as-torch-batches-egoclipdataset), requesting these modalities adds:

| Modality | Keys | Shape / dtype | Notes |
|---|---|---|---|
| `rgb` | `frames` | `(B, T, 3, H, W)` float32 | `[0, 1]` |
| `hand_box` *(always)* | `hand_bbox_2d`, `hand_bbox_valid` | `(B, 2, T, 4)`, `(B, 2, T)` | Always present; Ego4D FHO key frames |
| `depth` | `depth`, `depth_valid` | `(B, T, 1, H, W)` float32, `(B,)` | Metres (`0` = no reading) |
| `seg` | `seg`, `seg_valid` | `(B, T, H, W)` uint8, `(B,)` | VOC instance IDs |
| `audio` | `audio`, `audio_valid` | `(B, C, S)` float32, `(B,)` | `S = round(clip_len / fps × sample_rate)` (requires `fps` in config) |
| `imu` | `imu`, `imu_valid` | `(B, T, 6)`, `(B, T)` | `[accel, gyro]` interpolated to frame times |
| `imu` | `imu_in_camera_frame`, `gravity_cam` | `(B,)`, `(B, 3)` | Unit gravity (down) in camera frame; zero if `frame != "camera"` |
| `gaze` | `gaze_2d`, `gaze_valid` | `(B, T, 2)`, `(B, T)` | Pixels in resized/cropped coordinates |
| `scene` | `scene_points`, `scene_valid` | `(B, N, 6)`, `(B,)` | `xyz` (world) + `rgb / 255`; `N = scene_points` (default `8192`) |
| `mesh` | `object_points`, `object_points_valid` | `(B, O, P, 6)`, `(B, O)` | Surface `xyz` + normal in each object's frame (apply `obj_T_cam_obj`); `P = mesh_points` (default `1024`) |
| `contact` | `contact`, `contact_dist`, `contact_valid` | `(B, 2, O, T)` bool / float32 / bool | Hand × object × time; distance in metres |
| `keyframes` | `keyframe`, `keyframe_valid` | `(B, 2, T)` bool, `(B,)` bool | Ego4D FHO `[contact onset, PNR]` on clip frames |

> **Masking rule:** Missing values (`NaN` or absent modalities) are filled with `0` in tensors. Always mask losses and metrics with the corresponding `*_valid` flags.

### Useful CLI commands

```bash
python scripts/example_dataloader.py configs/experiment/all_modalities.yaml   # test one mixed batch
robot modalities                                                              # live per-dataset coverage
robot prepare --dataset hoi4d                                                 # pre-build CAD mesh caches
robot prepare --dataset epic_kitchens                                         # pre-build IMU & VISOR caches
robot export --dataset hoi4d --modalities rgb depth seg scene mesh --limit 1 --out exports/demo
```

---

## 5. In the viewer

Start the web viewer on `amdserver`:

```bash
scripts/viewer.sh start   # serves http://100.121.118.8:8765
```

### Navigation & filtering
- Dataset tabs for **HOI4D**, **EPIC-KITCHENS**, and **Ego4D**.
- Per-sequence modality badges and dashed sidebar filter chips (including `seg_sparse` for EPIC VISOR videos).

### Overlays & inspection panels

| Dataset / feature | Viewer layer or panel | Details |
|---|---|---|
| **HOI4D CAD & MANO meshes** | `object mesh (CAD)`, `hand mesh (MANO)` | Shaded CAD objects/parts posed by `T_cam_obj` (`/api/mesh/{dataset}?path=...`) painted in a single depth sort with 778-vertex MANO hand surfaces (`/api/sequence/{ds}/{sid}/handmesh`, `int16` 0.1 mm) for accurate occlusion. Hand meshes turn pink while in contact. |
| **HOI4D derived contact** | `contact (derived)` | Same 1 cm distance threshold as the `contact` tensors. Labels touching hands with the object name and distance, highlights the object's 3D box in pink, and adds a pink contact lane below the timeline. |
| **HOI4D depth & masks** | `depth (paused)`, `masks (paused)` | Rendered per frame while paused (`/api/modality/{ds}/{sid}/{kind}/{index}`): depth as lossy WebP with a 0.2–2.0 m turbo colour map, masks as exact PNG. |
| **3D view** | `3D` button, key `3` | Hands, object and the filmed scene at real scale, to orbit and walk through (three.js 0.170.0, self-hosted in `static/vendor/`). The scene is each frame's depth (`/api/depth/{ds}/{sid}?start&end&step`, gzipped `uint16` mm) as a surface coloured with the video. Up comes from the largest horizontal plane in the room scan (`estimate_up`, `/api/world/...`): median 3° and 95% within 16° of an object axis on 120 sequences. Distances are measured hand surface to object surface, with touching below 5 mm, so they can differ from the box-based `contact` lane. EPIC and Ego4D have no depth or camera pose: only a selected run's hand mesh is 3D, over a flat video. |
| **HOI4D scene cloud** | `scene cloud` *(off by default)* | Projects 60k points from `3Dseg/label.pcd` using each frame's camera pose, z-buffered and coloured by semantic label. Useful for spotting the ~1 in 5 misregistered sequences (e.g. `ZY20210800001-H1-C1-N19-S100-s02-T1`). |
| **EPIC VISOR masks & contact** | `masks (VISOR)`, `mask names`, *Masks (VISOR)* card | Filled per-entity polygons (left hand cyan, right hand orange) across interpolated runs and manual frames. Manual frames show touched-object labels (`"right hand ● knife"`), pink outlines on hand + touched object, and a `"◆ VISOR manual (GT) frame"` / `"VISOR interpolated"` banner. Timeline bottom lane marks interpolated runs (purple) and manual frames (white ticks). |
| **Ego4D FHO & gaze** | `hand 2D box`, `object 2D box`, `contact / PNR frames`, `gaze` | Draws FHO bounding boxes on key frames, a gaze target ring, yellow (contact onset) and red (PNR) timeline ticks, and a banner within ±2 frames of each key frame. |
| **IMU plot** | *IMU* card | Displays bin-averaged accelerometer and gyroscope traces (EPIC & Ego4D) with a synchronised playhead. |

### Display controls & shortcuts

| Control | Key | Behaviour |
|---|---|---|
| **Play / Pause** | `Space` | Toggle video playback. |
| **Step frame / 1 s** | `←` / `→`, `Shift+←` / `Shift+→` | Step by 1 frame or 1 second. |
| **Jump actions** | `[` / `]` | Jump to previous / next annotated action. |
| **Jump VISOR GT frames** | `,` / `.` | Jump between manual VISOR GT frames (also buttons in the *Masks (VISOR)* card). |
| **⧉ split view** *(paused only)* | `v` | Shows paused depth or masks at full opacity in a side pane (with a 0.2–2.0 m turbo bar for depth). If both layers are on, depth moves to the side pane and masks stay on the video. Turning split view on with neither active automatically enables `depth (paused)` when available. |
| **▣ video** | `b` | Hides the RGB video so overlays draw on black; any depth/mask image on the main stage displays at 100% opacity instead of 55%. Playback, seeking, and timeline remain active. |
