## 2026-11-08 - EPIC-KITCHENS downloads consolidated on amdserver
- amdserver is the canonical data store. thinkbook's P02/P03 (84 videos, ~97 GiB) and macmini's
  P04_01–04 were copied to it, MD5-checked again on the server, and then deleted from both helpers.
- The rest of P04 was downloaded on amdserver itself.
- Network: direct Tailscale SSH between amdserver and thinkbook stalled; thinkbook→amdserver over
  public IPv6 worked, and macmini's transfer was routed through thinkbook.
- Gotcha: `epic-sync` trusts the remote `.verified` entries even after a failed rsync. Bypass it and
  re-hash on the destination.
- Audit logs and manifests: `/hdd/Robot/migration-20261108/`. Scripts and recovery notes:
  [migration report](results/migration-20261108/README.md).

## 2026-11-09 - Month 1 data pipeline: egograph package and dataset viewer
- Added `src/egograph`: adapters for HOI4D, EPIC-100, and Ego4D, parsing into egoformat-v1
  (`docs/DATA_FORMAT.md`). Also: frame-exact PyAV reader, K-aware transforms, torch `EgoClipDataset`,
  `egograph export`, and a `PoseExtractor` interface for the Month 2 baselines. Layout: `docs/ARCHITECTURE.md`.
- amdserver: extracted `HOI4D_release.zip` (2,973 videos), cloned EPIC-100 annotations into
  `data/epic_kitchens/annotations`, and created the `egograph` conda env (a clone of stablehand: torch 2.14 + ROCm).
- Indexes in `data/_index/`: HOI4D 2,973 seqs / 16.5 h (1,685 with MANO hands; all have obj pose,
  camera, and actions); EPIC 156 videos / 22.2 h (P01–P05). Ego4D not downloaded.
- HOI4D conventions measured, not assumed. Objects use intrinsic XYZ Euler and (l,w,h) dims, with
  projected-box IoU 0.945 vs 0.71 for the next-best convention. MANO uses flat_hand_mean=True and the
  original MANO_LEFT (no smplx shapedirs fix): reprojection 0.7 px right and 0.85 px left, vs 29–32 px otherwise.
- Some HOI4D objpose files are zero-padded (`00000.json`); the adapter handles both naming styles.
- Viewer: `scripts/viewer.sh start` serves http://100.121.118.8:8765 (Tailscale only). It shows video with
  GT hand keypoints, MANO→2D, 3D/2D object boxes, the action timeline, the camera trajectory, and a standard-clip preview.
- Tests: 11 pass on amdserver (`pytest -q`). A mixed batch of 4 HOI4D+EPIC clips at 1080p decode takes about 12 s
  (first batch). For training, `egograph export` downsized clips first.
- Next: download Ego4D (needs LAB22_API_KEY); then Month 2 baseline wrappers in `egograph/extractors/`.

## 2026-11-16 - All core-paper modalities in the loader; Ego4D in index + viewer
- Schema egoformat-v1.1 (v1 still loads): `Clip.depth/seg/audio/scene`, `Annotations.gaze_2d/imu`,
  `HandTrack.bbox_2d`, `SequenceMeta.modalities`. `EgoLoader(modalities=[...])` loads on request;
  `EgoClipDataset` emits fixed-shape keys with `*_valid` (missing -> zeros) so mixed batches collate.
  Config: `data.modalities` (default [rgb]); example `configs/experiment/all_modalities.yaml`.
- Sources: HOI4D depth (FFV1 16-bit mm AVI, pixel-aligned), 2D masks (VOC ids), 3Dseg scene cloud
  (verified in the T_world_cam frame: median |depth - projected z| 1-3.5 cm); EPIC audio + GoPro
  GPMF IMU (new `gpmf.py`, mapped to OpenCV camera frame); Ego4D audio, IMU CSV (device frame),
  gaze (v flipped; checked by eye), narrations, FHO actions + hand/object boxes on key frames.
- Contact proxy (`contact.py`): hand joints to object box < 1 cm; calibrated on 40 rigid HOI4D seqs
  (carry/pick/put 98-99%, grasp 92%, reach 26%, rest 0%).
- Fixes: HOI4D `_load_actions` KeyError on 17 `markResult` files; Ego4D adapter root ("ego4d" vs
  "Ego4D") was why Ego4D never indexed. Ego4D: 278 videos indexed, v2 annotations (6 GB) + IMU/gaze
  downloaded into data/Ego4D. HOI4D depth extraction still running (log data/HOI4D/extract_depth.log);
  HOI4D auto-reindexes when it prints DONE.
- CLI: `egograph prepare` (EPIC IMU cache), `egograph modalities`, `export --modalities`.
  Viewer: Ego4D tab, modality badges/filters, hand boxes, gaze, IMU plot, depth/mask overlays.
- Tests: 21 pass (new tests/test_modalities.py + 3 real-data tests). Docs: docs/MODALITIES.md.

## 2026-11-17 - Modalities scoped to TOPIC_PLAN; HOI4D CAD + Ego4D FHO-only download
- Decision: real labels only, no pseudo-labelling (Depth-Anything/WiLoR/SAM2) to fill gaps.
- Plan-relevant: RGB, intrinsics, camera traj, 3D hands, object 6-DoF + meshes, contact, action text.
  Secondary: IMU/gravity, 2D boxes, depth, masks. Not used: audio, gaze (off by default). See docs/MODALITIES.md.
- Ego4D modality counts are low by design (IMU 23%, gaze 31 videos of 9821); our 278 match that.
- HOI4D depth extraction done: depth 2973/2973 after reindex.
- HOI4D CAD models added to data/HOI4D/download.py (1.5 GB zip, 2581 obj) and extracted to
  data/HOI4D/HOI4D_CAD_Model_for_release/. Loader does not read meshes yet.
- New scripts/ego4d_select_fho.py -> configs/data/ego4d_fho_uids.txt: FHO videos with boxes, ranked by
  boxed actions/GB, 150 GB budget = 586 videos, 64k/106k boxed actions (full set would be 1.24 TB).
  Downloading with lab22 --parts full_scale --uid-file (log data/Ego4D/fho_download.log); then checksum
  verify + egograph index --dataset ego4d.

## 2026-11-17 - viewer: label annotation flags, disable unavailable overlays
- Trigger: the 4 unlabeled sidebar dots were misread (P01_02's yellow dot = actions, not pose); EPIC-KITCHENS has actions only.
- Sidebar dots → lettered flags H/O/C/A with a legend; sequence badges coloured to match.
- Overlay toggles with no data for the sequence are now disabled and struck through. An "only action labels" note is shown, the empty pose lane is hidden from the timeline, and the empty trajectory SVG is collapsed.
- Fixed a stale `S.trajXY` that carried over between sequences. Files: `src/egograph/viewer/static/{app.js,index.html,style.css}`.

## 2026-11-17 - Uncommitted work wiped by a macmini sync; recovered
- 00:37: `scripts/sync_to_server.sh` run from macmini (rsync --delete-after, .git excluded) replaced
  amdserver's working tree with macmini's, deleting all uncommitted 11-16/11-17 work. uv.lock lost too.
- Recovered by replaying every Write/Edit/heredoc edit from the Claude transcript onto HEAD (40 ops, all
  asserts passed), then 3-way merged with macmini's viewer edits (KINDS legend, updateLayers) and its
  WORKLOG change. Backup outside the repo: ~/egograph-wip-backup-20261117/.
- pytest: 20 pass, 1 fail: test_hoi4d_depth_seg_scene now picks a different first sequence (depth is
  complete) where scene cloud vs depth is 14 cm off; to investigate.
- HOI4D CAD meshes: rigid meshes are centred at the object origin with extents = box (l,w,h) in metres;
  articulated parts use objs/new-k-align.obj per part. Loader + viewer integration not started.

## 2026-11-17 - HOI4D CAD meshes in loader, tensors and viewer; scene misregistration found
- New `mesh` modality (HOI4D, 2967/2973 seqs): `Clip.meshes` {object_id: ObjectMesh}, saved as
  `meshes/<oid>.npz`; tensors `object_points (O,P,6)` + `object_points_valid`, config `mesh_points: 1024`.
  `egograph/data/mesh.py` parses each .obj once into a cache (~3k-face draw mesh + 8192 surface
  samples with normals); `egograph prepare --dataset hoi4d` built all 1140 (217 MB).
- Rigid: `rigid/<Cat>/<NNN>.obj`, already in the objpose frame (extents = box dims to mm).
  Articulated: `-align` part meshes paired to part labels by assignment on box-size gap + name
  keywords; median gap 0.3–2 cm per part type (lockers/trash cans 3–5 cm: loose boxes).
- Checks: rigid silhouette vs mask IoU median 0.65–0.8, identity orientation beats 180° flips;
  figures in `results/mesh_check/`. Viewer: layer "object mesh (CAD)" + `/api/mesh/{ds}` (path-guarded).
- `test_hoi4d_depth_seg_scene` failure explained: ~1 in 5 HOI4D sequences has a constant 10–60 cm
  scene/pose misregistration in the source data (not scale, not a frame offset). Test now
  requires 4 of 6 sequences to agree; documented in docs/MODALITIES.md.
- Fixed temp-file races in the mesh and EPIC IMU caches (parallel writers). Ego4D FHO
  checksum verify: 588/588 ok. Tests: 24 pass.

## 2026-11-18 - Viewer: MANO hand mesh, contact, scene cloud; Ego4D FHO contact/PNR key frames
- Audit of raw data/modalities vs viewer. Plan-relevant gaps closed; audio skipped (not in the study).
- Viewer layers: "hand mesh (MANO)" (`/api/.../handmesh`, int16 0.1 mm; one depth sort with CAD
  meshes), "contact (derived)" (same 1 cm proxy as tensors: label, pink box, timeline lane),
  "scene cloud" (HOI4D 3Dseg projected per frame, z-buffered; misregistered seqs are obvious),
  "contact / PNR frames" (Ego4D timeline ticks + banner). Chunks now carry contact dist and T_cam_world.
- New modality `keyframes` (Ego4D 587/831): FHO `contact_frame` (~half the actions) and `pnr_frame`
  → tensors `keyframe (2,T)`, `keyframe_valid`; `contact.fho_keyframes`. Ego4D reindexed.
- Decision: `fho_oscc-pnr` not loaded: its 65k state-change clips on our videos repeat fho_main PNR
  frames (98% exact); only 12k "no state change" negatives are new. sta/lta/goalstep/nlq/vq/av skipped.
- Tests: 27 pass (+keyframe mapping, Ego4D keyframes, viewer hand mesh/contact/scene endpoints).
  Screenshots: results/viewer_check/. Viewer restarted on :8765.

## 2026-11-18 - viewer: split view for depth / masks
- New "⧉ split view" button (key `v`) puts the paused depth or mask PNG in its own pane next to
  the video at full opacity, with a 0.2-2.0 m turbo colour bar for depth. With depth and masks
  both on, depth goes to the pane and masks stay overlaid on the video. Turning split on with
  neither layer active switches depth on. Still paused-only, same `/api/modality` endpoint (w=1280).
- Files: `src/egograph/viewer/static/{index.html,app.js,style.css}`. Checked in headless
  Chromium on HOI4D ZY20210800001-H1-C1-N19-S100-s02-T1 frame 120.

## 2026-11-19 - EPIC VISOR annotations downloaded; docs refreshed
- VISOR (data.bris `2v6cgv1x04ol22qp9rm9x2j6a7`) restricted to our P01–P05 videos: sparse GT JSON +
  dense interpolation zips for 62 of our 156 EPIC videos, plus `frame_mapping.json`, noun classes v2,
  README. 127 files, 4.1 GB, in `data/epic_kitchens/VISOR/` (`MANIFEST.txt` = path + bytes).
  6 more of ours are in VISOR test (no annotations); 88 are not in VISOR. RGB frame zips skipped.
- Check: all 127 sizes match, 62/62 zips pass `unzip -t`, 62 JSONs parse. Content: 15,948 frames,
  82,291 polygon masks; hand masks carry `in_contact_object` (20,925 name the touched mask), i.e.
  real EPIC contact labels.
- Not loaded yet: the EPIC adapter needs `seg` (polygons → masks) and contact, mapped through
  `frame_mapping.json` and checked against our decoded frames.
- Docs: MODALITIES.md (coverage rows, VISOR source section, viewer split view), DATASETS_GUIDE.md
  (VISOR step), ARCHITECTURE.md (mesh.py, FHO key frames, ego4d_select_fho.py), README.md
  (egoformat-v1.1, Modalities link).

## 2026-11-19 - EPIC VISOR masks + hand contact in the adapter and viewer (`seg_sparse`)
- Correction to the entry above: 53 of our 156 EPIC videos have VISOR (45 train, 8 val), not 62;
  the other 9 downloaded (P01_14, P02_12, P03_22–24, P04_24–26, P04_33) have no local video.
- Frame mapping: VISOR frame n = last video frame with timestamp < n/R, R = round(fps) (60 for
  59.94 fps, 50 for 50 fps). `visor.frame_map` uses packet timestamps → VideoReader index.
  The closed form ceil(n·fps/R)−1 fails after a timestamp gap (P05_08: off by 1 after n≈35k).
  Checked vs VISOR's own JPEGs: 52/52 sampled frames exact on P01_03, P05_08, P01_103.
  `frame_mapping.json` (→ old rgb_frames) not used. Duplicate landings deduped, manual wins.
- New: `adapters/visor.py`, `PolygonMasks` + `CONTACT_*` in schema, modality `seg_sparse` (53),
  `adapter.load_polygon_masks`, polygons Douglas–Peucker-simplified (~1.7 px @1080p, 4× fewer
  points; cv2 if installed, numpy DP was 50x slower), cached per video (662 MB) via `egograph
  prepare`: 48 min incl. 89 IMU caches that were missing. 14,214 manual + 866,904 interpolated
  frames, 18,588 hand contacts (= raw counts). Not in tensors yet.
- Viewer: layers "masks (VISOR)" + "mask names", hand→object contact on manual frames (pink),
  manual/interpolated banner, timeline lane, `,`/`.` jump to GT frames, "Masks (VISOR)" card,
  gzip on API. Busiest chunk 0.5 MB gz. Screenshots: results/viewer_check/epic_visor_*.jpg.
- Tests: 31 pass (+4 test_visor.py). EPIC reindexed; viewer restarted on :8765.

## 2026-11-19 - Rename package from egograph to robot
- Renamed `src/egograph` to `src/robot`, updated `pyproject.toml` (`name = "robot"`, CLI `robot = "robot.cli:main"`), and updated imports, tests, scripts, and docs (`AGENTS.md`, `README.md`, `docs/*.md`).
- Kept the conda environment name `egograph` (`~/miniforge3/envs/egograph`) unchanged on amdserver.
- Reinstalled editable (`pip install --no-build-isolation --no-deps -e .`); `pytest -q` passes (31 passed) and `robot status` runs cleanly.

## 2026-11-20 - Viewer video toggle; all work moves to main
- Viewer: new "▣ video" button (key `b`) hides the RGB video so overlays (pose, masks,
  depth, scene cloud) draw on black; a depth/mask image on the main stage then shows at
  full opacity. Documented in `docs/MODALITIES.md`.
- Git: `data-modalities` fast-forwarded into `main`. From now on we work only on `main`
  (rule added to `AGENTS.md`); no feature branches.

## 2026-11-21 - DataLoader-only dataset statistics notebooks + no-frame transform fix
- Added 3 DataLoader-only analysis notebooks under `src/notebooks/` using exclusively `EgoClipDataset.from_config` + `torch.utils.data.DataLoader` (no raw files, indexes, or adapters): `01_hoi4d_statistics.ipynb`, `02_epic_kitchens_statistics.ipynb`, and `03_ego4d_statistics.ipynb`. All 3 executed cleanly end-to-end with the `egograph` kernel (installed `matplotlib`, `pandas`, `seaborn`, `ipykernel`, `nbformat`, `nbclient` into `egograph`).
- Fixed a transform bug exposed by the Ego4D annotation-only DataLoader pass: when `frames`/`depth`/`seg` are `None`, `Resize` followed by `CenterCrop` computed the crop offset from the unresized `meta.(height, width)`. `transforms.py` now tracks `_grid_hw` on the `Clip` without mutating `SequenceMeta` (also respected by `clip_to_tensors` in `torch_dataset.py`), with regression test `tests/test_geometry.py::test_transforms_without_frames_match_with_frames`. `pytest -q`: 32 passed.

## 2026-12-06 - Month 2 foundation: StableHand extractor, eval/profiling suite, baseline audit
- **Baseline audit (`docs/MONTH2_BASELINES.md`):** Verified StableHand (`huajian-zeng/stablehand`) is ready locally on `amdserver` ROCm; EgoGrasp (`MINT-SJTU/EgoGrasp`) is still an empty placeholder (no code/weights); WHOLE (`JudyYe/egorecon`) has code without checkpoints and hard CUDA-only deps (`jax[cuda12]`, `pytorch3d`, `nvdiffrast`); PiHand is a Month 5–6 RL sim policy. Fallback plan: Tier 1 local WiLoR + StableHand on HOI4D, Tier 2 Colab/Kaggle FoundationPose + StableHand via `robot export`.
- **StableHand wrapper (`src/robot/extractors/stablehand.py`):** Registered `@register_extractor` (`stablehand`), running `/home/nguyenlt/Robot/stablehand` (`dit_arctic` default for pinhole HOI4D, `qn`, `stablehand` conda env) via subprocess bridge; supports `camera_mode={oracle,vggt_cache,identity}` and `proposal_mode={extractor,wilor_cache,annotations}`. Upstream WiLoR/VGGT-Omega are not installed yet.
- **Month 2 eval & profiler (`src/robot/eval/`, `scripts/eval_baseline.py`):** Added deterministic splits in `configs/data/month2_eval_splits.json` + `configs/experiment/month2_eval.yaml` (`hoi4d_val`: 45 seqs across 9 categories, `hoi4d_smoke`: 6, `epic_qual`: 8, `ego4d_qual`: 8), 3D hand/object/penetration/contact/jitter metrics, stratified bottleneck profiling, and `Clip.save` prediction caching.
- **Smoke run (`runs/20261206-164536-stablehand-hoi4d-smoke-oracle/report.md`):** StableHand (`dit_arctic`, oracle cam + GT hand proposals, 64 frames × 6 seqs) achieved MPJPE 44.60 mm, PA-MPJPE 15.10 mm, RTE 22.94 mm, Contact-F1 0.797, AccErr 2.72 m/s², with contact-phase penetration 3.14 mm vs 0.10 mm non-contact. Full `pytest -q`: 51 passed.

## 2026-12-06 - Month 2 baselines: WiLoR + StableHand on hoi4d_val, viewer overlays, FoundationPose export
- **WiLoR (`src/robot/extractors/wilor.py`):** Installed `wilor-mini` in isolated `wilor` conda env (ROCm 7.2) with centroid-aware pinhole `K` translation conversion (`wilor_cam_to_pinhole_trans`, 0.8–1.1 mm FK agreement with `ManoModel`); registered `wilor` and chained `wilor_stablehand` (`proposal_extractor="wilor"`).
- **HOI4D val raw-RGB benchmark (45 seqs × 64 frames, 15 fps):**
  - `wilor` (`runs/20261206-172142-wilor-hoi4d-val/report.md`): MPJPE 47.85 mm, PA-MPJPE 8.91 mm, RTE 54.16 mm, Recall 94.4%, Pen 3.26 mm (occluded 7.31 mm, contact 6.00 mm), Contact-F1 0.733, Jitter 3.53 m/s².
  - `wilor_stablehand` (`runs/20261206-172514-wilor-stablehand-hoi4d-val/report.md`): MPJPE 70.48 mm, PA-MPJPE 15.50 mm, RTE 65.84 mm, Recall 100.0%, Pen 2.17 mm (occluded 5.78 mm, contact 4.34 mm), Contact-F1 0.650, Jitter 1.15 m/s² (-67%). Confirms Month 3–4 hypothesis: hand-only flow matching fixes jitter/recall but drifts off-object without object-geometry conditioning.
- **Viewer (`src/robot/viewer/`):** Added `/api/runs`, `/api/prediction/...` (+ MANO mesh), prediction run dropdown, dashed pred hand/object overlays, GT→Pred error vectors, timeline coverage bar, and live MPJPE/RTE sidebar card.
- **FoundationPose cloud pipeline (`scripts/export_month2_split.py`, `scripts/run_foundationpose_remote.py`, `scripts/merge_predictions.py`, `docs/FOUNDATIONPOSE_CLOUD.md`):** Exported `m2_hoi4d_smoke_rigid` (3 seqs, 348 MB) and `m2_hoi4d_val_rigid` (30 seqs, 6.2 GB) to `/hdd/Robot/exports/`; Kaggle CLI verified authenticated & ready. Full `pytest -q`: 63 passed.

## 2026-12-06 - Month 2 deliverable report, in-the-wild sweeps, FoundationPose Kaggle setup
- **In-the-wild qualitative sweeps (`scripts/run_qualitative_sweep.py`):** Ran `wilor` and `wilor_stablehand` (`camera_mode=identity`) on `epic_qual` (8 VISOR seqs) and `ego4d_qual` (8 FHO seqs). StableHand cuts jitter -76% (EPIC: `21.2→5.1 m/s²`) and -80% (Ego4D: `47.4→9.5 m/s²`) with 100% recall, but identity-camera head motion degrades 2D alignment (`60.7%→41.6%` VISOR in-mask, `78.8%→58.7%` FHO in-box, `65–258 px` lag); also documented wide-angle L/R swaps (`Carpenter`) and VISOR glove-mask split (`P02_02`).
- **FoundationPose Kaggle pipeline (`scripts/run_foundationpose_remote.py`, `docs/FOUNDATIONPOSE_CLOUD.md`):** Uploaded `mainguyenngoc/hoi4d-m2-smoke-rigid` (347 MB) and `mainguyenngoc/hoi4d-m2-val-rigid-64f` (3.14 GB, 30 rigid seqs × 64f); solved Kaggle CUDA 13.0 / PyTorch 2.11 build (`nvdiffrast` sm_75, pure-Python `pytorch3d.transforms`, `mycpp`, HF mirror `gpue/foundationpose-weights`, `Utils.py:613` float/double fix). Full Dual-T4 job `mainguyenngoc/fp-hoi4d-val64-v1` is queued (blocked on Kaggle GPU pool allocation).
- **Month 2 deliverable (`docs/MONTH2_REPORT.md`):** Consolidated quantitative HOI4D, in-the-wild EPIC/Ego4D, and baseline audit results, mapping 6 cataloged failure modes (F1–F6) directly to Month 3–4 graph-guided flow matching requirements. Viewer restarted on `:8765`; `pytest -q`: 63 passed.

## 2026-12-15 - Slim the Month 2 commit: ignore viz/uv.lock, strip notebook outputs, shrink figures
- `.gitignore`: added `runs/**/viz/` (per-sequence FoundationPose debug PNGs, 4.9 MB) and `uv.lock` (stray; project uses conda).
- `.gitattributes` + `nbstripout` (installed in miniforge base): notebooks are committed without outputs; local copies keep them. Other machines need `pip install nbstripout && nbstripout --install --attributes .gitattributes` or they will commit outputs again.
- The 4 report figures under `runs/20261206-*/` resized to 1800 px wide and quantized to 256 colors (10 MB -> 2 MB). Full-res originals: `/hdd/Robot/exports/month2_figures_fullres/` on amdserver.
- Kept `runs/*/predictions/*.json` (434 KB; FoundationPose ones are Colab-only and the report's reproduce commands use them).

## 2026-12-19 - GPU swap to RTX 5060 Ti (CUDA); project env moves to uv
- amdserver's RX 9060 XT (ROCm) was replaced by an NVIDIA RTX 5060 Ti 16 GB (sm_120, driver 620.85, CUDA 13.0 wheels). The baseline conda envs `stablehand` and `wilor` (and the old `egograph`) already had torch 2.14.1+cu130.
- Project env is now uv: `uv sync --all-extras` builds `.venv` (Python 3.12, torch 2.14.1+cu130 from the PyTorch cu130 index on Linux, robot editable). `uv.lock` is committed (no longer gitignored); `.python-version` = 3.12.
- Dependency gaps that came up: MANO `.pkl` files need `chumpy` (pinned to git `580566e`, the numpy-2-safe commit; its setup.py needs `pip` at build time). The starlette TestClient needs `httpx2`. The `viz` extra adds matplotlib + opencv-headless. The default `dev` group adds the notebook deps (pandas, seaborn, ipykernel, nbstripout).
- `scripts/sync_to_server.sh` now excludes `/.venv`. Before this, `--delete-after` would have wiped the server's env on the next sync. `scripts/viewer.sh` defaults to `.venv/bin/python`.
- Docs: README, AGENTS, EXPERIMENTS, ARCHITECTURE and FOUNDATIONPOSE_CLOUD point to uv/CUDA. MONTH2_BASELINES and MONTH2_REPORT keep their 12-06 text, with a dated hardware note at the top.
- `uv run pytest -q`: 63 passed, including the gated StableHand and WiLoR HOI4D smoke tests on CUDA.
- Not done: no system CUDA toolkit (`nvcc` is missing), which local FoundationPose/nvdiffrast/pytorch3d builds need. The `vllm` conda env is still a ROCm build.

## 2026-12-22 - Month 2 baseline reruns on RTX 5060 Ti (CUDA 13.0)
- Reran all local Month 2 baselines on `amdserver` RTX 5060 Ti (CUDA 13.0, sm_120; ~9.9 GiB VRAM free with `llama-server` resident). FoundationPose was not rerun locally because `nvcc` is still missing.
- `stablehand` oracle (`hoi4d_smoke`, 6 seqs × 64f, `47.6s`): `runs/20261222-155651-stablehand-hoi4d-smoke-oracle-5060ti` — MPJPE `44.60 mm`, PA-MPJPE `15.10 mm`, RTE `22.94 mm`, Pen `1.10 mm`, Contact F1 `0.797` (diff `0.000` vs 12-06 ROCm).
- `wilor` (`hoi4d_val`, 45 seqs × 64f, `287.1s`): `runs/20261222-155743-wilor-hoi4d-val-5060ti` — MPJPE `47.86 mm` (`+0.006`), PA-MPJPE `8.91 mm`, RTE `54.17 mm` (`+0.015`), Pen `3.27 mm`, Contact F1 `0.733`, Recall `94.4%`.
- `wilor_stablehand` (`hoi4d_val`, 45 seqs × 64f, `406.6s`): `runs/20261222-160240-wilor-stablehand-hoi4d-val-5060ti` — MPJPE `70.48 mm` (`-0.005`), PA-MPJPE `15.50 mm` (`+0.003`), RTE `65.84 mm` (`-0.001`), Pen `2.16 mm` (`-0.011`), Contact F1 `0.650`, Recall `100.0%`.
- Qualitative sweeps (`epic_qual` + `ego4d_qual`, `198.2s` total on `cuda:0`):
  - EPIC: `runs/20261222-160932-wilor-epic-qual` (in-mask `60.6%`, jitter `21.18`), `runs/20261222-160932-wilor-stablehand-epic-qual` (in-mask `41.7%`, jitter `5.13`, recall `100%`).
  - Ego4D: `runs/20261222-161125-wilor-ego4d-qual` (in-box `78.8%`, jitter `47.35`), `runs/20261222-161125-wilor-stablehand-ego4d-qual` (in-box `58.7%`, jitter `9.55`, recall `100%`).
- Conclusion: all local Month 2 numbers reproduce ROCm results within floating-point noise (≤0.02 mm on HOI4D, ≤0.21 px / 0.04 m/s² on in-the-wild sweeps).

## 2026-12-22 - StableHand t_start ablation, J0 check, WebP sweep output
- **#4 WebP output (`scripts/run_qualitative_sweep.py`):** Switched contact sheets from uncompressed `.png` (~3–3.5 MB) to `.webp` (`quality=82, method=6`, ~200 KB, -94%).
- **#2 `t_start_mode` ablation (`src/robot/extractors/stablehand.py`):** Added opt-in `t_start_mode="min_all" | "min_detected"` (default `"min_all"`, baseline untouched). On `hoi4d_smoke`:
  - `oracle` + QN: `min_all` `44.60 mm` vs `min_detected` `44.60 mm` (no change).
  - `wilor_stablehand` + QN: `min_all` `71.27 mm` vs `min_detected` `71.31 mm` (no meaningful change).
  - `oracle` + `quality_override=1.0` + `min_detected`: `PA-MPJPE=2.56 mm`, `MPJPE=87.37 mm`, `RTE=84.60 mm` (error vector `-J0_canon`). Subtracting `J0_canon` on input dropped `qo=1.0` clip 1 to `13.52 mm`, but broke `qo=None` (`25.92 -> 89.92 mm`), confirming the author's released `dit_arctic` + `trans_base` expects the current input packing.
- **#1 Missing conditioning:** StableHand's README still lists data preprocessing as unreleased TODO. `StableHandExtractor` already wires `visual_feat_dir`, `scene_feat_dir`, and `depth_signal_dir`. Only `visual_feats` (1280-D WiLoR ViT) is local; `vggt_scene` (2048-D) and `depth_signal` (3-D) require VGGT-Omega (not installed).

## 2026-12-22 - Viewer: inference coverage badges, model separation, web inference button
- **Coverage status (`src/robot/viewer/app.py`, `static/app.js`):** `/api/sequences` now scans cached `runs/*/predictions/<dataset>/` and returns `has_pred`, `pred_models`, and `with_pred` count plus a `has_pred=true` filter. Sidebar shows a **`has inference`** filter chip and a cyan `N✓` / dim `no pred` badge on every sequence row (hover tooltip lists model names).
- **Clear model separation (`index.html`, `style.css`, `app.js`):** Added `#pred-mode-pill` (`GT ONLY` vs `MODEL: <extractor>`), inline `solid = GT / dashed = Model` legend, `[model]` prefix on run selector options, and a top-right `MODEL: <extractor>` canvas watermark badge when an inference overlay is active.
- **Run inference from web (`POST /api/infer`, `GET /api/infer/{job_id}`):** Single-GPU locked background runner defaulting to **full video length** (`max_frames=null`, optional cap in UI) for `wilor` / `wilor_stablehand` / `stablehand`. Saves standard `runs/<ts>-web-.../predictions/...` layout and auto-selects the completed run in the viewer.
- `uv run pytest tests/test_viewer_predictions.py -q`: 4 passed; smoke-checked `/api/sequences?has_pred=true` (45/2973 HOI4D sequences covered) and `/api/infer`.

## 2026-12-22 - Viewer redo: chunked CLI infer, Reload workflow, Opus 5.5 review fixes
- **Removed in-server GPU inference (`/api/infer`)** which OOMed/hung on long EPIC/Ego4D videos; replaced with standalone chunked `uv run --project <repo> robot infer` (`src/robot/extractors/infer.py`, `src/robot/cli.py`): bounded-RAM windows (`--chunk-size 128`), `VideoReader.read`, atomic window swaps, incremental `metrics.json` with `status` (`running`/`done`/`failed`/`interrupted`), `updated_at`, and `frames_done`.
- **Rewrote viewer backend (`src/robot/viewer/app.py`):** Added `POST /api/reload` and `GET /api/viewer/config`, cached run/coverage scan (ignoring hidden `.tmp`/`.bak` dirs), per-window prediction cache + `summary_only` and `?start=&end=` chunked prediction/handmesh endpoints (`Cache-Control: no-cache`), per-key locks instead of one global lock, strict dataset/Range/bounds checks (`404`/`416`), and `HEAD /video/...`.
- **Rebuilt frontend (`index.html`, `style.css`, `app.js`, `render.js`, `terminal.js`):** Precision dark studio UI with topbar + mini **Reload** (`Shift+R`), collapsible sidebar & filter drawer, **Run in terminal** modal (`bash`/`fish`-safe `shellArg`, `nohup` background toggle, `--splits` fix for sweeps, all warnings shown), grouped layer pills, distinct GT (solid sky/orange) vs Model (dashed white/magenta with dark halo), offscreen-cached error sparkline & IMU plot, modal focus trap/guard, `frameFromTime` sync, and keyboard-accessible sequence list.
- **Opus 5.5 review fixes (all applied):** Removed invalid `save_frames=False` in `Clip.save`, bounded memory for 368k-frame Ego4D runs, fixed `no-cache` handmesh header, fixed `run_qualitative_sweep.py --splits`, fixed `Math.max(...valid)` sparkline crash, fixed `fish`/`bash` backslash quoting, per-key locking, and modal shortcut leaks.
- Verified: `14 passed` (`test_viewer_predictions.py`, `test_visor.py`, `test_datasets.py`), `node --check` OK, `shellArg` round-trips in both `bash` and `fish`, batch `--help` OK, and live smoke `20 runs, 45 HOI4D / 8 EPIC / 8 Ego4D seqs with pred`.

## 2026-12-22 - Viewer UI redesign (one screen, shared timeline)
- Frontend only; `app.py` and every API route are unchanged. Still no build step.
- **Layout:** one fixed screen: sequence list, video over timeline, inspector (Compare / Actions / Details). Interface is neutral grey, so saturated colour always means data. Light and dark, following the system or the toggle.
- **Timeline (`timeline.js`):** actions, key frames, hands, object, contact, masks, model coverage, per-frame error and IMU now share one axis and playhead. It zooms (wheel, `+` `-` `0`) and replaces the separate error sparkline, IMU card and colour legend.
- **Runs:** a table with the error (or jitter) per run instead of a dropdown of run ids. The chosen run is kept when moving between sequences.
- **Video:** wheel zoom and drag pan with overlays staying sharp; labels no longer overlap. When the browser cannot decode a clip (HEVC in EPIC), it shows server-decoded still frames instead of black.
- **Fixed:** `nullVISOR interpolated` text; arrow keys stop stepping after picking a run; split view leaving depth on.
- Modules: `state`, `data`, `stage`, `render`, `timeline`, `browser`, `inspector`, `terminal`, `app`. IBM Plex Sans/Mono (OFL) are self-hosted in `static/fonts/`.
- The previous UI was never committed; it is saved at `refs/backup/viewer-20261222` (`git checkout refs/backup/viewer-20261222 -- src/robot/viewer/static`).

## 2026-12-23 - 3D view in the viewer, and a storage format rule

- **3D view** (`3D` button or key `3`): orbit or walk around the hands, the CAD object and the filmed
  scene at real scale, for ground truth and the selected run. Reason: the video overlay hides depth
  error. Example, kettle `ZY20210800001-H1-C12-N27-S165-s01-T1` frame 60, `fp-plus-wilor`: the hand is
  only 16 mm too near and 3 mm sideways, but floats 34 mm from the predicted kettle while the true hand
  touches it.
- Data: HOI4D has everything. EPIC and Ego4D have no depth or camera pose, so only a run's hand mesh is 3D.
- New endpoints `/api/depth` (exact mm, gzip) and `/api/world` (up direction from the room scan: median
  3°, 95% within 16° of an object axis, 120 sequences). Predictions now include `T_cam_obj`; `T_*` arrays
  are rounded to 5 decimals instead of 3.
- Distances in the 3D view are surface to surface (touch < 5 mm). The timeline contact lane still uses
  the box proxy in `data/contact.py`, so the two can disagree.
- **Storage rule** (now in `AGENTS.md`): exact values lossless, look-at-only images lossy WebP. Viewer
  depth previews 195 to 17 KB, still frames 103 to 42 KB. `/api/frame` now ends in `.webp` and
  `/api/modality` has no extension.
- three.js 0.170.0 (MIT) is self-hosted in `static/vendor/`. 70 tests pass.

## 2026-12-23 - WiLoR + StableHand: why it lost to WiLoR, and four fixes
- **Checkpoint:** no newer StableHand release exists. The post-paper "enhanced" one (2026-09-07) is what we
  already run; it changed the camera/scene model (VGGT-Omega), not the hand estimator (still WiLoR).
- **Fixes** (`extractors/stablehand.py`, `extractors/wilor.py`): add MANO's average hand to `dit_arctic`
  fingers; feed wrists in the convention it was trained on; tilt-aware gravity (`gravity_down="ego"`, new
  default); pass WiLoR image features and a neutral depth cue instead of zeros.
- **`hoi4d_val` (`runs/20261223-015724-wilor-stablehand-hoi4d-val-fixed`):** MPJPE 70.5 to 59.3, PA 15.5 to
  13.7, RTE 65.8 to 55.0 mm. WiLoR alone: 47.9 / 8.9 / 54.2.
  **Worse:** penetration 2.17 to 4.14 mm (WiLoR 3.26). Contact F1 0.650 to 0.675 (WiLoR 0.733).
- **Rules in:** StableHand helps smoothness and wrist position. **Rules out:** using it to improve hand shape.
  Its released ARCTIC ground truth has a finger zero-pose mismatch that inflates WiLoR's error there
  (PA 14.5 vs 6.4 mm corrected), so its reported ARCTIC PA gain should not be taken at face value.
- Rejected on the way: gravity alone, higher input trust, colour-swapped input, mean-shifted input, `dit_hot3d`.
- Older `wilor_stablehand` runs and the FP + StableHand table use the old settings; rerun before comparing.
- Details: `docs/STABLEHAND_INPUTS.md`. 73 tests pass.

## 2026-12-23 - New mode: WiLoR's hand on StableHand's wrist
- `wilor_stablehand_wrist` (`hand_source="proposal"`): keeps WiLoR's orientation, fingers and shape, takes the
  wrist from StableHand, and uses StableHand's whole hand in frames WiLoR lost. Plain `wilor_stablehand` is unchanged.
- **`hoi4d_val` (`runs/20261223-022003-wilor-stablehand-wrist-hoi4d-val`):** MPJPE 53.6, PA 9.2, RTE 55.0 mm, jitter
  1.91, recall 100%. Better than `wilor_stablehand` (59.3 / 13.7 / 55.0) except jitter (1.15). WiLoR alone is
  still best on MPJPE (47.9), partly because it is not scored on the 5.6% of hands it loses.
- Now the `robot infer` and viewer default on HOI4D only. 74 tests pass.

## 2026-12-23 - Month 2 rerun with fixed StableHand; failure modes rechecked
- Reran every StableHand result in `MONTH2_REPORT.md` (HOI4D, perfect input, FoundationPose merge, EPIC, Ego4D) and
  added `wilor_stablehand_wrist`. New runs: `runs/20261223-*`.
- **Sweep script:** it dropped the new WiLoR inputs before StableHand, so a plain rerun would have been half-fixed. Now passes them.
- **Why penetration rose (2.17 to 4.14 mm):** wrist depth. Old wrists were 18 mm too near (hands floated), fixed ones
  are 29 mm too far. True hands put on those wrists give 1.45 and 4.08 mm.
- **True hands also penetrate:** 2.66 mm overall, 5.47 in contact, so F1's "55x in contact" is mostly the metric.
- **Failure modes:** F3 (depth) is the main one; F2 holds at half size; F4 holds, partly from our wrapper; F6 holds.
  F1 mostly falls for WiLoR. F5's drift is real, but missing camera poses are not shown to cause it.
- **Candidate, not implemented:** shift StableHand's track by its median gap to our WiLoR wrist. Wrist mode: penetration
  3.67 to 2.09 mm, MPJPE 50.7 to 48.4 mm on frames WiLoR saw (WiLoR 49.3), but Contact F1 0.714 to 0.695.

## 2026-12-23 - Option: anchor StableHand's wrist path to WiLoR
- `anchor_to_proposal=True` / `robot infer --anchor-wrist` shifts each StableHand track by its median offset to our WiLoR
  wrist. Off by default. Needs no ground truth and leaves jitter unchanged.
- **`hoi4d_val`, wrist mode** (`runs/20261223-025351-wilor-stablehand-wrist-anchored-hoi4d-val`): MPJPE 53.6 to 50.6,
  penetration 3.67 to 2.14 mm, but Contact F1 0.714 to 0.695. Plain mode: MPJPE 59.3 to 59.2, penetration 4.14 to 2.21, F1 0.675 to 0.659.
- **In the wild, wrist mode:** joints in mask 44.9 to 54.2% (EPIC), in box 62.2 to 66.3% (Ego4D). WiLoR still leads (60.6, 78.8).
- Rejected: shifting depth only (MPJPE 56.1 mm, EPIC 42.0%). So part of the EPIC/Ego4D drift is a constant offset.

## 2026-12-23 - Contact test: how much of WiLoR's wrist error can contact remove?
- `scripts/contact_wrist_test.py` moves WiLoR's hand using the true object and true contact labels (`hoi4d_val`, 45 clips).
- **Wrist error per clip, 54.2 mm:** knowing only "this hand touches" gives 51.6, knowing which parts touch gives 45.9.
  With `off_axis` (next entry), 49.2 becomes 46.1 and 38.3.
- **Rules in:** the Month 3 graph should predict contact per hand part. **Rules out:** one yes/no per hand (gain could be
  chance), and penalising overlap without contact labels (no gain).
- **Setup changed after the first pass:** touch tolerance went from 3 to 10 mm (WiLoR's hand-shape error), because one shift per
  clip got worse with 3 mm. "Parts" gives 45.2 / 43.9 / 45.9 mm in contact frames at 3 / 10 / 20 mm, so it barely matters.
- These are upper limits; predicted contact and objects will do worse. Details: `docs/MONTH2_REPORT.md` §7.

## 2026-12-23 - Option: correct WiLoR for hands away from the image centre
- `off_axis` / `robot infer --off-axis` turns each hand by its camera ray and corrects its depth. No ground truth. Off by default.
- **WiLoR:** MPJPE 47.9 to 44.0, wrist 54.2 to 49.2 mm, Contact F1 0.733 to 0.729, penetration 3.27 to 3.84 mm;
  EPIC in mask 60.6 to 64.2%, Ego4D in box 78.8 to 81.1% (`runs/20261223-04*-wilor-off-axis-*`).
- **Wrist mode** (anchoring turns on by itself): MPJPE 53.6 to 48.3, F1 0.714 to 0.722. Plain StableHand is unchanged:
  it was trained on uncorrected hands and gets worse with corrected ones.
- **Mixed with FoundationPose:** F1 0.542 to 0.617 for WiLoR, but 0.584 to 0.527 for wrist mode.
- **Why the orientation part alone hurt frames without contact:** two errors were cancelling. Those hands are 26 mm too near, and
  the wrong tilt pushed the wrist about 20 mm back. An early orientation-only contact run gave 36.6 mm; 38.3 replaces it.
- What is left is depth: 48 mm along the camera ray, 9 mm sideways (was 22). 77 tests pass. Details: `docs/WILOR_OFF_AXIS.md`.

## 2026-12-23 - Corrected WiLoR is now the default

- User decision: keep the off-centre correction. `WiLoRExtractor(off_axis=True)` is the default, so `robot infer` and
  `eval_baseline.py` with `wilor` use it. `--no-off-axis` gives the old behaviour.
- `wilor_stablehand` and `wilor_stablehand_wrist` keep it off unless asked: it lowers wrist mode's Contact F1 with FoundationPose.
- Checked: 77 tests pass; a 16-frame `robot infer` records `off_axis: true` for `wilor` and `false` for wrist mode.
