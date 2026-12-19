# Month 2 Baselines Audit: StableHand, EgoGrasp, WHOLE (and PiHand)

> Audited **2026-12-06** for `amdserver` (AMD RX 9060 XT 16 GB VRAM, ROCm 7.2.4, 64 GB RAM; Colab/Kaggle available for CUDA-only or >16 GB jobs).
> **Hardware update 2026-12-19:** amdserver now has an **NVIDIA RTX 5060 Ti 16 GB** (CUDA 13.0, sm_120) in place of the RX 9060 XT. Every "ROCm blocker" below (`pytorch3d`, `jax[cuda12]`, `nvdiffrast`, FoundationPose) is now a local CUDA build rather than a Colab/Kaggle job, as long as it fits in 16 GB. The VRAM limits still apply (WHOLE peaks at about 14 GB). The audit text is kept as written on 2026-12-06.
> Aligned with `egoformat-v1.1` ([DATA_FORMAT.md](DATA_FORMAT.md), [MODALITIES.md](MODALITIES.md)) and our project direction in [Reasoning.md](../user-work/Reasoning.md) (extending StableHand's quality-aware flow matching with object geometry and contact signals).

---

## 1. Executive Summary & Comparison Table

**Bottom line:** Only **StableHand** has both public code and pretrained checkpoints ready to run immediately on `amdserver` (ROCm). **EgoGrasp**'s official GitHub repo is an empty placeholder (no code, no weights). **WHOLE** has an unannounced public code repo (`JudyYe/egorecon`), **no pretrained checkpoints**, and a CUDA-only stack (`pytorch3d`, `jax[cuda12]`, `FoundationPose`). **PiHand** is a simulation RL control policy (relevant to Month 5–6, not Month 2 video pose estimation) and is also unreleased.

| Baseline | Paper / Venue | Code Status | Pretrained Checkpoints | Key Upstream Dependencies | ROCm / 16 GB Feasibility (`amdserver`) | `egoformat-v1.1` I/O Mapping |
|---|---|---|---|---|---|---|
| **StableHand** | [arXiv:2605.18553](https://arxiv.org/abs/2605.18553) (NeurIPS 2026) | **Public & active** ([huajian-zeng/stablehand](https://github.com/huajian-zeng/stablehand), pushed 2026-11-06) | **Released** ([HF: `huajian-zeng/stablehand`](https://huggingface.co/huajian-zeng/stablehand)) | WiLoR (or HaMeR), Depth-Anything-V3 (DA3); DROID-SLAM/gravity when GT `T_world_cam` is absent | **Ready now (local ROCm).** Pure PyTorch DiT + QN (70.7M params, ~230 ms/clip, <4 GB VRAM). Dedicated `stablehand` env already on `amdserver`. | **In:** `frames`, `K`, `T_world_cam` (GT on HOI4D; DA3/SLAM on EPIC/Ego4D), `imu` (`gravity_cam`). **Out:** `annotations.hands.{left,right}` (`mano_pose`, `mano_betas`, `mano_trans`, `joints_3d`). |
| **EgoGrasp** | [arXiv:2601.01050](https://arxiv.org/abs/2601.01050) | **Placeholder only** ([MINT-SJTU/EgoGrasp](https://github.com/MINT-SJTU/EgoGrasp): empty `README.md`, pushed 2026-02-07) | **Unreleased** (none on GitHub Releases or HF) | Stage 1: DA3, WiLoR, SAM2, SAM3D (multi-view), MEMFOF + PnP. Stages 2–3: Body Diffusion, HOI Diffusion, SMPL-X / 6-DoF test-time opt. | **Blocked (unreleased).** Stage 1 models (DA3, WiLoR, SAM2, MEMFOF) are mostly pure PyTorch and fit in 16 GB sequentially; SAM3D needs >16 GB + CUDA ops (bypassable on HOI4D via GT `clip.meshes`). | **In:** `frames` (+ optional `K`, `depth`, `seg`, `meshes` on HOI4D). **Out:** `T_world_cam`, `hands.{left,right}` (MANO), `objects[].T_cam_obj` (converted from world `SE(3)` via `T_world_cam⁻¹`). |
| **WHOLE** | [arXiv:2602.22209](https://arxiv.org/abs/2602.22209) (CVPR 2026) | **Public (unannounced)** ([JudyYe/egorecon](https://github.com/JudyYe/egorecon), pushed 2026-02-25; project page still says "Coming Soon") | **Unreleased** (0 releases, no HF weights; local ckpt path in `config/test.yaml`) | Metric SLAM (`T_world_cam` + gravity), 2D hand/obj masks (SAM), rough hand tracker (HaWoR), object templates, GPT-5 VLM (3 fps contact), FoundationPose submodule | **Blocked (no weights + CUDA-only).** 12.35M params, 14 GB peak VRAM, 59.3s/150-frame clip on RTX 6000 Blackwell, but hard-depends on `pytorch3d`, `jax[cuda12]`/`jaxls`, `FoundationPose` (`nvdiffrast`), `bps_torch`, plus private `jutils`/`move_utils`/`mayday`. | **In:** `frames`, `K`, `T_world_cam` (+ gravity), `seg`, `meshes`, rough `hands`, contact labels. **Out:** refined `hands.{left,right}` (MANO + joints), `objects[].T_cam_obj`, binary contact. |
| **PiHand** *(out of scope for M2)* | [arXiv:2610.31299](https://arxiv.org/abs/2610.31299) | **Placeholder only** ([nberndt/PiHand](https://github.com/nberndt/PiHand), pushed 2026-12-01) | **Unreleased** | Physics simulator (GRAB / DexYCB mocap tracking -> goal-conditioned VAE -> residual RL) | N/A for Month 2 — this is a **simulation control policy**, not a video pose estimator. Revisit in Month 5–6. | Consumes trajectories (not video); not an `egoformat-v1.1` video extractor. |

---

## 2. Detailed Audit: EgoGrasp (`arXiv:2601.01050`)

- **Authors & Links:** Hongming Fu, Wenjia Wang, Xiaozhen Qiao, Rolandos Alexandros Potamias, Taku Komura, Shuo Yang, Zheng Liu, Bo Zhao (SJTU / HKU / USTC / Imperial / HIT / BAAI).
  - Project page: <https://mint-sjtu.github.io/EgoGrasp.io>
  - Official GitHub: <https://github.com/MINT-SJTU/EgoGrasp>
- **Code & Checkpoint Availability (verified 2026-12-06):**
  - `MINT-SJTU/EgoGrasp` contains only a 1-line `README.md` (`# EgoGrasp`), size `0 KB`, last pushed `2026-02-07`.
  - No code or checkpoints exist under `MINT-SJTU` or first author `Frank-F2022` on GitHub or HuggingFace. (Note: `RoboXTechnologies/RoboX-EgoGrasp-v0.1` on HF is a small sample dataset, not EgoGrasp model weights.)
- **Architecture & Upstream Pipeline:**
  1. **Stage 1 — Egocentric Preprocessing (foundation models):**
     - **Depth-Anything-3 (DA3):** predicts camera intrinsics `K`, extrinsics `E_t`, and depth maps `D_t` (defines the world frame).
     - **WiLoR:** per-frame MANO hand poses `{\theta_l, \theta_r, \beta}`; metric scale factor computed as mean ratio between MANO depth (`z = f/s`) and DA3 depth.
     - **SAM2:** 2D masks for hands and target objects.
     - **SAM3D (multi-view):** reconstructs canonical open-vocabulary object mesh `M` and initial 6-DoF pose.
     - **MEMFOF + PnP:** optical-flow keypoint tracking on `M` + PnP to get preliminary object 6-DoF, followed by mask-IoU filtering to drop occluded/drifted frames.
  2. **Stage 2 — Body-Guided Diffusion:** Multimodal DiT (×4) + Vanilla DiT (×2) generating upper-body SMPL-X pose priors to constrain dual-hand world poses, followed by 50-step AdamW SMPL-X test-time optimization. Trained on AMASS, 100STYLE, GRAB, PA-HOI, HIMO (2× NVIDIA H20).
  3. **Stage 3 — HOI-Prior Diffusion & Test-Time 6-DoF Optimization:** Infills filtered object 6-DoF trajectories (200-step DDIM, sequences downsampled by 3×), then runs lightweight differentiable test-time optimization with four losses: `L_obj` (anchor), `L_contact` (zero relative velocity of grasping hand contact points in object frame), `L_penetration` (hand-to-object surface margin), and `L_temporal` (velocity/acceleration smoothness).
- **Evaluation & Dataset Overlap:** Evaluated on **H2O** and **HOI4D** (128-frame segments). Hand metrics: W-MPJPE, WA-MPJPE, PA-MPJPE (mm). Object/HOI metrics: RRE (°), RTE (mm) in world/local/wrist frames, wrist-frame Chamfer Distance (cm²), and **Penetration Depth (PD, mm)**.
- **ROCm / 16 GB Feasibility:**
  - Cannot run Stages 2–3 until code and checkpoints are released.
  - If released later: Stages 2–3 are pure PyTorch DiT + AdamW optimization (likely ROCm-compatible and <=16 GB VRAM). Among Stage 1 models, **DA3**, **WiLoR**, **SAM2**, and **MEMFOF** are pure PyTorch and run sequentially on RX 9060 XT (16 GB). **SAM3D** requires heavy VRAM and CUDA rasterization/3DGS ops (offload to Colab/Kaggle, or skip entirely on HOI4D by feeding GT `clip.meshes`, `K`, `depth`, `seg`).
- **`egoformat-v1.1` Mapping:**
  - Inputs: `clip.frames` (and on HOI4D, optionally bypass DA3/SAM2/SAM3D with `clip.K`, `clip.annotations.T_world_cam`, `clip.depth`, `clip.seg`, `clip.meshes`).
  - Outputs: `annotations.T_world_cam`, `annotations.hands.{left,right}` (MANO 48-D axis-angle `flat_hand_mean=True`, betas, trans, 21 OpenPose joints), and `annotations.objects[i].T_cam_obj = inv(T_world_cam) @ T_world_obj`.

---

## 3. Detailed Audit: WHOLE (`arXiv:2602.22209`)

- **Authors & Links:** Yufei (Judy) Ye, Jiaman Li, Ryan Rong, C. Karen Liu (Stanford University / Amazon FAR).
  - Project page: <https://judyye.github.io/whole-www> (Code button still disabled: *"Code (Coming Soon)"*)
  - Unannounced GitHub repo: <https://github.com/JudyYe/egorecon> (public, 3.0 MB, pushed `2026-02-25` — same day as arXiv v1).
- **Code & Checkpoint Availability (verified 2026-12-06):**
  - Full training, guidance, preprocessing, and evaluation code is present in `JudyYe/egorecon` (`egorecon/training/{trainer_hoi,test_hoi}.py`, `egorecon/manip/model/guidance_optimizer_hoi_jax.py`, `preprocess/vlm_query_hot3d.py`).
  - **No pretrained checkpoints are publicly released** (0 GitHub releases, no HuggingFace repos under `JudyYe`, `config/test.yaml` references local `${exp_dir}/weights/${ckpt_index}`).
  - Several submodules/imports are unbundled or internal: `git@github.com:JudyYe/{hot3d,FoundationPose,mayday}.git`, plus `jutils` and `move_utils`.
- **Architecture & Upstream Pipeline:**
  - **Core Diffusion Prior (`D_phi`):** 4-layer Transformer decoder (4 heads, 512 dim, **12.35M params**) operating on 120-frame windows in a gravity-aware local frame. Diffuses a 73-D per-frame state: 9-D object SE(3), 2-D bimanual contact binary, and 2×31-D hands (3 orient + 3 trans + 15 PCA pose + 10 shape). Conditioned on BPS object geometry + per-frame "Ambient Sensor" (`BPS_J(T_i[O])`) + noisy hand trajectory `H_bar`. Trained for 1M steps on HOT3D-CLIP (2,443 sequences).
  - **Test-Time Classifier Guidance:** Alternates DDPM/DDIM denoising with JAX-based nonlinear optimization (`jaxls` / `jaxlie`) minimizing:
    1. `g_reproj`: 2D hand joints + one-way Chamfer loss between reprojected object and 2D mask + binary contact.
    2. `g_inter`: hand–object contact distance + near-rigid transport of contact points (`||R_{t+1} R_t^T p_t - p_{t+1}||`) + static-object prior when not in contact.
    3. `g_temp`: temporal smoothness.
  - **Upstream Inputs Required:**
    - Gravity-aligned metric SLAM camera trajectory (`T_world_cam`).
    - Known 3D object template mesh (`clip.meshes`).
    - 2D hand & object segmentation masks (SAM / `clip.seg`).
    - Approximate world-space hand trajectory (HaWoR).
    - Binary contact labels at 3 fps via **GPT-5 VLM** with visual mask prompting (~18.6 s/image API latency; can be replaced by HOI4D derived `contact` or EPIC VISOR GT contact during local eval).
- **Hardware & ROCm Compatibility (`amdserver`):**
  - **Memory & Speed:** Peak **14 GB VRAM** (borderline on 16 GB RX 9060 XT); **59.34 s per 150-frame clip** on an RTX 6000 Blackwell (59.06 s in JAX guidance, 0.28 s in PyTorch diffusion).
  - **CUDA-Only Blockers on ROCm:**
    1. `pytorch3d` (`pytorch3d.ops`, `pytorch3d.structures.Meshes`, `Pt3dVisualizer`) — requires CUDA C++ extensions (`_C`); no official ROCm wheel.
    2. `jax[cuda12]==0.6.1` + `jaxls` + `jaxlie` — guidance optimizer is written in JAX (`guidance_optimizer_hoi_jax.py`). Official JAX CUDA wheels fail on ROCm; ROCm JAX on RDNA4 (Navi 44) is experimental, and CPU JAX would make the 59 s guidance step prohibitively slow.
    3. `FoundationPose` submodule (`nvdiffrast` CUDA rasterizer) — strictly NVIDIA CUDA.
    4. `bps_torch` — uses a CUDA Chamfer extension (CPU fallback exists but slow).
  - **Verdict:** Do **not** attempt to port WHOLE to ROCm or retrain 1M steps on HOT3D in Month 2. If checkpoints are released later (post-CVPR), run inference on **Colab/Kaggle (NVIDIA T4/L4)** via `robot export`. Meanwhile, reuse WHOLE's design insights (BPS / Ambient Sensor features and rigid-contact transport loss `L_inter`) in our Month 3–4 graph-diffusion model.
- **`egoformat-v1.1` Mapping (if checkpoints release):**
  - Inputs: `frames`, `K`, `T_world_cam`, `seg`, `meshes`, rough `hands` (from WiLoR/StableHand), `contact` (HOI4D/VISOR GT or VLM). Note: WHOLE uses **15-D MANO PCA** internally, requiring conversion to/from `egoformat-v1.1`'s 48-D axis-angle (`flat_hand_mean=True`).
  - Outputs: `annotations.hands.{left,right}`, `annotations.objects[i].T_cam_obj`, and `contact` binaries.

---

## 4. Recommended Month 2 Execution & Fallback Plan

Because EgoGrasp and WHOLE lack public pretrained checkpoints (and WHOLE is CUDA-only), Month 2 should not block on them. Instead, run a **3-tier baseline suite** on **HOI4D** (our 3D GT benchmark with 1,685 hand+object+mesh+depth+contact sequences) and a qualitative subset of **EPIC-KITCHENS** (VISOR contact GT) / **Ego4D** (FHO key frames):

### Tier 1 — Local ROCm (`amdserver`, immediate, pure PyTorch)
1. **WiLoR (Per-Frame Hand Floor):**
   - Run WiLoR per frame on HOI4D RGB, lift to world space with GT `K` and `T_world_cam` (plus GT or DA3 depth scaling).
   - Fits easily in <6 GB VRAM on RX 9060 XT. Gives the unsmoothed per-frame baseline (expected failure modes: severe jitter, missing/occluded frames, wrist depth drift).
2. **StableHand (`huajian-zeng/stablehand`, Hand-Only World-Space SOTA):**
   - Already supported by the local `stablehand` conda env (PyTorch 2.14.1+rocm7.2) and public HF weights (`huajian-zeng/stablehand`).
   - Evaluate on HOI4D using both **hand metrics** (W-MPJPE, WA-MPJPE, PA-MPJPE, acceleration error) **and HOI physical plausibility metrics** against GT object meshes (`clip.meshes` + `T_cam_obj`): **Penetration Depth (PD)**, **Contact F1 / distance error**, and **relative hand–object sliding during grasp**.
   - **Why this is high-signal for [Reasoning.md](../user-work/Reasoning.md):** Directly proves the exact failure modes of hand-only quality-aware flow matching (e.g., fingers passing through rigid CAD meshes or drifting off handles during occlusion) that Month 3–4 object-conditioned graph diffusion will fix.

### Tier 2 — Colab / Kaggle NVIDIA GPU via `robot export` (Object 6-DoF + Decoupled HOI Baseline)
3. **FoundationPose + StableHand (`FP + StableHand`, decoupled HOI baseline):**
   - **Why:** Reproduces the exact decoupled baseline (`FP + HaWoR`) that WHOLE benchmarks against, using our real HOI4D GT CAD meshes (`clip.meshes`), aligned depth (`clip.depth`), and masks (`clip.seg`).
   - **Why Colab/Kaggle:** FoundationPose requires `nvdiffrast` + PyTorch3D (NVIDIA CUDA-only) and runs cleanly on a free T4 (16 GB) or L4 (24 GB).
   - **Workflow:**
     ```bash
     # On amdserver: export a stratified HOI4D eval subset (e.g. 50–100 rigid sequences)
     robot export --dataset hoi4d --require has_hand_pose \
         --modalities rgb depth seg mesh --clip-len 128 --fps 15 \
         --out exports/m2_hoi4d_eval
     ```
     Upload `exports/m2_hoi4d_eval` to Colab/Kaggle -> run `NVlabs/FoundationPose` (`register` + `track_one`) -> save predicted `T_cam_obj` back into `annotations.npz` -> evaluate jointly with StableHand's predicted hands on `amdserver` (RRE, RTE, ADD/ADD-S, PD, contact consistency, out-of-view/occlusion drift).
   - *(Optional ROCm-only alternative if avoiding Colab)*: **MegaPose** (uses Panda3D CPU rendering, no `nvdiffrast`) or an **EgoGrasp Stage-1 style tracker** (SAM2 + RAFT/MEMFOF + OpenCV PnP on `clip.meshes`), though FoundationPose on Colab/Kaggle is stronger and faster.

### Tier 3 — Watchlist & Month 3–4 Reuse
- **Watchlist:** Check `MINT-SJTU/EgoGrasp` and `JudyYe/egorecon` (or `judyye.github.io/whole-www`) periodically; if checkpoints drop, run inference on the same `exports/m2_hoi4d_eval` split (Colab/Kaggle for WHOLE; `amdserver` or Colab for EgoGrasp).
- **Reusable Ideas for Month 3–4:**
  - From **StableHand**: 4-channel per-component quality network (`q_W^L, q_F^L, q_W^R, q_F^R`) + quality-aware flow matching schedule.
  - From **WHOLE**: Gravity-aware canonical frame, BPS + Ambient Sensor (`BPS_J(T_i[O])`) hand–object proximity features, and rigid-contact transport loss `L_inter`.
  - From **EgoGrasp**: Mask-IoU filtering of unreliable object poses + `L_contact` / `L_penetration` test-time or training losses.
