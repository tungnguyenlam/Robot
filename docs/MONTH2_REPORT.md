# Month 2 Deliverable: Baseline Reproduction & Bottleneck Profiling Report

> **Date:** 2026-12-06 · **Host:** `amdserver` (AMD RX 9060 XT 16 GB, ROCm 7.2.4) + Colab L4 (for CUDA-only FoundationPose)  
> **Hardware update 2026-12-19:** the RX 9060 XT has been replaced by an NVIDIA RTX 5060 Ti 16 GB (CUDA 13.0). The numbers below were measured on the old ROCm setup, and the Colab-only steps (FoundationPose) can now run locally. See [EXPERIMENTS.md](EXPERIMENTS.md).  
> **Roadmap reference:** [user-work/TOPIC_PLAN.md](../user-work/TOPIC_PLAN.md) · [user-work/Reasoning.md](../user-work/Reasoning.md)  
> **Companion docs:** [MONTH2_BASELINES.md](MONTH2_BASELINES.md) · [FOUNDATIONPOSE_CLOUD.md](FOUNDATIONPOSE_CLOUD.md) · [MODALITIES.md](MODALITIES.md)

---

## 1. Executive Summary

Month 2 set out to reproduce the three core baselines (**StableHand**, **EgoGrasp**, **WHOLE**) on our local egocentric datasets (**HOI4D**, **EPIC-KITCHENS-100**, **Ego4D**) and profile the exact failure modes that Month 3–4's object-informed graph + flow-matching model must solve.

### Headline findings
1. **Baseline availability ([MONTH2_BASELINES.md](MONTH2_BASELINES.md)):**
   - **StableHand** (`huajian-zeng/stablehand`, NeurIPS 2026): fully public code + weights (`dit_arctic`, `dit_hot3d`, `qn`), running locally on `amdserver` ROCm via [stablehand.py](../src/robot/extractors/stablehand.py).
   - **EgoGrasp** (`arXiv:2601.01050`): blocked — official repo `MINT-SJTU/EgoGrasp` is still an empty placeholder (no code/weights).
   - **WHOLE** (`arXiv:2602.22209`, CVPR 2026): blocked — code exists at `JudyYe/egorecon`, but no pretrained checkpoints are released and it hard-depends on CUDA-only ops (`jax[cuda12]`, `pytorch3d`, `nvdiffrast`/FoundationPose).
   - **Adopted Month 2 roster:** Local raw-RGB **WiLoR** (per-frame hand floor) + **WiLoR → StableHand** (world-space hand-only flow matching) on `amdserver`, plus **FoundationPose + StableHand** on a Colab L4 (30 rigid `hoi4d_val` sequences complete; see §3.3).

2. **Core empirical bottleneck (directly validating [Reasoning.md](../user-work/Reasoning.md)):**
   - On the full 45-sequence **HOI4D val** benchmark (`64 frames × 15 fps`), **WiLoR** achieves strong per-frame local pose (**8.91 mm PA-MPJPE**) and **0.733 Contact F1**, but suffers from **3.53 m/s² jitter**, **94.4% recall** (occlusion/border drops), and **7.31 mm occluded / 6.00 mm contact penetration**.
   - Chaining into **StableHand** (`dit_arctic`, oracle camera, zero-shot without object/visual conditioning) recovers **100.0% recall**, cuts jitter by **67%** (`3.53 → 1.15 m/s²`), and trims penetration by **33%** (`3.26 → 2.17 mm`), **but degrades absolute MPJPE by +22.6 mm (`47.85 → 70.48 mm`) and drops Contact F1 (`0.733 → 0.650`)** because its hand-only flow prior is unanchored to object geometry.
   - Even with **oracle GT hand proposals + oracle camera** (`hoi4d_smoke`), StableHand still exhibits **30× higher penetration during contact** (`3.14 mm` contact vs `0.10 mm` non-contact) and **0.797 Contact F1**.

3. **In-the-wild deployment bottleneck (EPIC-KITCHENS VISOR & Ego4D FHO):**
   - Without camera extrinsics (`camera_mode=identity`), StableHand still slashes jitter by **76–80%** (`21.2 → 5.1 m/s²` EPIC, `47.4 → 9.5 m/s²` Ego4D) and lifts recall to **100%**, but head motion drags predicted hands off the image plane by `65–258 px` (joints-in-mask `60.7% → 41.6%` EPIC; joints-in-box `78.8% → 58.7%` Ego4D). Reliable camera trajectories (SLAM/VGGT) are mandatory outside calibrated datasets.

---

## 2. Evaluation Benchmark & Tooling Built

- **Deterministic splits:** [configs/data/month2_eval_splits.json](../configs/data/month2_eval_splits.json) + [configs/experiment/month2_eval.yaml](../configs/experiment/month2_eval.yaml)
  - `hoi4d_val` (**45 sequences**, quantitative): 5 per category across all 9 HOI4D categories with 3D MANO + 6-DoF object + CAD mesh + depth + seg GT — 30 rigid (`ToyCar`, `Mug`, `Bottle`, `Bowl`, `Kettle`, `Knife`) + 15 articulated (`Laptop`, `TrashCan`, `Chair` [2-hand]).
  - `hoi4d_smoke` (**6 sequences**, quantitative): 3 rigid + 3 articulated subset for rapid iteration.
  - `epic_qual` (**8 sequences**, qualitative): EPIC-KITCHENS VISOR sequences across `P01`–`P05` (51 manual / 739 total VISOR hand masks).
  - `ego4d_qual` (**8 sequences**, qualitative): Ego4D FHO `val` sequences across 8 scenarios (299 GT FHO hand boxes).
- **Evaluation & profiling suite:** [src/robot/eval/](../src/robot/eval/) (`metrics.py`, `profiler.py`, `runner.py`) + [scripts/eval_baseline.py](../scripts/eval_baseline.py) + [scripts/run_qualitative_sweep.py](../scripts/run_qualitative_sweep.py).
- **Extractors:** [wilor.py](../src/robot/extractors/wilor.py) (`wilor`, isolated `wilor` env, centroid-aware pinhole `K` projection), [stablehand.py](../src/robot/extractors/stablehand.py) (`stablehand` & `wilor_stablehand`, isolated `stablehand` env).
- **Interactive viewer:** [src/robot/viewer/](../src/robot/viewer/) extended with `/api/runs`, `/api/prediction/...` (+ MANO mesh), prediction run selector, dashed pred hand/object overlays, GT→Pred error vectors, timeline coverage bar, and live frame MPJPE/RTE readout.
- **FoundationPose cloud pipeline:** [export_month2_split.py](../scripts/export_month2_split.py), [run_foundationpose_remote.py](../scripts/run_foundationpose_remote.py), [merge_predictions.py](../scripts/merge_predictions.py), [FOUNDATIONPOSE_CLOUD.md](FOUNDATIONPOSE_CLOUD.md).
- **Test coverage:** `pytest -q` passes **63 tests** across data loaders, geometry, meshes, VISOR, extractors, eval metrics, viewer predictions, and export/merge.

---

## 3. Quantitative Results on HOI4D (`hoi4d_val`, 45 seqs × 64 frames @ 15 fps)

### 3.1 Overall comparison

> **2026-12-23:** the `wilor_stablehand` and `stablehand` numbers in this report predate four input and decoding fixes.
> After them `wilor_stablehand` scores MPJPE 59.28, PA 13.66, RTE 54.96 mm, contact F1 0.675 on `hoi4d_val`.
> WiLoR alone is still ahead on MPJPE and PA. Causes and evidence: [STABLEHAND_INPUTS.md](STABLEHAND_INPUTS.md).

| Metric | `wilor` (raw RGB) | `wilor_stablehand` (ARCTIC DiT, oracle cam) | Delta | `stablehand` (oracle GT proposals, `hoi4d_smoke` ref) |
|---|---:|---:|---:|---:|
| **MPJPE / W-MPJPE (mm) ↓** | **47.85** | 70.48 | +22.63 | 44.60 |
| **PA-MPJPE (mm) ↓** | **8.91** | 15.50 | +6.59 | 15.10 |
| **WA-MPJPE (mm) ↓** | **23.92** | 38.87 | +14.95 | 35.53 |
| **Root Trans. Error — RTE (mm) ↓** | **54.16** | 65.84 | +11.68 | 22.94 |
| **Hand Recall (%) ↑** | 94.4 | **100.0** | +5.6 | 100.0 |
| **Penetration Depth (mm) ↓** | 3.26 | **2.17** | -1.09 (-33%) | 1.10 |
| **Penetrating Vertex Frac (%) ↓** | 2.01 | **1.39** | -0.62 | 0.51 |
| **Contact Distance Err (mm) ↓** | **19.00** | 22.48 | +3.48 | 17.61 |
| **Contact F1 ↑** | **0.733** | 0.650 | -0.083 | 0.797 |
| **Velocity Error (m/s) ↓** | 0.196 | **0.176** | -10% | 0.150 |
| **Acceleration Error (m/s²) ↓** | 4.352 | **2.853** | -34% | 2.720 |
| **Pred Jitter (m/s²) ↓** | 3.527 | **1.147** | -67% | 1.282 |

Source reports:
- `wilor`: [runs/20261206-172142-wilor-hoi4d-val/report.md](../runs/20261206-172142-wilor-hoi4d-val/report.md)
- `wilor_stablehand`: [runs/20261206-172514-wilor-stablehand-hoi4d-val/report.md](../runs/20261206-172514-wilor-stablehand-hoi4d-val/report.md)
- `stablehand` (oracle proposals, `hoi4d_smoke`): [runs/20261206-164536-stablehand-hoi4d-smoke-oracle/report.md](../runs/20261206-164536-stablehand-hoi4d-smoke-oracle/report.md)

### 3.2 Stratified bottleneck breakdown (`hoi4d_val`)

| Slice | `wilor` MPJPE (mm) | `wilor_stablehand` MPJPE (mm) | `wilor` Pen (mm) | `wilor_stablehand` Pen (mm) | `wilor` Jitter (m/s²) | `wilor_stablehand` Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|
| **Visible** (`n=1797/1839`) | 47.74 | 68.45 | 3.20 | 2.52 | 3.43 | 1.28 |
| **Occluded** (`n=54`) | 42.34 | 62.26 | **7.31** | **5.78** | 2.99 | 1.05 |
| **Out of frame** (`n=2/41`) | 62.21 | **114.94** | 0.00 | 0.00 | — | 1.31 |
| **Contact phase** (`n=1011/1013`) | 49.39 | 65.40 | **6.00** | **4.34** | 3.38 | 1.28 |
| **Non-contact** (`n=842/921`) | 45.46 | 73.51 | 0.11 | 0.60 | 3.46 | 1.27 |
| **High cam motion** (`n=109/156`) | 52.49 | 67.17 | 2.72 | 2.26 | **5.34** | **2.69** |
| **Rigid (30 seqs)** | 45.37 | 68.77 | 2.27 | 1.53 | 3.32 | 1.11 |
| **Articulated (15 seqs)** | 53.57 | 74.43 | **5.54** | **3.65** | 4.00 | 1.24 |

### 3.3 Rigid 30-sequence subset (baseline reference for FoundationPose merge)

The first 30 sequences of `hoi4d_val` are all rigid categories (`ToyCar`, `Mug`, `Bottle`, `Bowl`, `Kettle`, `Knife`), exported to `/hdd/Robot/exports/m2_hoi4d_val_rigid` (and uploaded as `mainguyenngoc/hoi4d-m2-val-rigid-64f` on Kaggle). FoundationPose was run on a Colab L4 (30/30 sequences, 1920/1920 frames tracked, 568 s total; `runs/20261214-132435-foundationpose-hoi4d-val-rigid`) and merged with the cached WiLoR / StableHand hand predictions (`runs/20261214-132435-fp-plus-{wilor,wilor-stablehand}-hoi4d-val-rigid`):

| Baseline (30 rigid `hoi4d_val` seqs, 64f) | MPJPE (mm) | PA-MPJPE (mm) | Hand RTE (mm) | Obj RRE (°) | Obj RTE (mm) | Obj ADD-S (mm) | Pen (mm) | Contact F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wilor` (GT object) | 45.37 | 8.54 | 51.99 | — | — | — | 2.27 | 0.727 |
| `wilor_stablehand` (GT object) | 68.77 | 15.49 | 64.59 | — | — | — | 1.53 | 0.651 |
| `foundationpose` (standalone) | — | — | — | 67.60 | 41.46 | 20.25 | — | — |
| `fp + wilor` | 45.37 | 8.54 | 51.99 | 67.60 | 41.46 | 20.25 | 1.73 | 0.542 |
| `fp + stablehand` | 68.77 | 15.49 | 64.59 | 67.60 | 41.46 | 20.25 | 1.09 | 0.497 |

Object RRE is dominated by symmetric categories and should not be read on its own. Per-category FP medians (RRE / ADD-S, n=5 each): Kettle **7.3° / 14.0 mm** (only clearly asymmetric class), Knife 85.6° / 6.9 mm (180° flip), Bowl 62.4° / 15.3 mm and Bottle 97.2° / 21.8 mm (rotationally symmetric), Mug 120.0° / 11.5 mm (handle ambiguity), ToyCar 98.4° / 21.2 mm (genuine failures on an asymmetric object). Overall median ADD-S 14.9 mm, ADD 47.8 mm. Swapping GT objects for FP objects leaves hand metrics unchanged but drops Contact F1 by ~0.15–0.19 (0.727→0.542 WiLoR, 0.651→0.497 StableHand) and lowers penetration (2.27→1.73, 1.53→1.09 mm), consistent with ~4 cm object translation error pushing hands and objects apart.

---

## 4. In-the-Wild Qualitative Results (`epic_qual` & `ego4d_qual`)

| Dataset (8 seqs × 64f) | Model | Detected ≥1 hand | Proxy Recall (VISOR / FHO) | 2D Alignment (In-mask / In-box) | Temporal Jitter (m/s²) |
|---|---|---:|---:|---:|---:|
| **EPIC-KITCHENS VISOR** | `wilor` | 96.1% | 86.5% | **60.7%** *(~69% excl. gloves)* | 21.22 |
| **EPIC-KITCHENS VISOR** | `wilor_stablehand` (`id cam`) | **100.0%** | **100.0%** | 41.6% *(~48% excl. gloves)* | **5.12** (-76%) |
| **Ego4D FHO** | `wilor` | 98.2% | 87.6% | **78.8%** (96.6 px center err) | 47.38 |
| **Ego4D FHO** | `wilor_stablehand` (`id cam`) | **100.0%** | **100.0%** | 58.7% (147.4 px center err) | **9.54** (-80%) |

Source reports & visual contact sheets:
- EPIC VISOR: [wilor report](../runs/20261206-183116-wilor-epic-qual/report.md) · [wilor_stablehand report](../runs/20261206-183116-wilor-stablehand-epic-qual/report.md) · [epic_qual_comparison.png](../runs/20261206-183116-wilor-stablehand-epic-qual/epic_qual_comparison.png)
- Ego4D FHO: [wilor report](../runs/20261206-183305-wilor-ego4d-qual/report.md) · [wilor_stablehand report](../runs/20261206-183305-wilor-stablehand-ego4d-qual/report.md) · [ego4d_qual_comparison.png](../runs/20261206-183305-wilor-stablehand-ego4d-qual/ego4d_qual_comparison.png)
- HOI4D Val visual: [compare_wilor_vs_stablehand.png](../runs/20261206-172514-wilor-stablehand-hoi4d-val/compare_wilor_vs_stablehand.png)

---

## 5. Cataloged Failure Modes → Month 3–4 Design Requirements

| # | Observed Failure Mode | Quantitative / Visual Evidence | Month 3–4 Graph-Guided Solution |
|---|---|---|---|
| **F1** | **Contact-phase & occluded penetration** | Penetration jumps **55×** in contact for WiLoR (`0.11 → 6.00 mm`) and spikes to **7.31 mm** (`wilor`) / **5.78 mm** (`wilor_stablehand`) under occlusion; articulated objects (`TrashCan`, `Chair`) are 2.4× worse than rigid objects. | Represent object surface points / keypoints as graph nodes with signed-distance proximity edges (`Month 3`) and add differentiable hand–object penetration & contact consistency losses (`Month 4`). |
| **F2** | **Object-unaware prior drift** | StableHand smooths trajectories (`-67%` jitter) but pulls hands away from actual grasp geometry (`MPJPE +22.6 mm`, `Contact F1 -0.083`, `Bowl f=40`: WiLoR `19 mm` → SH `79 mm`). | Condition flow-matching velocity field on **object-relative hand–object graph embeddings** (and quality-aware object contact signals) instead of hand-only motion priors. |
| **F3** | **Monocular depth ambiguity** | On `Chair` (`f=63`), 2D hand projections sit accurately over the RGB hands, yet 3D depth error reaches `100–168 mm` (`RTE = 54–66 mm` overall). | Anchor hand root depth via spatial proximity + contact edges to world-grounded object pose nodes (inspired by WHOLE's Ambient Sensor / BPS features). |
| **F4** | **Bimanual ghost-hand & out-of-frame hallucination** | StableHand's bimanual ARCTIC prior hallucinates a phantom left hand on single-hand clips (`TrashCan f=25`) and drifts `114.9 mm` on `out_of_frame` frames. | Explicitly encode per-hand existence/visibility confidence in graph node states and gate cross-hand edges so single-hand interactions don't hallucinate an inactive hand. |
| **F5** | **Camera-motion & handedness errors in the wild** | Without SLAM extrinsics (`camera_mode=identity`), head rotation drives `65–258 px` lag on EPIC/Ego4D; wide-angle viewpoints trigger L/R detector swaps (`Ego4D Carpenter`). | Enforce world-frame canonicalization with estimated camera trajectories (VGGT/SLAM) + temporal handedness-consistency edges in the spatio-temporal graph. |
| **F6** | **Dataset/eval caveats to control for** | HOI4D `Knife` has a ~30 px GT `T_cam_obj` offset on some clips; EPIC VISOR separates `"glove"` from `"hand"` (`P02_02`). | Report rigid vs. articulated & per-category slices (already in `profiler.py`), and merge VISOR glove masks when scoring gloved sequences. |

---

## 6. FoundationPose Close-Out (done 2026-12-14)

The Kaggle job never left the queue, so the run moved to a Colab L4 (`colab --auth adc`, session `fp-hoi4d`, since stopped) using `/tmp/opencode/fp_colab_setup.py` (FoundationPose build + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). The 3-sequence smoke run passed first (64/64 valid each, ~20 s/seq), then the full 30-sequence export (md5 `cfabf490…`) ran in 568 s. Reproduce the local half with:

```bash
PY=/home/nguyenlt/miniforge3/envs/egograph/bin/python
FP=runs/20261214-132435-foundationpose-hoi4d-val-rigid/predictions
$PY scripts/merge_predictions.py --intersection-only \
  --hands runs/20261206-172514-wilor-stablehand-hoi4d-val/predictions \
  --objects $FP --out runs/20261214-132435-fp-plus-wilor-stablehand-hoi4d-val-rigid/predictions
$PY scripts/eval_baseline.py --use-cache runs/20261214-132435-fp-plus-wilor-stablehand-hoi4d-val-rigid/predictions \
  --split hoi4d_val --max-sequences 30 --max-frames 64 --no-frames --no-save \
  --run-dir runs/20261214-132435-fp-plus-wilor-stablehand-hoi4d-val-rigid
```

Open follow-ups: (1) the evaluator's RRE is not symmetry-aware, so report ADD-S, or add symmetry-aware RRE for Bottle/Bowl/Mug/Knife; (2) ToyCar rotation failures (median 98°) are worth a visual check in the viewer.
