# Month 2 Deliverable: Baseline Reproduction & Bottleneck Profiling Report

> **Date:** 2026-12-06 · **Host:** `amdserver` (AMD RX 9060 XT 16 GB, ROCm 7.2.4) + Colab L4 (for CUDA-only FoundationPose)  
> **Hardware update 2026-12-19:** the RX 9060 XT has been replaced by an NVIDIA RTX 5060 Ti 16 GB (CUDA 13.0). The numbers below were measured on the old ROCm setup, and the Colab-only steps (FoundationPose) can now run locally. See [EXPERIMENTS.md](EXPERIMENTS.md).  
> **Roadmap reference:** [user-work/TOPIC_PLAN.md](../user-work/TOPIC_PLAN.md) · [user-work/Reasoning.md](../user-work/Reasoning.md)  
> **Companion docs:** [MONTH2_BASELINES.md](MONTH2_BASELINES.md) · [FOUNDATIONPOSE_CLOUD.md](FOUNDATIONPOSE_CLOUD.md) · [MODALITIES.md](MODALITIES.md)

---

> **Rerun 2026-12-23:** every StableHand number below was redone after fixing its inputs and finger decoding
> ([STABLEHAND_INPUTS.md](STABLEHAND_INPUTS.md)), and `wilor_stablehand_wrist` (WiLoR's hand on StableHand's wrist)
> was added. WiLoR and FoundationPose numbers are unchanged. F1, F2 and F5 changed; see §5.
>
> **Same day, second pass:** WiLoR has a correctable error for hands away from the image centre. Results with the
> `off_axis` option are in §3.1b; every other table is without it. §7 tests how much contact can fix.

## 1. Executive Summary

Month 2 set out to reproduce the three core baselines (**StableHand**, **EgoGrasp**, **WHOLE**) on our local egocentric datasets (**HOI4D**, **EPIC-KITCHENS-100**, **Ego4D**) and profile the exact failure modes that Month 3–4's object-informed graph + flow-matching model must solve.

### Headline findings
1. **Baseline availability ([MONTH2_BASELINES.md](MONTH2_BASELINES.md)):**
   - **StableHand** (`huajian-zeng/stablehand`, NeurIPS 2026): fully public code + weights (`dit_arctic`, `dit_hot3d`, `qn`), running locally on `amdserver` ROCm via [stablehand.py](../src/robot/extractors/stablehand.py).
   - **EgoGrasp** (`arXiv:2601.01050`): blocked — official repo `MINT-SJTU/EgoGrasp` is still an empty placeholder (no code/weights).
   - **WHOLE** (`arXiv:2602.22209`, CVPR 2026): blocked — code exists at `JudyYe/egorecon`, but no pretrained checkpoints are released and it hard-depends on CUDA-only ops (`jax[cuda12]`, `pytorch3d`, `nvdiffrast`/FoundationPose).
   - **Adopted Month 2 roster:** Local raw-RGB **WiLoR** (per-frame hand floor) + **WiLoR → StableHand** (world-space hand-only flow matching) on `amdserver`, plus **FoundationPose + StableHand** on a Colab L4 (30 rigid `hoi4d_val` sequences complete; see §3.3).

2. **The main bottleneck is where the hand is, not its shape (HOI4D val, 45 sequences):**
   - **WiLoR** gets hand shape right (**8.9 mm PA-MPJPE**), but its wrist is **54 mm** off, mostly in depth: about 48 mm along the camera ray against 21 mm sideways. It also has 3.5 m/s² jitter and misses 5.6% of hands.
   - Moving WiLoR's hand to the true wrist raises Contact F1 from **0.73 to 0.87**. Hand shape matters far less: StableHand's less accurate hand scores 0.86 there.
   - **StableHand** cuts jitter by 67% and fills every missed frame, but does not fix wrist depth (55 mm), and has worse MPJPE (59.3 vs 47.9 mm) and Contact F1 (0.675 vs 0.733). `wilor_stablehand_wrist` sits between them (53.6 mm, 0.714).
   - **Penetration must be read against the ground truth**, whose hands also overlap the object models (2.7 mm overall, 5.5 mm in contact). WiLoR's 6.0 mm in contact is close to that.

3. **In the wild (EPIC-KITCHENS VISOR and Ego4D FHO, no camera poses):**
   - StableHand cuts jitter by 77-82% and reaches 100% recall, but its hands drift off the image: joints in the hand mask fall from 60.6% to 43.6% (EPIC), joints in the hand box from 78.8% to 60.4% (Ego4D).
   - We used to blame missing camera poses. HOI4D does not support that: removing its true camera path there changed almost nothing (§5, F5).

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

| Metric | `wilor` | `wilor_stablehand` | `wilor_stablehand_wrist` | True hands (reference) | `stablehand`, perfect input (`hoi4d_smoke`, 6 seqs) |
|---|---:|---:|---:|---:|---:|
| **MPJPE / W-MPJPE (mm) ↓** | **47.85** | 59.28 | 53.61 | 0 | 50.01 |
| **PA-MPJPE (mm) ↓** | **8.91** | 13.66 | 9.20 | 0 | 20.24 |
| **WA-MPJPE (mm) ↓** | **23.92** | 32.68 | 26.26 | 0 | 34.11 |
| **Wrist error, RTE (mm) ↓** | **54.16** | 54.96 | 54.96 | 0 | 21.21 |
| **Hand recall (%) ↑** | 94.4 | **100.0** | **100.0** | 100 | 100.0 |
| **Penetration depth (mm), closer to true is better** | **3.26** | 4.14 | 3.67 | 2.66 | 0.87 |
| **Penetrating vertices (%)** | **2.01** | 3.09 | 2.76 | 1.79 | 0.89 |
| **Contact distance error (mm) ↓** | **19.00** | 22.80 | 21.21 | 0 | 21.91 |
| **Contact F1 ↑** | **0.733** | 0.675 | 0.714 | 1 | 0.728 |
| **Velocity error (m/s) ↓** | 0.196 | **0.169** | 0.178 | 0 | 0.151 |
| **Acceleration error (m/s²) ↓** | 4.35 | **2.85** | 3.59 | 0 | 2.68 |
| **Jitter (m/s²)** | 3.53 | **1.15** | 1.91 | 2.49 | 1.24 |

StableHand's jitter is below that of the true hands, so it also smooths away some real motion.

**Perfect input got worse with the fixes** (MPJPE 44.6 to 50.0, PA 15.1 to 20.2 mm). On all 45 sequences, turning off the
finger correction brings PA back from 19.5 to 14.2 mm but lowers Contact F1 from 0.78 to 0.65. The likely reason is that
near-perfect fingers are passed straight through, so the average hand pose is added twice. WiLoR input does not have this
problem (the correction improves its PA from 16.9 to 13.7 mm). Treat this column as a diagnostic, not an upper bound.

Source reports: [`wilor`](../runs/20261206-172142-wilor-hoi4d-val/report.md) ·
[`wilor_stablehand`](../runs/20261223-015724-wilor-stablehand-hoi4d-val-fixed/report.md) ·
[`wilor_stablehand_wrist`](../runs/20261223-022003-wilor-stablehand-wrist-hoi4d-val/report.md) ·
[`stablehand`](../runs/20261223-023543-stablehand-hoi4d-smoke-oracle-fixed/report.md)

### 3.1b With WiLoR's off-centre error corrected (`off_axis`, now the default for `wilor`)

WiLoR predicts each hand as if it were at the image centre. Correcting orientation and depth for that needs no ground
truth ([WILOR_OFF_AXIS.md](WILOR_OFF_AXIS.md)). Plain `wilor_stablehand` is unchanged, because it must be fed uncorrected hands.

| | MPJPE | Wrist | Penetration | Contact F1 | Jitter | EPIC in mask | Ego4D in box | F1 with FoundationPose |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wilor` | 47.9 | 54.2 | 3.27 | **0.733** | 3.52 | 60.6% | 78.8% | 0.542 |
| `wilor`, `off_axis` | **44.0** | **49.2** | 3.84 | 0.729 | 3.61 | **64.2%** | **81.1%** | **0.617** |
| `wilor_stablehand_wrist` | 53.6 | 55.0 | 3.67 | 0.714 | **1.91** | 44.9% | 62.2% | 0.584 |
| `wilor_stablehand_wrist`, `off_axis` (anchored) | 48.3 | 50.7 | 2.53 | 0.722 | 2.05 | 54.9% | 67.8% | 0.527 |

WiLoR's sideways wrist error falls from 22 to 9 mm. Its depth error stays at 48 mm, so F3 is now nearly the whole problem.

Reports: [`wilor`](../runs/20261223-041250-wilor-off-axis-hoi4d-val/report.md) ·
[wrist mode](../runs/20261223-041718-wilor-stablehand-wrist-off-axis-hoi4d-val/report.md) ·
FoundationPose [`wilor`](../runs/20261223-044654-fp-plus-wilor-off-axis-hoi4d-val-rigid/report.md),
[wrist mode](../runs/20261223-044654-fp-plus-wilor-stablehand-wrist-off-axis-hoi4d-val-rigid/report.md) ·
EPIC [`wilor`](../runs/20261223-043715-wilor-off-axis-epic-qual/report.md),
[wrist mode](../runs/20261223-043715-wilor-stablehand-wrist-off-axis-epic-qual/report.md) ·
Ego4D [`wilor`](../runs/20261223-043903-wilor-off-axis-ego4d-qual/report.md),
[wrist mode](../runs/20261223-043903-wilor-stablehand-wrist-off-axis-ego4d-qual/report.md).

### 3.2 Breakdown by situation (`hoi4d_val`)

W = `wilor`, SH = `wilor_stablehand`, SHW = `wilor_stablehand_wrist`. `n` is frames for W / the others.

| Slice | MPJPE W | MPJPE SH | MPJPE SHW | Pen W | Pen SH | Pen SHW | **Pen true** | Jitter W | Jitter SH | Jitter SHW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Visible** (`n=1797/1839`) | 47.73 | 58.96 | 53.47 | 3.21 | 5.23 | 4.59 | **2.89** | 3.43 | 1.27 | 2.32 |
| **Occluded** (`n=54`) | 42.33 | 57.61 | 53.47 | 7.30 | 12.23 | 9.73 | **4.31** | 2.99 | 1.02 | 2.30 |
| **Out of frame** (`n=2/41`) | 62.22 | 112.39 | 111.99 | - | 0.14 | 0.14 | - | - | 1.28 | 3.11 |
| **Contact** (`n=1011/1013`) | 49.37 | 60.02 | 56.61 | 6.01 | 9.07 | 7.97 | **5.47** | 3.37 | 1.29 | 2.21 |
| **No contact** (`n=842/921`) | 45.46 | 60.09 | 52.62 | 0.10 | 1.18 | 0.98 | **0.01** | 3.47 | 1.25 | 2.48 |
| **High camera motion** (`n=109/156`) | 52.46 | 55.22 | 48.86 | 2.75 | 3.21 | 2.92 | **3.25** | 5.31 | 2.70 | 3.84 |
| **Rigid (30 seqs)** | 45.37 | 58.73 | 54.19 | 2.27 | 2.94 | 2.64 | **1.99** | 3.32 | 1.13 | 1.80 |
| **Articulated (15 seqs)** | 53.60 | 60.57 | 52.25 | 5.56 | 6.91 | 6.05 | **4.23** | 3.98 | 1.20 | 2.17 |

### 3.2b Why penetration rose when StableHand was fixed (2.17 to 4.14 mm)

It is wrist depth, not finger shape. Error along the camera ray (+ is too far away):

| Hand | Wrist | Depth bias (mm) | Penetration (mm) | Contact F1 |
|---|---|---:|---:|---:|
| true | true | 0 | 2.66 | 1.00 |
| StableHand, old | its own | -18 | 2.16 | 0.65 |
| StableHand, fixed | its own | +29 | 4.14 | 0.67 |
| **true** | StableHand, old | -18 | **1.45** | 0.58 |
| **true** | StableHand, fixed | +29 | **4.08** | 0.67 |
| StableHand, fixed | old | -18 | 2.20 | 0.66 |

- The old low value was not better physics. Hands floated in front of the object: 54% of contact frames had no overlap at all, against 25% for the true hands.
- The fixed model is given WiLoR wrists in the convention it was trained on. On HOI4D these are 70 mm too far away, and it only pulls them back by about 41 mm. The 29 mm left over presses hands into objects.
- **Optional correction, no ground truth needed** (`anchor_to_proposal`, CLI `--anchor-wrist`, off by default): shift each StableHand track by its median offset to our own WiLoR wrist.

| | MPJPE (mm) | Wrist (mm) | Penetration (mm) | Contact F1 | EPIC in mask | Ego4D in box |
|---|---:|---:|---:|---:|---:|---:|
| `wilor` | **47.9** | **54.2** | 3.27 | **0.733** | **60.6%** | **78.8%** |
| `wilor_stablehand` | 59.3 | 55.0 | 4.14 | 0.675 | 43.6% | 60.4% |
| `wilor_stablehand`, anchored | 59.2 | 54.9 | 2.21 | 0.659 | 49.6% | 62.4% |
| `wilor_stablehand_wrist` | 53.6 | 55.0 | 3.67 | 0.714 | 44.9% | 62.2% |
| `wilor_stablehand_wrist`, anchored | 50.6 | 54.9 | 2.14 | 0.695 | 54.2% | 66.3% |

  Jitter is unchanged. Contact F1 drops because hands miss some true contacts again (recall 0.735 to 0.666 in wrist mode).
  Shifting only the depth was worse (wrist mode: MPJPE 56.1 mm, EPIC 42.0%), so the whole position is shifted.

- Averages hide errors in both directions. In contact frames WiLoR is at least 5 mm too deep in 17% and 5 mm too shallow in 18%.

### 3.3 Rigid 30-sequence subset (baseline reference for FoundationPose merge)

The first 30 sequences of `hoi4d_val` are all rigid categories (`ToyCar`, `Mug`, `Bottle`, `Bowl`, `Kettle`, `Knife`), exported to `/hdd/Robot/exports/m2_hoi4d_val_rigid` (and uploaded as `mainguyenngoc/hoi4d-m2-val-rigid-64f` on Kaggle). FoundationPose was run on a Colab L4 (30/30 sequences, 1920/1920 frames tracked, 568 s total; `runs/20261214-132435-foundationpose-hoi4d-val-rigid`) and merged with the cached WiLoR / StableHand hand predictions (`runs/20261214-132435-fp-plus-wilor-hoi4d-val-rigid`, `runs/20261223-023721-fp-plus-{wilor-stablehand,wilor-stablehand-wrist}-hoi4d-val-rigid`). For reference, true hands on true objects penetrate 1.99 mm here:

| Baseline (30 rigid `hoi4d_val` seqs, 64f) | MPJPE (mm) | PA-MPJPE (mm) | Hand RTE (mm) | Obj RRE (°) | Obj RTE (mm) | Obj ADD-S (mm) | Pen (mm) | Contact F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wilor` (GT object) | 45.37 | 8.54 | 51.99 | — | — | — | 2.27 | 0.727 |
| `wilor_stablehand` (GT object) | 58.73 | 12.68 | 55.07 | — | — | — | 2.94 | 0.654 |
| `wilor_stablehand_wrist` (GT object) | 54.19 | 8.74 | 55.07 | — | — | — | 2.64 | 0.705 |
| `foundationpose` (standalone) | — | — | — | 67.60 | 41.46 | 20.25 | — | — |
| `fp + wilor` | 45.37 | 8.54 | 51.99 | 67.60 | 41.46 | 20.25 | 1.73 | 0.542 |
| `fp + wilor_stablehand` | 58.73 | 12.68 | 55.07 | 67.60 | 41.46 | 20.25 | 1.80 | 0.530 |
| `fp + wilor_stablehand_wrist` | 54.19 | 8.74 | 55.07 | 67.60 | 41.46 | 20.25 | 1.98 | **0.584** |

Object RRE is dominated by symmetric categories and should not be read on its own. Per-category FP medians (RRE / ADD-S, n=5 each): Kettle **7.3° / 14.0 mm** (only clearly asymmetric class), Knife 85.6° / 6.9 mm (180° flip), Bowl 62.4° / 15.3 mm and Bottle 97.2° / 21.8 mm (rotationally symmetric), Mug 120.0° / 11.5 mm (handle ambiguity), ToyCar 98.4° / 21.2 mm (genuine failures on an asymmetric object). Overall median ADD-S 14.9 mm, ADD 47.8 mm. Swapping GT objects for FP objects leaves hand metrics unchanged but drops Contact F1 by 0.12–0.19 (0.727→0.542 WiLoR, 0.654→0.530 StableHand, 0.705→0.584 wrist mode) and lowers penetration (2.27→1.73, 2.94→1.80, 2.64→1.98 mm), consistent with ~4 cm object translation error pushing hands and objects apart.

---

## 4. In-the-Wild Qualitative Results (`epic_qual` & `ego4d_qual`)

| Dataset (8 seqs × 64f) | Model | Detected ≥1 hand | Proxy recall (VISOR / FHO) | Joints in mask / box | Shift from WiLoR (px) | Jitter (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| **EPIC VISOR** | `wilor` | 96.1% | 86.5% | **60.6%** | — | 21.18 |
| **EPIC VISOR** | `wilor_stablehand` | **100%** | **100%** | 43.6% | 71 (was 96) | **4.93** |
| **EPIC VISOR** | `wilor_stablehand_wrist` | **100%** | **100%** | 44.9% | 55 | 16.42 |
| **Ego4D FHO** | `wilor` | 98.2% | 87.6% | **78.8%** (96.6 px centre error) | — | 47.35 |
| **Ego4D FHO** | `wilor_stablehand` | **100%** | **100%** | 60.4% (176.3 px) | 108 (was 139) | **8.50** |
| **Ego4D FHO** | `wilor_stablehand_wrist` | **100%** | **100%** | 62.2% (164.1 px) | 84 | 30.28 |

The fixes helped a little: +1.9 points in mask on EPIC and +1.7 in box on Ego4D, though the Ego4D centre error rose from
147.6 to 176.3 px. The wrist mode stays misaligned too, so the wrist path is what drifts, not the hand shape. It also loses
most of the smoothing here, because WiLoR's hand orientation flickers.

Source reports: EPIC [wilor](../runs/20261223-023207-wilor-epic-qual/report.md) · [stablehand](../runs/20261223-023207-wilor-stablehand-epic-qual/report.md) · [wrist](../runs/20261223-023207-wilor-stablehand-wrist-epic-qual/report.md) · [sheet](../runs/20261223-023207-wilor-stablehand-epic-qual/epic_qual_comparison.webp).
Ego4D [wilor](../runs/20261223-023403-wilor-ego4d-qual/report.md) · [stablehand](../runs/20261223-023403-wilor-stablehand-ego4d-qual/report.md) · [wrist](../runs/20261223-023403-wilor-stablehand-wrist-ego4d-qual/report.md) · [sheet](../runs/20261223-023403-wilor-stablehand-ego4d-qual/ego4d_qual_comparison.webp).

HOI4D examples (`scripts/plot_hoi4d_comparison.py`). Third row: a left hand that does not exist (F4).

![True and predicted hands on four HOI4D frames](images/m2_hoi4d_hands.webp)

---

## 5. Cataloged Failure Modes → Month 3–4 Design Requirements

Rechecked 2026-12-23 against the fixed StableHand and the true hands.

| # | Failure mode | Still holds? | Evidence now | What it means for Months 3–4 |
|---|---|---|---|---|
| **F1** | **Penetration in contact and under occlusion** | **Mostly not, for WiLoR.** Yes for StableHand, but as a depth problem | The "55x jump in contact" also appears in the true hands (0.01 → 5.47 mm; WiLoR 0.10 → 6.01), and they too penetrate articulated objects about twice as much as rigid ones. WiLoR's excess is 0.5 mm in contact and 3.0 mm occluded (54 frames only). StableHand: 9.07 and 12.23 mm, from its 29 mm depth bias (§3.2b). | A plain penetration loss is a weak target, and floating hands satisfy it. Score penetration relative to the true hands, always together with Contact F1. |
| **F2** | **StableHand moves hands off the grasp** | **Yes, about half as large** | MPJPE +11.4 mm (was +22.6), Contact F1 -0.058 (was -0.083); wrist mode +5.8 mm and -0.019. The old `Bowl f=40` example shrank from 79 to 32 mm (WiLoR 19). Removing the depth bias does not recover Contact F1. | Object-aware conditioning is still justified. Quote the new numbers. |
| **F3** | **Depth from a single camera** | **Yes, and it is the main one** | WiLoR's wrist is about 48 mm off along the camera ray and 21 mm sideways. Putting its hand on the true wrist raises Contact F1 from 0.73 to 0.87. With `off_axis` the sideways part drops to 9 mm and depth stays at 48 (§3.1b). | Make wrist depth, anchored by the object and contact, the first thing the graph has to improve. |
| **F4** | **Ghost hands and out-of-frame drift** | **Yes, unchanged** | StableHand outputs 1,506 hand-frames with no annotated hand (WiLoR: 33), 1,473 of them where WiLoR saw nothing. Out-of-frame MPJPE 112 mm (41 frames). | Partly our own choice: the wrapper keeps a hand for the whole clip after one detection. Try masking first, before building it into the graph. |
| **F5** | **Camera motion and left/right swaps in the wild** | **Drift yes, cause unproven.** Swaps unchanged (they come from WiLoR) | Shift from WiLoR is still 44–139 px (EPIC) and 36–248 px (Ego4D). But on HOI4D, removing the true camera path left the shift the same (45 vs 44 px; 59 vs 55 px on the 7 clips where the camera turns 15° or more) and Contact F1 at 0.69 vs 0.67. | Do not assume SLAM/VGGT cameras will fix it. HOI4D moves less than EPIC or Ego4D, so test on a few clips with estimated cameras first. |
| **F6** | **Dataset and evaluation caveats** | **Yes, plus a new one** | Knife object-pose offset and VISOR gloves are unaffected. New: true HOI4D hands overlap the object models by 2.7 mm on average, 5.5 mm in contact. | Report true-hand penetration next to every model's. |

**In short:** the case for object-aware modelling stands, but the argument moves from "stop penetration" to "fix wrist depth".

---

## 6. FoundationPose Close-Out (done 2026-12-14)

The Kaggle job never left the queue, so the run moved to a Colab L4 (`colab --auth adc`, session `fp-hoi4d`, since stopped) using `/tmp/opencode/fp_colab_setup.py` (FoundationPose build + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). The 3-sequence smoke run passed first (64/64 valid each, ~20 s/seq), then the full 30-sequence export (md5 `cfabf490…`) ran in 568 s. Reproduce the local half with:

```bash
PY=/home/nguyenlt/miniforge3/envs/egograph/bin/python
FP=runs/20261214-132435-foundationpose-hoi4d-val-rigid/predictions
$PY scripts/merge_predictions.py --intersection-only \
  --hands runs/20261223-015724-wilor-stablehand-hoi4d-val-fixed/predictions \
  --objects $FP --out runs/20261223-023721-fp-plus-wilor-stablehand-hoi4d-val-rigid/predictions
$PY scripts/eval_baseline.py --use-cache runs/20261223-023721-fp-plus-wilor-stablehand-hoi4d-val-rigid/predictions \
  --split hoi4d_val --max-sequences 30 --max-frames 64 --no-frames --no-save \
  --run-dir runs/20261223-023721-fp-plus-wilor-stablehand-hoi4d-val-rigid
```

Open follow-ups: (1) the evaluator's RRE is not symmetry-aware, so report ADD-S, or add symmetry-aware RRE for Bottle/Bowl/Mug/Knife; (2) ToyCar rotation failures (median 98°) are worth a visual check in the viewer.

---

## 7. How much wrist error can contact remove? (input to the Month 3 design)

`scripts/contact_wrist_test.py` keeps WiLoR's hand and only moves it, using the **true** object pose and **true** contact
labels. These are upper limits: predicted contact and objects will do worse. Average wrist error on `hoi4d_val` in mm;
"contact" is per frame (1,052 of 1,920 hand-frames), "all" is averaged per clip like the 54 mm headline.

| What is known | Contact | All | Contact, `off_axis` | All, `off_axis` |
|---|---:|---:|---:|---:|
| Nothing (WiLoR) | 60.0 | 54.2 | 54.6 | 49.2 |
| The object, not the contact | 59.7 | 54.1 | 54.8 | 49.2 |
| This hand touches this object | 55.4 | 51.6 | 49.0 | 46.1 |
| **Which parts of the hand touch** | **43.9** | **45.9** | **33.1** | **38.3** |
| Also where on the object (uses the true hand) | 39.3 | 43.9 | 27.4 | 35.6 |
| Best possible shift (uses the true hand) | 26.0 | 37.4 | 17.3 | 30.9 |

- **Which parts touch** removes 27% of the contact-frame error (95% CI 15 to 39), or 39% (26 to 52) after `off_axis`.
- **A yes/no contact label is not enough:** 8% (-1 to 17) and 10% (0 to 21). About half of WiLoR's hands already
  overlap the object while in the wrong place, and many depths along the ray would touch it.
- **Together with `off_axis`, 54.2 becomes 38.3 mm.** So the graph should predict contact per hand part, not per hand.
- One shift fitted to a whole clip is worse than fitting each frame (parts, `off_axis`: 41.0 against 33.1 mm in contact).
- Shifting cannot fix rotation: even the best shift leaves 26 mm, or 17 mm after `off_axis`.
- **Caveats.** Contact labels come from object boxes; in 18% of "contact" frames the true hand is over 5 mm from the mesh.
  Expected error sizes (60 mm depth, 25 mm sideways) were set from this same split. A touch tolerance of 3 or 20 mm instead
  of 10 gives 45.2 and 45.9 mm for "parts" (43.9 here), so the conclusion does not depend on it.

Data: `runs/20261223-contact-wrist-test/{base,base-tol3,base-tol20,off-axis}/contact_wrist_test.json`.
