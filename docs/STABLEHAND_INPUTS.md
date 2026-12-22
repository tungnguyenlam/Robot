# Why WiLoR + StableHand scored worse than WiLoR, and what was fixed

2026-12-23. Checkpoint: the released "enhanced" StableHand (Hugging Face `huajian-zeng/stablehand`,
revision `b523aa8c`, 2026-09-07). It is the only public release and the one we already used. It changed
the camera and scene model (Depth Anything 3 to VGGT-Omega); the hand estimator is still WiLoR.

## Causes, largest first

1. **Finger zero pose.** The ARCTIC ground truth that `dit_arctic` was trained on stores fingers relative
   to MANO's average hand, but upstream treats them as absolute (`flat_hand_mean=True`). Evidence: adding
   the average hand to that ground truth cuts WiLoR's PA-MPJPE on ARCTIC from 14.5 to 6.4 mm, and its
   root-relative error from 27.1 to 17.0. So the model outputs fingers with the average pose missing.
   Fix: add it back when decoding (`fingers_relative_to_mean`, on for `arctic`).
2. **Wrist position convention.** Upstream's WiLoR proposals use the stock full-image translation (MANO
   origin at WiLoR's depth, image centre as principal point), about 33 mm too deep on ARCTIC. The model
   learned to pull hands closer. Ours are unbiased on HOI4D (1 mm), so the pull added error.
   Fix: `wilor_wrist_upstream`, which matches the released caches with a median bias under 3 mm.
3. **Gravity.** We assumed a level camera; it is really tilted 33-67 degrees down on HOI4D.
   Fix: `gravity_down="ego"`, a fixed 65 degree tilt (ARCTIC's median). As good as the room scan's gravity.
   True gravity looked *worse* until cause 2 was fixed, because the wrong pull was then applied in full.
4. **Missing inputs.** We sent zeros for the WiLoR image features and the depth cue. The features are the
   mean of WiLoR's last-layer image tokens (cosine 0.9999 with upstream's cache). VGGT-Omega's weights are
   gated, but a neutral depth cue with no scene features scores the same on ARCTIC as the real ones.

## Results

HOI4D val, 45 sequences, frames where WiLoR detected the hand (mm):

| | MPJPE | root-relative | PA | wrist | jitter |
|---|---:|---:|---:|---:|---:|
| WiLoR | **49.3** | **29.4** | **9.2** | 55.7 | 3.74 |
| + StableHand, before | 70.0 | 41.3 | 15.2 | 66.0 | 0.67 |
| + StableHand, all fixes | 57.7 | 38.5 | 14.0 | **53.6** | 0.69 |
| WiLoR hand on StableHand's wrist (`wilor_stablehand_wrist`) | 50.7 | 29.4 | 9.2 | 53.6 | 1.47 |

Official `hoi4d_val` runs, which also count frames WiLoR lost (WiLoR skips those, 5.6% of hands):

| | MPJPE | PA | wrist | jitter | penetration | contact F1 | recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wilor` | **47.9** | **8.9** | **54.2** | 3.52 | **3.3** | **0.733** | 94.4% |
| `wilor_stablehand` | 59.3 | 13.7 | 55.0 | **1.15** | 4.1 | 0.675 | **100%** |
| `wilor_stablehand_wrist` | 53.6 | 9.2 | 55.0 | 1.91 | 3.7 | 0.714 | **100%** |

`wilor_stablehand_wrist` uses WiLoR's orientation, fingers and shape wherever WiLoR saw the hand, and
StableHand's hand elsewhere. It is the default for `robot infer` on HOI4D only; EPIC and Ego4D have no 3D
ground truth to choose by, so they keep `wilor_stablehand`.

ARCTIC, 30 test clips, upstream's own inputs, **corrected** ground truth (mm):

| | MPJPE | root-relative | PA | wrist |
|---|---:|---:|---:|---:|
| WiLoR | 48.4 | **17.3** | **6.5** | 47.1 |
| + StableHand, average hand added | 49.0 | 23.1 | 7.1 | **40.9** |

Against the ground truth as released, the same clips give WiLoR PA 14.3 and StableHand PA 7.2.
So on these clips StableHand's hand-shape gain comes from the finger mismatch. What it really improves is
wrist position, smoothness and coverage of lost frames (those are about 104 mm off on HOI4D).

## Still open

- Penetration rose from 2.17 to 4.14 mm because wrists went from 18 mm too near to 29 mm too far: on HOI4D the
  model undoes only part of the depth offset in cause 2. See `MONTH2_REPORT.md` §3.2b.
  `anchor_to_proposal` (`robot infer --anchor-wrist`) removes the offset; it is off by default because it lowers Contact F1.
- WiLoR itself has an off-centre error that StableHand was trained with; see [WILOR_OFF_AXIS.md](WILOR_OFF_AXIS.md).
- With perfect input the finger correction hurts PA (14.2 to 19.5 mm), probably because it is added twice.
- Hand shape on HOI4D stays worse than WiLoR (14 vs 9 mm). Raising trust in the input did not help.
- `dit_hot3d` was not checked for the finger mismatch (no HOT3D ground truth here); on HOI4D it is far
  worse than `dit_arctic` either way.
- Upstream ran WiLoR on colour-swapped frames (their cache matches ours only with red and blue swapped).
  Copying that did not help on HOI4D, so we keep correct colours.
- Everything here was measured on `hoi4d_val`; no setting was tuned on it except choosing between
  equivalent gravity guesses. ARCTIC numbers are a 30-clip subset.
