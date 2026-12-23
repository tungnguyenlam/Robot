# WiLoR's off-centre error and the `off_axis` correction

2026-12-23. **On by default for `wilor`** (runs before this date are uncorrected unless named `off-axis`), off for
`wilor_stablehand*` because of the FoundationPose result below. Switch it with `robot infer --off-axis/--no-off-axis`,
`eval.extractor_kwargs.off_axis` (`wilor`) or `eval.extractor_kwargs.proposal_kwargs.off_axis` (`wilor_stablehand*`).
`run_qualitative_sweep.py` applies it to both WiLoR and wrist mode by default; use `--no-off-axis` there to undo.

## The problem

WiLoR only sees a crop, so it predicts each hand as if the camera were aimed straight at it. Our hands sit about 16° from
the image centre on HOI4D, 20° on EPIC and 21° on Ego4D. Two errors follow, and both can be computed without ground truth:

1. **Orientation.** The hand is turned by the angle between the image centre and its camera ray. Undoing that cuts WiLoR's
   mean rotation error on HOI4D from 19.4° to 12.8°.
2. **Depth.** A flat image stretches off-centre objects: by `1/cos a` radially and not at all across. WiLoR reads
   depth from size, so it comes out too near by about `sqrt(cos a)`.

## Why correcting only the orientation hurt frames without contact

It improved those hands: rotation 18.0° to 11.4°, joint error 45.5 to 44.2 mm, sideways wrist error 19.8 to 8.3 mm.
Only wrist depth got worse. WiLoR places these hands 26 mm too near, and the wrong tilt happened to push the wrist about
20 mm back. Removing the tilt exposed the depth error. Correcting depth as well removes most of it:

| Wrist error (mm), `hoi4d_val` | Contact | No contact | All |
|---|---:|---:|---:|
| Before | 60.0 | 50.8 | 55.9 |
| Orientation only | **53.2** | 53.3 | 53.2 |
| Orientation and depth (`off_axis`) | 54.6 | **44.8** | **50.2** |

The remaining error is almost all depth: 48 mm along the camera ray (unchanged) and 9 mm sideways (was 22).

## Results

| | MPJPE | PA | Wrist | Penetration | Contact F1 | Jitter | EPIC in mask | Ego4D in box |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wilor` | 47.9 | 8.9 | 54.2 | 3.27 | **0.733** | 3.52 | 60.6% | 78.8% |
| `wilor`, `off_axis` | **44.0** | 8.9 | **49.2** | 3.84 | 0.729 | 3.61 | **64.2%** | **81.1%** |
| `wilor_stablehand_wrist` | 53.6 | 9.2 | 55.0 | 3.67 | 0.714 | 1.91 | 44.9% | 62.2% |
| the same, anchored | 50.6 | 9.2 | 54.9 | 2.14 | 0.695 | 1.91 | 54.2% | 66.3% |
| the same, anchored, `off_axis` | 48.3 | 9.2 | 50.7 | 2.53 | 0.722 | 2.05 | 54.9% | 67.8% |

True hands penetrate 2.66 mm. All 8 EPIC clips improved or stayed equal; 7 of 8 Ego4D clips improved. EPIC and Ego4D have
no known focal length, so the correction there relies on our default guess.

**With FoundationPose objects (30 rigid sequences) the result is mixed:** Contact F1 rises from 0.542 to 0.617 for
`wilor`, but falls from 0.584 to 0.527 for wrist mode, although its MPJPE improves (54.2 to 46.1 mm).

## How it is wired

- **StableHand still receives the uncorrected hands** (`last_uncorrected_hands`), because it was trained on them. Corrected
  orientation made its PA worse (13.7 to 14.4 mm), and corrected wrists as well made its MPJPE 75.5 mm. So plain
  `wilor_stablehand` does not change with this option unless it is anchored.
- **Wrist mode needs `--anchor-wrist` with it**, and turns it on by itself. Without anchoring, corrected hands on
  StableHand's wrist path are worse (58.4 mm).
- Rejected: solving depth from WiLoR's 2D keypoints (contact wrist 57.8 mm, MPJPE 49.0 mm overall).
