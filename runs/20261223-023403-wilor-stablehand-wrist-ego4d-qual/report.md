# Qualitative Baseline Report: `wilor_stablehand_wrist` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand_wrist`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 30.27 |
| FHO hand-box recall (micro) | 100.0% |
| FHO joints-in-box | 62.2% |
| FHO center distance (px) | 164.1 px |
| FHO center distance (norm by box diag) | 0.583 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 39.53 | 100.0% | 55.4% | 98.8 / 0.589 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 7.21 | 100.0% | 83.1% | 55.1 / 0.212 |
| `b493e8e3-4e1` | Baker | `726..789` | 100.0% | 57.37 | 100.0% | 47.7% | 299.8 / 1.137 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 100.0% | 54.91 | 100.0% | 29.3% | 314.4 / 0.991 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 9.48 | 100.0% | 86.0% | 30.0 / 0.135 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 10.94 | 100.0% | 81.5% | 45.7 / 0.202 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 100.0% | 47.83 | 100.0% | 33.0% | 420.3 / 1.195 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 14.92 | 100.0% | 81.6% | 48.3 / 0.201 |
