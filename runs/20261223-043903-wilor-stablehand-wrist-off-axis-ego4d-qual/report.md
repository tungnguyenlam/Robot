# Qualitative Baseline Report: `wilor_stablehand_wrist` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand_wrist`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 30.59 |
| FHO hand-box recall (micro) | 100.0% |
| FHO joints-in-box | 67.8% |
| FHO center distance (px) | 147.3 px |
| FHO center distance (norm by box diag) | 0.521 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 41.22 | 100.0% | 57.3% | 101.7 / 0.606 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 7.57 | 100.0% | 95.7% | 26.9 / 0.103 |
| `b493e8e3-4e1` | Baker | `726..789` | 100.0% | 56.00 | 100.0% | 50.6% | 300.4 / 1.134 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 100.0% | 56.81 | 100.0% | 30.3% | 266.5 / 0.834 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 9.80 | 100.0% | 93.5% | 23.9 / 0.103 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 11.06 | 100.0% | 95.6% | 24.8 / 0.101 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 100.0% | 47.18 | 100.0% | 35.4% | 381.7 / 1.085 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 15.07 | 100.0% | 84.4% | 52.2 / 0.204 |
