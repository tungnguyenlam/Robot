# Qualitative Baseline Report: `wilor_stablehand` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 9.54 |
| FHO hand-box recall (micro) | 100.0% |
| FHO joints-in-box | 58.7% |
| FHO center distance (px) | 147.4 px |
| FHO center distance (norm by box diag) | 0.525 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 14.15 | 100.0% | 48.4% | 112.1 / 0.660 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 5.05 | 100.0% | 83.3% | 28.2 / 0.109 |
| `b493e8e3-4e1` | Baker | `726..789` | 100.0% | 12.20 | 100.0% | 23.9% | 325.8 / 1.099 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 100.0% | 11.12 | 100.0% | 35.0% | 294.2 / 0.923 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 5.44 | 100.0% | 79.4% | 40.2 / 0.169 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 5.29 | 100.0% | 83.3% | 36.0 / 0.144 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 100.0% | 16.79 | 100.0% | 36.9% | 288.2 / 0.892 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 6.29 | 100.0% | 79.6% | 54.6 / 0.204 |
