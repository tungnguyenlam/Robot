# Qualitative Baseline Report: `wilor_stablehand` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 8.50 |
| FHO hand-box recall (micro) | 100.0% |
| FHO joints-in-box | 60.4% |
| FHO center distance (px) | 176.3 px |
| FHO center distance (norm by box diag) | 0.615 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 13.60 | 100.0% | 54.0% | 103.1 / 0.613 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 2.79 | 100.0% | 84.9% | 46.5 / 0.179 |
| `b493e8e3-4e1` | Baker | `726..789` | 100.0% | 10.74 | 100.0% | 37.5% | 350.8 / 1.255 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 100.0% | 9.61 | 100.0% | 32.5% | 332.1 / 1.041 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 4.06 | 100.0% | 85.6% | 31.3 / 0.139 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 4.52 | 100.0% | 81.1% | 43.5 / 0.194 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 100.0% | 15.84 | 100.0% | 34.0% | 436.4 / 1.256 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 6.82 | 100.0% | 73.5% | 66.6 / 0.243 |
