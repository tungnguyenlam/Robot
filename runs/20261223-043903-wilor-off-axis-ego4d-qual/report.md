# Qualitative Baseline Report: `wilor` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 98.2% |
| Detected hand-slot rate (L+R) | 85.3% |
| Temporal jitter (m/s^2) | 49.00 |
| FHO hand-box recall (micro) | 87.6% |
| FHO joints-in-box | 81.1% |
| FHO center distance (px) | 96.7 px |
| FHO center distance (norm by box diag) | 0.322 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 96.76 | 87.5% | 69.2% | 90.8 / 0.538 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 10.53 | 97.8% | 96.2% | 27.0 / 0.104 |
| `b493e8e3-4e1` | Baker | `726..789` | 89.1% | 50.29 | 76.2% | 75.7% | 130.6 / 0.327 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 98.4% | 99.50 | 85.7% | 58.7% | 153.8 / 0.438 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 17.73 | 100.0% | 97.5% | 21.2 / 0.089 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 18.47 | 100.0% | 96.3% | 27.9 / 0.118 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 98.4% | 74.92 | 50.0% | 61.2% | 288.0 / 0.856 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 23.80 | 95.1% | 94.3% | 34.2 / 0.110 |
