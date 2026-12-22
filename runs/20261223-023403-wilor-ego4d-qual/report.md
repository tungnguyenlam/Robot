# Qualitative Baseline Report: `wilor` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 98.2% |
| Detected hand-slot rate (L+R) | 85.3% |
| Temporal jitter (m/s^2) | 47.35 |
| FHO hand-box recall (micro) | 87.6% |
| FHO joints-in-box | 78.8% |
| FHO center distance (px) | 96.6 px |
| FHO center distance (norm by box diag) | 0.322 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 92.90 | 87.5% | 64.7% | 90.7 / 0.537 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 10.23 | 97.8% | 94.9% | 27.2 / 0.105 |
| `b493e8e3-4e1` | Baker | `726..789` | 89.1% | 49.33 | 76.2% | 74.6% | 130.0 / 0.325 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 98.4% | 97.99 | 85.7% | 60.7% | 153.5 / 0.437 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 16.94 | 100.0% | 94.6% | 21.1 / 0.088 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 18.01 | 100.0% | 91.0% | 27.7 / 0.118 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 98.4% | 70.33 | 50.0% | 60.2% | 288.0 / 0.856 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 23.10 | 95.1% | 90.0% | 34.2 / 0.110 |
