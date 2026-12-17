# Qualitative Baseline Report: `wilor` on `ego4d_qual`

- **Dataset:** `ego4d` (8 clips, 512 frames total)
- **Extractor:** `wilor`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 98.2% |
| Detected hand-slot rate (L+R) | 85.3% |
| Temporal jitter (m/s^2) | 47.38 |
| FHO hand-box recall (micro) | 87.6% |
| FHO joints-in-box | 78.8% |
| FHO center distance (px) | 96.6 px |
| FHO center distance (norm by box diag) | 0.322 |
| FHO GT hand boxes evaluated | 299 |

## Per-Sequence Breakdown

| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a00c0367-4ed` | Carpenter | `29796..29859` | 100.0% | 93.05 | 87.5% | 64.7% | 90.6 / 0.537 |
| `9fabfbc8-1d5` | Cooking | `4144..4207` | 100.0% | 10.37 | 97.8% | 94.9% | 27.3 / 0.105 |
| `b493e8e3-4e1` | Baker | `726..789` | 89.1% | 49.33 | 76.2% | 74.4% | 130.1 / 0.326 |
| `46fe43da-974` | Grocery shopping indoors | `34411..34474` | 98.4% | 97.61 | 85.7% | 60.7% | 153.5 / 0.437 |
| `030c7542-09a` | Farmer | `746..809` | 100.0% | 17.04 | 100.0% | 94.6% | 21.1 / 0.089 |
| `52b99e0c-0f7` | Cleaning / laundry | `1869..1932` | 100.0% | 18.06 | 100.0% | 91.0% | 27.8 / 0.118 |
| `f0164f5d-c87` | Construction / renovation | `10004..10067` | 98.4% | 70.44 | 50.0% | 60.2% | 288.0 / 0.856 |
| `35b10335-048` | Making Bricks | `103852..103915` | 100.0% | 23.17 | 95.1% | 90.0% | 34.2 / 0.110 |
