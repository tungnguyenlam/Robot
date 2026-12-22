# Qualitative Baseline Report: `wilor_stablehand` on `epic_qual`

- **Dataset:** `epic_kitchens` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 4.93 |
| VISOR hand recall (all frames, micro) | 100.0% |
| VISOR joints-in-mask (all frames) | 43.6% |
| VISOR hand recall (manual frames, micro) | 100.0% |
| VISOR joints-in-mask (manual frames) | 40.7% |
| VISOR GT hand masks evaluated (all / manual) | 739 / 51 |

## Per-Sequence Breakdown

| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P01_107` | `2807..2933` (s=2) | 100.0% | 3.74 | 100.0% | 61.6% | 100.0% | 59.2% |
| `P02_09` | `106976..107102` (s=2) | 100.0% | 5.02 | 100.0% | 53.3% | 100.0% | 41.1% |
| `P02_02` | `3323..3449` (s=2) | 100.0% | 7.13 | 100.0% | 0.0% | 100.0% | 0.0% |
| `P03_10` | `1678..1804` (s=2) | 100.0% | 5.24 | 100.0% | 59.4% | 100.0% | 57.1% |
| `P03_120` | `19910..20036` (s=2) | 100.0% | 9.44 | 100.0% | 42.4% | 100.0% | 36.5% |
| `P04_13` | `508..634` (s=2) | 100.0% | 2.75 | 100.0% | 49.2% | 100.0% | 57.1% |
| `P04_06` | `14991..15117` (s=2) | 100.0% | 3.59 | 100.0% | 16.8% | 100.0% | 6.7% |
| `P05_01` | `21316..21442` (s=2) | 100.0% | 2.56 | 100.0% | 65.9% | 100.0% | 67.6% |
