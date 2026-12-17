# Qualitative Baseline Report: `wilor_stablehand` on `epic_qual`

- **Dataset:** `epic_kitchens` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 5.12 |
| VISOR hand recall (all frames, micro) | 100.0% |
| VISOR joints-in-mask (all frames) | 41.6% |
| VISOR hand recall (manual frames, micro) | 100.0% |
| VISOR joints-in-mask (manual frames) | 39.7% |
| VISOR GT hand masks evaluated (all / manual) | 739 / 51 |

## Per-Sequence Breakdown

| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P01_107` | `2807..2933` (s=2) | 100.0% | 4.00 | 100.0% | 54.4% | 100.0% | 46.9% |
| `P02_09` | `106976..107102` (s=2) | 100.0% | 5.09 | 100.0% | 47.6% | 100.0% | 40.7% |
| `P02_02` | `3323..3449` (s=2) | 100.0% | 5.13 | 100.0% | 0.0% | 100.0% | 0.0% |
| `P03_10` | `1678..1804` (s=2) | 100.0% | 5.90 | 100.0% | 62.5% | 100.0% | 73.3% |
| `P03_120` | `19910..20036` (s=2) | 100.0% | 9.36 | 100.0% | 47.6% | 100.0% | 35.4% |
| `P04_13` | `508..634` (s=2) | 100.0% | 5.37 | 100.0% | 36.5% | 100.0% | 50.8% |
| `P04_06` | `14991..15117` (s=2) | 100.0% | 3.71 | 100.0% | 22.1% | 100.0% | 9.5% |
| `P05_01` | `21316..21442` (s=2) | 100.0% | 2.37 | 100.0% | 62.2% | 100.0% | 61.0% |
