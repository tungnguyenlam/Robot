# Qualitative Baseline Report: `wilor_stablehand_wrist` on `epic_qual`

- **Dataset:** `epic_kitchens` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand_wrist`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 16.71 |
| VISOR hand recall (all frames, micro) | 100.0% |
| VISOR joints-in-mask (all frames) | 54.9% |
| VISOR hand recall (manual frames, micro) | 100.0% |
| VISOR joints-in-mask (manual frames) | 53.3% |
| VISOR GT hand masks evaluated (all / manual) | 739 / 51 |

## Per-Sequence Breakdown

| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P01_107` | `2807..2933` (s=2) | 100.0% | 7.61 | 100.0% | 68.3% | 100.0% | 76.9% |
| `P02_09` | `106976..107102` (s=2) | 100.0% | 17.24 | 100.0% | 67.3% | 100.0% | 61.0% |
| `P02_02` | `3323..3449` (s=2) | 100.0% | 41.48 | 100.0% | 0.0% | 100.0% | 0.0% |
| `P03_10` | `1678..1804` (s=2) | 100.0% | 18.59 | 100.0% | 63.7% | 100.0% | 69.5% |
| `P03_120` | `19910..20036` (s=2) | 100.0% | 15.33 | 100.0% | 62.5% | 100.0% | 55.6% |
| `P04_13` | `508..634` (s=2) | 100.0% | 9.82 | 100.0% | 67.0% | 100.0% | 79.4% |
| `P04_06` | `14991..15117` (s=2) | 100.0% | 17.00 | 100.0% | 32.0% | 100.0% | 7.6% |
| `P05_01` | `21316..21442` (s=2) | 100.0% | 6.63 | 100.0% | 78.8% | 100.0% | 76.2% |
