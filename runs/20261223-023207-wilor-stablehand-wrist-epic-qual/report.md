# Qualitative Baseline Report: `wilor_stablehand_wrist` on `epic_qual`

- **Dataset:** `epic_kitchens` (8 clips, 512 frames total)
- **Extractor:** `wilor_stablehand_wrist`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 100.0% |
| Detected hand-slot rate (L+R) | 100.0% |
| Temporal jitter (m/s^2) | 16.42 |
| VISOR hand recall (all frames, micro) | 100.0% |
| VISOR joints-in-mask (all frames) | 44.9% |
| VISOR hand recall (manual frames, micro) | 100.0% |
| VISOR joints-in-mask (manual frames) | 44.0% |
| VISOR GT hand masks evaluated (all / manual) | 739 / 51 |

## Per-Sequence Breakdown

| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P01_107` | `2807..2933` (s=2) | 100.0% | 8.04 | 100.0% | 67.6% | 100.0% | 68.0% |
| `P02_09` | `106976..107102` (s=2) | 100.0% | 17.24 | 100.0% | 52.0% | 100.0% | 42.4% |
| `P02_02` | `3323..3449` (s=2) | 100.0% | 41.41 | 100.0% | 0.0% | 100.0% | 0.0% |
| `P03_10` | `1678..1804` (s=2) | 100.0% | 17.19 | 100.0% | 59.4% | 100.0% | 61.9% |
| `P03_120` | `19910..20036` (s=2) | 100.0% | 14.70 | 100.0% | 38.5% | 100.0% | 36.0% |
| `P04_13` | `508..634` (s=2) | 100.0% | 9.27 | 100.0% | 49.0% | 100.0% | 68.3% |
| `P04_06` | `14991..15117` (s=2) | 100.0% | 17.25 | 100.0% | 23.9% | 100.0% | 5.7% |
| `P05_01` | `21316..21442` (s=2) | 100.0% | 6.25 | 100.0% | 68.8% | 100.0% | 69.5% |
