# Qualitative Baseline Report: `wilor` on `epic_qual`

- **Dataset:** `epic_kitchens` (8 clips, 512 frames total)
- **Extractor:** `wilor`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 96.1% |
| Detected hand-slot rate (L+R) | 71.7% |
| Temporal jitter (m/s^2) | 21.83 |
| VISOR hand recall (all frames, micro) | 86.5% |
| VISOR joints-in-mask (all frames) | 64.2% |
| VISOR hand recall (manual frames, micro) | 86.3% |
| VISOR joints-in-mask (manual frames) | 64.1% |
| VISOR GT hand masks evaluated (all / manual) | 739 / 51 |

## Per-Sequence Breakdown

| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P01_107` | `2807..2933` (s=2) | 100.0% | 12.36 | 98.6% | 84.6% | 100.0% | 89.1% |
| `P02_09` | `106976..107102` (s=2) | 100.0% | 29.31 | 98.9% | 74.8% | 90.9% | 70.5% |
| `P02_02` | `3323..3449` (s=2) | 95.3% | 44.96 | 69.8% | 0.0% | 83.3% | 0.0% |
| `P03_10` | `1678..1804` (s=2) | 100.0% | 21.34 | 88.3% | 75.9% | 100.0% | 93.3% |
| `P03_120` | `19910..20036` (s=2) | 90.6% | 13.50 | 95.1% | 71.8% | 77.8% | 72.1% |
| `P04_13` | `508..634` (s=2) | 100.0% | 13.48 | 93.8% | 70.1% | 100.0% | 84.1% |
| `P04_06` | `14991..15117` (s=2) | 82.8% | 28.79 | 66.1% | 49.5% | 60.0% | 19.0% |
| `P05_01` | `21316..21442` (s=2) | 100.0% | 10.86 | 74.8% | 86.6% | 80.0% | 84.5% |
