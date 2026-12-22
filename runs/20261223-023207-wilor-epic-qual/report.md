# Qualitative Baseline Report: `wilor` on `epic_qual`

- **Dataset:** `epic_kitchens` (8 clips, 512 frames total)
- **Extractor:** `wilor`

## Overall Proxy Diagnostics

| Metric | Value |
| --- | ---: |
| Detected-frame rate (>=1 hand) | 96.1% |
| Detected hand-slot rate (L+R) | 71.7% |
| Temporal jitter (m/s^2) | 21.18 |
| VISOR hand recall (all frames, micro) | 86.5% |
| VISOR joints-in-mask (all frames) | 60.6% |
| VISOR hand recall (manual frames, micro) | 86.3% |
| VISOR joints-in-mask (manual frames) | 60.6% |
| VISOR GT hand masks evaluated (all / manual) | 739 / 51 |

## Per-Sequence Breakdown

| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P01_107` | `2807..2933` (s=2) | 100.0% | 11.87 | 98.6% | 81.3% | 100.0% | 83.7% |
| `P02_09` | `106976..107102` (s=2) | 100.0% | 28.12 | 98.9% | 71.0% | 90.9% | 70.5% |
| `P02_02` | `3323..3449` (s=2) | 95.3% | 44.03 | 69.8% | 0.0% | 83.3% | 0.0% |
| `P03_10` | `1678..1804` (s=2) | 100.0% | 21.02 | 88.3% | 72.9% | 100.0% | 90.5% |
| `P03_120` | `19910..20036` (s=2) | 90.6% | 12.95 | 95.1% | 66.5% | 77.8% | 68.7% |
| `P04_13` | `508..634` (s=2) | 100.0% | 13.15 | 93.8% | 66.2% | 100.0% | 81.0% |
| `P04_06` | `14991..15117` (s=2) | 82.8% | 27.72 | 66.1% | 47.7% | 60.0% | 15.9% |
| `P05_01` | `21316..21442` (s=2) | 100.0% | 10.59 | 74.8% | 79.4% | 80.0% | 75.0% |
