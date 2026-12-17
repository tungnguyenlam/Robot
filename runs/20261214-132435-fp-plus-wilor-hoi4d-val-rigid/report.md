# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 45.37 | mm |
| PA-MPJPE (cam) | 8.54 | mm |
| Root Translation Error (RTE) | 51.99 | mm |
| W-MPJPE (world) | 45.37 | mm |
| WA-MPJPE (world-aligned) | 22.58 | mm |
| Hand Recall | 95.3 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | 1.73 | mm |
| Penetrating Vertex/Joint Frac | 1.43 | % |
| Contact Distance Error | 32.58 | mm |
| Contact F1 | 0.542 | — |
| Velocity Error | 0.176 | m/s |
| Acceleration Error | 3.961 | m/s² |
| Pred Jitter | 3.320 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | 44.33 | 8.82 | 52.61 | 61.91 | 2.92 | 2.93 |
| `out_of_frame` | 27 | 25.57 | 10.58 | 28.61 | 39.52 | 0.00 | — |
| `unknown` | 482 | — | — | — | 32.42 | — | — |
| `visible` | 1369 | 46.83 | 8.66 | 54.02 | 44.05 | 1.83 | 3.28 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | 49.77 | 9.31 | 58.00 | 51.14 | 3.61 | 3.17 |
| `non_contact` | 723 | 43.52 | 7.98 | 49.66 | 37.91 | 0.01 | 3.38 |
| `unknown` | 482 | — | — | — | 32.42 | — | — |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | 45.07 | 10.07 | 46.30 | 52.89 | 0.42 | 4.55 |
| `medium` | 1013 | 45.11 | 8.45 | 49.91 | 44.96 | 1.30 | 3.23 |
| `static_low` | 837 | 49.76 | 8.85 | 61.94 | 36.27 | 3.03 | 3.17 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | 45.37 | 8.54 | 51.99 | 41.46 | 1.73 | 3.32 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 38.37 | 8.39 | 44.86 | 57.72 | 2.72 | 3.33 |
| `Bowl` | 5 | 36.51 | 8.63 | 38.76 | 55.22 | 0.16 | 3.66 |
| `Kettle` | 5 | 52.11 | 8.26 | 59.05 | 31.92 | 4.98 | 3.25 |
| `Knife` | 5 | 51.82 | 8.35 | 53.44 | 18.36 | 0.14 | 3.40 |
| `Mug` | 5 | 36.47 | 8.66 | 40.54 | 41.69 | 1.27 | 3.64 |
| `ToyCar` | 5 | 56.96 | 8.96 | 75.30 | 43.85 | 1.14 | 2.65 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | 92.58 | 8.42 | 99.24 | 0.00 | 3.08 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 87.05 | 9.37 | 88.35 | 0.00 | 4.45 |
| `ZY20210800001-H1-C13-N15-S179-s04-T4` | Knife | 76.73 | 6.95 | 82.06 | 0.00 | 3.67 |
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 72.31 | 8.34 | 101.70 | 0.51 | 3.11 |
| `ZY20210800004-H4-C7-N15-S56-s02-T1` | Bowl | 72.02 | 10.27 | 67.11 | 0.00 | 3.97 |
