# Evaluation Report: `wilor_stablehand_wrist` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 50.63 | mm |
| PA-MPJPE (cam) | 9.20 | mm |
| Root Translation Error (RTE) | 54.93 | mm |
| W-MPJPE (world) | 50.63 | mm |
| WA-MPJPE (world-aligned) | 26.15 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 2.14 | mm |
| Penetrating Vertex/Joint Frac | 1.44 | % |
| Contact Distance Error | 20.67 | mm |
| Contact F1 | 0.695 | — |
| Velocity Error | 0.178 | m/s |
| Acceleration Error | 3.588 | m/s² |
| Pred Jitter | 1.910 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 40.23 | 8.31 | 48.65 | — | 6.43 | 2.30 |
| `out_of_frame` | 41 | 118.70 | 13.84 | 91.26 | — | 0.15 | 3.11 |
| `unknown` | 818 | — | — | — | — | 0.28 | 0.88 |
| `visible` | 1839 | 48.57 | 9.00 | 54.91 | — | 2.88 | 2.32 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1013 | 49.10 | 9.62 | 57.99 | — | 5.28 | 2.21 |
| `non_contact` | 921 | 50.62 | 8.49 | 52.77 | — | 0.33 | 2.48 |
| `unknown` | 818 | — | — | — | — | 0.28 | 0.88 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 156 | 55.90 | 11.58 | 58.83 | — | 1.94 | 3.84 |
| `medium` | 1443 | 47.82 | 8.83 | 51.68 | — | 2.13 | 1.99 |
| `static_low` | 1153 | 52.29 | 9.10 | 61.62 | — | 2.18 | 1.56 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 54.14 | 10.25 | 56.73 | — | 3.17 | 2.17 |
| `rigid` | 30 | 49.12 | 8.74 | 54.15 | — | 1.69 | 1.80 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 43.47 | 8.60 | 47.67 | — | 2.98 | 1.53 |
| `Bowl` | 5 | 37.73 | 8.77 | 36.10 | — | 1.16 | 2.06 |
| `Chair` | 5 | 73.15 | 14.20 | 73.58 | — | 3.29 | 2.19 |
| `Kettle` | 5 | 54.06 | 8.69 | 60.17 | — | 1.62 | 1.78 |
| `Knife` | 5 | 66.90 | 8.56 | 67.48 | — | 0.00 | 1.71 |
| `Laptop` | 5 | 56.51 | 10.27 | 58.32 | — | 2.47 | 2.21 |
| `Mug` | 5 | 34.71 | 8.79 | 37.56 | — | 1.53 | 2.37 |
| `ToyCar` | 5 | 57.82 | 9.04 | 75.91 | — | 2.86 | 1.33 |
| `TrashCan` | 5 | 40.37 | 7.86 | 45.03 | — | 3.80 | 2.13 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C20-N11-S284-s01-T3` | Chair | 117.79 | 15.32 | 72.98 | 0.00 | 12.09 |
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | 92.41 | 8.42 | 99.01 | 4.49 | 2.32 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 91.01 | 9.62 | 92.42 | 0.00 | 3.52 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 89.17 | 9.90 | 105.94 | 0.16 | 3.82 |
| `ZY20210800001-H1-C13-N15-S179-s04-T4` | Knife | 81.16 | 7.00 | 85.31 | 0.00 | 2.90 |
