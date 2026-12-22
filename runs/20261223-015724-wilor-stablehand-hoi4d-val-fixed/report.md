# Evaluation Report: `wilor_stablehand` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 59.28 | mm |
| PA-MPJPE (cam) | 13.66 | mm |
| Root Translation Error (RTE) | 54.96 | mm |
| W-MPJPE (world) | 59.28 | mm |
| WA-MPJPE (world-aligned) | 32.68 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 4.14 | mm |
| Penetrating Vertex/Joint Frac | 3.09 | % |
| Contact Distance Error | 22.80 | mm |
| Contact F1 | 0.675 | — |
| Velocity Error | 0.169 | m/s |
| Acceleration Error | 2.853 | m/s² |
| Pred Jitter | 1.149 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 57.61 | 11.70 | 57.34 | — | 12.23 | 1.02 |
| `out_of_frame` | 41 | 112.39 | 13.83 | 89.36 | — | 0.14 | 1.28 |
| `unknown` | 818 | — | — | — | — | 1.37 | 0.87 |
| `visible` | 1839 | 58.96 | 13.23 | 56.42 | — | 5.23 | 1.27 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1013 | 60.02 | 12.36 | 62.23 | — | 9.07 | 1.29 |
| `non_contact` | 921 | 60.09 | 14.13 | 51.55 | — | 1.18 | 1.25 |
| `unknown` | 818 | — | — | — | — | 1.37 | 0.87 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 156 | 55.22 | 12.75 | 52.72 | — | 3.21 | 2.70 |
| `medium` | 1443 | 56.91 | 13.72 | 51.70 | — | 4.25 | 1.26 |
| `static_low` | 1153 | 66.37 | 12.38 | 67.42 | — | 4.13 | 0.81 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 60.57 | 15.92 | 54.71 | — | 6.91 | 1.20 |
| `rigid` | 30 | 58.73 | 12.68 | 55.07 | — | 2.94 | 1.13 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 67.19 | 13.19 | 61.14 | — | 6.73 | 0.91 |
| `Bowl` | 5 | 43.13 | 11.81 | 33.73 | — | 2.35 | 1.31 |
| `Chair` | 5 | 74.43 | 18.88 | 64.68 | — | 4.79 | 1.47 |
| `Kettle` | 5 | 59.59 | 15.43 | 56.28 | — | 2.72 | 1.07 |
| `Knife` | 5 | 63.00 | 13.05 | 57.09 | — | 0.11 | 0.94 |
| `Laptop` | 5 | 65.76 | 17.83 | 55.04 | — | 2.54 | 1.45 |
| `Mug` | 5 | 44.03 | 12.15 | 41.59 | — | 2.54 | 1.68 |
| `ToyCar` | 5 | 75.41 | 10.46 | 80.58 | — | 3.19 | 0.86 |
| `TrashCan` | 5 | 47.05 | 12.24 | 48.40 | — | 12.56 | 0.78 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 98.73 | 14.39 | 88.07 | 0.00 | 4.37 |
| `ZY20210800003-H3-C20-N11-S284-s01-T3` | Chair | 95.46 | 20.79 | 29.98 | 0.00 | 6.45 |
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 95.40 | 7.77 | 120.57 | 0.13 | 1.42 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 94.54 | 15.91 | 98.22 | 7.46 | 2.88 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 92.23 | 17.80 | 96.82 | 0.97 | 2.87 |
