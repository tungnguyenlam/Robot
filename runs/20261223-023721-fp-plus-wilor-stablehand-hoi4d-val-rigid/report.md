# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 58.73 | mm |
| PA-MPJPE (cam) | 12.68 | mm |
| Root Translation Error (RTE) | 55.07 | mm |
| W-MPJPE (world) | 58.73 | mm |
| WA-MPJPE (world-aligned) | 31.31 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | 1.80 | mm |
| Penetrating Vertex/Joint Frac | 1.66 | % |
| Contact Distance Error | 28.63 | mm |
| Contact F1 | 0.530 | — |
| Velocity Error | 0.150 | m/s |
| Acceleration Error | 2.553 | m/s² |
| Pred Jitter | 1.128 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | 61.64 | 12.25 | 59.17 | 61.91 | 4.94 | 1.04 |
| `out_of_frame` | 27 | 115.76 | 13.06 | 97.71 | 39.52 | 0.00 | 1.19 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.79 |
| `visible` | 1369 | 59.61 | 12.40 | 56.60 | 44.05 | 2.37 | 1.25 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | 60.61 | 11.67 | 61.31 | 51.14 | 4.54 | 1.25 |
| `non_contact` | 723 | 60.84 | 13.15 | 53.62 | 37.91 | 0.30 | 1.23 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.79 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | 45.76 | 11.16 | 41.84 | 52.89 | 0.83 | 3.55 |
| `medium` | 1013 | 56.02 | 12.68 | 50.43 | 44.96 | 1.57 | 1.23 |
| `static_low` | 837 | 70.66 | 12.13 | 71.35 | 36.27 | 2.16 | 0.82 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | 58.73 | 12.68 | 55.07 | 41.46 | 1.80 | 1.13 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 67.19 | 13.19 | 61.14 | 57.72 | 4.36 | 0.91 |
| `Bowl` | 5 | 43.13 | 11.81 | 33.73 | 55.22 | 0.16 | 1.31 |
| `Kettle` | 5 | 59.59 | 15.43 | 56.28 | 31.92 | 3.39 | 1.07 |
| `Knife` | 5 | 63.00 | 13.05 | 57.09 | 18.36 | 0.06 | 0.94 |
| `Mug` | 5 | 44.03 | 12.15 | 41.59 | 41.69 | 1.60 | 1.68 |
| `ToyCar` | 5 | 75.41 | 10.46 | 80.58 | 43.85 | 1.24 | 0.86 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 98.73 | 14.39 | 88.07 | 0.01 | 4.37 |
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 95.40 | 7.77 | 120.57 | 1.29 | 1.42 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 94.54 | 15.91 | 98.22 | 10.71 | 2.88 |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | 90.57 | 11.73 | 116.34 | 18.65 | 1.66 |
| `ZY20210800003-H3-C1-N48-S83-s05-T1` | ToyCar | 86.74 | 8.82 | 107.51 | 0.00 | 2.69 |
