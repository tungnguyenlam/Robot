# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 54.19 | mm |
| PA-MPJPE (cam) | 8.74 | mm |
| Root Translation Error (RTE) | 55.07 | mm |
| W-MPJPE (world) | 54.19 | mm |
| WA-MPJPE (world-aligned) | 25.07 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | 1.98 | mm |
| Penetrating Vertex/Joint Frac | 1.70 | % |
| Contact Distance Error | 25.82 | mm |
| Contact F1 | 0.584 | — |
| Velocity Error | 0.156 | m/s |
| Acceleration Error | 3.125 | m/s² |
| Pred Jitter | 1.797 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | 56.50 | 8.83 | 59.17 | 61.91 | 4.83 | 2.15 |
| `out_of_frame` | 27 | 115.17 | 13.09 | 97.71 | 39.52 | 0.00 | 2.78 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.82 |
| `visible` | 1369 | 54.70 | 8.74 | 56.60 | 44.05 | 2.63 | 2.10 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | 57.99 | 9.36 | 61.31 | 51.14 | 5.08 | 1.87 |
| `non_contact` | 723 | 53.82 | 8.28 | 53.62 | 37.91 | 0.24 | 2.36 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.82 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | 41.07 | 10.06 | 41.84 | 52.89 | 0.99 | 4.69 |
| `medium` | 1013 | 51.89 | 8.59 | 50.43 | 44.96 | 1.60 | 1.96 |
| `static_low` | 837 | 64.62 | 9.04 | 71.35 | 36.27 | 2.53 | 1.38 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | 54.19 | 8.74 | 55.07 | 41.46 | 1.98 | 1.80 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 59.73 | 8.60 | 61.14 | 57.72 | 4.38 | 1.53 |
| `Bowl` | 5 | 38.45 | 8.77 | 33.73 | 55.22 | 0.18 | 2.06 |
| `Kettle` | 5 | 54.67 | 8.69 | 56.28 | 31.92 | 3.00 | 1.78 |
| `Knife` | 5 | 59.69 | 8.56 | 57.09 | 18.36 | 0.04 | 1.71 |
| `Mug` | 5 | 41.65 | 8.79 | 41.59 | 41.69 | 1.93 | 2.37 |
| `ToyCar` | 5 | 70.97 | 9.04 | 80.58 | 43.85 | 2.38 | 1.33 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 94.96 | 8.35 | 120.57 | 2.44 | 1.91 |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | 93.05 | 10.11 | 116.34 | 15.70 | 2.44 |
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 90.40 | 9.44 | 88.07 | 0.01 | 4.80 |
| `ZY20210800001-H1-C1-N21-S99-s04-T1` | ToyCar | 88.96 | 7.12 | 98.46 | 3.34 | 2.03 |
| `ZY20210800003-H3-C1-N48-S83-s05-T1` | ToyCar | 85.93 | 9.26 | 107.51 | 0.02 | 2.94 |
