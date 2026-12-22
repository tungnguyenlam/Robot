# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 46.08 | mm |
| PA-MPJPE (cam) | 8.74 | mm |
| Root Translation Error (RTE) | 49.11 | mm |
| W-MPJPE (world) | 46.08 | mm |
| WA-MPJPE (world-aligned) | 24.05 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | 1.68 | mm |
| Penetrating Vertex/Joint Frac | 1.10 | % |
| Contact Distance Error | 27.53 | mm |
| Contact F1 | 0.527 | — |
| Velocity Error | 0.165 | m/s |
| Acceleration Error | 3.299 | m/s² |
| Pred Jitter | 1.943 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | 41.29 | 8.83 | 43.40 | 61.91 | 4.96 | 2.14 |
| `out_of_frame` | 27 | 126.46 | 13.09 | 100.59 | 39.52 | 0.00 | 5.16 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.82 |
| `visible` | 1369 | 45.70 | 8.74 | 49.01 | 44.05 | 2.21 | 2.26 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | 50.15 | 9.36 | 52.38 | 51.14 | 4.51 | 1.94 |
| `non_contact` | 723 | 44.05 | 8.28 | 47.27 | 37.91 | 0.01 | 2.68 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.82 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | 41.02 | 10.06 | 42.01 | 52.89 | 0.45 | 4.99 |
| `medium` | 1013 | 43.59 | 8.59 | 44.99 | 44.96 | 1.37 | 2.10 |
| `static_low` | 837 | 53.78 | 9.04 | 58.98 | 36.27 | 2.17 | 1.52 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | 46.08 | 8.74 | 49.11 | 41.46 | 1.68 | 1.94 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 43.78 | 8.60 | 41.40 | 57.72 | 2.91 | 1.68 |
| `Bowl` | 5 | 36.11 | 8.77 | 30.75 | 55.22 | 0.06 | 2.32 |
| `Kettle` | 5 | 52.88 | 8.69 | 58.77 | 31.92 | 3.37 | 1.95 |
| `Knife` | 5 | 57.22 | 8.56 | 65.80 | 18.36 | 0.03 | 1.75 |
| `Mug` | 5 | 33.34 | 8.79 | 31.65 | 41.69 | 1.49 | 2.50 |
| `ToyCar` | 5 | 53.16 | 9.04 | 66.28 | 43.85 | 2.23 | 1.45 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 91.60 | 8.35 | 94.60 | 0.24 | 1.95 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 86.75 | 8.15 | 88.98 | 13.52 | 4.56 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 85.86 | 9.62 | 96.80 | 0.00 | 3.77 |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | 85.26 | 10.11 | 85.94 | 11.74 | 2.66 |
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 69.92 | 9.44 | 71.65 | 0.14 | 4.70 |
