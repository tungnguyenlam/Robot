# Evaluation Report: `wilor_stablehand_wrist` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 53.61 | mm |
| PA-MPJPE (cam) | 9.20 | mm |
| Root Translation Error (RTE) | 54.96 | mm |
| W-MPJPE (world) | 53.61 | mm |
| WA-MPJPE (world-aligned) | 26.26 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 3.67 | mm |
| Penetrating Vertex/Joint Frac | 2.76 | % |
| Contact Distance Error | 21.21 | mm |
| Contact F1 | 0.714 | — |
| Velocity Error | 0.178 | m/s |
| Acceleration Error | 3.588 | m/s² |
| Pred Jitter | 1.910 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 53.47 | 8.31 | 57.34 | — | 9.73 | 2.30 |
| `out_of_frame` | 41 | 111.99 | 13.84 | 89.36 | — | 0.14 | 3.11 |
| `unknown` | 818 | — | — | — | — | 1.37 | 0.88 |
| `visible` | 1839 | 53.47 | 9.00 | 56.42 | — | 4.59 | 2.32 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1013 | 56.61 | 9.62 | 62.23 | — | 7.97 | 2.21 |
| `non_contact` | 921 | 52.62 | 8.49 | 51.55 | — | 0.98 | 2.48 |
| `unknown` | 818 | — | — | — | — | 1.37 | 0.88 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 156 | 48.86 | 11.58 | 52.72 | — | 2.92 | 3.84 |
| `medium` | 1443 | 51.70 | 8.83 | 51.70 | — | 3.73 | 1.99 |
| `static_low` | 1153 | 60.97 | 9.10 | 67.42 | — | 3.69 | 1.56 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 52.25 | 10.25 | 54.71 | — | 6.05 | 2.17 |
| `rigid` | 30 | 54.19 | 8.74 | 55.07 | — | 2.64 | 1.80 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 59.73 | 8.60 | 61.14 | — | 5.26 | 1.53 |
| `Bowl` | 5 | 38.45 | 8.77 | 33.73 | — | 2.12 | 2.06 |
| `Chair` | 5 | 62.92 | 14.20 | 64.68 | — | 4.33 | 2.19 |
| `Kettle` | 5 | 54.67 | 8.69 | 56.28 | — | 2.86 | 1.78 |
| `Knife` | 5 | 59.69 | 8.56 | 57.09 | — | 0.13 | 1.71 |
| `Laptop` | 5 | 53.37 | 10.27 | 55.04 | — | 2.50 | 2.21 |
| `Mug` | 5 | 41.65 | 8.79 | 41.59 | — | 2.64 | 2.37 |
| `ToyCar` | 5 | 70.97 | 9.04 | 80.58 | — | 2.81 | 1.33 |
| `TrashCan` | 5 | 44.74 | 7.86 | 48.40 | — | 10.63 | 2.13 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 94.96 | 8.35 | 120.57 | 0.00 | 1.91 |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | 93.05 | 10.11 | 116.34 | 18.44 | 2.44 |
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 90.40 | 9.44 | 88.07 | 0.00 | 4.80 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 89.54 | 9.90 | 96.82 | 0.39 | 3.82 |
| `ZY20210800001-H1-C1-N21-S99-s04-T1` | ToyCar | 88.96 | 7.12 | 98.46 | 0.24 | 2.03 |
