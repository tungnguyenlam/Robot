# Evaluation Report: `wilor_stablehand_wrist` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 48.27 | mm |
| PA-MPJPE (cam) | 9.20 | mm |
| Root Translation Error (RTE) | 50.65 | mm |
| W-MPJPE (world) | 48.27 | mm |
| WA-MPJPE (world-aligned) | 25.44 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 2.53 | mm |
| Penetrating Vertex/Joint Frac | 1.56 | % |
| Contact Distance Error | 18.05 | mm |
| Contact F1 | 0.722 | — |
| Velocity Error | 0.191 | m/s |
| Acceleration Error | 3.840 | m/s² |
| Pred Jitter | 2.054 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 38.38 | 8.31 | 43.11 | — | 8.25 | 2.31 |
| `out_of_frame` | 41 | 128.67 | 13.84 | 97.78 | — | 0.19 | 5.20 |
| `unknown` | 818 | — | — | — | — | 0.23 | 0.88 |
| `visible` | 1839 | 46.32 | 9.00 | 49.74 | — | 3.44 | 2.49 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1013 | 49.18 | 9.62 | 52.31 | — | 6.47 | 2.25 |
| `non_contact` | 921 | 46.38 | 8.49 | 48.65 | — | 0.25 | 2.86 |
| `unknown` | 818 | — | — | — | — | 0.23 | 0.88 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 156 | 51.75 | 11.58 | 52.96 | — | 2.67 | 4.06 |
| `medium` | 1443 | 45.08 | 8.83 | 46.60 | — | 2.44 | 2.13 |
| `static_low` | 1153 | 52.02 | 9.10 | 57.10 | — | 2.63 | 1.71 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 53.33 | 10.25 | 54.21 | — | 3.36 | 2.31 |
| `rigid` | 30 | 46.08 | 8.74 | 49.11 | — | 2.18 | 1.94 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 43.78 | 8.60 | 41.40 | — | 4.72 | 1.68 |
| `Bowl` | 5 | 36.11 | 8.77 | 30.75 | — | 1.37 | 2.32 |
| `Chair` | 5 | 74.51 | 14.20 | 71.79 | — | 3.84 | 2.33 |
| `Kettle` | 5 | 52.88 | 8.69 | 58.77 | — | 2.49 | 1.95 |
| `Knife` | 5 | 57.22 | 8.56 | 65.80 | — | 0.06 | 1.75 |
| `Laptop` | 5 | 57.80 | 10.27 | 53.37 | — | 2.58 | 2.31 |
| `Mug` | 5 | 33.34 | 8.79 | 31.65 | — | 1.96 | 2.50 |
| `ToyCar` | 5 | 53.16 | 9.04 | 66.28 | — | 2.46 | 1.45 |
| `TrashCan` | 5 | 36.15 | 7.86 | 44.51 | — | 3.85 | 2.30 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 109.40 | 9.90 | 107.12 | 0.15 | 4.10 |
| `ZY20210800003-H3-C20-N11-S284-s01-T3` | Chair | 100.07 | 15.32 | 71.26 | 0.00 | 14.89 |
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 91.60 | 8.35 | 94.60 | 0.00 | 1.95 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 86.75 | 8.15 | 88.98 | 9.27 | 4.56 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 85.86 | 9.62 | 96.80 | 0.00 | 3.77 |
