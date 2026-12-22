# Evaluation Report: `wilor` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 44.02 | mm |
| PA-MPJPE (cam) | 8.91 | mm |
| Root Translation Error (RTE) | 49.15 | mm |
| W-MPJPE (world) | 44.02 | mm |
| WA-MPJPE (world-aligned) | 22.91 | mm |
| Hand Recall | 94.4 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 3.83 | mm |
| Penetrating Vertex/Joint Frac | 2.18 | % |
| Contact Distance Error | 15.15 | mm |
| Contact F1 | 0.729 | — |
| Velocity Error | 0.199 | m/s |
| Acceleration Error | 4.406 | m/s² |
| Pred Jitter | 3.609 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 40.21 | 8.26 | 46.40 | — | 8.59 | 3.04 |
| `out_of_frame` | 2 | 48.40 | 16.03 | 24.54 | — | 0.00 | — |
| `visible` | 1797 | 44.56 | 8.90 | 49.37 | — | 3.77 | 3.51 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1011 | 50.07 | 9.58 | 53.52 | — | 7.10 | 3.43 |
| `non_contact` | 842 | 37.70 | 8.07 | 44.17 | — | 0.08 | 3.58 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 109 | 50.21 | 11.42 | 53.98 | — | 3.76 | 5.46 |
| `medium` | 1116 | 42.86 | 8.65 | 46.50 | — | 3.19 | 3.42 |
| `static_low` | 628 | 46.24 | 8.87 | 53.36 | — | 5.21 | 3.29 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 48.88 | 9.76 | 54.17 | — | 5.96 | 4.10 |
| `rigid` | 30 | 41.91 | 8.54 | 46.98 | — | 2.91 | 3.40 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 38.20 | 8.39 | 38.91 | — | 5.64 | 3.42 |
| `Bowl` | 5 | 34.65 | 8.63 | 33.79 | — | 1.94 | 3.75 |
| `Chair` | 5 | 63.70 | 13.22 | 69.97 | — | 7.45 | 6.00 |
| `Kettle` | 5 | 50.36 | 8.26 | 58.06 | — | 4.93 | 3.34 |
| `Knife` | 5 | 42.32 | 8.35 | 51.74 | — | 0.38 | 3.47 |
| `Laptop` | 5 | 56.63 | 9.82 | 55.15 | — | 3.17 | 4.24 |
| `Mug` | 5 | 35.89 | 8.65 | 35.90 | — | 2.32 | 3.66 |
| `ToyCar` | 5 | 50.04 | 8.96 | 63.49 | — | 2.26 | 2.75 |
| `TrashCan` | 5 | 32.24 | 7.63 | 43.71 | — | 7.87 | 2.81 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 106.56 | 9.26 | 109.95 | 0.15 | 5.43 |
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 92.94 | 8.35 | 95.89 | 0.00 | 3.24 |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | 85.24 | 10.11 | 85.88 | 20.36 | 3.54 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 83.47 | 7.66 | 84.40 | 20.19 | 4.08 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 81.87 | 9.37 | 93.29 | 0.00 | 4.45 |
