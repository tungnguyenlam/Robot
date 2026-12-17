# Evaluation Report: `wilor` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 47.85 | mm |
| PA-MPJPE (cam) | 8.91 | mm |
| Root Translation Error (RTE) | 54.16 | mm |
| W-MPJPE (world) | 47.85 | mm |
| WA-MPJPE (world-aligned) | 23.92 | mm |
| Hand Recall | 94.4 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 3.26 | mm |
| Penetrating Vertex/Joint Frac | 2.01 | % |
| Contact Distance Error | 19.00 | mm |
| Contact F1 | 0.733 | — |
| Velocity Error | 0.196 | m/s |
| Acceleration Error | 4.352 | m/s² |
| Pred Jitter | 3.527 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 42.34 | 8.26 | 51.20 | — | 7.31 | 2.99 |
| `out_of_frame` | 2 | 62.21 | 16.03 | 33.52 | — | 0.00 | — |
| `visible` | 1797 | 47.74 | 8.90 | 55.08 | — | 3.20 | 3.43 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1011 | 49.39 | 9.58 | 58.80 | — | 6.00 | 3.38 |
| `non_contact` | 842 | 45.46 | 8.07 | 50.33 | — | 0.11 | 3.46 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 109 | 52.49 | 11.42 | 58.13 | — | 2.72 | 5.34 |
| `medium` | 1116 | 46.53 | 8.65 | 51.94 | — | 2.83 | 3.35 |
| `static_low` | 628 | 48.66 | 8.87 | 59.76 | — | 4.30 | 3.21 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 53.57 | 9.76 | 59.16 | — | 5.54 | 4.00 |
| `rigid` | 30 | 45.37 | 8.54 | 51.99 | — | 2.27 | 3.32 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 38.37 | 8.39 | 44.86 | — | 3.81 | 3.33 |
| `Bowl` | 5 | 36.51 | 8.63 | 38.76 | — | 1.75 | 3.66 |
| `Chair` | 5 | 69.75 | 13.22 | 76.37 | — | 6.28 | 5.83 |
| `Kettle` | 5 | 52.11 | 8.26 | 59.05 | — | 3.17 | 3.25 |
| `Knife` | 5 | 51.82 | 8.35 | 53.44 | — | 0.16 | 3.40 |
| `Laptop` | 5 | 58.04 | 9.82 | 62.12 | — | 3.34 | 4.16 |
| `Mug` | 5 | 36.47 | 8.66 | 40.54 | — | 2.05 | 3.64 |
| `ToyCar` | 5 | 56.96 | 8.96 | 75.30 | — | 2.67 | 2.65 |
| `TrashCan` | 5 | 39.39 | 7.63 | 45.87 | — | 7.31 | 2.75 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C20-N11-S284-s01-T3` | Chair | 99.78 | 12.47 | 72.83 | 0.00 | 7.91 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 97.35 | 9.26 | 112.96 | 0.13 | 5.29 |
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | 92.58 | 8.42 | 99.24 | 4.23 | 3.08 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 87.05 | 9.37 | 88.35 | 0.00 | 4.45 |
| `ZY20210800001-H1-C13-N15-S179-s04-T4` | Knife | 76.73 | 6.95 | 82.06 | 0.00 | 3.67 |
