# Evaluation Report: `wilor_stablehand` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 70.48 | mm |
| PA-MPJPE (cam) | 15.50 | mm |
| Root Translation Error (RTE) | 65.84 | mm |
| W-MPJPE (world) | 70.48 | mm |
| WA-MPJPE (world-aligned) | 38.87 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 2.17 | mm |
| Penetrating Vertex/Joint Frac | 1.39 | % |
| Contact Distance Error | 22.48 | mm |
| Contact F1 | 0.650 | — |
| Velocity Error | 0.176 | m/s |
| Acceleration Error | 2.853 | m/s² |
| Pred Jitter | 1.147 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 62.26 | 14.61 | 59.90 | — | 5.78 | 1.05 |
| `out_of_frame` | 41 | 114.94 | 19.68 | 96.40 | — | 0.00 | 1.31 |
| `unknown` | 818 | — | — | — | — | 1.26 | 0.83 |
| `visible` | 1839 | 68.45 | 15.52 | 64.64 | — | 2.52 | 1.28 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1013 | 65.40 | 15.92 | 64.46 | — | 4.34 | 1.28 |
| `non_contact` | 921 | 73.51 | 15.22 | 65.98 | — | 0.60 | 1.27 |
| `unknown` | 818 | — | — | — | — | 1.26 | 0.83 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 156 | 67.17 | 17.87 | 65.45 | — | 2.26 | 2.69 |
| `medium` | 1443 | 67.16 | 15.37 | 62.47 | — | 1.95 | 1.27 |
| `static_low` | 1153 | 73.29 | 15.58 | 69.87 | — | 2.44 | 0.80 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 74.43 | 15.53 | 68.71 | — | 3.65 | 1.24 |
| `rigid` | 30 | 68.77 | 15.49 | 64.59 | — | 1.53 | 1.11 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 66.90 | 15.84 | 58.59 | — | 3.56 | 0.92 |
| `Bowl` | 5 | 58.47 | 15.40 | 51.44 | — | 1.10 | 1.26 |
| `Chair` | 5 | 91.41 | 15.28 | 89.21 | — | 2.32 | 1.41 |
| `Kettle` | 5 | 77.47 | 16.09 | 73.33 | — | 1.33 | 0.99 |
| `Knife` | 5 | 79.70 | 14.84 | 74.89 | — | 0.06 | 0.98 |
| `Laptop` | 5 | 76.30 | 17.46 | 68.35 | — | 1.11 | 1.57 |
| `Mug` | 5 | 53.74 | 14.91 | 51.16 | — | 2.03 | 1.67 |
| `ToyCar` | 5 | 76.33 | 15.87 | 78.12 | — | 1.11 | 0.82 |
| `TrashCan` | 5 | 62.39 | 13.74 | 56.77 | — | 6.98 | 0.81 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C20-N11-S284-s01-T3` | Chair | 132.76 | 17.48 | 112.89 | 0.00 | 6.32 |
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | 104.46 | 14.42 | 115.98 | 0.00 | 2.03 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 100.22 | 17.42 | 90.81 | 1.36 | 2.98 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 98.13 | 17.02 | 103.78 | 0.00 | 2.65 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 91.93 | 14.42 | 86.28 | 3.91 | 2.85 |
