# Evaluation Report: `wilor_stablehand` on `hoi4d_val`

- **Clips evaluated:** 45

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 59.17 | mm |
| PA-MPJPE (cam) | 13.66 | mm |
| Root Translation Error (RTE) | 54.93 | mm |
| W-MPJPE (world) | 59.17 | mm |
| WA-MPJPE (world-aligned) | 32.66 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 2.21 | mm |
| Penetrating Vertex/Joint Frac | 1.48 | % |
| Contact Distance Error | 23.58 | mm |
| Contact F1 | 0.659 | — |
| Velocity Error | 0.169 | m/s |
| Acceleration Error | 2.853 | m/s² |
| Pred Jitter | 1.149 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 54 | 48.28 | 11.70 | 48.65 | — | 7.52 | 1.02 |
| `out_of_frame` | 41 | 119.04 | 13.83 | 91.26 | — | 0.15 | 1.28 |
| `unknown` | 818 | — | — | — | — | 0.28 | 0.87 |
| `visible` | 1839 | 56.79 | 13.23 | 54.91 | — | 2.96 | 1.27 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 1013 | 56.03 | 12.36 | 57.99 | — | 5.47 | 1.29 |
| `non_contact` | 921 | 59.90 | 14.13 | 52.77 | — | 0.34 | 1.25 |
| `unknown` | 818 | — | — | — | — | 0.28 | 0.87 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 156 | 65.00 | 12.75 | 58.83 | — | 2.17 | 2.70 |
| `medium` | 1443 | 56.25 | 13.72 | 51.68 | — | 2.19 | 1.26 |
| `static_low` | 1153 | 59.49 | 12.38 | 61.62 | — | 2.25 | 0.81 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 15 | 65.20 | 15.92 | 56.73 | — | 3.24 | 1.20 |
| `rigid` | 30 | 56.56 | 12.68 | 54.15 | — | 1.77 | 1.13 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 53.37 | 13.19 | 47.67 | — | 5.08 | 0.91 |
| `Bowl` | 5 | 45.90 | 11.81 | 36.10 | — | 1.09 | 1.31 |
| `Chair` | 5 | 89.40 | 18.88 | 73.58 | — | 3.25 | 1.47 |
| `Kettle` | 5 | 63.33 | 15.43 | 60.17 | — | 1.84 | 1.07 |
| `Knife` | 5 | 71.58 | 13.05 | 67.48 | — | 0.00 | 0.94 |
| `Laptop` | 5 | 69.49 | 17.83 | 58.32 | — | 2.23 | 1.45 |
| `Mug` | 5 | 40.07 | 12.15 | 37.56 | — | 1.55 | 1.68 |
| `ToyCar` | 5 | 65.11 | 10.46 | 75.91 | — | 1.02 | 0.86 |
| `TrashCan` | 5 | 46.39 | 12.24 | 45.03 | — | 4.25 | 0.78 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C20-N11-S284-s01-T3` | Chair | 149.70 | 20.79 | 72.98 | 0.00 | 6.45 |
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | 116.35 | 10.87 | 99.01 | 1.95 | 2.00 |
| `ZY20210800004-H4-C5-N23-S109-s04-T5` | Bottle | 100.26 | 17.07 | 71.72 | 3.96 | 2.19 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 96.66 | 13.49 | 92.42 | 0.00 | 2.70 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 92.70 | 17.80 | 105.94 | 0.00 | 2.87 |
