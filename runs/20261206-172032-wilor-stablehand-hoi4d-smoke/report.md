# Evaluation Report: `wilor_stablehand` on `hoi4d_smoke`

- **Clips evaluated:** 6

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 71.24 | mm |
| PA-MPJPE (cam) | 15.05 | mm |
| Root Translation Error (RTE) | 67.07 | mm |
| W-MPJPE (world) | 71.24 | mm |
| WA-MPJPE (world-aligned) | 42.68 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 1.68 | mm |
| Penetrating Vertex/Joint Frac | 1.08 | % |
| Contact Distance Error | 21.67 | mm |
| Contact F1 | 0.569 | — |
| Velocity Error | 0.177 | m/s |
| Acceleration Error | 2.796 | m/s² |
| Pred Jitter | 1.133 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 11 | 56.73 | 13.95 | 52.62 | — | 4.72 | 1.39 |
| `out_of_frame` | 7 | 119.99 | 18.92 | 100.83 | — | 0.00 | 1.08 |
| `unknown` | 116 | — | — | — | — | 0.00 | 0.65 |
| `visible` | 250 | 68.56 | 14.98 | 64.76 | — | 2.38 | 1.34 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 131 | 69.40 | 15.62 | 71.44 | — | 4.35 | 1.28 |
| `non_contact` | 137 | 69.43 | 14.48 | 59.25 | — | 0.56 | 1.39 |
| `unknown` | 116 | — | — | — | — | 0.00 | 0.65 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 20 | 70.87 | 14.36 | 73.35 | — | 3.86 | 2.32 |
| `medium` | 201 | 69.14 | 15.31 | 62.94 | — | 1.78 | 1.26 |
| `static_low` | 163 | 69.62 | 14.64 | 67.87 | — | 1.30 | 0.84 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 3 | 81.35 | 14.39 | 81.08 | — | 1.42 | 1.33 |
| `rigid` | 3 | 61.14 | 15.71 | 53.07 | — | 1.95 | 0.94 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 1 | 46.96 | 13.96 | 37.56 | — | 2.56 | 0.81 |
| `Chair` | 1 | 70.04 | 14.17 | 67.72 | — | 2.90 | 1.54 |
| `Knife` | 1 | 85.69 | 18.01 | 76.01 | — | 0.00 | 1.05 |
| `Laptop` | 1 | 100.22 | 17.42 | 90.81 | — | 1.36 | 1.75 |
| `Mug` | 1 | 50.78 | 15.16 | 45.63 | — | 3.28 | 0.96 |
| `TrashCan` | 1 | 73.78 | 11.59 | 84.73 | — | 0.00 | 0.69 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 100.22 | 17.42 | 90.81 | 1.36 | 2.98 |
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 85.69 | 18.01 | 76.01 | 0.00 | 4.22 |
| `ZY20210800001-H1-C14-N34-S155-s03-T1` | TrashCan | 73.78 | 11.59 | 84.73 | 0.00 | 2.41 |
| `ZY20210800004-H4-C20-N41-S301-s05-T3` | Chair | 70.04 | 14.17 | 67.72 | 2.90 | 3.48 |
| `ZY20210800002-H2-C2-N39-S30-s05-T3` | Mug | 50.78 | 15.16 | 45.63 | 3.28 | 1.91 |
