# Evaluation Report: `stablehand` on `hoi4d_smoke`

- **Clips evaluated:** 6

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 50.01 | mm |
| PA-MPJPE (cam) | 20.24 | mm |
| Root Translation Error (RTE) | 21.21 | mm |
| W-MPJPE (world) | 50.01 | mm |
| WA-MPJPE (world-aligned) | 34.11 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 0.87 | mm |
| Penetrating Vertex/Joint Frac | 0.89 | % |
| Contact Distance Error | 21.91 | mm |
| Contact F1 | 0.728 | — |
| Velocity Error | 0.151 | m/s |
| Acceleration Error | 2.678 | m/s² |
| Pred Jitter | 1.240 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 11 | 45.39 | 20.53 | 17.10 | — | 1.21 | 1.01 |
| `out_of_frame` | 7 | 61.89 | 15.23 | 24.56 | — | 0.00 | 1.20 |
| `unknown` | 116 | — | — | — | — | 0.00 | 1.15 |
| `visible` | 250 | 48.60 | 19.77 | 20.57 | — | 1.28 | 1.29 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 131 | 44.23 | 16.45 | 17.65 | — | 2.55 | 1.11 |
| `non_contact` | 137 | 53.20 | 22.77 | 23.28 | — | 0.00 | 1.43 |
| `unknown` | 116 | — | — | — | — | 0.00 | 1.15 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 20 | 52.27 | 17.53 | 15.22 | — | 0.68 | 1.58 |
| `medium` | 201 | 47.36 | 20.10 | 20.19 | — | 1.49 | 1.21 |
| `static_low` | 163 | 50.97 | 19.34 | 22.55 | — | 0.13 | 1.23 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 3 | 51.99 | 20.91 | 23.86 | — | 0.98 | 1.10 |
| `rigid` | 3 | 48.03 | 19.58 | 18.55 | — | 0.75 | 1.38 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 1 | 48.01 | 22.80 | 13.41 | — | 0.01 | 0.70 |
| `Chair` | 1 | 56.97 | 21.67 | 16.15 | — | 2.28 | 1.14 |
| `Knife` | 1 | 58.49 | 22.12 | 28.92 | — | 0.00 | 2.52 |
| `Laptop` | 1 | 50.74 | 21.98 | 26.49 | — | 0.26 | 1.43 |
| `Mug` | 1 | 37.60 | 13.82 | 13.32 | — | 2.25 | 0.93 |
| `TrashCan` | 1 | 48.25 | 19.06 | 28.96 | — | 0.40 | 0.72 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 58.49 | 22.12 | 28.92 | 0.00 | 4.55 |
| `ZY20210800004-H4-C20-N41-S301-s05-T3` | Chair | 56.97 | 21.67 | 16.15 | 2.28 | 3.09 |
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 50.74 | 21.98 | 26.49 | 0.26 | 2.59 |
| `ZY20210800001-H1-C14-N34-S155-s03-T1` | TrashCan | 48.25 | 19.06 | 28.96 | 0.40 | 2.25 |
| `ZY20210800002-H2-C5-N29-S263-s05-T4` | Bottle | 48.01 | 22.80 | 13.41 | 0.01 | 1.65 |
