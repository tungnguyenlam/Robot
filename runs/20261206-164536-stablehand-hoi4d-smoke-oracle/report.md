# Evaluation Report: `stablehand` on `hoi4d_smoke`

- **Clips evaluated:** 6

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 44.60 | mm |
| PA-MPJPE (cam) | 15.10 | mm |
| Root Translation Error (RTE) | 22.94 | mm |
| W-MPJPE (world) | 44.60 | mm |
| WA-MPJPE (world-aligned) | 35.53 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 1.10 | mm |
| Penetrating Vertex/Joint Frac | 0.51 | % |
| Contact Distance Error | 17.61 | mm |
| Contact F1 | 0.797 | — |
| Velocity Error | 0.150 | m/s |
| Acceleration Error | 2.720 | m/s² |
| Pred Jitter | 1.282 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 11 | 39.90 | 15.55 | 20.74 | — | 2.26 | 1.12 |
| `out_of_frame` | 7 | 48.25 | 18.23 | 29.40 | — | 0.00 | 1.27 |
| `unknown` | 116 | — | — | — | — | 0.00 | 1.13 |
| `visible` | 250 | 42.90 | 15.12 | 22.22 | — | 1.60 | 1.36 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 131 | 33.66 | 15.70 | 21.41 | — | 3.14 | 1.19 |
| `non_contact` | 137 | 51.76 | 14.75 | 23.24 | — | 0.10 | 1.49 |
| `unknown` | 116 | — | — | — | — | 0.00 | 1.13 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 20 | 33.57 | 12.67 | 17.60 | — | 1.37 | 1.85 |
| `medium` | 201 | 42.08 | 15.55 | 20.76 | — | 1.68 | 1.27 |
| `static_low` | 163 | 46.94 | 15.17 | 26.78 | — | 0.37 | 1.23 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 3 | 47.33 | 13.99 | 24.84 | — | 0.94 | 1.19 |
| `rigid` | 3 | 41.87 | 16.21 | 21.04 | — | 1.27 | 1.37 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 1 | 47.52 | 14.20 | 22.56 | — | 0.11 | 0.68 |
| `Chair` | 1 | 50.69 | 12.63 | 18.42 | — | 1.91 | 1.39 |
| `Knife` | 1 | 52.16 | 17.86 | 25.23 | — | 0.54 | 2.48 |
| `Laptop` | 1 | 53.41 | 15.97 | 16.36 | — | 0.92 | 1.39 |
| `Mug` | 1 | 25.92 | 16.57 | 15.34 | — | 3.15 | 0.95 |
| `TrashCan` | 1 | 37.89 | 13.37 | 39.75 | — | 0.00 | 0.81 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 53.41 | 15.97 | 16.36 | 0.92 | 2.60 |
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 52.16 | 17.86 | 25.23 | 0.54 | 4.51 |
| `ZY20210800004-H4-C20-N41-S301-s05-T3` | Chair | 50.69 | 12.63 | 18.42 | 1.91 | 3.26 |
| `ZY20210800002-H2-C5-N29-S263-s05-T4` | Bottle | 47.52 | 14.20 | 22.56 | 0.11 | 1.65 |
| `ZY20210800001-H1-C14-N34-S155-s03-T1` | TrashCan | 37.89 | 13.37 | 39.75 | 0.00 | 2.35 |
