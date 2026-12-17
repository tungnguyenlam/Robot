# Evaluation Report: `wilor` on `hoi4d_smoke`

- **Clips evaluated:** 6

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 49.13 | mm |
| PA-MPJPE (cam) | 9.06 | mm |
| Root Translation Error (RTE) | 57.80 | mm |
| W-MPJPE (world) | 49.13 | mm |
| WA-MPJPE (world-aligned) | 24.85 | mm |
| Hand Recall | 94.9 | % |
| Object Translation Error | — | mm |
| Object Rotation Error | — | deg |
| Object ADD | — | mm |
| Object ADD-S | — | mm |
| Penetration Depth (max/frame) | 2.15 | mm |
| Penetrating Vertex/Joint Frac | 1.53 | % |
| Contact Distance Error | 23.92 | mm |
| Contact F1 | 0.581 | — |
| Velocity Error | 0.228 | m/s |
| Acceleration Error | 4.978 | m/s² |
| Pred Jitter | 4.268 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 11 | 34.59 | 7.34 | 41.25 | — | 4.10 | 2.74 |
| `visible` | 246 | 47.88 | 9.26 | 56.37 | — | 2.24 | 4.18 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 131 | 56.86 | 10.21 | 69.25 | — | 4.52 | 4.34 |
| `non_contact` | 126 | 37.46 | 8.12 | 41.77 | — | 0.04 | 3.88 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 20 | 65.54 | 11.48 | 87.38 | — | 6.62 | 7.80 |
| `medium` | 161 | 48.98 | 9.24 | 55.43 | — | 1.98 | 3.66 |
| `static_low` | 76 | 38.99 | 8.46 | 48.00 | — | 1.91 | 4.11 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `articulated` | 3 | 68.19 | 9.58 | 83.93 | — | 2.25 | 4.78 |
| `rigid` | 3 | 30.08 | 8.54 | 31.66 | — | 2.05 | 3.75 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 1 | 18.90 | 5.87 | 25.19 | — | 1.98 | 3.68 |
| `Chair` | 1 | 56.61 | 12.45 | 77.95 | — | 6.54 | 6.78 |
| `Knife` | 1 | 41.49 | 9.29 | 34.34 | — | 0.00 | 4.67 |
| `Laptop` | 1 | 97.35 | 9.26 | 112.96 | — | 0.13 | 5.02 |
| `Mug` | 1 | 29.84 | 10.45 | 35.44 | — | 4.17 | 2.92 |
| `TrashCan` | 1 | 50.61 | 7.04 | 60.89 | — | 0.06 | 2.55 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C3-N14-S353-s02-T1` | Laptop | 97.35 | 9.26 | 112.96 | 0.13 | 5.29 |
| `ZY20210800004-H4-C20-N41-S301-s05-T3` | Chair | 56.61 | 12.45 | 77.95 | 6.54 | 7.92 |
| `ZY20210800001-H1-C14-N34-S155-s03-T1` | TrashCan | 50.61 | 7.04 | 60.89 | 0.06 | 3.46 |
| `ZY20210800003-H3-C13-N31-S200-s02-T2` | Knife | 41.49 | 9.29 | 34.34 | 0.00 | 6.24 |
| `ZY20210800002-H2-C2-N39-S30-s05-T3` | Mug | 29.84 | 10.45 | 35.44 | 4.17 | 3.34 |
