# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | — | mm |
| PA-MPJPE (cam) | — | mm |
| Root Translation Error (RTE) | — | mm |
| W-MPJPE (world) | — | mm |
| WA-MPJPE (world-aligned) | — | mm |
| Hand Recall | 0.0 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | — | mm |
| Penetrating Vertex/Joint Frac | — | % |
| Contact Distance Error | — | mm |
| Contact F1 | — | — |
| Velocity Error | — | m/s |
| Acceleration Error | — | m/s² |
| Pred Jitter | — | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | — | — | — | 61.91 | — | — |
| `out_of_frame` | 27 | — | — | — | 39.52 | — | — |
| `unknown` | 482 | — | — | — | 32.42 | — | — |
| `visible` | 1369 | — | — | — | 44.05 | — | — |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | — | — | — | 51.14 | — | — |
| `non_contact` | 723 | — | — | — | 37.91 | — | — |
| `unknown` | 482 | — | — | — | 32.42 | — | — |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | — | — | — | 52.89 | — | — |
| `medium` | 1013 | — | — | — | 44.96 | — | — |
| `static_low` | 837 | — | — | — | 36.27 | — | — |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | — | — | — | 41.46 | — | — |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | — | — | — | 57.72 | — | — |
| `Bowl` | 5 | — | — | — | 55.22 | — | — |
| `Kettle` | 5 | — | — | — | 31.92 | — | — |
| `Knife` | 5 | — | — | — | 18.36 | — | — |
| `Mug` | 5 | — | — | — | 41.69 | — | — |
| `ToyCar` | 5 | — | — | — | 43.85 | — | — |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C5-N39-S268-s05-T6` | Bottle | — | — | — | — | — |
| `ZY20210800002-H2-C7-N16-S64-s03-T1` | Bowl | — | — | — | — | — |
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | — | — | — | — | — |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | — | — | — | — | — |
| `ZY20210800002-H2-C2-N39-S30-s05-T3` | Mug | — | — | — | — | — |
