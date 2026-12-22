# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 41.91 | mm |
| PA-MPJPE (cam) | 8.54 | mm |
| Root Translation Error (RTE) | 46.98 | mm |
| W-MPJPE (world) | 41.91 | mm |
| WA-MPJPE (world-aligned) | 21.83 | mm |
| Hand Recall | 95.3 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | 2.43 | mm |
| Penetrating Vertex/Joint Frac | 1.69 | % |
| Contact Distance Error | 25.77 | mm |
| Contact F1 | 0.617 | — |
| Velocity Error | 0.180 | m/s |
| Acceleration Error | 4.023 | m/s² |
| Pred Jitter | 3.397 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | 42.23 | 8.82 | 46.97 | 61.91 | 4.64 | 3.00 |
| `out_of_frame` | 27 | 40.79 | 10.57 | 25.39 | 39.52 | 0.00 | — |
| `unknown` | 482 | — | — | — | 32.42 | — | — |
| `visible` | 1369 | 43.39 | 8.66 | 48.00 | 44.05 | 2.54 | 3.36 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | 50.28 | 9.32 | 52.96 | 51.14 | 5.04 | 3.21 |
| `non_contact` | 723 | 35.99 | 7.98 | 42.63 | 37.91 | 0.02 | 3.49 |
| `unknown` | 482 | — | — | — | 32.42 | — | — |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | 39.57 | 10.07 | 42.45 | 52.89 | 0.63 | 4.59 |
| `medium` | 1013 | 41.26 | 8.45 | 44.70 | 44.96 | 1.83 | 3.30 |
| `static_low` | 837 | 47.45 | 8.85 | 54.26 | 36.27 | 4.21 | 3.26 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | 41.91 | 8.54 | 46.98 | 41.46 | 2.43 | 3.40 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 38.20 | 8.39 | 38.91 | 57.72 | 3.93 | 3.42 |
| `Bowl` | 5 | 34.65 | 8.63 | 33.79 | 55.22 | 0.32 | 3.75 |
| `Kettle` | 5 | 50.36 | 8.26 | 58.06 | 31.92 | 6.70 | 3.34 |
| `Knife` | 5 | 42.32 | 8.35 | 51.74 | 18.36 | 0.30 | 3.47 |
| `Mug` | 5 | 35.89 | 8.65 | 35.90 | 41.69 | 1.35 | 3.66 |
| `ToyCar` | 5 | 50.04 | 8.96 | 63.49 | 43.85 | 1.95 | 2.75 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 92.94 | 8.35 | 95.89 | 0.24 | 3.24 |
| `ZY20210800001-H1-C5-N46-S57-s05-T2` | Bottle | 85.24 | 10.11 | 85.88 | 15.04 | 3.54 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 83.47 | 7.66 | 84.40 | 28.61 | 4.08 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 81.87 | 9.37 | 93.29 | 0.00 | 4.45 |
| `ZY20210800001-H1-C13-N15-S179-s04-T4` | Knife | 55.67 | 6.95 | 77.67 | 0.00 | 3.72 |
