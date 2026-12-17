# Evaluation Report: `ground_truth` on `hoi4d_val`

- **Clips evaluated:** 30

## Overall Metrics

| Metric | Value | Unit |
|---|---:|---|
| MPJPE (cam) | 68.77 | mm |
| PA-MPJPE (cam) | 15.49 | mm |
| Root Translation Error (RTE) | 64.59 | mm |
| W-MPJPE (world) | 68.77 | mm |
| WA-MPJPE (world-aligned) | 37.75 | mm |
| Hand Recall | 100.0 | % |
| Object Translation Error | 41.46 | mm |
| Object Rotation Error | 67.60 | deg |
| Object ADD | 52.93 | mm |
| Object ADD-S | 20.25 | mm |
| Penetration Depth (max/frame) | 1.09 | mm |
| Penetrating Vertex/Joint Frac | 0.88 | % |
| Contact Distance Error | 32.09 | mm |
| Contact F1 | 0.497 | — |
| Velocity Error | 0.153 | m/s |
| Acceleration Error | 2.542 | m/s² |
| Pred Jitter | 1.106 | m/s² |

## By Hand Occlusion / Visibility

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `occluded` | 42 | 63.50 | 14.96 | 61.89 | 61.91 | 2.63 | 1.09 |
| `out_of_frame` | 27 | 117.60 | 19.94 | 98.06 | 39.52 | 0.00 | 1.23 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.72 |
| `visible` | 1369 | 68.11 | 15.58 | 64.56 | 44.05 | 1.45 | 1.24 |

## By Contact Phase

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact` | 715 | 65.08 | 16.05 | 63.97 | 51.14 | 2.90 | 1.23 |
| `non_contact` | 723 | 72.70 | 15.25 | 66.24 | 37.91 | 0.02 | 1.23 |
| `unknown` | 482 | — | — | — | 32.42 | 0.00 | 0.72 |

## By Camera Motion Speed

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 70 | 59.17 | 18.81 | 55.52 | 52.89 | 0.82 | 3.60 |
| `medium` | 1013 | 65.86 | 15.36 | 61.53 | 44.96 | 0.76 | 1.22 |
| `static_low` | 837 | 75.35 | 15.71 | 72.42 | 36.27 | 1.51 | 0.78 |

## By Object Type

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rigid` | 30 | 68.77 | 15.49 | 64.59 | 41.46 | 1.09 | 1.11 |

## By Object Category

| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bottle` | 5 | 66.90 | 15.84 | 58.59 | 57.72 | 2.95 | 0.92 |
| `Bowl` | 5 | 58.47 | 15.40 | 51.44 | 55.22 | 0.00 | 1.26 |
| `Kettle` | 5 | 77.47 | 16.09 | 73.33 | 31.92 | 2.23 | 0.99 |
| `Knife` | 5 | 79.70 | 14.84 | 74.89 | 18.36 | 0.10 | 0.98 |
| `Mug` | 5 | 53.74 | 14.91 | 51.16 | 41.69 | 1.17 | 1.67 |
| `ToyCar` | 5 | 76.33 | 15.87 | 78.12 | 43.85 | 0.09 | 0.82 |

## Worst-5 Failure Clips

| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| `ZY20210800001-H1-C1-N24-S100-s01-T2` | ToyCar | 104.46 | 14.42 | 115.98 | 0.00 | 2.03 |
| `ZY20210800004-H4-C12-N27-S235-s01-T1` | Kettle | 98.13 | 17.02 | 103.78 | 0.00 | 2.65 |
| `ZY20210800002-H2-C12-N11-S196-s03-T2` | Kettle | 91.93 | 14.42 | 86.28 | 7.47 | 2.85 |
| `ZY20210800002-H2-C1-N32-S88-s01-T1` | ToyCar | 91.05 | 16.00 | 84.90 | 0.35 | 1.37 |
| `ZY20210800004-H4-C5-N23-S109-s04-T5` | Bottle | 90.34 | 22.81 | 79.90 | 0.00 | 2.26 |
