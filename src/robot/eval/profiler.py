"""Stratified bottleneck profiler and Markdown/JSON report generator for Month 2 baselines.

Buckets per-frame and per-clip metrics by:
1. Hand occlusion / visibility (``visible``, ``occluded``, ``out_of_frame``)
2. Contact phase (``contact``, ``non_contact``)
3. Camera motion speed (``static_low``, ``medium``, ``high``, ``unknown``)
4. Object structure / category (``rigid`` vs ``articulated``, per-category)
Plus worst-k failure clips ranking and ``metrics.json`` / ``report.md`` output.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from robot.data.contact import DEFAULT_THRESHOLD_M, hand_object_contact
from robot.data.geometry import project
from robot.data.schema import HAND_SIDES, Annotations, Clip
from robot.eval.metrics import ClipEvalResult, rotation_error_deg

DEFAULT_CAMERA_MOTION_BUCKETS = {
    "low_linear_mps": 0.05,
    "high_linear_mps": 0.20,
    "low_angular_dps": 5.0,
    "high_angular_dps": 20.0,
}

PROFILE_FRAME_KEYS = (
    "mpjpe_m",
    "pa_mpjpe_m",
    "rte_m",
    "w_mpjpe_m",
    "obj_trans_err_m",
    "obj_rot_err_deg",
    "obj_add_m",
    "penetration_depth_m",
    "penetration_frac",
    "vel_err_mps",
    "acc_err_mps2",
    "jitter_mps2",
)


def _clean_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to strict JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-6 else 0.0


def _frame_size(clip: Clip | None) -> tuple[int, int] | None:
    if clip is None:
        return None
    if clip.frames is not None:
        return int(clip.frames.shape[2]), int(clip.frames.shape[1])
    if clip.meta.width and clip.meta.height:
        return int(clip.meta.width), int(clip.meta.height)
    return None


def compute_frame_strata(
    gt: Annotations,
    clip: Clip | None = None,
    *,
    contact_threshold: float = DEFAULT_THRESHOLD_M,
    occlusion_iou_threshold: float = 0.15,
    camera_motion_buckets: dict[str, float] | None = None,
) -> dict[int, dict[str, str]]:
    """Assign each frame ``t`` to its stratification buckets: ``occlusion``, ``contact_phase``,
    and ``camera_motion``."""
    T = gt.num_frames
    cm_cfg = {**DEFAULT_CAMERA_MOTION_BUCKETS, **(camera_motion_buckets or {})}
    wh = _frame_size(clip)
    K = clip.K if clip is not None else None

    # 1. Contact phase per frame.
    gt_c, gt_d = hand_object_contact(gt, threshold=contact_threshold)
    has_c = np.isfinite(gt_d).any(axis=(0, 1)) if gt_d.size else np.zeros(T, dtype=bool)
    in_c = (gt_c & np.isfinite(gt_d)).any(axis=(0, 1)) if gt_c.size else np.zeros(T, dtype=bool)

    # 2. Camera motion speed per frame (from T_world_cam).
    cam_bucket: list[str] = ["unknown"] * T
    if gt.T_world_cam is not None and len(gt.T_world_cam) >= T and T >= 2:
        ts = np.asarray(gt.timestamps[:T], dtype=np.float64)
        T_wc = np.asarray(gt.T_world_cam[:T], dtype=np.float64)
        cam_ok = np.isfinite(T_wc).all(axis=(1, 2))
        for t in range(T):
            if not cam_ok[t]:
                continue
            # Use backward difference if available, else forward difference.
            if t > 0 and cam_ok[t - 1] and (ts[t] - ts[t - 1]) > 1e-6:
                t0, t1 = t - 1, t
            elif t + 1 < T and cam_ok[t + 1] and (ts[t + 1] - ts[t]) > 1e-6:
                t0, t1 = t, t + 1
            else:
                continue
            dt = float(ts[t1] - ts[t0])
            lin_v = float(np.linalg.norm(T_wc[t1, :3, 3] - T_wc[t0, :3, 3]) / dt)
            ang_v = rotation_error_deg(T_wc[t0, :3, :3], T_wc[t1, :3, :3]) / dt
            if lin_v >= cm_cfg["high_linear_mps"] or ang_v >= cm_cfg["high_angular_dps"]:
                cam_bucket[t] = "high"
            elif lin_v < cm_cfg["low_linear_mps"] and ang_v < cm_cfg["low_angular_dps"]:
                cam_bucket[t] = "static_low"
            else:
                cam_bucket[t] = "medium"

    # 3. Hand occlusion / visibility per frame.
    strata: dict[int, dict[str, str]] = {}
    for t in range(T):
        occ = "unknown"
        any_hand = False
        is_oof = False
        is_occ = False

        for side in HAND_SIDES:
            h = gt.hands.get(side)
            if h is None or not h.valid[t]:
                continue
            j2d = h.joints_2d[t]
            if not np.isfinite(j2d).all() and K is not None and np.isfinite(h.joints_3d[t]).all():
                j2d = project(h.joints_3d[t], K)
            if not np.isfinite(j2d).all():
                continue
            any_hand = True

            if wh is not None:
                W, H = wh
                in_bounds = (j2d[:, 0] >= 0) & (j2d[:, 0] < W) & (j2d[:, 1] >= 0) & (j2d[:, 1] < H)
                if float((~in_bounds).mean()) >= 0.25:
                    is_oof = True
                    continue

            hand_box = np.array([j2d[:, 0].min(), j2d[:, 1].min(), j2d[:, 0].max(), j2d[:, 1].max()], dtype=np.float64)
            hand_z = float(np.nanmean(h.joints_3d[t, :, 2])) if np.isfinite(h.joints_3d[t]).all() else float("nan")

            # Check overlap with object 2D boxes and relative depth.
            for ob in gt.objects:
                if t >= len(ob.valid) or not ob.valid[t]:
                    continue
                ob_box = ob.bbox_2d[t]
                if np.isfinite(ob_box).all():
                    iou = _box_iou(hand_box, ob_box)
                    if iou >= occlusion_iou_threshold:
                        is_occ = True
                        break
                    # Depth occlusion: hand behind object while boxes overlap at all.
                    if iou > 0.02 and np.isfinite(hand_z) and np.isfinite(ob.T_cam_obj[t]).all():
                        obj_z = float(ob.T_cam_obj[t, 2, 3])
                        if hand_z > obj_z + 0.02:
                            is_occ = True
                            break

        if any_hand:
            if is_oof:
                occ = "out_of_frame"
            elif is_occ:
                occ = "occluded"
            else:
                occ = "visible"

        c_phase = "unknown"
        if has_c[t]:
            c_phase = "contact" if in_c[t] else "non_contact"

        strata[t] = {
            "occlusion": occ,
            "contact_phase": c_phase,
            "camera_motion": cam_bucket[t],
        }
    return strata


def _aggregate_records(records: list[dict[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {"count": len(records)}
    keys = sorted({k for r in records for k in r.keys()})
    for k in keys:
        vals = [r[k] for r in records if k in r and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def profile_results(
    clip_results: list[ClipEvalResult],
    clip_strata: list[dict[int, dict[str, str]]],
    *,
    worst_k: int = 5,
    rank_by: str = "mpjpe_m",
) -> dict[str, Any]:
    """Aggregate clip metrics and produce stratified bottleneck profiles + worst-k failure clips."""
    overall = _aggregate_records([r.metrics for r in clip_results])
    overall["num_clips"] = len(clip_results)

    # Frame-level stratification across occlusion, contact_phase, camera_motion.
    strat_buckets: dict[str, dict[str, list[dict[str, float]]]] = {
        "occlusion": {},
        "contact_phase": {},
        "camera_motion": {},
    }
    for res, strata in zip(clip_results, clip_strata):
        for t, fmetrics in res.per_frame.items():
            st = strata.get(t)
            if not st:
                continue
            for dim in ("occlusion", "contact_phase", "camera_motion"):
                b = st.get(dim, "unknown")
                strat_buckets[dim].setdefault(b, []).append(fmetrics)

    stratified: dict[str, dict[str, dict[str, Any]]] = {
        dim: {b: _aggregate_records(recs) for b, recs in sorted(buckets.items())}
        for dim, buckets in strat_buckets.items()
    }

    # Clip-level stratification by object type (rigid vs articulated) and category.
    by_rigid: dict[str, list[dict[str, float]]] = {}
    by_cat: dict[str, list[dict[str, float]]] = {}
    for res in clip_results:
        if "rigid" in res.tags:
            label = "rigid" if res.tags["rigid"] else "articulated"
            by_rigid.setdefault(label, []).append(res.metrics)
        if "category_name" in res.tags:
            by_cat.setdefault(str(res.tags["category_name"]), []).append(res.metrics)
    if by_rigid:
        stratified["object_type"] = {k: _aggregate_records(v) for k, v in sorted(by_rigid.items())}
    if by_cat:
        stratified["category"] = {k: _aggregate_records(v) for k, v in sorted(by_cat.items())}

    # Worst-k failure clips ranking.
    fallback_keys = (rank_by, "mpjpe_m", "pa_mpjpe_m", "obj_trans_err_m", "jitter_mps2")
    ranked_rows: list[tuple[float, str, ClipEvalResult]] = []
    for res in clip_results:
        score = float("nan")
        used_key = rank_by
        for k in fallback_keys:
            v = res.metrics.get(k, float("nan"))
            if np.isfinite(v):
                score = float(v)
                used_key = k
                break
        if np.isfinite(score):
            ranked_rows.append((score, used_key, res))
    ranked_rows.sort(key=lambda item: item[0], reverse=True)

    worst_clips = []
    for score, used_key, res in ranked_rows[:worst_k]:
        worst_clips.append({
            "dataset": res.dataset,
            "sequence_id": res.sequence_id,
            "category": res.tags.get("category_name"),
            "rigid": res.tags.get("rigid"),
            "rank_metric": used_key,
            "rank_value": score,
            "metrics": res.metrics,
        })

    per_clip = [
        {
            "dataset": res.dataset,
            "sequence_id": res.sequence_id,
            "num_frames": res.num_frames,
            "category": res.tags.get("category_name"),
            "rigid": res.tags.get("rigid"),
            "metrics": res.metrics,
        }
        for res in clip_results
    ]

    return {
        "overall": overall,
        "stratified": stratified,
        "worst_clips": worst_clips,
        "per_clip": per_clip,
    }


def _fmt(val: Any, scale: float = 1.0, digits: int = 2) -> str:
    if val is None or (isinstance(val, (float, np.floating)) and not np.isfinite(val)):
        return "—"
    return f"{float(val) * scale:.{digits}f}"


def render_markdown_report(
    profile: dict[str, Any],
    *,
    extractor_name: str,
    split_name: str,
) -> str:
    """Render a concise Markdown bottleneck-profiling report."""
    ov = profile["overall"]
    lines: list[str] = [
        f"# Evaluation Report: `{extractor_name}` on `{split_name}`",
        "",
        f"- **Clips evaluated:** {ov.get('num_clips', 0)}",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value | Unit |",
        "|---|---:|---|",
        f"| MPJPE (cam) | {_fmt(ov.get('mpjpe_m'), 1000.0, 2)} | mm |",
        f"| PA-MPJPE (cam) | {_fmt(ov.get('pa_mpjpe_m'), 1000.0, 2)} | mm |",
        f"| Root Translation Error (RTE) | {_fmt(ov.get('rte_m'), 1000.0, 2)} | mm |",
        f"| W-MPJPE (world) | {_fmt(ov.get('w_mpjpe_m'), 1000.0, 2)} | mm |",
        f"| WA-MPJPE (world-aligned) | {_fmt(ov.get('wa_mpjpe_m'), 1000.0, 2)} | mm |",
        f"| Hand Recall | {_fmt(ov.get('hand_recall'), 100.0, 1)} | % |",
        f"| Object Translation Error | {_fmt(ov.get('obj_trans_err_m'), 1000.0, 2)} | mm |",
        f"| Object Rotation Error | {_fmt(ov.get('obj_rot_err_deg'), 1.0, 2)} | deg |",
        f"| Object ADD | {_fmt(ov.get('obj_add_m'), 1000.0, 2)} | mm |",
        f"| Object ADD-S | {_fmt(ov.get('obj_adds_m'), 1000.0, 2)} | mm |",
        f"| Penetration Depth (max/frame) | {_fmt(ov.get('penetration_depth_m'), 1000.0, 2)} | mm |",
        f"| Penetrating Vertex/Joint Frac | {_fmt(ov.get('penetration_frac'), 100.0, 2)} | % |",
        f"| Contact Distance Error | {_fmt(ov.get('contact_dist_err_m'), 1000.0, 2)} | mm |",
        f"| Contact F1 | {_fmt(ov.get('contact_f1'), 1.0, 3)} | — |",
        f"| Velocity Error | {_fmt(ov.get('vel_err_mps'), 1.0, 3)} | m/s |",
        f"| Acceleration Error | {_fmt(ov.get('acc_err_mps2'), 1.0, 3)} | m/s² |",
        f"| Pred Jitter | {_fmt(ov.get('jitter_mps2'), 1.0, 3)} | m/s² |",
        "",
    ]

    for dim, label in (
        ("occlusion", "By Hand Occlusion / Visibility"),
        ("contact_phase", "By Contact Phase"),
        ("camera_motion", "By Camera Motion Speed"),
        ("object_type", "By Object Type"),
        ("category", "By Object Category"),
    ):
        buckets = profile.get("stratified", {}).get(dim)
        if not buckets:
            continue
        lines.extend([
            f"## {label}",
            "",
            "| Bucket | Count | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Obj Trans (mm) | Pen (mm) | Jitter (m/s²) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for bname, bm in buckets.items():
            lines.append(
                f"| `{bname}` | {bm.get('count', 0)} "
                f"| {_fmt(bm.get('mpjpe_m'), 1000.0, 2)} "
                f"| {_fmt(bm.get('pa_mpjpe_m'), 1000.0, 2)} "
                f"| {_fmt(bm.get('rte_m'), 1000.0, 2)} "
                f"| {_fmt(bm.get('obj_trans_err_m'), 1000.0, 2)} "
                f"| {_fmt(bm.get('penetration_depth_m'), 1000.0, 2)} "
                f"| {_fmt(bm.get('jitter_mps2'), 1.0, 2)} |"
            )
        lines.append("")

    worst = profile.get("worst_clips", [])
    if worst:
        lines.extend([
            f"## Worst-{len(worst)} Failure Clips",
            "",
            "| Sequence | Category | MPJPE (mm) | PA-MPJPE (mm) | RTE (mm) | Pen (mm) | Acc Err (m/s²) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for item in worst:
            m = item["metrics"]
            cat = item.get("category") or "—"
            lines.append(
                f"| `{item['sequence_id']}` | {cat} "
                f"| {_fmt(m.get('mpjpe_m'), 1000.0, 2)} "
                f"| {_fmt(m.get('pa_mpjpe_m'), 1000.0, 2)} "
                f"| {_fmt(m.get('rte_m'), 1000.0, 2)} "
                f"| {_fmt(m.get('penetration_depth_m'), 1000.0, 2)} "
                f"| {_fmt(m.get('acc_err_mps2'), 1.0, 2)} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_report(
    out_dir: str | Path,
    profile: dict[str, Any],
    *,
    extractor_name: str,
    split_name: str,
) -> tuple[Path, Path]:
    """Write ``metrics.json`` and ``report.md`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "extractor": extractor_name,
        "split": split_name,
        **_clean_json(profile),
    }
    metrics_path = out / "metrics.json"
    report_path = out / "report.md"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    report_path.write_text(render_markdown_report(profile, extractor_name=extractor_name, split_name=split_name))
    return metrics_path, report_path
