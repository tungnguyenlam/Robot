"""Evaluation metrics for 3D hand-object pose and interaction in ``egoformat-v1.1``.

All functions operate directly on ``(pred: Annotations, gt: Annotations, clip: Clip | None)``
and handle missing/invalid frames (``NaN`` or ``valid == False``) gracefully.

Units follow the egoformat convention:
- distances in metres (``*_m``)
- angles in degrees (``*_deg``)
- velocities in m/s (``*_mps``)
- accelerations / jitter in m/s^2 (``*_mps2``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from robot.data.contact import DEFAULT_THRESHOLD_M, box_signed_distance, hand_object_contact
from robot.data.geometry import box_corners, transform_points
from robot.data.schema import HAND_SIDES, Annotations, Clip, ObjectMesh, ObjectTrack

_MANO_SINGLETON: Any = None
_MANO_UNAVAILABLE: bool = False


def _get_mano_model() -> Any | None:
    """Lazily instantiate ``ManoModel`` once per process; return None if unavailable."""
    global _MANO_SINGLETON, _MANO_UNAVAILABLE
    if _MANO_UNAVAILABLE:
        return None
    if _MANO_SINGLETON is None:
        try:
            from robot.hands.mano import ManoModel
            _MANO_SINGLETON = ManoModel(device="cpu")
        except Exception:
            _MANO_UNAVAILABLE = True
            return None
    return _MANO_SINGLETON


def _safe_mean(values: list[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


# --------------------------------------------------------------------------- geometry helpers
def procrustes_align(pred: np.ndarray, gt: np.ndarray, allow_scale: bool = True) -> np.ndarray:
    """Align ``pred`` (N, 3) to ``gt`` (N, 3) via Umeyama similarity (or rigid) Procrustes.

    Guards against reflection (enforces ``det(R) = +1``). Returns aligned ``pred`` of shape (N, 3).
    """
    X = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(gt, dtype=np.float64)
    if X.shape != Y.shape or X.ndim != 2 or X.shape[1] != 3 or len(X) < 2:
        return X.copy()

    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    X0 = X - mu_x
    Y0 = Y - mu_y

    var_x = float(np.sum(X0 ** 2))
    if var_x < 1e-12:
        return np.broadcast_to(mu_y, X.shape).copy()

    cov = (X0.T @ Y0)  # (3, 3)
    U, S, Vt = np.linalg.svd(cov)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        S[-1] *= -1.0
        R = Vt.T @ U.T

    scale = float(np.sum(S) / var_x) if allow_scale else 1.0
    t = mu_y - scale * (R @ mu_x)
    return (scale * (X @ R.T) + t)


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic angle between two 3x3 rotation matrices in degrees.

    Uses ``||R_pred - R_gt||_F = 2*sqrt(2)*sin(theta/2)``, which is exact on SO(3) and avoids
    ``arccos(1 - eps)`` float32 precision loss near ``theta = 0``.
    """
    diff = np.asarray(R_pred, dtype=np.float64) - np.asarray(R_gt, dtype=np.float64)
    sin_half = np.clip(np.linalg.norm(diff, ord="fro") / (2.0 * np.sqrt(2.0)), 0.0, 1.0)
    return float(np.rad2deg(2.0 * np.arcsin(sin_half)))


def _valid_transform_mask(T: np.ndarray | None, n_frames: int) -> np.ndarray:
    if T is None or len(T) != n_frames:
        return np.zeros(n_frames, dtype=bool)
    return np.isfinite(T).all(axis=(1, 2))


def _transform_joints(T: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Apply (4, 4) transform to (21, 3) joints."""
    return transform_points(np.asarray(T, dtype=np.float64), np.asarray(joints, dtype=np.float64))


# --------------------------------------------------------------------------- 3D Hand accuracy
def compute_hand_metrics(
    pred: Annotations,
    gt: Annotations,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Compute camera-frame and world-frame 3D hand accuracy metrics.

    Metrics returned in summary dict:
    - ``mpjpe_m``: camera-frame mean per-joint position error (m)
    - ``pa_mpjpe_m``: per-frame Procrustes-aligned MPJPE (m)
    - ``rte_m``: camera-frame root (wrist, joint 0) translation error (m)
    - ``w_mpjpe_m``: world-frame MPJPE (m), when ``gt.T_world_cam`` is present
    - ``wa_mpjpe_m``: world-aligned MPJPE (m) via one sequence-level Procrustes alignment per hand
    - ``hand_recall``: fraction of GT-valid hand frames where prediction is also valid & finite
    - ``hand_valid_frames``: number of evaluated (side, frame) pairs

    Also returns ``per_frame``: mapping ``t -> {mpjpe_m, pa_mpjpe_m, rte_m, w_mpjpe_m}`` averaged
    across valid hands at frame ``t``.
    """
    T = min(pred.num_frames, gt.num_frames)
    gt_cam_ok = _valid_transform_mask(gt.T_world_cam, T)
    pred_cam_ok = _valid_transform_mask(pred.T_world_cam, T)

    mpjpe_all: list[float] = []
    pa_all: list[float] = []
    rte_all: list[float] = []
    w_mpjpe_all: list[float] = []
    wa_mpjpe_all: list[float] = []

    frame_buckets: dict[int, dict[str, list[float]]] = {}
    gt_total = 0
    both_total = 0

    for side in HAND_SIDES:
        gh = gt.hands.get(side)
        ph = pred.hands.get(side)
        if gh is None or ph is None:
            continue

        g_ok = gh.valid[:T] & np.isfinite(gh.joints_3d[:T]).all(axis=(1, 2))
        p_ok = ph.valid[:T] & np.isfinite(ph.joints_3d[:T]).all(axis=(1, 2))
        gt_total += int(g_ok.sum())
        both = g_ok & p_ok
        both_total += int(both.sum())

        w_pred_seq: list[np.ndarray] = []
        w_gt_seq: list[np.ndarray] = []

        for t in np.flatnonzero(both):
            jp = np.asarray(ph.joints_3d[t], dtype=np.float64)
            jg = np.asarray(gh.joints_3d[t], dtype=np.float64)

            err_mpjpe = float(np.linalg.norm(jp - jg, axis=-1).mean())
            jp_pa = procrustes_align(jp, jg, allow_scale=True)
            err_pa = float(np.linalg.norm(jp_pa - jg, axis=-1).mean())
            err_rte = float(np.linalg.norm(jp[0] - jg[0]))

            mpjpe_all.append(err_mpjpe)
            pa_all.append(err_pa)
            rte_all.append(err_rte)

            fb = frame_buckets.setdefault(int(t), {"mpjpe_m": [], "pa_mpjpe_m": [], "rte_m": [], "w_mpjpe_m": []})
            fb["mpjpe_m"].append(err_mpjpe)
            fb["pa_mpjpe_m"].append(err_pa)
            fb["rte_m"].append(err_rte)

            if gt_cam_ok[t]:
                T_gt = gt.T_world_cam[t]
                T_pr = pred.T_world_cam[t] if pred_cam_ok[t] else T_gt
                jg_w = _transform_joints(T_gt, jg)
                jp_w = _transform_joints(T_pr, jp)
                err_w = float(np.linalg.norm(jp_w - jg_w, axis=-1).mean())
                w_mpjpe_all.append(err_w)
                fb["w_mpjpe_m"].append(err_w)
                w_pred_seq.append(jp_w)
                w_gt_seq.append(jg_w)

        if w_pred_seq:
            P_all = np.concatenate(w_pred_seq, axis=0)
            G_all = np.concatenate(w_gt_seq, axis=0)
            P_aligned = procrustes_align(P_all, G_all, allow_scale=True)
            errs = np.linalg.norm(P_aligned - G_all, axis=-1)
            wa_mpjpe_all.extend(errs.tolist())

    per_frame: dict[int, dict[str, float]] = {}
    for t, vals in frame_buckets.items():
        per_frame[t] = {k: _safe_mean(v) for k, v in vals.items() if v}

    summary = {
        "mpjpe_m": _safe_mean(mpjpe_all),
        "pa_mpjpe_m": _safe_mean(pa_all),
        "rte_m": _safe_mean(rte_all),
        "w_mpjpe_m": _safe_mean(w_mpjpe_all),
        "wa_mpjpe_m": _safe_mean(wa_mpjpe_all),
        "hand_recall": float(both_total / gt_total) if gt_total > 0 else float("nan"),
        "hand_valid_frames": float(both_total),
    }
    return summary, per_frame


# --------------------------------------------------------------------------- 3D Object accuracy
def _match_objects(pred_objs: list[ObjectTrack], gt_objs: list[ObjectTrack]) -> list[tuple[ObjectTrack, ObjectTrack]]:
    """Match predicted objects to GT objects by ``object_id``, falling back to ``label``."""
    pairs: list[tuple[ObjectTrack, ObjectTrack]] = []
    used_pred: set[int] = set()
    pred_by_id = {o.object_id: i for i, o in enumerate(pred_objs)}

    unmatched_gt: list[ObjectTrack] = []
    for go in gt_objs:
        if go.object_id in pred_by_id and pred_by_id[go.object_id] not in used_pred:
            idx = pred_by_id[go.object_id]
            pairs.append((pred_objs[idx], go))
            used_pred.add(idx)
        else:
            unmatched_gt.append(go)

    for go in unmatched_gt:
        for i, po in enumerate(pred_objs):
            if i not in used_pred and po.label == go.label:
                pairs.append((po, go))
                used_pred.add(i)
                break
    return pairs


def _object_surface_points(
    gt_obj: ObjectTrack,
    meshes: dict[str, ObjectMesh] | None,
    max_points: int = 1024,
) -> np.ndarray | None:
    """Surface points (P, 3) in the object's local frame (CAD mesh if present, else box corners)."""
    if meshes and gt_obj.object_id in meshes:
        pts = np.asarray(meshes[gt_obj.object_id].points, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0:
            return pts[:max_points]
    if np.isfinite(gt_obj.dimensions).all() and (gt_obj.dimensions > 0).all():
        return box_corners(gt_obj.dimensions).astype(np.float64)
    return None


def compute_object_metrics(
    pred: Annotations,
    gt: Annotations,
    clip: Clip | None = None,
    mesh_points: int = 1024,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Compute 6-DoF object pose accuracy: translation, rotation, ADD, and ADD-S."""
    T = min(pred.num_frames, gt.num_frames)
    meshes = clip.meshes if clip is not None else None
    pairs = _match_objects(pred.objects, gt.objects)

    trans_errs: list[float] = []
    rot_errs: list[float] = []
    add_errs: list[float] = []
    adds_errs: list[float] = []
    frame_buckets: dict[int, dict[str, list[float]]] = {}

    gt_total = sum(
        int((go.valid[:T] & np.isfinite(go.T_cam_obj[:T]).all(axis=(1, 2))).sum())
        for go in gt.objects
    )
    both_total = 0

    for po, go in pairs:
        g_ok = go.valid[:T] & np.isfinite(go.T_cam_obj[:T]).all(axis=(1, 2))
        p_ok = po.valid[:T] & np.isfinite(po.T_cam_obj[:T]).all(axis=(1, 2))
        both = g_ok & p_ok
        both_total += int(both.sum())

        pts_local = _object_surface_points(go, meshes, max_points=mesh_points)

        for t in np.flatnonzero(both):
            Tp = np.asarray(po.T_cam_obj[t], dtype=np.float64)
            Tg = np.asarray(go.T_cam_obj[t], dtype=np.float64)

            t_err = float(np.linalg.norm(Tp[:3, 3] - Tg[:3, 3]))
            r_err = rotation_error_deg(Tp[:3, :3], Tg[:3, :3])
            trans_errs.append(t_err)
            rot_errs.append(r_err)

            fb = frame_buckets.setdefault(int(t), {
                "obj_trans_err_m": [], "obj_rot_err_deg": [], "obj_add_m": [], "obj_adds_m": [],
            })
            fb["obj_trans_err_m"].append(t_err)
            fb["obj_rot_err_deg"].append(r_err)

            if pts_local is not None:
                P_pred = transform_points(Tp, pts_local)
                P_gt = transform_points(Tg, pts_local)
                add_val = float(np.linalg.norm(P_pred - P_gt, axis=-1).mean())
                adds_val = float(cKDTree(P_gt).query(P_pred, k=1)[0].mean())
                add_errs.append(add_val)
                adds_errs.append(adds_val)
                fb["obj_add_m"].append(add_val)
                fb["obj_adds_m"].append(adds_val)

    per_frame = {t: {k: _safe_mean(v) for k, v in vals.items() if v} for t, vals in frame_buckets.items()}
    summary = {
        "obj_trans_err_m": _safe_mean(trans_errs),
        "obj_rot_err_deg": _safe_mean(rot_errs),
        "obj_add_m": _safe_mean(add_errs),
        "obj_adds_m": _safe_mean(adds_errs),
        "obj_recall": float(both_total / gt_total) if gt_total > 0 else float("nan"),
        "obj_valid_frames": float(both_total),
    }
    return summary, per_frame


# --------------------------------------------------------------------------- Physical plausibility
def _hand_points_at(
    pred: Annotations,
    side: str,
    frame_indices: np.ndarray,
    use_mano: bool = True,
) -> tuple[dict[int, np.ndarray], bool]:
    """Return ``{t: (P, 3)}`` camera-frame hand points (MANO vertices if available, else 21 joints)."""
    h = pred.hands.get(side)
    if h is None or len(frame_indices) == 0:
        return {}, False

    if use_mano:
        mano_ok = (
            np.isfinite(h.mano_pose[frame_indices]).all(axis=1)
            & np.isfinite(h.mano_betas[frame_indices]).all(axis=1)
            & np.isfinite(h.mano_trans[frame_indices]).all(axis=1)
        )
        if mano_ok.all():
            model = _get_mano_model()
            if model is not None:
                _, verts = model.forward(
                    side,
                    h.mano_pose[frame_indices],
                    h.mano_betas[frame_indices],
                    h.mano_trans[frame_indices],
                )
                return {int(t): np.asarray(verts[i], dtype=np.float64) for i, t in enumerate(frame_indices)}, True

    out: dict[int, np.ndarray] = {}
    for t in frame_indices:
        if np.isfinite(h.joints_3d[t]).all():
            out[int(t)] = np.asarray(h.joints_3d[t], dtype=np.float64)
    return out, False


def _point_penetration_depths(
    pts_obj: np.ndarray,
    obj: ObjectTrack,
    mesh_tree: cKDTree | None,
    mesh_pts: np.ndarray | None,
    mesh_nrm: np.ndarray | None,
) -> np.ndarray:
    """Return non-negative penetration depth (m) for each point in ``pts_obj`` (P, 3)."""
    has_box = np.isfinite(obj.dimensions).all() and (obj.dimensions > 0).all()
    box_sd = box_signed_distance(pts_obj, obj.dimensions) if has_box else None

    if mesh_tree is not None and mesh_pts is not None and mesh_nrm is not None:
        _, idx = mesh_tree.query(pts_obj, k=1)
        diff = pts_obj - mesh_pts[idx]
        # Outward normals: dot(diff, normal) < 0 means inside the object surface.
        signed = np.einsum("ij,ij->i", diff, mesh_nrm[idx])
        depth = np.maximum(-signed, 0.0)
        if box_sd is not None:
            # Points strictly outside the object's oriented 3D bounding box cannot penetrate.
            depth = np.where(box_sd > 0.0, 0.0, depth)
        return depth

    if box_sd is not None:
        return np.maximum(-box_sd, 0.0)
    return np.zeros(len(pts_obj), dtype=np.float64)


def compute_physics_metrics(
    pred: Annotations,
    gt: Annotations,
    clip: Clip | None = None,
    use_mano: bool = True,
    mesh_points: int = 1024,
    contact_threshold: float = DEFAULT_THRESHOLD_M,
    penetration_eps_m: float = 1e-4,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Compute physical plausibility metrics: hand-object penetration and contact accuracy.

    If ``pred.objects`` is empty (e.g., hand-only extractors like StableHand), GT objects are
    used as the object geometry so penetration and contact can still be evaluated.
    """
    T = min(pred.num_frames, gt.num_frames)
    meshes = clip.meshes if clip is not None else None

    # Choose object source for penetration / contact evaluation.
    pred_has_valid_objs = any(
        bool((o.valid[:T] & np.isfinite(o.T_cam_obj[:T]).all(axis=(1, 2))).any())
        for o in pred.objects
    )
    eval_objs = pred.objects if pred_has_valid_objs else gt.objects

    # Pre-build KD-trees for object meshes.
    mesh_cache: dict[str, tuple[cKDTree, np.ndarray, np.ndarray]] = {}
    if meshes:
        for ob in eval_objs:
            if ob.object_id in meshes and ob.object_id not in mesh_cache:
                m = meshes[ob.object_id]
                pts = np.asarray(m.points[:mesh_points], dtype=np.float64)
                nrm = np.asarray(m.normals[:mesh_points], dtype=np.float64)
                if len(pts) > 0 and pts.shape == nrm.shape:
                    mesh_cache[ob.object_id] = (cKDTree(pts), pts, nrm)

    max_pen_per_hand_frame: list[float] = []
    mean_pen_per_hand_frame: list[float] = []
    pen_frac_per_hand_frame: list[float] = []
    used_mano_any = False
    frame_buckets: dict[int, dict[str, list[float]]] = {}

    for side in HAND_SIDES:
        ph = pred.hands.get(side)
        if ph is None:
            continue
        valid_ts = np.flatnonzero(ph.valid[:T] & np.isfinite(ph.joints_3d[:T]).all(axis=(1, 2)))
        if len(valid_ts) == 0:
            continue
        hand_pts_map, used_mano = _hand_points_at(pred, side, valid_ts, use_mano=use_mano)
        used_mano_any = used_mano_any or used_mano

        for t, pts_cam in hand_pts_map.items():
            best_depths = np.zeros(len(pts_cam), dtype=np.float64)
            any_obj = False
            for ob in eval_objs:
                if t >= len(ob.valid) or not ob.valid[t] or not np.isfinite(ob.T_cam_obj[t]).all():
                    continue
                any_obj = True
                R = np.asarray(ob.T_cam_obj[t, :3, :3], dtype=np.float64)
                p = np.asarray(ob.T_cam_obj[t, :3, 3], dtype=np.float64)
                pts_obj = (pts_cam - p) @ R
                entry = mesh_cache.get(ob.object_id)
                depths = _point_penetration_depths(
                    pts_obj, ob,
                    entry[0] if entry else None,
                    entry[1] if entry else None,
                    entry[2] if entry else None,
                )
                best_depths = np.maximum(best_depths, depths)
            if any_obj:
                mx = float(best_depths.max())
                mn = float(best_depths.mean())
                fr = float((best_depths > penetration_eps_m).mean())
                max_pen_per_hand_frame.append(mx)
                mean_pen_per_hand_frame.append(mn)
                pen_frac_per_hand_frame.append(fr)
                fb = frame_buckets.setdefault(int(t), {
                    "penetration_depth_m": [], "penetration_frac": [],
                })
                fb["penetration_depth_m"].append(mx)
                fb["penetration_frac"].append(fr)

    # Contact distance & contact F1 against GT derived contact.
    gt_contact, gt_dist = hand_object_contact(gt, threshold=contact_threshold)
    if pred_has_valid_objs:
        # Align pred objects to GT object order for pairwise comparison.
        matched = _match_objects(pred.objects, gt.objects)
        aligned_pred_objs: list[ObjectTrack] = []
        matched_map = {go.object_id: po for po, go in matched}
        for go in gt.objects:
            if go.object_id in matched_map:
                aligned_pred_objs.append(matched_map[go.object_id])
            else:
                aligned_pred_objs.append(ObjectTrack.empty(go.object_id, go.label, pred.num_frames))
        pred_for_contact = Annotations(
            frame_indices=pred.frame_indices,
            timestamps=pred.timestamps,
            hands=pred.hands,
            objects=aligned_pred_objs,
            T_world_cam=pred.T_world_cam,
        )
    else:
        pred_for_contact = Annotations(
            frame_indices=pred.frame_indices,
            timestamps=pred.timestamps,
            hands=pred.hands,
            objects=gt.objects,
            T_world_cam=pred.T_world_cam,
        )
    pred_contact, pred_dist = hand_object_contact(pred_for_contact, threshold=contact_threshold)

    # Truncate time axis to T if lengths differ.
    gt_c = gt_contact[:, :, :T]
    gt_d = gt_dist[:, :, :T]
    pr_c = pred_contact[:, :, :T]
    pr_d = pred_dist[:, :, :T]

    valid_c = np.isfinite(gt_d) & np.isfinite(pr_d)
    if valid_c.any():
        dist_err = float(np.abs(pr_d[valid_c] - gt_d[valid_c]).mean())
        tp = int((pr_c & gt_c & valid_c).sum())
        fp = int((pr_c & (~gt_c) & valid_c).sum())
        fn = int(((~pr_c) & gt_c & valid_c).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
        gt_pos_mask = gt_c & valid_c
        contact_gap = float(np.maximum(pr_d[gt_pos_mask], 0.0).mean()) if gt_pos_mask.any() else float("nan")
    else:
        dist_err = prec = rec = f1 = contact_gap = float("nan")

    per_frame = {t: {k: _safe_mean(v) for k, v in vals.items() if v} for t, vals in frame_buckets.items()}
    summary = {
        "penetration_depth_m": _safe_mean(max_pen_per_hand_frame),
        "penetration_mean_m": _safe_mean(mean_pen_per_hand_frame),
        "penetration_frac": _safe_mean(pen_frac_per_hand_frame),
        "penetration_used_mano": 1.0 if used_mano_any else 0.0,
        "contact_dist_err_m": dist_err,
        "contact_gap_m": contact_gap,
        "contact_precision": prec,
        "contact_recall": rec,
        "contact_f1": f1,
    }
    return summary, per_frame


# --------------------------------------------------------------------------- Temporal stability
def compute_temporal_metrics(
    pred: Annotations,
    gt: Annotations,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Compute joint velocity error, acceleration error, and jitter (m/s^2)."""
    T = min(pred.num_frames, gt.num_frames)
    if T < 2:
        return {
            "vel_err_mps": float("nan"),
            "acc_err_mps2": float("nan"),
            "jitter_mps2": float("nan"),
            "gt_jitter_mps2": float("nan"),
        }, {}

    ts = np.asarray(gt.timestamps[:T], dtype=np.float64)
    dts = np.diff(ts)
    pos_dts = dts[dts > 1e-6]
    median_dt = float(np.median(pos_dts)) if pos_dts.size else (1.0 / 15.0)
    max_dt = 2.5 * median_dt

    vel_errs: list[float] = []
    acc_errs: list[float] = []
    pred_jitters: list[float] = []
    gt_jitters: list[float] = []
    frame_buckets: dict[int, dict[str, list[float]]] = {}

    for side in HAND_SIDES:
        gh = gt.hands.get(side)
        ph = pred.hands.get(side)
        if gh is None or ph is None:
            continue
        g_ok = gh.valid[:T] & np.isfinite(gh.joints_3d[:T]).all(axis=(1, 2))
        p_ok = ph.valid[:T] & np.isfinite(ph.joints_3d[:T]).all(axis=(1, 2))

        # Velocity on consecutive valid pairs (t, t+1).
        for t in range(T - 1):
            dt = float(dts[t])
            if dt <= 1e-6 or dt > max_dt:
                continue
            if g_ok[t] and g_ok[t + 1] and p_ok[t] and p_ok[t + 1]:
                vp = (ph.joints_3d[t + 1].astype(np.float64) - ph.joints_3d[t].astype(np.float64)) / dt
                vg = (gh.joints_3d[t + 1].astype(np.float64) - gh.joints_3d[t].astype(np.float64)) / dt
                ve = float(np.linalg.norm(vp - vg, axis=-1).mean())
                vel_errs.append(ve)
                frame_buckets.setdefault(t, {"vel_err_mps": [], "acc_err_mps2": [], "jitter_mps2": []})["vel_err_mps"].append(ve)

        # Acceleration / jitter on consecutive valid triples (t-1, t, t+1).
        for t in range(1, T - 1):
            dt0 = float(dts[t - 1])
            dt1 = float(dts[t])
            if dt0 <= 1e-6 or dt1 <= 1e-6 or dt0 > max_dt or dt1 > max_dt:
                continue
            dt_mid = 0.5 * (dt0 + dt1)

            if p_ok[t - 1] and p_ok[t] and p_ok[t + 1]:
                vp0 = (ph.joints_3d[t].astype(np.float64) - ph.joints_3d[t - 1].astype(np.float64)) / dt0
                vp1 = (ph.joints_3d[t + 1].astype(np.float64) - ph.joints_3d[t].astype(np.float64)) / dt1
                ap = (vp1 - vp0) / dt_mid
                jp_norm = float(np.linalg.norm(ap, axis=-1).mean())
                pred_jitters.append(jp_norm)
                frame_buckets.setdefault(t, {"vel_err_mps": [], "acc_err_mps2": [], "jitter_mps2": []})["jitter_mps2"].append(jp_norm)

                if g_ok[t - 1] and g_ok[t] and g_ok[t + 1]:
                    vg0 = (gh.joints_3d[t].astype(np.float64) - gh.joints_3d[t - 1].astype(np.float64)) / dt0
                    vg1 = (gh.joints_3d[t + 1].astype(np.float64) - gh.joints_3d[t].astype(np.float64)) / dt1
                    ag = (vg1 - vg0) / dt_mid
                    ae = float(np.linalg.norm(ap - ag, axis=-1).mean())
                    acc_errs.append(ae)
                    gt_jitters.append(float(np.linalg.norm(ag, axis=-1).mean()))
                    frame_buckets[t]["acc_err_mps2"].append(ae)

    per_frame = {t: {k: _safe_mean(v) for k, v in vals.items() if v} for t, vals in frame_buckets.items()}
    summary = {
        "vel_err_mps": _safe_mean(vel_errs),
        "acc_err_mps2": _safe_mean(acc_errs),
        "jitter_mps2": _safe_mean(pred_jitters),
        "gt_jitter_mps2": _safe_mean(gt_jitters),
    }
    return summary, per_frame


# --------------------------------------------------------------------------- combined clip eval
@dataclass
class ClipEvalResult:
    dataset: str
    sequence_id: str
    num_frames: int
    tags: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    per_frame: dict[int, dict[str, float]] = field(default_factory=dict)


def evaluate_clip(
    pred: Annotations,
    gt: Annotations,
    clip: Clip | None = None,
    *,
    use_mano: bool = True,
    mesh_points: int = 1024,
    contact_threshold: float = DEFAULT_THRESHOLD_M,
) -> ClipEvalResult:
    """Compute all Month 2 metrics for a single clip."""
    hand_s, hand_f = compute_hand_metrics(pred, gt)
    obj_s, obj_f = compute_object_metrics(pred, gt, clip=clip, mesh_points=mesh_points)
    phys_s, phys_f = compute_physics_metrics(
        pred, gt, clip=clip, use_mano=use_mano, mesh_points=mesh_points,
        contact_threshold=contact_threshold,
    )
    temp_s, temp_f = compute_temporal_metrics(pred, gt)

    metrics = {**hand_s, **obj_s, **phys_s, **temp_s}
    per_frame: dict[int, dict[str, float]] = {}
    for d in (hand_f, obj_f, phys_f, temp_f):
        for t, vals in d.items():
            per_frame.setdefault(t, {}).update(vals)

    ds = clip.meta.dataset if clip is not None else "unknown"
    sid = clip.meta.sequence_id if clip is not None else "unknown"
    tags = dict(clip.meta.tags) if clip is not None else {}
    return ClipEvalResult(
        dataset=ds,
        sequence_id=sid,
        num_frames=min(pred.num_frames, gt.num_frames),
        tags=tags,
        metrics=metrics,
        per_frame=per_frame,
    )
