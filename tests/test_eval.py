"""Unit and integration tests for ``robot.eval`` (metrics, profiler, runner)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from robot.config import load_config
from robot.data.geometry import make_T
from robot.data.schema import (
    HAND_SIDES,
    NUM_HAND_JOINTS,
    Annotations,
    Clip,
    HandTrack,
    ObjectMesh,
    ObjectTrack,
    SequenceMeta,
)
from robot.eval.metrics import (
    compute_hand_metrics,
    compute_object_metrics,
    compute_physics_metrics,
    compute_temporal_metrics,
    evaluate_clip,
)
from robot.eval.profiler import compute_frame_strata, profile_results, write_report
from robot.eval.runner import load_eval_split, run_evaluation


# --------------------------------------------------------------------------- synthetic helpers
def _base_hand_joints() -> np.ndarray:
    """Deterministic non-degenerate 21-joint hand skeleton in camera frame (m)."""
    rng = np.random.default_rng(42)
    j = np.zeros((NUM_HAND_JOINTS, 3), dtype=np.float32)
    for idx in range(1, NUM_HAND_JOINTS):
        finger = (idx - 1) // 4
        seg = (idx - 1) % 4 + 1
        j[idx] = np.array([(finger - 2) * 0.02, -seg * 0.025, 0.005 * rng.standard_normal()], dtype=np.float32)
    # Place hand ~0.5 m in front of camera.
    j += np.array([0.0, 0.0, 0.5], dtype=np.float32)
    return j


def _cube_mesh(side: float = 0.10) -> ObjectMesh:
    """Synthetic axis-aligned cube surface sample points + outward normals."""
    h = side / 2.0
    pts_list = []
    nrm_list = []
    grid = np.linspace(-h * 0.9, h * 0.9, 9, dtype=np.float32)
    uu, vv = np.meshgrid(grid, grid)
    u, v = uu.ravel(), vv.ravel()
    for axis in range(3):
        for sign in (-1.0, 1.0):
            p = np.zeros((len(u), 3), dtype=np.float32)
            n = np.zeros((len(u), 3), dtype=np.float32)
            other = [a for a in range(3) if a != axis]
            p[:, axis] = sign * h
            p[:, other[0]] = u
            p[:, other[1]] = v
            n[:, axis] = sign
            pts_list.append(p)
            nrm_list.append(n)
    pts = np.concatenate(pts_list, axis=0)
    nrm = np.concatenate(nrm_list, axis=0)
    verts = np.array([[sx * h, sy * h, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float32)
    faces = np.zeros((1, 3), dtype=np.int32)
    return ObjectMesh(vertices=verts, faces=faces, points=pts, normals=nrm, source="synthetic_cube")


def _make_synthetic_clip(T: int = 10, fps: float = 10.0) -> Clip:
    fi = np.arange(T, dtype=np.int64)
    ts = fi.astype(np.float64) / fps

    j0 = _base_hand_joints()
    right_j3d = np.repeat(j0[None, :, :], T, axis=0)
    right_j2d = np.full((T, NUM_HAND_JOINTS, 2), 320.0, dtype=np.float32)
    right_j2d[:, :, 0] += np.linspace(-30, 30, NUM_HAND_JOINTS, dtype=np.float32)[None, :]
    right_j2d[:, :, 1] += np.linspace(-30, 30, NUM_HAND_JOINTS, dtype=np.float32)[None, :]

    hands = {
        "left": HandTrack.empty("left", T),
        "right": HandTrack(
            side="right",
            valid=np.ones(T, dtype=bool),
            joints_2d=right_j2d,
            joints_3d=right_j3d,
            mano_pose=np.full((T, 48), np.nan, dtype=np.float32),
            mano_betas=np.full((T, 10), np.nan, dtype=np.float32),
            mano_trans=np.full((T, 3), np.nan, dtype=np.float32),
        ),
    }

    # Cube of side 0.10 m placed at z = 0.70 m (outside hand at z = 0.50 m).
    T_obj = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], T, axis=0)
    T_obj[:, :3, 3] = np.array([0.0, 0.0, 0.70], dtype=np.float32)
    bbox = np.repeat(np.array([[280.0, 280.0, 360.0, 360.0]], dtype=np.float32), T, axis=0)
    obj = ObjectTrack(
        object_id="obj0",
        label="Cube",
        valid=np.ones(T, dtype=bool),
        T_cam_obj=T_obj,
        bbox_2d=bbox,
        dimensions=np.array([0.10, 0.10, 0.10], dtype=np.float32),
    )

    # Camera rotates gently around y-axis.
    T_wc = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], T, axis=0)
    for t in range(T):
        ang = np.deg2rad(2.0 * t)
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        T_wc[t] = make_T(R, np.array([0.01 * t, 0.0, 0.0], dtype=np.float32))

    ann = Annotations(
        frame_indices=fi,
        timestamps=ts,
        hands=hands,
        objects=[obj],
        T_world_cam=T_wc,
    )
    meta = SequenceMeta(
        dataset="synthetic",
        sequence_id="syn_001",
        video_path="",
        fps=fps,
        num_frames=T,
        width=640,
        height=480,
        duration_s=T / fps,
        has_hand_pose=True,
        has_object_pose=True,
        has_camera_pose=True,
        tags={"category_name": "Cube", "rigid": True, "hands": ["right"]},
    )
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return Clip(meta=meta, frames=None, K=K, annotations=ann, meshes={"obj0": _cube_mesh(0.10)})


# --------------------------------------------------------------------------- unit tests
def test_exact_identity_metrics():
    clip = _make_synthetic_clip(T=10, fps=10.0)
    gt = clip.annotations
    pred = copy.deepcopy(gt)
    res = evaluate_clip(pred, gt, clip, use_mano=False)
    m = res.metrics
    assert m["mpjpe_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["pa_mpjpe_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["rte_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["w_mpjpe_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["wa_mpjpe_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["hand_recall"] == pytest.approx(1.0)
    assert m["obj_trans_err_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["obj_rot_err_deg"] == pytest.approx(0.0, abs=1e-5)
    assert m["obj_add_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["obj_adds_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["penetration_depth_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["penetration_frac"] == pytest.approx(0.0, abs=1e-7)
    assert m["contact_dist_err_m"] == pytest.approx(0.0, abs=1e-7)
    assert m["contact_f1"] == pytest.approx(1.0)
    assert m["vel_err_mps"] == pytest.approx(0.0, abs=1e-7)
    assert m["acc_err_mps2"] == pytest.approx(0.0, abs=1e-7)


def test_shifted_hand_perturbation():
    clip = _make_synthetic_clip(T=10, fps=10.0)
    gt = clip.annotations
    pred = copy.deepcopy(gt)
    # Shift right hand by (0.03, 0.04, 0.0) -> exact norm 0.05 m.
    pred.hands["right"].joints_3d = pred.hands["right"].joints_3d + np.array([0.03, 0.04, 0.0], dtype=np.float32)

    hand_m, _ = compute_hand_metrics(pred, gt)
    temp_m, _ = compute_temporal_metrics(pred, gt)
    assert hand_m["mpjpe_m"] == pytest.approx(0.05, abs=1e-5)
    assert hand_m["rte_m"] == pytest.approx(0.05, abs=1e-5)
    assert hand_m["pa_mpjpe_m"] == pytest.approx(0.0, abs=1e-6)
    assert hand_m["w_mpjpe_m"] == pytest.approx(0.05, abs=1e-5)
    assert temp_m["vel_err_mps"] == pytest.approx(0.0, abs=1e-6)
    assert temp_m["acc_err_mps2"] == pytest.approx(0.0, abs=1e-6)


def test_jittery_hand_perturbation():
    clip = _make_synthetic_clip(T=10, fps=10.0)
    gt = clip.annotations
    pred = copy.deepcopy(gt)
    delta = 0.01  # m, dt = 0.1 s -> vel = 2*delta/dt = 0.2 m/s, acc = 4*delta/dt^2 = 4.0 m/s^2
    signs = np.array([(-1.0) ** t for t in range(10)], dtype=np.float32)
    pred.hands["right"].joints_3d[:, :, 2] += signs[:, None] * delta

    temp_m, _ = compute_temporal_metrics(pred, gt)
    assert temp_m["vel_err_mps"] == pytest.approx(0.2, abs=1e-4)
    assert temp_m["acc_err_mps2"] == pytest.approx(4.0, abs=1e-3)
    assert temp_m["jitter_mps2"] == pytest.approx(4.0, abs=1e-3)
    assert temp_m["gt_jitter_mps2"] == pytest.approx(0.0, abs=1e-6)


def test_missing_and_nan_frames_handled():
    clip = _make_synthetic_clip(T=10, fps=10.0)
    gt = clip.annotations
    pred = copy.deepcopy(gt)
    # Mark 2 GT frames invalid, and 2 more pred frames NaN/invalid.
    gt.hands["right"].valid[0:2] = False
    pred.hands["right"].valid[2] = False
    pred.hands["right"].joints_3d[3, 0, :] = np.nan

    hand_m, _ = compute_hand_metrics(pred, gt)
    # 8 GT-valid frames, 6 predicted validly -> recall = 6/8 = 0.75.
    assert hand_m["hand_valid_frames"] == pytest.approx(6.0)
    assert hand_m["hand_recall"] == pytest.approx(0.75)
    assert hand_m["mpjpe_m"] == pytest.approx(0.0, abs=1e-6)


def test_object_translation_rotation_add_adds():
    clip = _make_synthetic_clip(T=6, fps=10.0)
    gt = clip.annotations

    # Case 1: Pure translation by 0.10 m along x.
    pred_t = copy.deepcopy(gt)
    pred_t.objects[0].T_cam_obj[:, 0, 3] += 0.10
    om_t, _ = compute_object_metrics(pred_t, gt, clip=clip)
    assert om_t["obj_trans_err_m"] == pytest.approx(0.10, abs=1e-5)
    assert om_t["obj_rot_err_deg"] == pytest.approx(0.0, abs=1e-4)
    assert om_t["obj_add_m"] == pytest.approx(0.10, abs=1e-5)

    # Case 2: Pure 90-degree rotation around z-axis on symmetric cube.
    pred_r = copy.deepcopy(gt)
    Rz90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    pred_r.objects[0].T_cam_obj[:, :3, :3] = Rz90[None, :, :]
    om_r, _ = compute_object_metrics(pred_r, gt, clip=clip)
    assert om_r["obj_trans_err_m"] == pytest.approx(0.0, abs=1e-6)
    assert om_r["obj_rot_err_deg"] == pytest.approx(90.0, abs=1e-3)
    assert om_r["obj_add_m"] > 0.04
    assert om_r["obj_adds_m"] == pytest.approx(0.0, abs=1e-5)


def test_penetration_and_contact_f1():
    clip = _make_synthetic_clip(T=8, fps=10.0)
    gt = clip.annotations
    # Put GT hand in contact on frames 0..3 (distance ~ 0.005 m outside cube face at z = 0.65 m)
    # and far away on frames 4..7 (z = 0.50 m -> distance ~ 0.15 m).
    gt.hands["right"].joints_3d[:4] = np.array([0.0, 0.0, 0.645], dtype=np.float32)
    gt.hands["right"].joints_3d[4:] = np.array([0.0, 0.0, 0.50], dtype=np.float32)

    # Case A: Penetrating hand placed at the center of the 0.10 m cube (depth = 0.05 m).
    pred_pen = copy.deepcopy(gt)
    pred_pen.hands["right"].joints_3d[:] = np.array([0.0, 0.0, 0.70], dtype=np.float32)
    phys_mesh, _ = compute_physics_metrics(pred_pen, gt, clip=clip, use_mano=False)
    assert phys_mesh["penetration_depth_m"] == pytest.approx(0.05, abs=1e-3)
    assert phys_mesh["penetration_frac"] == pytest.approx(1.0)
    # Box fallback (clip=None) gives exact 0.05 m as well.
    phys_box, _ = compute_physics_metrics(pred_pen, gt, clip=None, use_mano=False)
    assert phys_box["penetration_depth_m"] == pytest.approx(0.05, abs=1e-5)
    assert phys_box["penetration_frac"] == pytest.approx(1.0)

    # Case B: Contact F1 — pred matches 2 of 4 GT contact frames (TP=2, FN=2, FP=0 -> P=1, R=0.5, F1=2/3).
    pred_c = copy.deepcopy(gt)
    pred_c.hands["right"].joints_3d[2:4] = np.array([0.0, 0.0, 0.50], dtype=np.float32)
    phys_c, _ = compute_physics_metrics(pred_c, gt, clip=clip, use_mano=False, contact_threshold=0.01)
    assert phys_c["contact_precision"] == pytest.approx(1.0)
    assert phys_c["contact_recall"] == pytest.approx(0.5)
    assert phys_c["contact_f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)


def test_profiler_strata_and_report_io(tmp_path: Path):
    clip = _make_synthetic_clip(T=6, fps=10.0)
    gt = clip.annotations
    pred = copy.deepcopy(gt)
    pred.hands["right"].joints_3d += np.array([0.02, 0.0, 0.0], dtype=np.float32)

    res = evaluate_clip(pred, gt, clip, use_mano=False)
    strata = compute_frame_strata(gt, clip)
    assert len(strata) == 6
    assert all(set(v.keys()) == {"occlusion", "contact_phase", "camera_motion"} for v in strata.values())

    prof = profile_results([res], [strata], worst_k=3)
    m_path, r_path = write_report(tmp_path, prof, extractor_name="dummy", split_name="synthetic")
    data = json.loads(m_path.read_text())
    assert data["extractor"] == "dummy"
    assert data["overall"]["mpjpe_m"] == pytest.approx(0.02, abs=1e-5)
    assert len(data["worst_clips"]) == 1
    md = r_path.read_text()
    assert "# Evaluation Report: `dummy` on `synthetic`" in md
    assert "## Overall Metrics" in md
    assert "## Worst-1 Failure Clips" in md


# --------------------------------------------------------------------------- integration test
def test_hoi4d_smoke_ground_truth_integration(tmp_path: Path):
    """Run GroundTruthExtractor on 3 HOI4D smoke sequences, verify ~0 pose/jitter error,
    prediction caching, --use-cache reload, and clean report generation."""
    dataset, kind, seqs = load_eval_split("configs/data/month2_eval_splits.json", "hoi4d_smoke")
    assert dataset == "hoi4d"
    assert kind == "quantitative"
    assert len(seqs) >= 3

    cfg = load_config("configs/experiment/month2_eval.yaml", [
        "eval.split=hoi4d_smoke",
        "eval.extractor=ground_truth",
        "eval.max_sequences=3",
        "eval.max_frames=30",
        "eval.frame_stride=2",
        "eval.load_frames=false",
        "eval.save_predictions=true",
        "eval.use_mano=false",
    ])
    run1_dir = tmp_path / "run_gt"
    res1 = run_evaluation(cfg, run_dir=run1_dir, log=None)

    ov = res1.profile["overall"]
    assert ov["num_clips"] == 3
    assert ov["mpjpe_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["pa_mpjpe_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["rte_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["w_mpjpe_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["wa_mpjpe_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["obj_trans_err_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["obj_rot_err_deg"] == pytest.approx(0.0, abs=1e-3)
    assert ov["obj_add_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["obj_adds_m"] == pytest.approx(0.0, abs=1e-5)
    assert ov["vel_err_mps"] == pytest.approx(0.0, abs=1e-5)
    assert ov["acc_err_mps2"] == pytest.approx(0.0, abs=1e-5)
    assert ov["contact_f1"] == pytest.approx(1.0, abs=1e-5)

    assert res1.metrics_path.exists()
    assert res1.report_path.exists()
    parsed = json.loads(res1.metrics_path.read_text())
    assert parsed["overall"]["num_clips"] == 3
    assert "occlusion" in parsed["stratified"]
    assert "contact_phase" in parsed["stratified"]
    assert "camera_motion" in parsed["stratified"]

    # Re-evaluate strictly from cached predictions (--use-cache path).
    cfg_cached = load_config("configs/experiment/month2_eval.yaml", [
        "eval.split=hoi4d_smoke",
        "eval.extractor=ground_truth",
        "eval.max_sequences=3",
        "eval.max_frames=30",
        "eval.frame_stride=2",
        "eval.load_frames=false",
        "eval.save_predictions=false",
        "eval.use_mano=false",
        f"eval.use_cache={run1_dir / 'predictions'}",
    ])
    run2_dir = tmp_path / "run_cached"
    res2 = run_evaluation(cfg_cached, run_dir=run2_dir, log=None)
    assert res2.profile["overall"]["mpjpe_m"] == pytest.approx(0.0, abs=1e-5)
    assert res2.profile["overall"]["contact_f1"] == pytest.approx(1.0, abs=1e-5)
