"""Unit tests and gated HOI4D smoke test for StableHandExtractor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot.data.geometry import make_T, project
from robot.data.schema import Annotations, Clip, HAND_SIDES, HandTrack, SequenceMeta
from robot.extractors.base import EXTRACTORS, PoseExtractor
from robot.extractors.stablehand import (
    DEFAULT_STABLEHAND_PYTHON,
    DEFAULT_STABLEHAND_ROOT,
    StableHandExtractor,
    anchor_to_wrists,
    axis_angle_to_matrix,
    build_canonical_frame,
    camera_poses_to_canonical,
    keep_proposal_hands,
    load_wilor_cache_as_hands,
    matrix_to_axis_angle,
    matrix_to_rot6d_cols,
    matrix_to_rot6d_rows,
    move_wrists,
    neutral_depth_signal,
    proposals_cam_to_stablehand,
    quat_wxyz_to_matrix,
    rot6d_to_matrix_cols,
    rot6d_to_matrix_rows,
    stablehand_world_to_annotations,
)


def _random_rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    return Rotation.random(n, random_state=rng).as_matrix()


def _synthetic_camera_trajectory(rng: np.random.Generator, T: int) -> np.ndarray:
    poses = np.zeros((T, 4, 4), dtype=np.float64)
    R = _random_rotations(rng, T)
    t = rng.uniform(-0.5, 0.5, size=(T, 3))
    poses[:, :3, :3] = R
    poses[:, :3, 3] = t
    poses[:, 3, 3] = 1.0
    return poses


# --------------------------------------------------------------------------- unit tests
def test_extractor_registration():
    assert "stablehand" in EXTRACTORS
    assert EXTRACTORS["stablehand"] is StableHandExtractor
    assert issubclass(StableHandExtractor, PoseExtractor)
    assert StableHandExtractor.name == "stablehand"


def test_rotation_helpers_roundtrip():
    rng = np.random.default_rng(0)
    R = _random_rotations(rng, 12)

    np.testing.assert_allclose(rot6d_to_matrix_rows(matrix_to_rot6d_rows(R)), R, atol=1e-6)
    np.testing.assert_allclose(rot6d_to_matrix_cols(matrix_to_rot6d_cols(R)), R, atol=1e-6)
    np.testing.assert_allclose(axis_angle_to_matrix(matrix_to_axis_angle(R)), R, atol=1e-6)

    q_xyzw = Rotation.from_matrix(R).as_quat()
    q_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, :3]], axis=-1)
    np.testing.assert_allclose(quat_wxyz_to_matrix(q_wxyz), R, atol=1e-6)
    # Zero quaternion should safely map to identity.
    np.testing.assert_allclose(quat_wxyz_to_matrix(np.zeros((1, 4))), np.eye(3)[None], atol=1e-6)


@pytest.mark.parametrize("gravity", ["opencv", "hoi4d", "hot3d", "arctic"])
def test_canonical_frame_alignment(gravity: str):
    rng = np.random.default_rng(1)
    T_wc = _synthetic_camera_trajectory(rng, 10)
    R_cfw, c0 = build_canonical_frame(T_wc[0], gravity_down=gravity)
    T_cc, cam_feats = camera_poses_to_canonical(T_wc, R_cfw, c0)

    # Frame 0 camera must sit at the canonical origin.
    np.testing.assert_allclose(T_cc[0, :3, 3], np.zeros(3), atol=1e-6)
    # R_cfw must be a proper rotation matrix.
    np.testing.assert_allclose(R_cfw @ R_cfw.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R_cfw), 1.0, atol=1e-6)
    # cam_feats encodes columns of R_canon_cam + translation.
    np.testing.assert_allclose(rot6d_to_matrix_cols(cam_feats[:, :6]), T_cc[:, :3, :3], atol=1e-5)
    np.testing.assert_allclose(cam_feats[:, 6:9], T_cc[:, :3, 3], atol=1e-5)


@pytest.mark.parametrize("rot_column,orient_flip", [(False, True), (True, False)])
def test_cam_to_stablehand_to_annotations_roundtrip(rot_column: bool, orient_flip: bool):
    rng = np.random.default_rng(42)
    T = 8
    T_wc = _synthetic_camera_trajectory(rng, T)
    R_cfw, c0 = build_canonical_frame(T_wc[0], gravity_down="hoi4d")
    T_cc, _ = camera_poses_to_canonical(T_wc, R_cfw, c0)
    R_cc = T_cc[:, :3, :3]
    t_cc = T_cc[:, :3, 3]

    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    j0_by_side = {
        "left": np.array([-0.09, 0.005, 0.006], dtype=np.float64),
        "right": np.array([0.09, 0.005, 0.006], dtype=np.float64),
    }

    hands_in: dict[str, HandTrack] = {}
    joints_canon_by_side: dict[str, np.ndarray] = {}
    pred_world = np.zeros((T, 108), dtype=np.float64)

    for si, side in enumerate(HAND_SIDES):
        off = si * 54
        valid = np.ones(T, dtype=bool)
        if side == "left":
            valid[3] = False  # test missing-frame NaN masking

        R_hand_cam = _random_rotations(rng, T)
        go_cam = matrix_to_axis_angle(R_hand_cam)
        hp = rng.uniform(-0.3, 0.3, size=(T, 45))
        pose = np.concatenate([go_cam, hp], axis=-1).astype(np.float32)
        betas = np.broadcast_to(rng.normal(0.0, 0.2, size=(1, 10)).astype(np.float32), (T, 10)).copy()

        # Place hand in front of camera (+z in OpenCV camera frame).
        trans_cam = np.stack([
            rng.uniform(-0.15, 0.15, size=T),
            rng.uniform(-0.15, 0.15, size=T),
            rng.uniform(0.45, 0.75, size=T),
        ], axis=-1).astype(np.float32)
        wrist_cam = trans_cam.astype(np.float64) + j0_by_side[side][None, :]
        # Build synthetic 21 joints in camera frame anchored at wrist_cam.
        offsets_local = rng.uniform(-0.08, 0.08, size=(21, 3))
        offsets_local[0] = 0.0
        j3d_cam = wrist_cam[:, None, :] + np.einsum("tij,kj->tki", R_hand_cam, offsets_local)
        j2d_cam = project(j3d_cam, K)

        # Ground-truth canonical world representation that StableHand DiT would predict.
        R_canon = np.einsum("tij,tjk->tik", R_cc, R_hand_cam)
        wrist_canon = np.einsum("tij,tj->ti", R_cc, wrist_cam) + t_cc
        trans_canon = wrist_canon - j0_by_side[side][None, :]
        pred_world[:, off:off + 6] = (
            matrix_to_rot6d_cols(R_canon) if rot_column else matrix_to_rot6d_rows(R_canon)
        )
        pred_world[:, off + 6:off + 51] = hp
        pred_world[:, off + 51:off + 54] = trans_canon
        joints_canon_by_side[side] = np.einsum("tij,tkj->tki", R_cc, j3d_cam) + t_cc[:, None, :]

        # Mask invalid frame in input track.
        pose_in = pose.copy()
        trans_in = trans_cam.copy()
        j3d_in = j3d_cam.astype(np.float32).copy()
        pose_in[~valid] = np.nan
        trans_in[~valid] = np.nan
        j3d_in[~valid] = np.nan
        hands_in[side] = HandTrack(side, valid, j2d_cam, j3d_in, pose_in, betas, trans_in)

    # Check forward packing into StableHand inputs.
    prop_world, prop_cam, prop_conf, betas_20 = proposals_cam_to_stablehand(
        hands_in, T_cc, proposal_orient_flip=orient_flip, j0_by_side=j0_by_side,
    )
    assert prop_world.shape == (T, 108)
    assert prop_cam.shape == (T, 108)
    assert prop_conf.shape == (T, 2)
    assert betas_20.shape == (20,)
    assert prop_conf[3, 0] == 0.0
    assert np.all(prop_world[3, :54] == 0.0)
    assert np.all(prop_conf[:, 1] == 1.0)

    # Check inverse conversion back to egoformat-v1.1 Annotations.
    ann = stablehand_world_to_annotations(
        pred_world=pred_world,
        betas=betas_20,
        T_canon_cam=T_cc,
        frame_indices=np.arange(T, dtype=np.int64),
        timestamps=np.arange(T, dtype=np.float64) / 15.0,
        T_world_cam=T_wc,
        K=K,
        rot_column=rot_column,
        j0_by_side=j0_by_side,
        joints_canon_by_side=joints_canon_by_side,
        valid_by_side={s: hands_in[s].valid for s in HAND_SIDES},
    )
    assert ann.T_world_cam is not None
    np.testing.assert_allclose(ann.T_world_cam, T_wc.astype(np.float32), atol=1e-6)

    for side in HAND_SIDES:
        h_in = hands_in[side]
        h_out = ann.hands[side]
        m = h_in.valid
        np.testing.assert_array_equal(h_out.valid, m)
        # Rotation matrices from recovered global_orient match original.
        R_in = axis_angle_to_matrix(h_in.mano_pose[m, :3])
        R_out = axis_angle_to_matrix(h_out.mano_pose[m, :3])
        np.testing.assert_allclose(R_out, R_in, atol=1e-5)
        np.testing.assert_allclose(h_out.mano_pose[m, 3:], h_in.mano_pose[m, 3:], atol=1e-5)
        np.testing.assert_allclose(h_out.mano_trans[m], h_in.mano_trans[m], atol=1e-5)
        np.testing.assert_allclose(h_out.joints_3d[m], h_in.joints_3d[m], atol=1e-5)
        np.testing.assert_allclose(h_out.joints_2d[m], h_in.joints_2d[m], atol=1e-3)
        if (~m).any():
            assert np.isnan(h_out.joints_3d[~m]).all()
            assert np.isnan(h_out.mano_pose[~m]).all()


def test_load_wilor_cache_as_hands(tmp_path: Path):
    T = 5
    npz_path = tmp_path / "clip.npz"
    np.savez(
        npz_path,
        L_present=np.array([1, 1, 0, 1, 1], dtype=np.uint8),
        R_present=np.zeros(T, dtype=np.uint8),
        L_t=np.tile(np.array([[0.1, 0.2, 0.5]], dtype=np.float32), (T, 1)),
        R_t=np.zeros((T, 3), dtype=np.float32),
        L_q=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1)),
        R_q=np.zeros((T, 4), dtype=np.float32),
        L_poses=np.zeros((T, 15, 3), dtype=np.float32),
        R_poses=np.zeros((T, 15, 3), dtype=np.float32),
        L_conf=np.array([0.9, 0.8, 0.0, 0.7, 0.95], dtype=np.float32),
        R_conf=np.zeros(T, dtype=np.float32),
    )
    hands, confs = load_wilor_cache_as_hands(npz_path, T=T)
    assert hands["left"].valid.tolist() == [True, True, False, True, True]
    assert not hands["right"].valid.any()
    np.testing.assert_allclose(hands["left"].joints_3d[0, 0], [0.1, 0.2, 0.5], atol=1e-6)
    np.testing.assert_allclose(confs["left"][0], 0.9, atol=1e-6)


def test_oracle_camera_requires_T_world_cam():
    meta = SequenceMeta("dummy", "seq0", "a.mp4", 15.0, 4, 640, 480, 4 / 15.0)
    ann = Annotations.empty(np.arange(4), fps=15.0)
    clip = Clip(meta=meta, frames=None, K=None, annotations=ann)
    ext = StableHandExtractor(camera_mode="oracle", proposal_mode="annotations")
    with pytest.raises((ValueError, FileNotFoundError)):
        ext._resolve_camera(clip)


# --------------------------------------------------------------------------- gated HOI4D smoke test
_HAS_STABLEHAND = (
    DEFAULT_STABLEHAND_ROOT.is_dir()
    and DEFAULT_STABLEHAND_PYTHON.is_file()
    and (DEFAULT_STABLEHAND_ROOT / "save/dit_arctic/model.pt").is_file()
    and (DEFAULT_STABLEHAND_ROOT / "save/qn/model.pt").is_file()
    and (DEFAULT_STABLEHAND_ROOT / "data_loaders/mano_models/MANO_RIGHT.pkl").is_file()
)


def _load_one_hoi4d_clip(length: int = 32) -> Clip | None:
    try:
        from robot.data.loader import EgoLoader

        loader = EgoLoader()
        idx = loader.index("hoi4d")
        seqs = idx.filter(require=["has_hand_pose", "has_camera_pose"])
        if not seqs:
            return None
        return loader.load_clip("hoi4d", seqs[0].sequence_id, range(length), with_frames=False)
    except Exception:
        return None


def test_ego_gravity_follows_first_camera():
    # The guess is defined in the first camera, so it must not depend on the world frame.
    T_wc = np.tile(np.eye(4), (2, 1, 1))
    T_wc[:, :3, :3] = Rotation.from_euler("xyz", [20, -50, 130], degrees=True).as_matrix()
    R_cfw, _ = build_canonical_frame(T_wc[0], gravity_down="ego")
    R_ref, _ = build_canonical_frame(np.eye(4), gravity_down="ego")
    np.testing.assert_allclose(R_cfw @ T_wc[0, :3, :3], R_ref, atol=1e-9)
    # An upright camera looking at a table: its optical axis points forward and down.
    assert R_ref[1, 2] < -0.5 and R_ref[2, 2] > 0.2


def test_keep_proposal_hands_only_where_detected():
    rng = np.random.default_rng(0)
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])

    def tracks(valid):
        out = {s: HandTrack.empty(s, 3) for s in HAND_SIDES}
        h = out["right"]
        h.valid[:] = valid
        v = h.valid
        h.joints_3d[v] = rng.normal([0, 0, 0.6], 0.03, (v.sum(), 21, 3))
        h.joints_2d[v] = project(h.joints_3d[v], K)
        h.mano_pose[v], h.mano_betas[v] = rng.normal(size=(v.sum(), 48)), rng.normal(size=(v.sum(), 10))
        h.mano_trans[v] = h.joints_3d[v, 0] - 0.09
        return out

    prop, ref = tracks([True, False, True]), tracks([True, True, True])
    before = {n: getattr(ref["right"], n).copy() for n in ("joints_3d", "mano_pose", "mano_trans")}
    ann = Annotations(frame_indices=np.arange(3), timestamps=np.arange(3) / 15.0, hands=ref, objects=[], T_world_cam=None)
    out = keep_proposal_hands(ann, prop, K).hands
    r, p = out["right"], prop["right"]
    np.testing.assert_allclose(r.joints_3d[:, 0], before["joints_3d"][:, 0], atol=1e-6)  # refined wrist everywhere
    for t in (0, 2):
        np.testing.assert_allclose(r.joints_3d[t] - r.joints_3d[t, 0], p.joints_3d[t] - p.joints_3d[t, 0], atol=1e-6)
        np.testing.assert_allclose(r.mano_pose[t], p.mano_pose[t])
        np.testing.assert_allclose(r.mano_trans[t], r.joints_3d[t, 0] - 0.09, atol=1e-6)
        np.testing.assert_allclose(r.joints_2d[t], project(r.joints_3d[t], K), atol=1e-3)
    for n, v in before.items():  # undetected frame untouched
        np.testing.assert_allclose(getattr(r, n)[1], v[1])
    assert r.valid.all() and not out["left"].valid.any()


def test_stablehand_gets_uncorrected_hands_and_keeps_corrected_ones():
    T = 3
    def track(offset):
        hands = {s: HandTrack.empty(s, T) for s in HAND_SIDES}
        hands["right"].valid[:] = True
        hands["right"].joints_3d[:] = offset
        hands["right"].mano_trans[:] = offset
        return hands
    corrected, uncorrected = track(0.5), track(0.4)

    class Fake(PoseExtractor):
        name = "fake"
        last_uncorrected_hands = uncorrected
        last_upstream_wrist_by_side = {"left": np.full((T, 3), np.nan), "right": np.full((T, 3), 0.45)}

        def extract(self, clip):
            return Annotations(frame_indices=np.arange(T), timestamps=np.arange(T) / 15.0, hands=corrected, objects=[], T_world_cam=None)

    ext = StableHandExtractor(proposal_mode="extractor", proposal_extractor=Fake())
    clip = type("C", (), {"annotations": Fake().extract(None)})()
    fed, _ = ext._resolve_proposals(clip)
    np.testing.assert_allclose(fed["right"].joints_3d, 0.45, atol=1e-6)
    assert ext._own_hands is corrected


def test_anchor_to_wrists_removes_constant_offset_only():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    T = 5
    hands = {s: HandTrack.empty(s, T) for s in HAND_SIDES}
    h = hands["right"]
    h.valid[:] = True
    h.joints_3d[:] = np.random.default_rng(1).normal([0, 0, 0.6], 0.03, (T, 21, 3))
    h.mano_trans[:] = h.joints_3d[:, 0] - 0.09
    before = h.joints_3d.copy()
    offset = np.array([0.01, -0.02, -0.03])
    wrists = {"left": np.full((T, 3), np.nan), "right": before[:, 0] + offset}
    wrists["right"][1] += 0.5  # one bad detection must not matter
    wrists["right"][4] = np.nan  # nor a missed frame
    ann = Annotations(frame_indices=np.arange(T), timestamps=np.arange(T) / 15.0, hands=hands, objects=[], T_world_cam=None)
    out = anchor_to_wrists(ann, wrists, K).hands
    np.testing.assert_allclose(out["right"].joints_3d, before + offset, atol=1e-6)
    np.testing.assert_allclose(out["right"].mano_trans, before[:, 0] - 0.09 + offset, atol=1e-6)
    np.testing.assert_allclose(out["right"].joints_2d, project(before.reshape(-1, 3) + offset, K).reshape(T, 21, 2), atol=1e-2)
    assert not out["left"].valid.any()


def test_neutral_depth_signal_and_move_wrists():
    hands = {s: HandTrack.empty(s, 3) for s in HAND_SIDES}
    right = hands["right"]
    right.valid[:2] = True
    right.joints_3d[:2] = np.linspace(0.4, 0.6, 21)[None, :, None]
    right.mano_trans[:2] = 0.1
    sig = neutral_depth_signal(hands)
    np.testing.assert_allclose(sig[:, 0], [[0, 1, 0]] * 3)  # never detected: upstream's filler
    np.testing.assert_allclose(sig[2, 1], [0, 1, 0])
    np.testing.assert_allclose(sig[:2, 1, 0] * sig[:2, 1, 1], 0.5, atol=1e-6)  # ratio * depth = hand z

    wrists = {s: np.full((3, 3), np.nan) for s in HAND_SIDES}
    wrists["right"][:2] = [0.0, 0.1, 0.7]
    moved = move_wrists(hands, wrists)["right"]
    np.testing.assert_allclose(moved.joints_3d[:2, 0], wrists["right"][:2], atol=1e-6)
    np.testing.assert_allclose(moved.joints_3d[0] - moved.joints_3d[0, 0], right.joints_3d[0] - right.joints_3d[0, 0], atol=1e-6)
    np.testing.assert_allclose(moved.mano_trans[0] - 0.1, wrists["right"][0] - 0.4, atol=1e-6)
    np.testing.assert_allclose(right.joints_3d[0, 0], 0.4)  # input untouched


@pytest.mark.skipif(not _HAS_STABLEHAND, reason="StableHand repo, conda env, or checkpoints not installed")
def test_stablehand_hoi4d_smoke():
    clip = _load_one_hoi4d_clip(length=32)
    if clip is None:
        pytest.skip("HOI4D dataset index or hand+camera sequence not available")

    ext = StableHandExtractor(
        checkpoint="arctic",
        camera_mode="oracle",
        proposal_mode="annotations",
        gravity_down="hoi4d",
        n_steps=10,
        seed=42,
    )
    pred = ext.extract(clip)

    T = clip.annotations.num_frames
    assert pred.num_frames == T
    assert pred.T_world_cam is not None
    assert pred.T_world_cam.shape == (T, 4, 4)

    # At least one hand is annotated in the selected HOI4D clip.
    observed_sides = [s for s in HAND_SIDES if clip.annotations.hands[s].valid.any()]
    assert observed_sides

    from robot.hands.mano import ManoModel

    mano = ManoModel(device="cpu", flat_hand_mean=True, fix_left_shapedirs=False)
    for side in HAND_SIDES:
        gt_h = clip.annotations.hands[side]
        pr_h = pred.hands[side]
        if side not in observed_sides:
            assert not pr_h.valid.any()
            assert np.isnan(pr_h.joints_3d).all()
            continue

        assert pr_h.valid.all()
        assert pr_h.joints_3d.shape == (T, 21, 3)
        assert pr_h.joints_2d.shape == (T, 21, 2)
        assert pr_h.mano_pose.shape == (T, 48)
        assert pr_h.mano_betas.shape == (T, 10)
        assert pr_h.mano_trans.shape == (T, 3)
        assert np.isfinite(pr_h.joints_3d).all()
        assert np.isfinite(pr_h.mano_pose).all()
        assert np.isfinite(pr_h.mano_trans).all()

        # Verify camera-frame MANO params reproduce joints_3d via robot.hands.mano.ManoModel.
        fk_joints = mano.joints(side, pr_h.mano_pose, pr_h.mano_betas, pr_h.mano_trans)
        np.testing.assert_allclose(fk_joints, pr_h.joints_3d, atol=1e-4)

        # Sanity check: predicted joints stay in the same physical ballpark as GT (not flipped/exploded).
        m = gt_h.valid
        mpjpe_m = float(np.linalg.norm(pr_h.joints_3d[m] - gt_h.joints_3d[m], axis=-1).mean())
        assert mpjpe_m < 0.25, f"Unexpectedly large MPJPE on HOI4D smoke clip: {mpjpe_m * 1000:.1f} mm"
