"""Unit tests and gated real-HOI4D smoke test for WiLoRExtractor and WiLoR->StableHand chaining."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot.data.geometry import project
from robot.data.schema import Annotations, Clip, HAND_SIDES, HandTrack, SequenceMeta
from robot.extractors import (
    EXTRACTORS,
    PoseExtractor,
    StableHandExtractor,
    WiLoRExtractor,
    WiLoRStableHandExtractor,
)
from robot.extractors.wilor import (
    DEFAULT_WILOR_PYTHON,
    DEFAULT_WILOR_ROOT,
    flip_left_hand_mano,
    off_axis_turn,
    pack_wilor_arrays_to_annotations,
    wilor_cam_to_pinhole_trans,
    wilor_wrist_upstream,
)


# --------------------------------------------------------------------------- unit tests (CPU-only)
def test_wilor_and_chained_registration():
    assert "wilor" in EXTRACTORS
    assert EXTRACTORS["wilor"] is WiLoRExtractor
    assert issubclass(WiLoRExtractor, PoseExtractor)
    assert WiLoRExtractor.name == "wilor"

    assert "wilor_stablehand" in EXTRACTORS
    assert EXTRACTORS["wilor_stablehand"] is WiLoRStableHandExtractor
    assert issubclass(WiLoRStableHandExtractor, StableHandExtractor)
    assert WiLoRStableHandExtractor.name == "wilor_stablehand"

    chained = WiLoRStableHandExtractor()
    assert chained.proposal_mode == "extractor"
    assert chained.proposal_extractor == "wilor"
    assert chained.camera_mode == "oracle"


def test_stablehand_string_proposal_extractor_resolution():
    T = 4
    meta = SequenceMeta(
        dataset="synthetic",
        sequence_id="seq0",
        video_path="dummy.mp4",
        fps=15.0,
        num_frames=T,
        width=640,
        height=480,
        duration_s=T / 15.0,
    )
    ann = Annotations(
        frame_indices=np.arange(T, dtype=np.int64),
        timestamps=np.arange(T, dtype=np.float64) / 15.0,
        hands={side: HandTrack.empty(side, T) for side in HAND_SIDES},
        objects=[],
        T_world_cam=np.broadcast_to(np.eye(4, dtype=np.float32)[None], (T, 4, 4)).copy(),
    )
    clip = Clip(meta=meta, frames=None, K=None, annotations=ann)

    ext = StableHandExtractor(proposal_mode="extractor", proposal_extractor="ground_truth")
    hands, conf = ext._resolve_proposals(clip)
    assert set(hands.keys()) == {"left", "right"}
    assert conf is None
    assert ext._resolved_proposal_extractor is not None
    assert ext._resolved_proposal_extractor.name == "ground_truth"

    bad = StableHandExtractor(proposal_mode="extractor", proposal_extractor="does_not_exist")
    with pytest.raises(KeyError, match="Unknown proposal_extractor"):
        bad._resolve_proposals(clip)


def test_wilor_cam_to_pinhole_trans_centroid_and_depth():
    rng = np.random.default_rng(7)
    K = np.array([[1080.0, 0.0, 950.0], [0.0, 1082.0, 530.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Local MANO joints with non-zero centroid (like real MANO where origin != centroid).
    kpts_rel = rng.normal(0.0, 0.03, size=(21, 3)) + np.array([0.09, -0.05, 0.08])
    true_z_bar = 0.65
    f = 0.5 * (K[0, 0] + K[1, 1])
    box_size = 450.0
    s = 2.0 * f / (box_size * true_z_bar)
    pred_cam = np.array([s, 0.02, -0.01], dtype=np.float64)

    # Target 2D centroid at an off-center location (left side of 1080p frame).
    target_uv = np.array([520.0, 780.0])
    kpts_2d_wilor = rng.normal(0.0, 20.0, size=(21, 2))
    kpts_2d_wilor += target_uv - kpts_2d_wilor.mean(axis=0)

    trans = wilor_cam_to_pinhole_trans(pred_cam, box_size, kpts_rel, kpts_2d_wilor, K)
    j3d = kpts_rel + trans[None, :]

    # Mean depth must equal Z_bar = 2 * f / (box_size * s).
    assert np.isclose(j3d[:, 2].mean(), true_z_bar, atol=1e-6)
    # Pinhole projection of the 3D centroid must match the WiLoR 2D centroid exactly.
    centroid_uv = project(j3d.mean(axis=0, keepdims=True), K)[0]
    np.testing.assert_allclose(centroid_uv, target_uv, atol=1e-4)


def test_flip_left_hand_mano_convention():
    rng = np.random.default_rng(11)
    go_r = Rotation.random(random_state=rng).as_rotvec()
    hp_r = Rotation.random(15, random_state=rng).as_rotvec().reshape(45)
    kpts_r = rng.normal(0.0, 0.05, size=(21, 3))

    go_l, hp_l, kpts_l = flip_left_hand_mano(go_r, hp_r, kpts_r)

    # Mirror matrix M = diag(-1, 1, 1): R_l == M @ R_r @ M.
    M = np.diag([-1.0, 1.0, 1.0])
    R_r = Rotation.from_rotvec(go_r).as_matrix()
    R_l = Rotation.from_rotvec(go_l).as_matrix()
    np.testing.assert_allclose(R_l, M @ R_r @ M, atol=1e-6)

    for j in range(15):
        Rj_r = Rotation.from_rotvec(hp_r[3 * j:3 * (j + 1)]).as_matrix()
        Rj_l = Rotation.from_rotvec(hp_l[3 * j:3 * (j + 1)]).as_matrix()
        np.testing.assert_allclose(Rj_l, M @ Rj_r @ M, atol=1e-6)

    # 3D keypoints mirror across x.
    np.testing.assert_allclose(kpts_l[:, 0], -kpts_r[:, 0], atol=1e-6)
    np.testing.assert_allclose(kpts_l[:, 1:], kpts_r[:, 1:], atol=1e-6)

    # Involution check: flipping twice restores originals.
    go_rr, hp_rr, kpts_rr = flip_left_hand_mano(go_l, hp_l, kpts_l)
    np.testing.assert_allclose(go_rr, go_r, atol=1e-6)
    np.testing.assert_allclose(hp_rr, hp_r, atol=1e-6)
    np.testing.assert_allclose(kpts_rr, kpts_r, atol=1e-6)


def test_pack_wilor_arrays_missing_hand_masking():
    rng = np.random.default_rng(23)
    T = 5
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    raw: dict[str, np.ndarray] = {}
    for side in HAND_SIDES:
        raw[f"{side}_valid"] = np.zeros(T, dtype=bool)
        raw[f"{side}_global_orient"] = np.full((T, 3), np.nan, dtype=np.float32)
        raw[f"{side}_hand_pose"] = np.full((T, 45), np.nan, dtype=np.float32)
        raw[f"{side}_betas"] = np.full((T, 10), np.nan, dtype=np.float32)
        raw[f"{side}_kpts_3d_rel"] = np.full((T, 21, 3), np.nan, dtype=np.float32)
        raw[f"{side}_kpts_2d_wilor"] = np.full((T, 21, 2), np.nan, dtype=np.float32)
        raw[f"{side}_pred_cam"] = np.full((T, 3), np.nan, dtype=np.float32)
        raw[f"{side}_box_size"] = np.full((T,), np.nan, dtype=np.float32)
        raw[f"{side}_bbox"] = np.full((T, 4), np.nan, dtype=np.float32)
        raw[f"{side}_conf"] = np.zeros((T,), dtype=np.float32)

    # Right hand valid on frames [1, 3]; frame 4 has degenerate s <= 0 and must be masked out.
    for t in (1, 3, 4):
        raw["right_valid"][t] = True
        raw["right_global_orient"][t] = rng.normal(0.0, 0.2, size=3)
        raw["right_hand_pose"][t] = rng.normal(0.0, 0.2, size=45)
        raw["right_betas"][t] = rng.normal(0.0, 0.1, size=10)
        raw["right_kpts_3d_rel"][t] = rng.normal(0.0, 0.03, size=(21, 3))
        raw["right_kpts_2d_wilor"][t] = rng.uniform(300.0, 500.0, size=(21, 2))
        raw["right_pred_cam"][t] = np.array([6.0 if t != 4 else 0.0, 0.0, 0.0], dtype=np.float32)
        raw["right_box_size"][t] = 400.0
        raw["right_bbox"][t] = np.array([300.0, 250.0, 460.0, 410.0], dtype=np.float32)
        raw["right_conf"][t] = 0.85

    ann, confs = pack_wilor_arrays_to_annotations(
        raw=raw,
        K=K,
        frame_indices=np.arange(T, dtype=np.int64),
        timestamps=np.arange(T, dtype=np.float64) / 15.0,
    )

    assert ann.T_world_cam is None
    # Left hand completely unobserved -> all invalid & NaN.
    lh = ann.hands["left"]
    assert not lh.valid.any()
    assert np.isnan(lh.joints_3d).all()
    assert np.isnan(lh.mano_pose).all()
    assert np.all(confs["left"] == 0.0)

    # Right hand valid only on [1, 3] (frame 4 rejected due to s <= 0).
    rh = ann.hands["right"]
    np.testing.assert_array_equal(rh.valid, np.array([False, True, False, True, False]))
    for t in (0, 2, 4):
        assert np.isnan(rh.joints_3d[t]).all()
        assert np.isnan(rh.joints_2d[t]).all()
        assert np.isnan(rh.mano_pose[t]).all()
        assert np.isnan(rh.mano_betas[t]).all()
        assert np.isnan(rh.mano_trans[t]).all()
        assert confs["right"][t] == 0.0
    for t in (1, 3):
        assert np.isfinite(rh.joints_3d[t]).all()
        assert np.isfinite(rh.joints_2d[t]).all()
        assert np.isfinite(rh.mano_pose[t]).all()
        assert np.isfinite(rh.mano_betas[t]).all()
        assert np.isfinite(rh.mano_trans[t]).all()
        np.testing.assert_allclose(rh.joints_2d[t], project(rh.joints_3d[t], K), atol=1e-4)
        assert np.isclose(confs["right"][t], 0.85)


def test_off_axis_recovers_hand_seen_by_a_camera_aimed_at_it():
    """A small hand far off-centre, predicted as WiLoR would: relative to its own camera ray."""
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]], dtype=np.float32)
    ray = np.array([0.45, -0.25, 1.0])
    true = np.random.default_rng(0).normal(0, 0.004, (21, 3))
    true += ray * 0.6 - true.mean(axis=0)
    k2d = project(true, K)
    turn = off_axis_turn(k2d, K)
    np.testing.assert_allclose(turn.apply([0, 0, 1]), ray / np.linalg.norm(ray), atol=1e-3)

    seen = turn.inv().apply(true - true[0])  # orientation in the crop's own view
    # Apparent size: geometric mean of the radial and tangential magnification.
    centre = true.mean(axis=0)
    J = np.array([[1, 0, -ray[0]], [0, 1, -ray[1]]]) * 900.0 / centre[2]
    u = ray / np.linalg.norm(ray)
    a = np.cross(u, [0, 1, 0]) / np.linalg.norm(np.cross(u, [0, 1, 0]))
    scale = np.sqrt(abs(np.linalg.det(J @ np.stack([a, np.cross(u, a)], axis=1))))
    raw = {}
    for side in HAND_SIDES:
        raw |= {
            f"{side}_valid": np.array([side == "right"]),
            f"{side}_global_orient": np.zeros((1, 3)),
            f"{side}_hand_pose": np.zeros((1, 45)),
            f"{side}_betas": np.zeros((1, 10)),
            f"{side}_kpts_3d_rel": seen[None],
            f"{side}_kpts_2d_wilor": k2d[None],
            f"{side}_pred_cam": np.array([[2.0, 0, 0]]),
            f"{side}_box_size": np.array([scale]),  # 2 f / (box * s) = f / scale
        }
    pack = lambda on: pack_wilor_arrays_to_annotations(raw, K, np.arange(1), np.zeros(1), off_axis=on)[0].hands["right"]
    fixed, plain = pack(True), pack(False)
    np.testing.assert_allclose(fixed.joints_3d[0], true, atol=5e-4)
    np.testing.assert_allclose(fixed.mano_pose[0, :3], turn.as_rotvec(), atol=1e-6)
    np.testing.assert_allclose(fixed.joints_3d[0, 0] - fixed.mano_trans[0], seen[0], atol=1e-6)
    assert np.linalg.norm(plain.joints_3d[0] - true, axis=1).mean() > 0.02


def test_wilor_wrist_upstream_matches_stock_full_image_translation():
    K = np.array([[800.0, 0, 600.0], [0, 800.0, 300.0], [0, 0, 1]])
    raw = {}
    for side in HAND_SIDES:
        raw[f"{side}_pred_cam"] = np.array([[8.0, 0.01, -0.02]])
        raw[f"{side}_bbox"] = np.array([[700.0, 300.0, 800.0, 400.0]])
        raw[f"{side}_box_size"] = np.array([250.0])
        raw[f"{side}_kpts_3d_rel"] = np.full((1, 21, 3), 0.05)
    w = wilor_wrist_upstream(raw, K, width=1280, height=720)["right"][0]
    k = 2.0 / (250.0 * 8.0)  # image centre (640, 360), not the principal point
    np.testing.assert_allclose(w, [0.01 + 110 * k + 0.05, -0.02 - 10 * k + 0.05, 800 * k + 0.05])


# --------------------------------------------------------------------------- gated real-HOI4D smoke test
_HAS_WILOR = (
    DEFAULT_WILOR_ROOT.is_dir()
    and DEFAULT_WILOR_PYTHON.is_file()
    and (DEFAULT_WILOR_ROOT / "wilor_mini" / "pretrained_models" / "wilor_final.ckpt").is_file()
)


@pytest.mark.skipif(not _HAS_WILOR, reason="WiLoR-mini repo, conda env, or weights not installed")
def test_wilor_real_hoi4d_smoke():
    from robot.data.loader import EgoLoader
    from robot.hands.mano import ManoModel

    loader = EgoLoader(modalities=["rgb"])
    try:
        clip = loader.load_clip(
            "hoi4d",
            "ZY20210800004-H4-C20-N41-S301-s05-T3",
            frame_indices=[30, 40, 50, 60],
        )
    except Exception as exc:
        pytest.skip(f"HOI4D dataset unavailable: {exc}")

    extractor = WiLoRExtractor(persistent=False)
    ann = extractor.extract(clip)
    assert ann.T_world_cam is None

    mano = ManoModel()
    for side in ("left", "right"):
        ph = ann.hands[side]
        gh = clip.annotations.hands[side]
        both = ph.valid & gh.valid
        assert both.any(), f"Expected at least one valid {side} hand frame"

        t = int(np.flatnonzero(both)[0])
        mpjpe_mm = float(np.linalg.norm(ph.joints_3d[t] - gh.joints_3d[t], axis=-1).mean() * 1000.0)
        assert mpjpe_mm < 80.0, f"{side} MPJPE too high: {mpjpe_mm:.1f} mm"

        # Verify ManoModel FK agrees with WiLoR joints_3d to within 5 mm.
        fk_j3d = mano.joints(
            side,
            ph.mano_pose[t:t + 1],
            ph.mano_betas[t:t + 1],
            ph.mano_trans[t:t + 1],
        )[0]
        fk_diff_mm = float(np.linalg.norm(fk_j3d - ph.joints_3d[t], axis=-1).mean() * 1000.0)
        assert fk_diff_mm < 5.0, f"{side} ManoModel FK mismatch: {fk_diff_mm:.2f} mm"
