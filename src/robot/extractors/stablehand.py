"""StableHand world-space bimanual hand pose extractor (Month 2 baseline).

Wraps the isolated StableHand repository (default ``/home/nguyenlt/Robot/stablehand``)
and its ``stablehand`` conda environment via a subprocess bridge, converting outputs
into ``egoformat-v1.1`` :class:`~robot.data.schema.Annotations`.

StableHand is a quality-aware flow-matching motion prior (DiT + Quality Network) that
refines noisy per-frame camera-space hand proposals into temporally coherent 4D
world-space dual-hand motion. It requires:

1. **Camera trajectory** (``camera_mode``):
   - ``"oracle"`` (default): uses ``clip.annotations.T_world_cam`` (e.g. HOI4D GT).
   - ``"vggt_cache"``: loads precomputed VGGT-Omega ``camera_extrinsics`` from
     ``vggt_dir/<clip_id>.npz``.
   - ``"identity"``: static identity camera for all frames.

2. **Initial per-frame camera-space hand proposals** (``proposal_mode``):
   - ``"extractor"``: invokes an upstream per-frame :class:`PoseExtractor` (e.g.
     WiLoR or HaMeR) passed as ``proposal_extractor``.
   - ``"wilor_cache"``: loads precomputed WiLoR proposals from
     ``wilor_dir/<clip_id>.npz`` (and optional visual/scene/depth caches).
   - ``"annotations"``: uses ``clip.annotations.hands`` as initial camera-space
     proposals (for oracle/synthetic-noise refinement benchmarks and smoke tests
     when WiLoR preprocessing is not installed).

What the released (2026-09 "enhanced") checkpoints need from a WiLoR proposal, checked against
upstream's ARCTIC caches: WiLoR's pooled ViT features, stock WiLoR wrist positions
(:func:`~robot.extractors.wilor.wilor_wrist_upstream`), a depth cue
(:func:`neutral_depth_signal` replaces VGGT-Omega, whose weights are gated), a roughly
gravity-aligned frame, and for ``arctic`` adding MANO's average hand to the output fingers.
See ``docs/STABLEHAND_INPUTS.md``.

All coordinate-frame, 6D-rotation, and MANO conversions are implemented as pure-NumPy
functions so they can be unit-tested on any machine without PyTorch or weights.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from robot.data.geometry import project
from robot.data.schema import Annotations, Clip, HAND_SIDES, HandTrack
from robot.extractors.base import EXTRACTORS, PoseExtractor, register_extractor

DEFAULT_STABLEHAND_ROOT = Path("/home/nguyenlt/Robot/stablehand")
DEFAULT_STABLEHAND_PYTHON = Path("/home/nguyenlt/miniforge3/envs/stablehand/bin/python")

SINGLE_HAND_DIM = 54
DUAL_HAND_DIM = 108

# Documented deployment sigmas (wrist_mm, finger_mm) from StableHand README / demo.sh.
CHECKPOINT_PRESETS: dict[str, dict[str, Any]] = {
    "arctic": {
        "ckpt": "save/dit_arctic/model.pt",
        "qn_ckpt": "save/qn/model.pt",
        "normalizer_dir": "data/normalizers/arctic",
        "qn_sigma": (29.102446586693446, 11.377515771894934),
        # Trained on ARCTIC MANO parameters whose fingers are relative to MANO's average hand,
        # while its WiLoR input and upstream's FK are flat-hand. Decode by adding the mean back.
        "fingers_relative_to_mean": True,
    },
    "hot3d": {
        "ckpt": "save/dit_hot3d/model.pt",
        "qn_ckpt": "save/qn/model.pt",
        "normalizer_dir": "data/normalizers/hot3d",
        "qn_sigma": (26.18328668456495, 3.9939303136949373),
        "fingers_relative_to_mean": False,
    },
}

# Gravity-down unit vectors in world coordinates for known dataset conventions.
# OpenCV camera-0 worlds (HOI4D) have +y pointing down in image space.
GRAVITY_PRESETS: dict[str, tuple[float, float, float]] = {
    "opencv": (0.0, 1.0, 0.0),
    "hoi4d": (0.0, 1.0, 0.0),
    "hot3d": (0.0, -1.0, 0.0),
    "arctic": (0.0, 0.0, -1.0),
}
# "ego": gravity unknown, first camera is an upright head camera looking down at the hands.
# The tilt is the median over StableHand's ARCTIC clips; on HOI4D val it does as well as gravity
# from the room scan, while assuming a level camera ("opencv") puts hands outside the prior.
EGO_CAMERA_TILT_DEG = 65.0

# Median (WiLoR hand depth) / (VGGT-Omega scene depth) over StableHand's released ARCTIC caches.
NEUTRAL_DEPTH_RATIO = 1.7


def neutral_depth_signal(hands: dict[str, HandTrack]) -> np.ndarray:
    """Quality Network depth cue ``(T, 2, 3)`` for clips without VGGT-Omega depth.

    The channels are (scene depth at the hand, WiLoR hand depth / scene depth, validity).
    Detected hands get a typical "scene depth agrees with the hand" value; undetected hands
    get upstream's ``(0, 1, 0)``. An all-zero signal never occurs in upstream data and makes
    the Quality Network distrust good hands (ARCTIC root-relative error 24 -> 30 mm), while
    this one matches real VGGT-Omega depth there.
    """
    T = len(hands[HAND_SIDES[0]].valid)
    out = np.zeros((T, 2, 3), dtype=np.float32)
    out[..., 1] = 1.0
    for si, side in enumerate(HAND_SIDES):
        v = np.asarray(hands[side].valid, dtype=bool)
        if v.any():
            out[v, si, 0] = hands[side].joints_3d[v, :, 2].mean(axis=1) / NEUTRAL_DEPTH_RATIO
            out[v, si, 1] = NEUTRAL_DEPTH_RATIO
            out[v, si, 2] = 1.0
    return np.nan_to_num(out)


def move_wrists(hands: dict[str, HandTrack], wrists: dict[str, np.ndarray]) -> dict[str, HandTrack]:
    """Translate each hand track rigidly so its wrist sits at ``wrists[side]`` ``(T, 3)``."""
    out = {}
    for side, h in hands.items():
        d = (wrists[side] - h.joints_3d[:, 0]).astype(np.float32)
        out[side] = replace(h, joints_3d=h.joints_3d + d[:, None], mano_trans=h.mano_trans + d)
    return out


def anchor_to_wrists(
    refined: Annotations, wrists: dict[str, np.ndarray], K: np.ndarray | None
) -> Annotations:
    """Shift each refined track by its median offset to ``wrists[side]`` ``(T, 3)``, camera frame.

    One constant shift per hand and clip, so the refined motion stays as smooth as it was.
    ``wrists`` is NaN where the hand was not detected. Edits ``refined`` in place and returns it.
    """
    for side, out in refined.hands.items():
        gap = wrists[side] - out.joints_3d[:, 0]
        seen = out.valid & np.isfinite(gap).all(axis=1)
        if not seen.any():
            continue
        moved = move_wrists({side: out}, {side: out.joints_3d[:, 0] + np.median(gap[seen], axis=0)})[side]
        if K is not None:
            moved.joints_2d = out.joints_2d.copy()
            moved.joints_2d[out.valid] = project(moved.joints_3d[out.valid], np.asarray(K))
        refined.hands[side] = moved
    return refined


def keep_proposal_hands(
    refined: Annotations, proposals: dict[str, HandTrack], K: np.ndarray | None
) -> Annotations:
    """Put the proposal's hand (orientation, fingers, shape) on the refined wrist.

    Applies to frames where the proposal detected the hand; the others keep the refined hand.
    Edits ``refined`` in place and returns it.
    """
    for side, out in refined.hands.items():
        prop = proposals[side]
        m = (
            np.asarray(prop.valid, dtype=bool)
            & out.valid
            & np.isfinite(prop.joints_3d).all(axis=(1, 2))
            & np.isfinite(prop.mano_pose).all(axis=1)
        )
        if not m.any():
            continue
        moved = move_wrists({side: prop}, {side: out.joints_3d[:, 0]})[side]
        for name in ("joints_3d", "mano_pose", "mano_betas", "mano_trans"):
            getattr(out, name)[m] = getattr(moved, name)[m]
        if K is not None:
            out.joints_2d[m] = project(out.joints_3d[m], np.asarray(K))
    return refined


# --------------------------------------------------------------------------- rotation helpers
def rot6d_to_matrix_rows(r6d: np.ndarray) -> np.ndarray:
    """Decode Zhou et al. 6D rotation ``(..., 6)`` treating the two 3-vectors as ROWS."""
    r = np.asarray(r6d, dtype=np.float64)
    a1, a2 = r[..., :3], r[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / (np.linalg.norm(a2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-2)


def rot6d_to_matrix_cols(r6d: np.ndarray) -> np.ndarray:
    """Decode 6D rotation ``(..., 6)`` treating the two 3-vectors as COLUMNS."""
    r = np.asarray(r6d, dtype=np.float64)
    a1, a2 = r[..., :3], r[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / (np.linalg.norm(a2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-1)


def matrix_to_rot6d_rows(R: np.ndarray) -> np.ndarray:
    """Encode rotation matrix ``(..., 3, 3)`` as its first two ROWS flattened ``(..., 6)``."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., 0, :], R[..., 1, :]], axis=-1)


def matrix_to_rot6d_cols(R: np.ndarray) -> np.ndarray:
    """Encode rotation matrix ``(..., 3, 3)`` as its first two COLUMNS flattened ``(..., 6)``."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle ``(..., 3)`` (radians) to rotation matrices ``(..., 3, 3)``."""
    arr = np.asarray(aa, dtype=np.float64)
    shape = arr.shape[:-1]
    mats = Rotation.from_rotvec(arr.reshape(-1, 3)).as_matrix()
    return mats.reshape(*shape, 3, 3)


def matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrices ``(..., 3, 3)`` to axis-angle ``(..., 3)`` (radians)."""
    arr = np.asarray(R, dtype=np.float64)
    shape = arr.shape[:-2]
    vecs = Rotation.from_matrix(arr.reshape(-1, 3, 3)).as_rotvec()
    return vecs.reshape(*shape, 3)


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert ``(w, x, y, z)`` quaternions ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    arr = np.asarray(q, dtype=np.float64)
    shape = arr.shape[:-1]
    q_flat = arr.reshape(-1, 4)
    # scipy uses (x, y, z, w); handle all-zero quaternions cleanly as identity.
    norms = np.linalg.norm(q_flat, axis=-1)
    safe = q_flat.copy()
    zero = norms < 1e-8
    safe[zero] = np.array([1.0, 0.0, 0.0, 0.0])
    q_xyzw = np.concatenate([safe[:, 1:4], safe[:, 0:1]], axis=-1)
    mats = Rotation.from_quat(q_xyzw).as_matrix()
    return mats.reshape(*shape, 3, 3)


# --------------------------------------------------------------------------- canonical frame
def gravity_align_rotation(
    g_down: np.ndarray | tuple[float, float, float],
    up_plus_y: bool = True,
) -> np.ndarray:
    """Rotation ``R`` mapping ``g_down`` to ``(0, -1, 0)`` (when ``up_plus_y=True``).

    Matches ``data_loaders/tcanon.py::gravity_align_rotation`` in StableHand.
    """
    g = np.asarray(g_down, dtype=np.float64)
    g = g / (np.linalg.norm(g) + 1e-9)
    fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(fwd @ g)) > 0.95:
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    f = fwd - float(fwd @ g) * g
    f = f / (np.linalg.norm(f) + 1e-9)
    y = (-g) if up_plus_y else g
    z = f
    x = np.cross(y, z)
    x = x / (np.linalg.norm(x) + 1e-9)
    z = np.cross(x, y)
    R = np.stack([x, y, z], axis=0)
    if abs(float(np.linalg.det(R)) - 1.0) >= 1e-5:
        raise ValueError("gravity_align_rotation produced an improper rotation")
    return R


def resolve_gravity_down(gravity: str | np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Resolve a preset name (e.g. ``'hoi4d'``, ``'opencv'``, ``'arctic'``) or 3-vector."""
    if isinstance(gravity, str):
        key = gravity.lower()
        if key not in GRAVITY_PRESETS:
            raise ValueError(f"Unknown gravity preset {gravity!r}; expected one of {sorted(GRAVITY_PRESETS)}")
        return np.asarray(GRAVITY_PRESETS[key], dtype=np.float64)
    vec = np.asarray(gravity, dtype=np.float64).reshape(3)
    if np.linalg.norm(vec) < 1e-8:
        raise ValueError("gravity_down vector must be non-zero")
    return vec


def build_canonical_frame(
    T_world_cam_0: np.ndarray,
    gravity_down: str | np.ndarray | tuple[float, float, float] = "opencv",
    up_plus_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-to-canonical rotation ``R_cfw (3, 3)`` and origin ``c0 (3,)``.

    In the canonical frame, camera 0 is at the origin and ``+y`` points up against gravity.
    """
    T0 = np.asarray(T_world_cam_0, dtype=np.float64)
    R_wc0 = T0[:3, :3]
    c0 = T0[:3, 3].copy()
    R_cw0 = R_wc0.T
    if isinstance(gravity_down, str) and gravity_down.lower() == "ego":
        tilt = np.radians(EGO_CAMERA_TILT_DEG)
        g = R_wc0 @ np.array([0.0, np.cos(tilt), np.sin(tilt)])
    else:
        g = resolve_gravity_down(gravity_down)
    R_grav = gravity_align_rotation(R_cw0 @ g, up_plus_y=up_plus_y)
    R_cfw = R_grav @ R_cw0
    return R_cfw, c0


def camera_poses_to_canonical(
    T_world_cam: np.ndarray,
    R_cfw: np.ndarray,
    c0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map ``T_world_cam (T, 4, 4)`` into the canonical frame.

    Returns
    -------
    T_canon_cam : (T, 4, 4) float64
        Camera-to-canonical transforms.
    cam_feats : (T, 9) float32
        StableHand camera features: column-encoded 6D rotation of ``R_canon_cam``
        followed by ``t_canon_cam`` (matching ``data_loaders/clip_dataset.py``).
    """
    Twc = np.asarray(T_world_cam, dtype=np.float64)
    T = Twc.shape[0]
    R_wc = Twc[:, :3, :3]
    t_wc = Twc[:, :3, 3]

    R_cc = np.einsum("ij,tjk->tik", R_cfw, R_wc)
    t_cc = (t_wc - c0[None, :]) @ R_cfw.T

    T_canon_cam = np.zeros((T, 4, 4), dtype=np.float64)
    T_canon_cam[:, :3, :3] = R_cc
    T_canon_cam[:, :3, 3] = t_cc
    T_canon_cam[:, 3, 3] = 1.0

    cam_rot6d = matrix_to_rot6d_cols(R_cc)
    cam_feats = np.concatenate([cam_rot6d, t_cc], axis=-1).astype(np.float32)
    return T_canon_cam, cam_feats


# --------------------------------------------------------------------------- proposal packing
def proposals_cam_to_stablehand(
    hands: dict[str, HandTrack],
    T_canon_cam: np.ndarray,
    *,
    proposal_orient_flip: bool = True,
    j0_by_side: dict[str, np.ndarray] | None = None,
    conf_by_side: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack camera-space :class:`HandTrack` proposals into StableHand's input arrays.

    In StableHand's ``_load_wilor`` convention, camera-space translations are the 3D
    **wrist joint** positions (``joints_3d[:, 0]`` or ``j0 + mano_trans``), lifted into
    canonical world via ``R_canon_cam @ wrist_cam + t_canon_cam``.

    Returns
    -------
    proposal_world : (T, 108) float32
    proposal_cam : (T, 108) float32
    proposal_conf : (T, 2) float32
    betas : (20,) float32
        Concatenated ``[left_betas (10,), right_betas (10,)]``.
    """
    T_cc = np.asarray(T_canon_cam, dtype=np.float64)
    T = T_cc.shape[0]
    R_wc = T_cc[:, :3, :3]
    t_wc = T_cc[:, :3, 3]

    proposal_world = np.zeros((T, DUAL_HAND_DIM), dtype=np.float32)
    proposal_cam = np.zeros((T, DUAL_HAND_DIM), dtype=np.float32)
    proposal_conf = np.zeros((T, 2), dtype=np.float32)
    betas = np.zeros((20,), dtype=np.float32)

    for si, side in enumerate(HAND_SIDES):
        offset = si * SINGLE_HAND_DIM
        track = hands.get(side)
        if track is None:
            continue
        valid = np.asarray(track.valid, dtype=bool).copy()
        if len(valid) != T:
            raise ValueError(f"{side} HandTrack length {len(valid)} != T={T}")

        pose = np.asarray(track.mano_pose, dtype=np.float64)
        trans = np.asarray(track.mano_trans, dtype=np.float64)
        j3d = np.asarray(track.joints_3d, dtype=np.float64)
        betas_seq = np.asarray(track.mano_betas, dtype=np.float64)

        # Resolve camera-frame wrist joint position: prefer joints_3d[:, 0], fall back to j0 + trans.
        wrist_cam = j3d[:, 0, :].copy()
        missing_wrist = ~np.isfinite(wrist_cam).all(axis=-1)
        if missing_wrist.any():
            j0 = np.zeros(3, dtype=np.float64) if j0_by_side is None else np.asarray(j0_by_side[side], dtype=np.float64)
            wrist_cam[missing_wrist] = trans[missing_wrist] + j0[None, :]

        pose_ok = np.isfinite(pose).all(axis=-1)
        wrist_ok = np.isfinite(wrist_cam).all(axis=-1)
        mask = valid & pose_ok & wrist_ok
        if not mask.any():
            continue

        # Aggregate per-sequence betas from valid frames.
        betas_valid = betas_seq[mask]
        finite_b = np.isfinite(betas_valid).all(axis=-1)
        if finite_b.any():
            betas[si * 10:(si + 1) * 10] = np.mean(betas_valid[finite_b], axis=0).astype(np.float32)

        go_safe = np.where(mask[:, None], pose[:, :3], 0.0)
        hp_safe = np.where(mask[:, None], pose[:, 3:48], 0.0)
        w_safe = np.where(mask[:, None], wrist_cam, 0.0)

        R_cam = axis_angle_to_matrix(go_safe)
        rot6d_cam = matrix_to_rot6d_cols(R_cam)

        wrist_world = np.einsum("tij,tj->ti", R_wc, w_safe) + t_wc
        R_world = np.einsum("tij,tjk->tik", R_wc, R_cam)
        rot6d_world = (
            matrix_to_rot6d_rows(R_world)
            if proposal_orient_flip
            else matrix_to_rot6d_cols(R_world)
        )

        m3 = mask[:, None]
        proposal_world[:, offset:offset + 6] = np.where(m3, rot6d_world, 0.0).astype(np.float32)
        proposal_world[:, offset + 6:offset + 51] = np.where(m3, hp_safe, 0.0).astype(np.float32)
        proposal_world[:, offset + 51:offset + 54] = np.where(m3, wrist_world, 0.0).astype(np.float32)

        proposal_cam[:, offset:offset + 6] = np.where(m3, rot6d_cam, 0.0).astype(np.float32)
        proposal_cam[:, offset + 6:offset + 51] = np.where(m3, hp_safe, 0.0).astype(np.float32)
        proposal_cam[:, offset + 51:offset + 54] = np.where(m3, w_safe, 0.0).astype(np.float32)

        if conf_by_side is not None and side in conf_by_side:
            conf = np.asarray(conf_by_side[side], dtype=np.float32)
            proposal_conf[:, si] = np.where(mask, conf, 0.0)
        else:
            proposal_conf[:, si] = mask.astype(np.float32)

    return proposal_world, proposal_cam, proposal_conf, betas


# --------------------------------------------------------------------------- output decoding
def stablehand_world_to_annotations(
    pred_world: np.ndarray,
    betas: np.ndarray,
    T_canon_cam: np.ndarray,
    frame_indices: np.ndarray,
    timestamps: np.ndarray,
    *,
    T_world_cam: np.ndarray | None = None,
    K: np.ndarray | None = None,
    rot_column: bool = False,
    j0_by_side: dict[str, np.ndarray] | None = None,
    joints_canon_by_side: dict[str, np.ndarray] | None = None,
    valid_by_side: dict[str, np.ndarray] | None = None,
) -> Annotations:
    """Convert StableHand's canonical-world ``pred_world (T, 108)`` into ``egoformat-v1.1``.

    Parameters
    ----------
    pred_world : (T, 108) array
        Denormalised StableHand DiT prediction (with ``trans_base`` already recomposed).
    betas : (20,) array
        ``[left_betas (10,), right_betas (10,)]``.
    T_canon_cam : (T, 4, 4) array
        Camera-to-canonical transforms used during inference.
    frame_indices, timestamps : (T,) arrays
        Clip frame indices and timestamps.
    T_world_cam : (T, 4, 4) array or None
        Camera trajectory to store in the returned :class:`Annotations`.
    K : (3, 3) array or None
        Camera intrinsics used to project ``joints_3d`` to ``joints_2d``.
    rot_column : bool
        ``state_rot_is_column(tcanon_hand_convention)``: ``False`` for ``dit_arctic``
        (``"fixed"``), ``True`` for ``dit_hot3d`` (``"legacy"``).
    j0_by_side : dict[str, (3,)] or None
        MANO rest wrist joint ``J0`` per hand for exact ``transl`` conversion.
    joints_canon_by_side : dict[str, (T, 21, 3)] or None
        21 OpenPose joints in canonical world space from MANO FK; transformed into the
        camera frame to populate ``HandTrack.joints_3d``.
    valid_by_side : dict[str, (T,) bool] or None
        Per-hand validity mask. Defaults to all-True for both hands.
    """
    pw = np.asarray(pred_world, dtype=np.float64)
    T_cc = np.asarray(T_canon_cam, dtype=np.float64)
    betas_arr = np.asarray(betas, dtype=np.float32).reshape(20)
    T = pw.shape[0]
    if pw.shape != (T, DUAL_HAND_DIM):
        raise ValueError(f"Expected pred_world shape ({T}, {DUAL_HAND_DIM}), got {pw.shape}")
    if T_cc.shape != (T, 4, 4):
        raise ValueError(f"Expected T_canon_cam shape ({T}, 4, 4), got {T_cc.shape}")

    R_wc = T_cc[:, :3, :3]
    t_wc = T_cc[:, :3, 3]
    R_cw = np.swapaxes(R_wc, -1, -2)  # (T, 3, 3)

    hands: dict[str, HandTrack] = {}
    for si, side in enumerate(HAND_SIDES):
        offset = si * SINGLE_HAND_DIM
        valid = (
            np.ones(T, dtype=bool)
            if valid_by_side is None or side not in valid_by_side
            else np.asarray(valid_by_side[side], dtype=bool).copy()
        )
        if not valid.any():
            hands[side] = HandTrack.empty(side, T)
            continue

        r6d = pw[:, offset:offset + 6]
        hand_pose = pw[:, offset + 6:offset + 51]
        trans_canon = pw[:, offset + 51:offset + 54]

        R_canon = rot6d_to_matrix_cols(r6d) if rot_column else rot6d_to_matrix_rows(r6d)
        R_cam = np.einsum("tij,tjk->tik", R_cw, R_canon)
        go_cam = matrix_to_axis_angle(R_cam)

        j0 = np.zeros(3, dtype=np.float64) if j0_by_side is None else np.asarray(j0_by_side[side], dtype=np.float64)
        # In MANO: p_canon = R_canon @ (p_local - j0) + j0 + trans_canon.
        # Transforming to camera: p_cam = R_cw @ (p_canon - t_wc)
        #   => trans_cam = R_cw @ (j0 + trans_canon - t_wc) - j0.
        wrist_canon = j0[None, :] + trans_canon
        wrist_cam = np.einsum("tij,tj->ti", R_cw, wrist_canon - t_wc)
        trans_cam = wrist_cam - j0[None, :]

        mano_pose = np.concatenate([go_cam, hand_pose], axis=-1).astype(np.float32)
        mano_betas = np.broadcast_to(betas_arr[si * 10:(si + 1) * 10][None, :], (T, 10)).copy()
        mano_trans = trans_cam.astype(np.float32)

        if joints_canon_by_side is not None and side in joints_canon_by_side:
            jc = np.asarray(joints_canon_by_side[side], dtype=np.float64)
            if jc.shape != (T, 21, 3):
                raise ValueError(f"Expected {side} joints_canon shape ({T}, 21, 3), got {jc.shape}")
            joints_3d = np.einsum("tij,tkj->tki", R_cw, jc - t_wc[:, None, :]).astype(np.float32)
        else:
            joints_3d = np.full((T, 21, 3), np.nan, dtype=np.float32)

        if K is not None and np.isfinite(joints_3d).any():
            joints_2d = project(joints_3d, K)
        else:
            joints_2d = np.full((T, 21, 2), np.nan, dtype=np.float32)

        # Mask out invalid frames with NaN (egoformat-v1.1 convention).
        if not valid.all():
            inv = ~valid
            mano_pose[inv] = np.nan
            mano_betas[inv] = np.nan
            mano_trans[inv] = np.nan
            joints_3d[inv] = np.nan
            joints_2d[inv] = np.nan

        hands[side] = HandTrack(
            side=side,
            valid=valid,
            joints_2d=joints_2d,
            joints_3d=joints_3d,
            mano_pose=mano_pose,
            mano_betas=mano_betas,
            mano_trans=mano_trans,
        )

    return Annotations(
        frame_indices=np.asarray(frame_indices, dtype=np.int64).copy(),
        timestamps=np.asarray(timestamps, dtype=np.float64).copy(),
        hands=hands,
        objects=[],
        T_world_cam=None if T_world_cam is None else np.asarray(T_world_cam, dtype=np.float32).copy(),
    )


def load_wilor_cache_as_hands(
    npz_path: str | Path,
    T: int,
    start: int = 0,
) -> tuple[dict[str, HandTrack], dict[str, np.ndarray]]:
    """Load a StableHand-format WiLoR proposal NPZ into camera-space :class:`HandTrack`s."""
    with np.load(npz_path, allow_pickle=True) as w:
        end = start + T
        hands: dict[str, HandTrack] = {}
        confs: dict[str, np.ndarray] = {}
        for prefix, side in (("L", "left"), ("R", "right")):
            present = np.asarray(w[f"{prefix}_present"])[start:end].astype(np.float32) > 0.5
            t_cam = np.asarray(w[f"{prefix}_t"])[start:end].astype(np.float32)
            q_cam = np.asarray(w[f"{prefix}_q"])[start:end].astype(np.float64)
            poses = np.asarray(w[f"{prefix}_poses"])[start:end].reshape(T, 45).astype(np.float32)
            betas = (
                np.asarray(w[f"{prefix}_beta"])[start:end].reshape(T, 10).astype(np.float32)
                if f"{prefix}_beta" in w.files
                else np.zeros((T, 10), dtype=np.float32)
            )
            conf = (
                np.asarray(w[f"{prefix}_conf"])[start:end].astype(np.float32)
                if f"{prefix}_conf" in w.files
                else present.astype(np.float32)
            )
            go = matrix_to_axis_angle(quat_wxyz_to_matrix(q_cam)).astype(np.float32)
            mano_pose = np.concatenate([go, poses], axis=-1)
            joints_3d = np.full((T, 21, 3), np.nan, dtype=np.float32)
            if f"{prefix}_cam_joints" in w.files:
                joints_3d = np.asarray(w[f"{prefix}_cam_joints"])[start:end].astype(np.float32)
            else:
                joints_3d[:, 0, :] = t_cam
            track = HandTrack(
                side=side,
                valid=present,
                joints_2d=np.full((T, 21, 2), np.nan, dtype=np.float32),
                joints_3d=joints_3d,
                mano_pose=mano_pose,
                mano_betas=betas,
                mano_trans=t_cam,  # wrist_cam; joints_3d[:, 0] takes precedence in packing
            )
            hands[side] = track
            confs[side] = conf
    return hands, confs


# --------------------------------------------------------------------------- subprocess worker
_WORKER_SCRIPT = r"""
import json
import os
import sys
import numpy as np
import torch

cfg = json.loads(sys.argv[1])
in_path = sys.argv[2]
out_path = sys.argv[3]

repo_root = cfg["repo_root"]
sys.path.insert(0, repo_root)
os.chdir(repo_root)

from data_loaders.clip_dataset import _build_trans_base, recompose_residual_world_np
from data_loaders.geometry import rotation_6d_to_matrix
from data_loaders.tcanon import state_rot_is_column
from sample.infer_clips import load_model, load_qn_only
from utils.mano import create_mano_layers
from utils.window_util import camera_to_window_relative

TIP_VERTS = [745, 317, 444, 556, 673]
REORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]

seed = int(cfg["seed"])
torch.manual_seed(seed)
np.random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device(cfg["device"])
model, _, qg, scheduler, normalizer, margs, _ = load_model(
    cfg["ckpt"], device, normalizer_dir=cfg.get("normalizer_dir")
)
qn_model, qn_args = load_qn_only(cfg["qn_ckpt"], device)

mano_left_conv = getattr(margs, "tcanon_mano_left", "official")
rot_column = bool(state_rot_is_column(getattr(margs, "tcanon_hand_convention", "fixed")))
mano_dir = cfg.get("mano_dir") or os.path.join(repo_root, "data_loaders", "mano_models")
mano_l, mano_r = create_mano_layers(mano_dir, mano_left_conv)

inp = np.load(in_path)
proposal_world_np = inp["proposal_world"].astype(np.float32)
proposal_cam_np = inp["proposal_cam"].astype(np.float32)
proposal_conf_np = inp["proposal_conf"].astype(np.float32)
cam_feats_np = inp["cam_feats"].astype(np.float32)
betas_np = inp["betas"].astype(np.float32)
T = int(proposal_world_np.shape[0])

# Compute MANO rest wrist J0 for exact world->camera transl conversion.
with torch.no_grad():
    j0_l = mano_l(betas=torch.from_numpy(betas_np[0:10])[None], return_verts=True).joints[0, 0].cpu().numpy()
    j0_r = mano_r(betas=torch.from_numpy(betas_np[10:20])[None], return_verts=True).joints[0, 0].cpu().numpy()

proposal = torch.from_numpy(proposal_world_np.copy())
proposal_conf = torch.from_numpy(proposal_conf_np.copy())

trans_base = None
if bool(getattr(margs, "trans_residual", False)):
    trans_base = _build_trans_base(
        proposal,
        proposal_conf,
        smooth_win=int(getattr(margs, "trans_base_smooth_win", 0) or 0),
        anchor_conf_min=float(getattr(margs, "anchor_conf_min", 0.0) or 0.0),
        flip_guard=bool(getattr(margs, "anchor_flip_guard", False)),
    )
    pl = proposal_conf[:, 0] > 0
    pr = proposal_conf[:, 1] > 0
    proposal[pl, 51:54] -= trans_base[pl, 0:3]
    proposal[pr, 54 + 51:54 + 54] -= trans_base[pr, 3:6]

det_mask = (proposal_conf.sum(dim=-1) > 0).unsqueeze(-1)
proposal_norm = torch.where(det_mask, normalizer(proposal), torch.zeros_like(proposal))

proposal_dev = proposal_norm.unsqueeze(0).to(device)
proposal_cam_dev = torch.from_numpy(proposal_cam_np).unsqueeze(0).to(device)
proposal_conf_dev = proposal_conf.unsqueeze(0).to(device)
cam_feats_dev = torch.from_numpy(cam_feats_np).unsqueeze(0).to(device)
betas_dev = torch.from_numpy(betas_np).unsqueeze(0).to(device)
mask_dev = torch.ones(1, T, dtype=torch.bool, device=device)
crop_info_dev = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=device)

q_granularity = int(getattr(margs, "q_granularity", 2))
with torch.no_grad():
    if cfg.get("quality_override") is not None:
        q_val = float(cfg["quality_override"])
        q_percomp = torch.full((T, 2 * q_granularity), q_val, dtype=torch.float32)
        for hi in range(2):
            undet = proposal_conf[:, hi] <= 0
            q_percomp[undet, hi * q_granularity:(hi + 1) * q_granularity] = 0.0
    else:
        qn_kwargs = dict(
            mano_proposal=proposal_cam_dev,
            raw_confidence=proposal_conf_dev,
            cam_feats=cam_feats_dev,
        )
        if int(getattr(qn_args, "qn_da3_depth_dim", 0) or 0) > 0:
            if "depth_signal" in inp.files:
                dsig = torch.from_numpy(inp["depth_signal"].astype(np.float32)).unsqueeze(0).to(device)
            else:
                dsig = torch.zeros(1, T, 2, int(qn_args.qn_da3_depth_dim), dtype=torch.float32, device=device)
            qn_kwargs["da3_depth_signal"] = dsig
        q_raw = qn_model(**qn_kwargs)
        e_hat = torch.expm1(q_raw).clamp(min=0.0)
        sig_one = torch.as_tensor(cfg["qn_sigma"], device=e_hat.device, dtype=e_hat.dtype)
        sig = torch.cat([sig_one, sig_one], dim=0)
        q_percomp = torch.exp(-e_hat / sig).squeeze(0).cpu()

    qpc = torch.nan_to_num(q_percomp.unsqueeze(0).to(device), nan=0.0)
    q_L = qpc[:, :, :q_granularity].mean(-1)
    q_R = qpc[:, :, q_granularity:].mean(-1)
    q_for_gate = torch.stack([q_L, q_R], dim=-1)

    vit_feats_perhand = None
    if getattr(margs, "vit_obs_mode", "") == "perhand":
        if "visual_feats_perhand" in inp.files:
            vit_feats_perhand = torch.from_numpy(inp["visual_feats_perhand"].astype(np.float32)).unsqueeze(0).to(device)
        else:
            vdim = int(getattr(margs, "visual_dim", 1280))
            # All-zero features trigger the checkpoint's learned vit_missing token.
            vit_feats_perhand = torch.zeros(1, T, 2, vdim, dtype=torch.float32, device=device)

    scene_feats = None
    if "scene_feats" in inp.files:
        scene_feats = torch.from_numpy(inp["scene_feats"].astype(np.float32)).unsqueeze(0).to(device)

    obs_gated, obs_bias = qg(proposal_dev, q_for_gate, vit_feats_perhand=vit_feats_perhand)
    head_feats = camera_to_window_relative(cam_feats_dev)

    q_per_dim = torch.zeros(1, 108, T, device=device)
    for hand_idx, state_off in enumerate((0, 54)):
        qoff = hand_idx * 2
        q_wrist = qpc[:, :, qoff].unsqueeze(1)
        q_fingers = qpc[:, :, qoff + 1].unsqueeze(1)
        q_per_dim[:, state_off:state_off + 6, :] = q_wrist
        q_per_dim[:, state_off + 51:state_off + 54, :] = q_wrist
        q_per_dim[:, state_off + 6:state_off + 51, :] = q_fingers

    model_kwargs = {
        "head_motion_feats": head_feats,
        "obs_gated_tokens": obs_gated,
        "obs_attn_bias": obs_bias,
        "proposal": proposal_dev,
        "proposal_conf": proposal_conf_dev,
        "scene_feats": scene_feats,
        "betas": betas_dev,
        "attention_mask": mask_dev,
        "crop_info": crop_info_dev,
        "q_per_frame": qpc,
    }

    t_start_mode = cfg.get("t_start_mode", "min_all")
    if t_start_mode == "min_detected":
        det_h = proposal_conf_dev > 0  # (1, T, 2)
        if det_h.any():
            q_det = []
            for hi in range(2):
                mask_hi = det_h[:, :, hi]
                if mask_hi.any():
                    qoff = hi * 2
                    q_det.append(qpc[:, :, qoff:qoff + 2][mask_hi])
            t_start_val = float(torch.cat(q_det, dim=0).min().item())
        else:
            t_start_val = 0.0
        t_start_val = min(max(t_start_val, 0.0), 0.95)
        x_init = q_per_dim * proposal_dev.transpose(1, 2) + (1.0 - q_per_dim) * torch.randn((1, 108, T), device=device)
        x_pred_ch = scheduler.sample(
            model=model,
            shape=(1, 108, T),
            model_kwargs=model_kwargs,
            num_steps=int(cfg["n_steps"]),
            device=device,
            x_init=x_init,
            t_start=t_start_val,
            quality_per_hand=torch.stack([q_L, q_R], dim=1),
        )
    else:
        x_pred_ch = scheduler.sample_with_quality_schedule(
            model,
            shape=(1, 108, T),
            quality_left=q_L,
            quality_right=q_R,
            x_proposal=proposal_dev.transpose(1, 2),
            model_kwargs=model_kwargs,
            num_steps=int(cfg["n_steps"]),
            device=device,
            q_per_dim=q_per_dim,
        )
    x_pred = x_pred_ch.transpose(1, 2)
    pred_world = normalizer.inverse(x_pred.squeeze(0).cpu()).numpy()
    if trans_base is not None:
        recompose_residual_world_np(pred_world, trans_base.numpy())
    if cfg.get("fingers_relative_to_mean"):
        import smplx
        for off, name, is_r in ((0, "MANO_LEFT.pkl", False), (54, "MANO_RIGHT.pkl", True)):
            m = smplx.create(
                os.path.join(mano_dir, name), "mano", use_pca=False, is_rhand=is_r, flat_hand_mean=False
            )
            pred_world[:, off + 6:off + 51] += m.hand_mean.numpy().reshape(1, 45)

    # Batched MANO FK in canonical world space -> 21 OpenPose joints per hand.
    from scipy.spatial.transform import Rotation as _Rot
    joints_out = {}
    for side, off, layer, b_slice in (
        ("left", 0, mano_l, betas_np[0:10]),
        ("right", 54, mano_r, betas_np[10:20]),
    ):
        R_mat = rotation_6d_to_matrix(torch.from_numpy(pred_world[:, off:off + 6]).float())
        if rot_column:
            R_mat = R_mat.transpose(-1, -2)
        go_aa = _Rot.from_matrix(R_mat.numpy()).as_rotvec().astype(np.float32)
        hp_aa = pred_world[:, off + 6:off + 51].astype(np.float32)
        tr = pred_world[:, off + 51:off + 54].astype(np.float32)
        b_t = torch.from_numpy(np.broadcast_to(b_slice[None, :], (T, 10)).copy()).float()
        out = layer(
            betas=b_t,
            global_orient=torch.from_numpy(go_aa),
            hand_pose=torch.from_numpy(hp_aa),
            transl=torch.from_numpy(tr),
            return_verts=True,
        )
        j21 = torch.cat([out.joints[:, :16], out.vertices[:, TIP_VERTS]], dim=1)[:, REORDER]
        joints_out[side] = j21.cpu().numpy().astype(np.float32)

np.savez_compressed(
    out_path,
    pred_world=pred_world.astype(np.float32),
    j0_left=j0_l.astype(np.float32),
    j0_right=j0_r.astype(np.float32),
    joints_canon_left=joints_out["left"],
    joints_canon_right=joints_out["right"],
    rot_column=np.array(rot_column, dtype=np.bool_),
    q_percomp=q_percomp.numpy().astype(np.float32),
)
"""


# --------------------------------------------------------------------------- PoseExtractor
@register_extractor
class StableHandExtractor(PoseExtractor):
    """Month 2 StableHand baseline wrapping ``/home/nguyenlt/Robot/stablehand``.

    Runs StableHand's DiT + Quality Network inside the isolated ``stablehand`` conda
    environment via subprocess, and converts the resulting world-space dual-hand
    motion into ``egoformat-v1.1`` :class:`Annotations`.
    """

    name = "stablehand"
    needs_intrinsics = False

    def __init__(
        self,
        *,
        checkpoint: str = "arctic",
        qn_ckpt: str | Path | None = None,
        normalizer_dir: str | Path | None = None,
        mano_dir: str | Path | None = None,
        stablehand_root: str | Path = DEFAULT_STABLEHAND_ROOT,
        python_bin: str | Path = DEFAULT_STABLEHAND_PYTHON,
        device: str = "cuda:0",
        n_steps: int = 20,
        seed: int = 42,
        qn_sigma: tuple[float, float] | None = None,
        fingers_relative_to_mean: bool | None = None,
        quality_override: float | None = None,
        camera_mode: Literal["oracle", "vggt_cache", "identity"] = "oracle",
        proposal_mode: Literal["annotations", "wilor_cache", "extractor"] = "annotations",
        proposal_extractor: PoseExtractor | str | None = None,
        proposal_kwargs: dict[str, Any] | None = None,
        wilor_dir: str | Path | None = None,
        visual_feat_dir: str | Path | None = None,
        scene_feat_dir: str | Path | None = None,
        scene_feat_key: str = "scene_pooled",
        depth_signal_dir: str | Path | None = None,
        vggt_dir: str | Path | None = None,
        gravity_down: str | tuple[float, float, float] = "ego",
        hand_source: Literal["stablehand", "proposal"] = "stablehand",
        anchor_to_proposal: bool | None = None,
        keep_unobserved_hands: bool = False,
        t_start_mode: Literal["min_all", "min_detected"] = "min_all",
        timeout_s: float = 300.0,
    ) -> None:
        self.repo_root = Path(stablehand_root)
        self.python_bin = Path(python_bin)
        self.device = device
        self.n_steps = int(n_steps)
        self.seed = int(seed)
        self.quality_override = quality_override
        self.camera_mode = camera_mode
        self.proposal_mode = proposal_mode
        self.proposal_extractor = proposal_extractor
        self.proposal_kwargs = dict(proposal_kwargs or {})  # used when it is given by name
        self._resolved_proposal_extractor: PoseExtractor | None = (
            proposal_extractor if isinstance(proposal_extractor, PoseExtractor) else None
        )
        self.wilor_dir = Path(wilor_dir) if wilor_dir is not None else None
        self.visual_feat_dir = Path(visual_feat_dir) if visual_feat_dir is not None else None
        self.scene_feat_dir = Path(scene_feat_dir) if scene_feat_dir is not None else None
        self.scene_feat_key = scene_feat_key
        self.depth_signal_dir = Path(depth_signal_dir) if depth_signal_dir is not None else None
        self.vggt_dir = Path(vggt_dir) if vggt_dir is not None else None
        self.gravity_down = gravity_down
        if hand_source not in ("stablehand", "proposal"):
            raise ValueError(f"Unknown hand_source: {hand_source!r}")
        self.hand_source = hand_source
        # Undo StableHand's constant position bias using the proposal's own (metric) wrists.
        # None: only where it is needed, for off-axis corrected hands placed on StableHand's wrist
        # (its wrists compensate for the uncorrected orientation).
        self.anchor_to_proposal = anchor_to_proposal
        self.keep_unobserved_hands = keep_unobserved_hands
        self.t_start_mode = t_start_mode
        self.timeout_s = float(timeout_s)

        if checkpoint in CHECKPOINT_PRESETS:
            preset = CHECKPOINT_PRESETS[checkpoint]
            self.ckpt_path = self.repo_root / preset["ckpt"]
            self.qn_ckpt_path = Path(qn_ckpt) if qn_ckpt is not None else self.repo_root / preset["qn_ckpt"]
            self.normalizer_dir = (
                Path(normalizer_dir)
                if normalizer_dir is not None
                else self.repo_root / preset["normalizer_dir"]
            )
            self.qn_sigma = tuple(qn_sigma) if qn_sigma is not None else tuple(preset["qn_sigma"])
        else:
            self.ckpt_path = Path(checkpoint)
            self.qn_ckpt_path = Path(qn_ckpt) if qn_ckpt is not None else self.repo_root / "save/qn/model.pt"
            self.normalizer_dir = Path(normalizer_dir) if normalizer_dir is not None else None
            self.qn_sigma = tuple(qn_sigma) if qn_sigma is not None else CHECKPOINT_PRESETS["arctic"]["qn_sigma"]

        if fingers_relative_to_mean is None:
            fingers_relative_to_mean = CHECKPOINT_PRESETS.get(checkpoint, {}).get(
                "fingers_relative_to_mean", False
            )
        self.fingers_relative_to_mean = bool(fingers_relative_to_mean)
        self.mano_dir = Path(mano_dir) if mano_dir is not None else self.repo_root / "data_loaders/mano_models"

        # Read checkpoint args.json if present to match proposal_orient_flip / tcanon convention.
        args_file = self.ckpt_path.parent / "args.json"
        self.ckpt_args: dict[str, Any] = json.loads(args_file.read_text()) if args_file.is_file() else {}
        self.proposal_orient_flip = bool(self.ckpt_args.get("proposal_orient_flip", checkpoint == "arctic"))

    def _resolve_camera(self, clip: Clip) -> np.ndarray:
        T = clip.annotations.num_frames
        if self.camera_mode == "oracle":
            if clip.annotations.T_world_cam is None:
                raise ValueError(
                    "StableHandExtractor(camera_mode='oracle') requires clip.annotations.T_world_cam."
                )
            return np.asarray(clip.annotations.T_world_cam, dtype=np.float64)
        if self.camera_mode == "identity":
            return np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (T, 4, 4)).copy()
        if self.camera_mode == "vggt_cache":
            if self.vggt_dir is None:
                raise ValueError("camera_mode='vggt_cache' requires vggt_dir.")
            path = self.vggt_dir / f"{clip.meta.sequence_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"VGGT camera cache not found: {path}")
            W2C = np.load(path)["camera_extrinsics"][:T].astype(np.float64)
            if W2C.shape[1] == 3:
                pad = np.zeros((T, 4, 4), dtype=np.float64)
                pad[:, :3, :] = W2C
                pad[:, 3, 3] = 1.0
                W2C = pad
            W2C = np.einsum("tij,jk->tik", W2C, np.linalg.inv(W2C[0]))
            C2W = np.zeros_like(W2C)
            C2W[:, :3, :3] = np.swapaxes(W2C[:, :3, :3], -1, -2)
            C2W[:, :3, 3] = -np.einsum("tij,tj->ti", C2W[:, :3, :3], W2C[:, :3, 3])
            C2W[:, 3, 3] = 1.0
            return C2W
        raise ValueError(f"Unknown camera_mode: {self.camera_mode!r}")

    def _resolve_proposals(self, clip: Clip) -> tuple[dict[str, HandTrack], dict[str, np.ndarray] | None]:
        T = clip.annotations.num_frames
        self._own_hands: dict[str, HandTrack] | None = None  # the proposal's final, metric hands
        if self.proposal_mode == "annotations":
            return clip.annotations.hands, None
        if self.proposal_mode == "extractor":
            if self.proposal_extractor is None:
                raise ValueError("proposal_mode='extractor' requires proposal_extractor.")
            if self._resolved_proposal_extractor is None:
                if isinstance(self.proposal_extractor, str):
                    # Ensure built-in extractors are imported before registry lookup.
                    import robot.extractors  # noqa: F401

                    if self.proposal_extractor not in EXTRACTORS:
                        raise KeyError(
                            f"Unknown proposal_extractor {self.proposal_extractor!r}; "
                            f"registered: {sorted(EXTRACTORS)}"
                        )
                    kwargs = dict(self.proposal_kwargs)
                    if self.proposal_extractor == "wilor":
                        # On by default for WiLoR alone, not here: docs/WILOR_OFF_AXIS.md.
                        kwargs.setdefault("off_axis", False)
                    self._resolved_proposal_extractor = EXTRACTORS[self.proposal_extractor](**kwargs)
                else:
                    self._resolved_proposal_extractor = self.proposal_extractor
            init_ann = self._resolved_proposal_extractor.extract(clip)
            conf_in = getattr(self._resolved_proposal_extractor, "last_conf_by_side", None)
            wrists = getattr(self._resolved_proposal_extractor, "last_upstream_wrist_by_side", None)
            self._own_hands = init_ann.hands
            hands = getattr(self._resolved_proposal_extractor, "last_uncorrected_hands", None) or init_ann.hands
            if wrists is not None:
                hands = move_wrists(hands, wrists)
            return hands, conf_in
        if self.proposal_mode == "wilor_cache":
            if self.wilor_dir is None:
                raise ValueError("proposal_mode='wilor_cache' requires wilor_dir.")
            path = self.wilor_dir / f"{clip.meta.sequence_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"WiLoR proposal cache not found: {path}")
            return load_wilor_cache_as_hands(path, T=T)
        raise ValueError(f"Unknown proposal_mode: {self.proposal_mode!r}")

    def _conditioning(self, clip: Clip, hands: dict[str, HandTrack]) -> dict[str, np.ndarray]:
        """Extra network inputs: caches when configured, else what WiLoR itself provides."""
        T = clip.annotations.num_frames
        cid = clip.meta.sequence_id
        extra: dict[str, np.ndarray] = {}
        if self.visual_feat_dir is not None:
            vp = self.visual_feat_dir / f"{cid}.npz"
            if vp.is_file():
                with np.load(vp) as v:
                    extra["visual_feats_perhand"] = np.stack(
                        [v["L_visual"][:T].astype(np.float32), v["R_visual"][:T].astype(np.float32)],
                        axis=1,
                    )
        elif self.proposal_mode == "extractor":
            vis = getattr(self._resolved_proposal_extractor, "last_visual_by_side", None)
            if vis is not None:
                extra["visual_feats_perhand"] = np.stack([vis[s] for s in HAND_SIDES], axis=1)
        if self.scene_feat_dir is not None:
            sp = self.scene_feat_dir / f"{cid}.npz"
            if sp.is_file():
                with np.load(sp) as s:
                    if self.scene_feat_key in s.files:
                        extra["scene_feats"] = s[self.scene_feat_key][:T].astype(np.float32)
        if self.depth_signal_dir is not None:
            dp = self.depth_signal_dir / f"{cid}.npz"
            if dp.is_file():
                with np.load(dp) as d:
                    extra["depth_signal"] = d["depth_signal"][:T].astype(np.float32)
        extra.setdefault("depth_signal", neutral_depth_signal(hands))
        return extra

    def extract(self, clip: Clip) -> Annotations:
        """Run StableHand world-space refinement on ``clip`` and return ``Annotations``."""
        if not self.repo_root.is_dir():
            raise FileNotFoundError(f"StableHand repository not found at {self.repo_root}")
        if not self.python_bin.is_file():
            raise FileNotFoundError(f"StableHand Python executable not found at {self.python_bin}")
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"StableHand checkpoint not found at {self.ckpt_path}")

        T_world_cam = self._resolve_camera(clip)
        R_cfw, c0 = build_canonical_frame(T_world_cam[0], gravity_down=self.gravity_down)
        T_canon_cam, cam_feats = camera_poses_to_canonical(T_world_cam, R_cfw, c0)

        hands_in, conf_in = self._resolve_proposals(clip)
        own_hands = self._own_hands or hands_in
        proposal_world, proposal_cam, proposal_conf, betas = proposals_cam_to_stablehand(
            hands_in,
            T_canon_cam,
            proposal_orient_flip=self.proposal_orient_flip,
            conf_by_side=conf_in,
        )
        extra = self._conditioning(clip, hands_in)

        with tempfile.TemporaryDirectory(prefix="robot_stablehand_") as tmp:
            in_path = os.path.join(tmp, "input.npz")
            out_path = os.path.join(tmp, "output.npz")
            np.savez_compressed(
                in_path,
                proposal_world=proposal_world,
                proposal_cam=proposal_cam,
                proposal_conf=proposal_conf,
                cam_feats=cam_feats,
                betas=betas,
                **extra,
            )
            worker_cfg = {
                "repo_root": str(self.repo_root),
                "ckpt": str(self.ckpt_path),
                "qn_ckpt": str(self.qn_ckpt_path),
                "normalizer_dir": str(self.normalizer_dir) if self.normalizer_dir is not None else None,
                "mano_dir": str(self.mano_dir),
                "device": self.device,
                "n_steps": self.n_steps,
                "seed": self.seed,
                "qn_sigma": list(self.qn_sigma),
                "t_start_mode": self.t_start_mode,
                "fingers_relative_to_mean": self.fingers_relative_to_mean,
                "quality_override": self.quality_override,
            }
            proc = subprocess.run(
                [str(self.python_bin), "-c", _WORKER_SCRIPT, json.dumps(worker_cfg), in_path, out_path],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"StableHand worker failed (exit {proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            with np.load(out_path) as z:
                pred_world = z["pred_world"]
                j0_by_side = {"left": z["j0_left"], "right": z["j0_right"]}
                joints_canon_by_side = {
                    "left": z["joints_canon_left"],
                    "right": z["joints_canon_right"],
                }
                rot_column = bool(z["rot_column"])

        T = clip.annotations.num_frames
        valid_by_side = {
            side: (
                np.ones(T, dtype=bool)
                if (self.keep_unobserved_hands or bool((proposal_conf[:, si] > 0).any()))
                else np.zeros(T, dtype=bool)
            )
            for si, side in enumerate(HAND_SIDES)
        }
        refined = stablehand_world_to_annotations(
            pred_world=pred_world,
            betas=betas,
            T_canon_cam=T_canon_cam,
            frame_indices=clip.annotations.frame_indices,
            timestamps=clip.annotations.timestamps,
            T_world_cam=T_world_cam,
            K=clip.K,
            rot_column=rot_column,
            j0_by_side=j0_by_side,
            joints_canon_by_side=joints_canon_by_side,
            valid_by_side=valid_by_side,
        )
        anchor = self.anchor_to_proposal
        if anchor is None:
            anchor = self.hand_source == "proposal" and getattr(self._resolved_proposal_extractor, "off_axis", False)
        if anchor:
            refined = anchor_to_wrists(refined, {s: h.joints_3d[:, 0] for s, h in own_hands.items()}, clip.K)
        if self.hand_source == "proposal":
            return keep_proposal_hands(refined, own_hands, clip.K)
        return refined


@register_extractor
class WiLoRStableHandExtractor(StableHandExtractor):
    """Convenience extractor chaining WiLoR per-frame proposals into StableHand.

    Defaults to ``checkpoint="arctic"``, ``camera_mode="oracle"``,
    ``proposal_mode="extractor"``, and ``proposal_extractor="wilor"`` so
    ``scripts/eval_baseline.py --extractor wilor_stablehand`` works out of the box.
    """

    name = "wilor_stablehand"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("checkpoint", "arctic")
        kwargs.setdefault("camera_mode", "oracle")
        kwargs.setdefault("proposal_mode", "extractor")
        kwargs.setdefault("proposal_extractor", "wilor")
        super().__init__(**kwargs)


@register_extractor
class WiLoRStableHandWristExtractor(WiLoRStableHandExtractor):
    """WiLoR's hand placed on StableHand's wrist (``hand_source="proposal"``).

    StableHand's wrist is smoother than WiLoR's, but WiLoR's hand shape and orientation are
    more accurate (``docs/STABLEHAND_INPUTS.md``). Frames WiLoR missed keep StableHand's hand.
    """

    name = "wilor_stablehand_wrist"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("hand_source", "proposal")
        super().__init__(**kwargs)
