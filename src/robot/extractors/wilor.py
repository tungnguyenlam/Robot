"""WiLoR per-frame 3D hand pose extractor (Month 2 floor baseline).

Wraps ``wilor-mini`` (default ``/home/nguyenlt/Robot/wilor-mini``) and its isolated
``wilor`` conda environment via a persistent subprocess bridge, converting per-frame
predictions into ``egoformat-v1.1`` :class:`~robot.data.schema.Annotations`.

Coordinate & camera conventions verified against HOI4D ground truth:
- ``wilor_mini`` expects BGR images (YOLO + ``WiLor.forward`` flips the last channel to
  RGB before ImageNet normalization); ``clip.frames`` (RGB) are converted to BGR before
  inference.
- For left hands (``is_right == 0``), WiLoR horizontally flips the crop, runs
  ``MANO_RIGHT.pkl``, and mirrors ``pred_keypoints_3d`` (x), ``pred_cam[1]``, and
  ``global_orient`` / ``hand_pose`` (y, z axis-angle components). The resulting
  48-D axis-angle pose matches :class:`robot.hands.mano.ManoModel`
  (``flat_hand_mean=True``, OpenPose 21-joint order) to ~1 mm.
- WiLoR's weak-perspective ``pred_cam = [s, tx_c, ty_c]`` uses a large virtual focal
  length (``5000 / 256 * max(W, H)``). We convert to metric camera-frame coordinates
  using the true pinhole intrinsics ``K`` (or :func:`default_intrinsics` when ``K`` is
  absent), setting the hand centroid depth ``Z_bar = 2 * f / (box_size * s)`` and
  aligning the 3D centroid projection to WiLoR's 2D keypoint centroid.
- WiLoR sees a crop, so it predicts every hand as if it were at the image centre. The
  ``off_axis`` option corrects orientation and depth for hands away from it
  (:func:`off_axis_turn`); see docs/WILOR_OFF_AXIS.md.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robot.data.geometry import default_intrinsics, project
from robot.data.schema import Annotations, Clip, HAND_SIDES, HandTrack
from robot.extractors.base import PoseExtractor, register_extractor

DEFAULT_WILOR_ROOT = Path("/home/nguyenlt/Robot/wilor-mini")
DEFAULT_WILOR_PYTHON = Path("/home/nguyenlt/miniforge3/envs/wilor/bin/python")


# --------------------------------------------------------------------------- pure-NumPy helpers
def flip_left_hand_mano(
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    keypoints_3d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror right-hand MANO outputs across the YZ plane (x -> -x) into left-hand space.

    Matches ``wilor_mini``'s left-hand post-processing: negates ``x`` on 3D joints and
    negates the ``(y, z)`` components of every 3D axis-angle rotation vector.
    """
    go = np.asarray(global_orient, dtype=np.float64).copy()
    hp = np.asarray(hand_pose, dtype=np.float64).copy()
    kpts = np.asarray(keypoints_3d, dtype=np.float64).copy()

    go[..., 1:3] *= -1.0
    hp_r = hp.reshape(*hp.shape[:-1], -1, 3)
    hp_r[..., 1:3] *= -1.0
    hp = hp_r.reshape(hp.shape)
    kpts[..., 0] *= -1.0
    return go, hp, kpts


def wilor_cam_to_pinhole_trans(
    pred_cam: np.ndarray,
    box_size: float,
    kpts_3d_rel: np.ndarray,
    kpts_2d_wilor: np.ndarray,
    K: np.ndarray,
    off_axis: bool = False,
) -> np.ndarray:
    """Convert WiLoR weak-perspective camera params into metric pinhole ``mano_trans (3,)``.

    In WiLoR's weak-perspective crop model, ``Z_bar = 2 * f / (box_size * s)`` is the
    mean metric depth of the hand (not the MANO origin, which sits ~6-9 cm behind the
    centroid). Setting ``mano_trans = [(u_bar - px)*Z_bar/fx - mu_x,
    (v_bar - py)*Z_bar/fy - mu_y, Z_bar - mu_z]`` aligns the pinhole projection of the
    hand centroid with WiLoR's 2D prediction while preserving metric depth.

    ``off_axis`` corrects ``Z_bar`` for the stretching of a flat image: at an angle ``a`` from
    the optical axis a hand looks ``1 / sqrt(cos a)`` larger (``1 / cos a`` radially, 1 across),
    so the uncorrected depth is too small by that factor.
    """
    cam = np.asarray(pred_cam, dtype=np.float64).reshape(3)
    k3d = np.asarray(kpts_3d_rel, dtype=np.float64).reshape(-1, 3)
    k2d = np.asarray(kpts_2d_wilor, dtype=np.float64).reshape(-1, 2)
    K64 = np.asarray(K, dtype=np.float64).reshape(3, 3)

    fx, fy = float(K64[0, 0]), float(K64[1, 1])
    px, py = float(K64[0, 2]), float(K64[1, 2])
    f = 0.5 * (fx + fy)

    s = float(cam[0])
    bs = max(float(box_size) * s, 1e-6)
    z_bar = 2.0 * f / bs

    mu = k3d.mean(axis=0)
    u_bar, v_bar = k2d.mean(axis=0)

    if off_axis:
        z_bar *= np.sqrt(np.linalg.norm([(u_bar - px) / fx, (v_bar - py) / fy, 1.0]))

    tx = (u_bar - px) * z_bar / fx - mu[0]
    ty = (v_bar - py) * z_bar / fy - mu[1]
    tz = z_bar - mu[2]
    return np.array([tx, ty, tz], dtype=np.float64)


def off_axis_turn(kpts_2d: np.ndarray, K: np.ndarray) -> Rotation:
    """Rotation from the optical axis to the camera ray through the hand's 2D centroid.

    WiLoR's crop looks the same as a camera aimed straight at the hand, so its orientation is
    relative to that ray. Applying this turn expresses it in the real camera's axes.
    """
    u_bar, v_bar = np.asarray(kpts_2d, dtype=np.float64).reshape(-1, 2).mean(axis=0)
    ray = np.array([(u_bar - K[0, 2]) / K[0, 0], (v_bar - K[1, 2]) / K[1, 1], 1.0])
    axis = np.array([-ray[1], ray[0], 0.0])  # optical axis x ray; its length is tan(angle)
    tan = np.linalg.norm(axis)
    return Rotation.from_rotvec(axis * (np.arctan(tan) / tan if tan > 1e-9 else 1.0))


def wilor_wrist_upstream(
    raw: dict[str, np.ndarray], K: np.ndarray, width: int, height: int
) -> dict[str, np.ndarray]:
    """Camera-frame wrists ``(T, 3)`` per side in the convention StableHand was trained on.

    StableHand's released WiLoR proposals use the stock WiLoR full-image translation: the
    MANO *origin* (not the hand centroid) sits at depth ``2 f / (box_size * s)`` and the
    principal point is the image centre. That puts hands a few centimetres too deep, an
    offset the motion prior learned to undo, so it must be fed this and not
    :func:`wilor_cam_to_pinhole_trans`. Reproduces the released ARCTIC caches to ~2 mm.
    """
    f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    out = {}
    for side in HAND_SIDES:
        cam = np.asarray(raw[f"{side}_pred_cam"], dtype=np.float64)
        box = np.asarray(raw[f"{side}_bbox"], dtype=np.float64)
        centre = 0.5 * (box[:, :2] + box[:, 2:4]) - 0.5 * np.array([width, height])
        k = 2.0 / (np.asarray(raw[f"{side}_box_size"], dtype=np.float64) * cam[:, 0])
        trans = np.stack([cam[:, 1] + centre[:, 0] * k, cam[:, 2] + centre[:, 1] * k, f * k], axis=1)
        out[side] = trans + np.asarray(raw[f"{side}_kpts_3d_rel"], dtype=np.float64)[:, 0]
    return out


def pack_wilor_arrays_to_annotations(
    raw: dict[str, np.ndarray],
    K: np.ndarray,
    frame_indices: np.ndarray,
    timestamps: np.ndarray,
    off_axis: bool = False,
) -> tuple[Annotations, dict[str, np.ndarray]]:
    """Pack raw per-side WiLoR worker arrays into ``egoformat-v1.1`` :class:`Annotations`.

    Expected keys in ``raw`` for each ``side`` in ``("left", "right")``:
    - ``{side}_valid``: ``(T,)`` bool
    - ``{side}_global_orient``: ``(T, 3)`` float32 axis-angle
    - ``{side}_hand_pose``: ``(T, 45)`` float32 axis-angle
    - ``{side}_betas``: ``(T, 10)`` float32
    - ``{side}_kpts_3d_rel``: ``(T, 21, 3)`` float32 MANO-origin joints (metres)
    - ``{side}_kpts_2d_wilor``: ``(T, 21, 2)`` float32 WiLoR 2D keypoints (pixels)
    - ``{side}_pred_cam``: ``(T, 3)`` float32 ``[s, tx_c, ty_c]``
    - ``{side}_box_size``: ``(T,)`` float32 crop side length (pixels)
    - ``{side}_bbox``: ``(T, 4)`` float32 ``xyxy`` hand box (pixels)
    - ``{side}_conf``: ``(T,)`` float32 detector confidence

    ``off_axis`` corrects orientation and depth of hands away from the image centre.
    """
    T = len(frame_indices)
    K32 = np.asarray(K, dtype=np.float32)

    hands: dict[str, HandTrack] = {}
    confs: dict[str, np.ndarray] = {}

    for side in HAND_SIDES:
        valid = np.asarray(raw[f"{side}_valid"], dtype=bool).copy()
        if len(valid) != T:
            raise ValueError(f"{side}_valid length {len(valid)} != T={T}")
        conf = (
            np.asarray(raw[f"{side}_conf"], dtype=np.float32).copy()
            if f"{side}_conf" in raw
            else valid.astype(np.float32)
        )
        confs[side] = np.where(valid, conf, 0.0).astype(np.float32)

        if not valid.any():
            hands[side] = HandTrack.empty(side, T)
            continue

        go = np.asarray(raw[f"{side}_global_orient"], dtype=np.float32)
        hp = np.asarray(raw[f"{side}_hand_pose"], dtype=np.float32)
        betas = np.asarray(raw[f"{side}_betas"], dtype=np.float32)
        k3d_rel = np.asarray(raw[f"{side}_kpts_3d_rel"], dtype=np.float64)
        k2d_wilor = np.asarray(raw[f"{side}_kpts_2d_wilor"], dtype=np.float64)
        pred_cam = np.asarray(raw[f"{side}_pred_cam"], dtype=np.float64)
        box_size = np.asarray(raw[f"{side}_box_size"], dtype=np.float64)
        bbox = (
            np.asarray(raw[f"{side}_bbox"], dtype=np.float32).copy()
            if f"{side}_bbox" in raw
            else np.full((T, 4), np.nan, dtype=np.float32)
        )

        mano_pose = np.full((T, 48), np.nan, dtype=np.float32)
        mano_betas = np.full((T, 10), np.nan, dtype=np.float32)
        mano_trans = np.full((T, 3), np.nan, dtype=np.float32)
        joints_3d = np.full((T, 21, 3), np.nan, dtype=np.float32)
        joints_2d = np.full((T, 21, 2), np.nan, dtype=np.float32)
        bbox_out = np.full((T, 4), np.nan, dtype=np.float32)

        for t in np.flatnonzero(valid):
            if (
                not np.isfinite(pred_cam[t]).all()
                or pred_cam[t, 0] <= 1e-6
                or not np.isfinite(box_size[t])
                or box_size[t] <= 1e-6
                or not np.isfinite(k3d_rel[t]).all()
                or not np.isfinite(k2d_wilor[t]).all()
            ):
                valid[t] = False
                confs[side][t] = 0.0
                continue

            rel, orient = k3d_rel[t], go[t]
            if off_axis:  # MANO rotates about its wrist joint
                turn = off_axis_turn(k2d_wilor[t], K32)
                rel = turn.apply(rel - rel[0]) + rel[0]
                orient = (turn * Rotation.from_rotvec(orient)).as_rotvec()

            trans = wilor_cam_to_pinhole_trans(
                pred_cam=pred_cam[t],
                box_size=float(box_size[t]),
                kpts_3d_rel=rel,
                kpts_2d_wilor=k2d_wilor[t],
                K=K32,
                off_axis=off_axis,
            )
            j3d = (rel + trans[None, :]).astype(np.float32)
            j2d = project(j3d, K32)

            mano_pose[t, :3] = orient
            mano_pose[t, 3:] = hp[t]
            mano_betas[t] = betas[t]
            mano_trans[t] = trans.astype(np.float32)
            joints_3d[t] = j3d
            joints_2d[t] = j2d
            bbox_out[t] = bbox[t]

        hands[side] = HandTrack(
            side=side,
            valid=valid,
            joints_2d=joints_2d,
            joints_3d=joints_3d,
            mano_pose=mano_pose,
            mano_betas=mano_betas,
            mano_trans=mano_trans,
            bbox_2d=bbox_out,
        )

    ann = Annotations(
        frame_indices=np.asarray(frame_indices, dtype=np.int64).copy(),
        timestamps=np.asarray(timestamps, dtype=np.float64).copy(),
        hands=hands,
        objects=[],
        T_world_cam=None,
    )
    return ann, confs


# --------------------------------------------------------------------------- subprocess worker
_WORKER_SCRIPT = r"""
import json
import os
import sys
import traceback
import numpy as np
import torch

# Keep protocol JSON strictly on the real stdout; route library prints to stderr.
_proto_out = sys.stdout
sys.stdout = sys.stderr

cfg = json.loads(sys.argv[1])
wilor_root = cfg["wilor_root"]
if wilor_root and wilor_root not in sys.path:
    sys.path.insert(0, wilor_root)

from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)

device = torch.device(cfg["device"])
dtype = torch.float16 if cfg["dtype"] == "float16" else torch.float32
pretrained_dir = cfg.get("pretrained_dir") or os.path.join(wilor_root, "wilor_mini")
hand_conf = float(cfg["hand_conf"])
rescale_factor = float(cfg["rescale_factor"])

pipe = WiLorHandPose3dEstimationPipeline(
    device=device,
    dtype=dtype,
    wilor_pretrained_dir=pretrained_dir,
    verbose=False,
)

# Mean of the final (normalized) ViT image tokens per hand crop. This is the ``visual_feats``
# conditioning StableHand's released checkpoints were trained on; the first 18 tokens are
# WiLoR's 16 pose + shape + camera queries.
_vit = {}
pipe.wilor_model.backbone.last_norm.register_forward_hook(
    lambda _m, _i, o: _vit.__setitem__("feat", o[:, 18:].float().mean(dim=1).cpu().numpy())
)


def _process_clip(in_path: str, out_path: str) -> None:
    with np.load(in_path) as inp:
        frames = inp["frames"]  # (T, H, W, 3) uint8 RGB
    T = int(frames.shape[0])

    out = {}
    for side in ("left", "right"):
        out[f"{side}_valid"] = np.zeros((T,), dtype=np.bool_)
        out[f"{side}_global_orient"] = np.full((T, 3), np.nan, dtype=np.float32)
        out[f"{side}_hand_pose"] = np.full((T, 45), np.nan, dtype=np.float32)
        out[f"{side}_betas"] = np.full((T, 10), np.nan, dtype=np.float32)
        out[f"{side}_kpts_3d_rel"] = np.full((T, 21, 3), np.nan, dtype=np.float32)
        out[f"{side}_kpts_2d_wilor"] = np.full((T, 21, 2), np.nan, dtype=np.float32)
        out[f"{side}_pred_cam"] = np.full((T, 3), np.nan, dtype=np.float32)
        out[f"{side}_box_size"] = np.full((T,), np.nan, dtype=np.float32)
        out[f"{side}_bbox"] = np.full((T, 4), np.nan, dtype=np.float32)
        out[f"{side}_conf"] = np.zeros((T,), dtype=np.float32)
        out[f"{side}_visual"] = np.zeros((T, 1280), dtype=np.float32)

    for t in range(T):
        # Convert RGB -> BGR for YOLO + WiLor.forward (which flips last channel back to RGB).
        img_bgr = np.ascontiguousarray(frames[t, :, :, ::-1])
        detections = pipe.hand_detector(img_bgr, conf=hand_conf, verbose=False)[0]

        # Keep highest-confidence detection per side (0=left, 1=right).
        best = {}
        for det in detections:
            box_data = det.boxes.data.cpu().detach().squeeze().numpy()
            if box_data.ndim != 1 or box_data.shape[0] < 4:
                continue
            cls_val = int(round(float(det.boxes.cls.cpu().detach().squeeze().item())))
            conf_val = float(det.boxes.conf.cpu().detach().squeeze().item())
            if cls_val not in (0, 1):
                continue
            prev = best.get(cls_val)
            if prev is None or conf_val > prev[0]:
                best[cls_val] = (conf_val, box_data[:4].astype(np.float32))

        if not best:
            continue

        cls_list = sorted(best.keys())
        bboxes = np.stack([best[c][1] for c in cls_list], axis=0)
        is_rights = [float(c) for c in cls_list]
        confs = [best[c][0] for c in cls_list]

        preds = pipe.predict_with_bboxes(
            img_bgr, bboxes, is_rights, rescale_factor=rescale_factor
        )
        for i, (p, c_val, conf_val) in enumerate(zip(preds, cls_list, confs)):
            side = "right" if c_val == 1 else "left"
            bbox = np.asarray(p["hand_bbox"], dtype=np.float32)
            box_size = float((rescale_factor * (bbox[2:4] - bbox[0:2])).max())
            wp = p["wilor_preds"]

            out[f"{side}_valid"][t] = True
            out[f"{side}_global_orient"][t] = wp["global_orient"][0].reshape(3).astype(np.float32)
            out[f"{side}_hand_pose"][t] = wp["hand_pose"][0].reshape(45).astype(np.float32)
            out[f"{side}_betas"][t] = wp["betas"][0].reshape(10).astype(np.float32)
            out[f"{side}_kpts_3d_rel"][t] = wp["pred_keypoints_3d"][0].reshape(21, 3).astype(np.float32)
            out[f"{side}_kpts_2d_wilor"][t] = wp["pred_keypoints_2d"][0].reshape(21, 2).astype(np.float32)
            out[f"{side}_pred_cam"][t] = wp["pred_cam"][0].reshape(3).astype(np.float32)
            out[f"{side}_box_size"][t] = box_size
            out[f"{side}_bbox"][t] = bbox
            out[f"{side}_conf"][t] = conf_val
            out[f"{side}_visual"][t] = _vit["feat"][i]

    np.savez_compressed(out_path, **out)


if cfg.get("persistent", True):
    _proto_out.write(json.dumps({"status": "ready"}) + "\n")
    _proto_out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        try:
            _process_clip(req["in_path"], req["out_path"])
            _proto_out.write(json.dumps({"status": "ok"}) + "\n")
        except Exception:
            _proto_out.write(json.dumps({"status": "error", "traceback": traceback.format_exc()}) + "\n")
        _proto_out.flush()
else:
    _process_clip(sys.argv[2], sys.argv[3])
"""


# --------------------------------------------------------------------------- PoseExtractor
@register_extractor
class WiLoRExtractor(PoseExtractor):
    """Month 2 per-frame 3D hand pose baseline wrapping ``wilor-mini``.

    Runs YOLO hand detection + WiLoR ViT/MANO regression inside the isolated ``wilor``
    conda environment via a persistent subprocess bridge (avoiding repeated 2.5 GB
    checkpoint reloads across sequences), and converts outputs into ``egoformat-v1.1``
    camera-frame :class:`Annotations`.
    """

    name = "wilor"
    needs_intrinsics = False

    def __init__(
        self,
        *,
        wilor_root: str | Path = DEFAULT_WILOR_ROOT,
        python_bin: str | Path = DEFAULT_WILOR_PYTHON,
        pretrained_dir: str | Path | None = None,
        device: str = "cuda:0",
        dtype: str = "float16",
        hand_conf: float = 0.3,
        rescale_factor: float = 2.5,
        persistent: bool = True,
        timeout_s: float = 300.0,
        off_axis: bool = False,
    ) -> None:
        self.wilor_root = Path(wilor_root)
        self.python_bin = Path(python_bin)
        self.pretrained_dir = (
            Path(pretrained_dir) if pretrained_dir is not None else self.wilor_root / "wilor_mini"
        )
        self.device = device
        self.dtype = dtype
        self.hand_conf = float(hand_conf)
        self.rescale_factor = float(rescale_factor)
        self.persistent = bool(persistent)
        self.timeout_s = float(timeout_s)
        # Correct orientation and depth of hands away from the image centre.
        self.off_axis = bool(off_axis)

        self._proc: subprocess.Popen[str] | None = None
        self.last_conf_by_side: dict[str, np.ndarray] | None = None
        # (T, 1280) pooled ViT features per side, zeros where the hand was not detected.
        self.last_visual_by_side: dict[str, np.ndarray] | None = None
        # (T, 3) camera-frame wrists in StableHand's proposal convention (NaN if undetected).
        self.last_upstream_wrist_by_side: dict[str, np.ndarray] | None = None
        # Hands without the off-axis correction, which StableHand was trained on.
        self.last_uncorrected_hands: dict[str, HandTrack] | None = None
        atexit.register(self.close)

    def _worker_env(self) -> dict[str, str]:
        env = os.environ.copy()
        # PyTorch >=2.6 defaults weights_only=True, which breaks ultralytics 8.1.34 YOLO load.
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        return env

    def _worker_cfg(self) -> dict[str, Any]:
        return {
            "wilor_root": str(self.wilor_root),
            "pretrained_dir": str(self.pretrained_dir),
            "device": self.device,
            "dtype": self.dtype,
            "hand_conf": self.hand_conf,
            "rescale_factor": self.rescale_factor,
            "persistent": self.persistent,
        }

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            [str(self.python_bin), "-u", "-c", _WORKER_SCRIPT, json.dumps(self._worker_cfg())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self._worker_env(),
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            rc = self._proc.wait()
            self._proc = None
            raise RuntimeError(f"WiLoR worker exited during startup (exit {rc}):\n{stderr}")
        msg = json.loads(ready_line)
        if msg.get("status") != "ready":
            self.close()
            raise RuntimeError(f"Unexpected WiLoR worker handshake: {msg}")
        return self._proc

    def close(self) -> None:
        """Shut down the persistent WiLoR subprocess if running."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()
                proc.wait(timeout=5.0)

    def _run_worker(self, in_path: str, out_path: str) -> None:
        if self.persistent:
            proc = self._ensure_worker()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"in_path": in_path, "out_path": out_path}) + "\n")
            proc.stdin.flush()
            reply_line = proc.stdout.readline()
            if not reply_line:
                stderr = proc.stderr.read() if proc.stderr else ""
                rc = proc.poll()
                self.close()
                raise RuntimeError(f"WiLoR worker terminated unexpectedly (exit {rc}):\n{stderr}")
            reply = json.loads(reply_line)
            if reply.get("status") != "ok":
                raise RuntimeError(f"WiLoR worker error:\n{reply.get('traceback', reply)}")
        else:
            proc = subprocess.run(
                [
                    str(self.python_bin),
                    "-c",
                    _WORKER_SCRIPT,
                    json.dumps(self._worker_cfg()),
                    in_path,
                    out_path,
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env=self._worker_env(),
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"WiLoR worker failed (exit {proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

    def extract(self, clip: Clip) -> Annotations:
        """Run per-frame WiLoR 3D hand estimation on ``clip.frames``."""
        if clip.frames is None or len(clip.frames) == 0:
            raise ValueError("WiLoRExtractor requires RGB clip.frames.")
        if not self.wilor_root.is_dir():
            raise FileNotFoundError(f"WiLoR-mini repository not found at {self.wilor_root}")
        if not self.python_bin.is_file():
            raise FileNotFoundError(f"WiLoR Python executable not found at {self.python_bin}")

        frames = np.asarray(clip.frames, dtype=np.uint8)
        _, H, W, _ = frames.shape
        K = np.asarray(clip.K, dtype=np.float32) if clip.K is not None else default_intrinsics(W, H)

        with tempfile.TemporaryDirectory(prefix="robot_wilor_") as tmp:
            in_path = os.path.join(tmp, "input.npz")
            out_path = os.path.join(tmp, "output.npz")
            np.savez(in_path, frames=frames)
            self._run_worker(in_path, out_path)
            with np.load(out_path) as z:
                raw = {k: z[k] for k in z.files}

        frame_indices, timestamps = clip.annotations.frame_indices, clip.annotations.timestamps
        ann, confs = pack_wilor_arrays_to_annotations(raw, K, frame_indices, timestamps, self.off_axis)
        self.last_uncorrected_hands = (
            pack_wilor_arrays_to_annotations(raw, K, frame_indices, timestamps)[0].hands
            if self.off_axis
            else ann.hands
        )
        self.last_conf_by_side = confs
        self.last_upstream_wrist_by_side = wilor_wrist_upstream(raw, K, W, H)
        self.last_visual_by_side = {
            side: raw[f"{side}_visual"] * ann.hands[side].valid[:, None] for side in HAND_SIDES
        }
        return ann
