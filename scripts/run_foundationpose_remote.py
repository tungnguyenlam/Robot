#!/usr/bin/env python3
"""Self-contained FoundationPose inference runner for Colab / Kaggle NVIDIA GPUs.

Reads an export produced by ``scripts/export_month2_split.py`` (``<export_dir>/manifest.json``),
runs ``NVlabs/FoundationPose`` (``register`` at ``init_frame_idx`` + ``track_one`` forward/backward),
and writes predicted ``T_cam_obj`` trajectories in ``egoformat-v1.1`` prediction cache layout:

    <out_preds>/<dataset>/<sequence_id>/<first_frame:07d>/
        annotations.npz
        meta.json

This script has **no dependency on the ``robot`` package**, so it can be copied directly
to Colab or Kaggle alongside the exported data.

Use ``--mock`` (or ``--dry-run``) to validate the entire I/O contract locally on ``amdserver``
without CUDA, ``nvdiffrast``, or ``NVlabs/FoundationPose``.

Examples:
    # Local smoke test (no CUDA):
    python scripts/run_foundationpose_remote.py \\
        --export-dir /hdd/Robot/exports/m2_hoi4d_smoke_rigid \\
        --out-preds /tmp/fp_mock_preds --mock

    # On Colab / Kaggle GPU with NVlabs/FoundationPose installed:
    python scripts/run_foundationpose_remote.py \\
        --export-dir /content/m2_hoi4d_smoke_rigid \\
        --out-preds /content/fp_preds \\
        --fp-repo /content/FoundationPose
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCHEMA_VERSION = "egoformat-v1.1"
HAND_SIDES = ("left", "right")


def _nan(shape: tuple[int, ...]) -> np.ndarray:
    return np.full(shape, np.nan, dtype=np.float32)


def _load_cam_k(path: Path) -> np.ndarray:
    vals = np.loadtxt(path, dtype=np.float32)
    return vals.reshape(3, 3)


def _load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8, copy=True)


def _load_depth_m(path: Path) -> np.ndarray:
    raw = np.asarray(Image.open(path))
    depth_m = raw.astype(np.float32) / 1000.0
    depth_m[(depth_m < 0.01) | (depth_m > 10.0) | (~np.isfinite(depth_m))] = 0.0
    return depth_m


def _load_mask_bool(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path)) > 0


def _axis_angle_to_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / norm
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def _to_numpy_4x4(pose: Any) -> np.ndarray:
    if hasattr(pose, "detach"):
        pose = pose.detach().cpu().numpy()
    return np.asarray(pose, dtype=np.float32).reshape(4, 4)


def _slice_seq(seq: dict[str, Any], max_frames: int | None) -> dict[str, Any]:
    if max_frames is None or int(seq["num_frames"]) <= int(max_frames):
        return seq
    mf = int(max_frames)
    out = dict(seq)
    out["num_frames"] = mf
    out["frame_indices"] = list(seq["frame_indices"])[:mf]
    if int(out.get("init_frame_idx", 0)) >= mf:
        raise ValueError(
            f"{seq['sequence_id']}: init_frame_idx={out['init_frame_idx']} >= max_frames={mf}"
        )
    return out


def _write_egoformat_prediction(
    *,
    out_clip_dir: Path,
    seq: dict[str, Any],
    export_dir: Path,
    T_cam_obj: np.ndarray,
    valid: np.ndarray,
) -> Path:
    """Write ``annotations.npz`` + ``meta.json`` matching ``robot.data.schema.Clip.save``."""
    out_clip_dir.mkdir(parents=True, exist_ok=True)
    T = int(seq["num_frames"])
    frame_indices = np.asarray(seq["frame_indices"], dtype=np.int64)
    fps = float(seq.get("fps", 15.0))
    timestamps = frame_indices.astype(np.float64) / fps

    clip_meta_path = export_dir / seq["clip_dir"] / "meta.json"
    clip_ann_path = export_dir / seq["clip_dir"] / "annotations.npz"

    source_meta: dict[str, Any]
    K_list: Any
    frame_size: list[int] | None
    actions: list[dict[str, Any]] = []
    T_world_cam: np.ndarray | None = None

    if clip_meta_path.exists():
        src_meta = json.loads(clip_meta_path.read_text())
        source_meta = src_meta["source"]
        K_list = src_meta.get("K")
        frame_size = src_meta.get("frame_size")
        actions = src_meta.get("actions", [])
    else:
        K = _load_cam_k(export_dir / seq["cam_K"])
        K_list = K.tolist()
        frame_size = [int(seq["width"]), int(seq["height"])]
        source_meta = {
            "dataset": seq["dataset"],
            "sequence_id": seq["sequence_id"],
            "video_path": "",
            "fps": fps,
            "num_frames": T,
            "width": int(seq["width"]),
            "height": int(seq["height"]),
            "duration_s": float(T / fps) if fps > 0 else 0.0,
            "intrinsics": K_list,
            "has_hand_pose": False,
            "has_object_pose": True,
            "has_camera_pose": False,
            "has_actions": False,
            "tags": {
                "category": seq.get("category"),
                "category_name": seq.get("category_name"),
            },
            "modalities": ["object_pose"],
        }

    if clip_ann_path.exists():
        with np.load(clip_ann_path) as z:
            if "T_world_cam" in z.files:
                T_world_cam = np.asarray(z["T_world_cam"], dtype=np.float32)[:T]
            if "timestamps" in z.files:
                timestamps = np.asarray(z["timestamps"], dtype=np.float64)[:T]

    dims = seq.get("object_dimensions")
    obj_dims = np.asarray(dims, dtype=np.float32) if dims is not None else _nan((3,))

    arrays: dict[str, np.ndarray] = {
        "frame_indices": frame_indices,
        "timestamps": timestamps,
    }
    if T_world_cam is not None:
        arrays["T_world_cam"] = T_world_cam

    for side in HAND_SIDES:
        arrays[f"hand_{side}_valid"] = np.zeros(T, dtype=bool)
        arrays[f"hand_{side}_joints_2d"] = _nan((T, 21, 2))
        arrays[f"hand_{side}_joints_3d"] = _nan((T, 21, 3))
        arrays[f"hand_{side}_mano_pose"] = _nan((T, 48))
        arrays[f"hand_{side}_mano_betas"] = _nan((T, 10))
        arrays[f"hand_{side}_mano_trans"] = _nan((T, 3))
        arrays[f"hand_{side}_bbox_2d"] = _nan((T, 4))

    arrays["obj0_valid"] = np.asarray(valid, dtype=bool)
    arrays["obj0_T_cam_obj"] = np.asarray(T_cam_obj, dtype=np.float32)
    arrays["obj0_bbox_2d"] = _nan((T, 4))
    arrays["obj0_dimensions"] = obj_dims

    np.savez_compressed(out_clip_dir / "annotations.npz", **arrays)

    meta = {
        "schema": SCHEMA_VERSION,
        "source": source_meta,
        "num_frames": T,
        "frame_size": frame_size,
        "frame_format": None,
        "K": K_list,
        "depth": False,
        "seg": False,
        "audio_sr": None,
        "meshes": None,
        "objects": [
            {
                "object_id": str(seq.get("object_id", "1")),
                "label": str(seq.get("object_label", seq.get("category_name", "object"))),
                "mesh_path": seq.get("mesh_path_rel"),
            }
        ],
        "actions": actions,
        "imu_frame": None,
    }
    (out_clip_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return out_clip_dir


def _validate_sequence_assets(export_dir: Path, seq: dict[str, Any]) -> tuple[list[Path], list[Path]]:
    cam_k = export_dir / seq["cam_K"]
    mesh_obj = export_dir / seq["mesh_obj"] if seq.get("mesh_obj") else None
    first_mask = export_dir / seq["first_mask"]
    rgb_dir = export_dir / seq["rgb_dir"]
    depth_dir = export_dir / seq["depth_dir"]

    if not cam_k.exists():
        raise FileNotFoundError(f"Missing cam_K.txt: {cam_k}")
    if mesh_obj is None or not mesh_obj.exists():
        raise FileNotFoundError(f"Missing mesh.obj for {seq['sequence_id']}: {mesh_obj}")
    if not first_mask.exists():
        raise FileNotFoundError(f"Missing first_mask.png: {first_mask}")

    rgb_files = sorted(rgb_dir.glob("*.png"))
    depth_files = sorted(depth_dir.glob("*.png"))
    T = int(seq["num_frames"])
    if len(rgb_files) < T:
        raise ValueError(f"{seq['sequence_id']}: expected at least {T} RGB PNGs in {rgb_dir}, found {len(rgb_files)}")
    if len(depth_files) < T:
        raise ValueError(f"{seq['sequence_id']}: expected at least {T} depth PNGs in {depth_dir}, found {len(depth_files)}")
    rgb_files = rgb_files[:T]
    depth_files = depth_files[:T]

    mask = _load_mask_bool(first_mask)
    if not mask.any():
        raise ValueError(f"{seq['sequence_id']}: first_mask.png is empty ({first_mask})")

    return rgb_files, depth_files


def _predict_mock(
    export_dir: Path,
    seq: dict[str, Any],
    *,
    noise_m: float = 0.005,
    noise_deg: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic mock predictor for local I/O contract verification without CUDA."""
    _validate_sequence_assets(export_dir, seq)
    T = int(seq["num_frames"])
    rng = np.random.default_rng(seed + abs(hash(seq["sequence_id"])) % (2**31))

    clip_ann_path = export_dir / seq["clip_dir"] / "annotations.npz"
    T_out = np.full((T, 4, 4), np.nan, dtype=np.float32)
    valid = np.ones(T, dtype=bool)

    if clip_ann_path.exists():
        with np.load(clip_ann_path) as z:
            if "obj0_T_cam_obj" in z.files:
                gt_T = np.asarray(z["obj0_T_cam_obj"], dtype=np.float64)
                gt_valid = np.asarray(z["obj0_valid"], dtype=bool) if "obj0_valid" in z.files else np.ones(T, bool)
                for t in range(T):
                    if not gt_valid[t] or not np.isfinite(gt_T[t]).all():
                        valid[t] = False
                        continue
                    axis = rng.normal(size=3)
                    angle = np.deg2rad(rng.normal(scale=noise_deg))
                    dR = _axis_angle_to_rot(axis, float(angle))
                    dt = rng.normal(scale=noise_m, size=3)
                    T_pred = gt_T[t].copy()
                    T_pred[:3, :3] = dR @ T_pred[:3, :3]
                    T_pred[:3, 3] = T_pred[:3, 3] + dt
                    T_out[t] = T_pred.astype(np.float32)
                return T_out, valid

    # Fallback when clip annotations are absent: constant pose in front of camera
    for t in range(T):
        M = np.eye(4, dtype=np.float32)
        M[:3, 3] = np.array([0.0, 0.0, 0.8], dtype=np.float32)
        T_out[t] = M
    return T_out, valid


class _FoundationPoseRunner:
    """Thin wrapper around ``NVlabs/FoundationPose`` initialized lazily on CUDA."""

    def __init__(self, fp_repo: Path, est_refine_iter: int = 5, track_refine_iter: int = 2) -> None:
        fp_repo = fp_repo.resolve()
        if not fp_repo.exists():
            raise FileNotFoundError(
                f"FoundationPose repo not found at {fp_repo}. Pass --fp-repo /path/to/FoundationPose "
                "or run with --mock for local I/O testing."
            )
        if str(fp_repo) not in sys.path:
            sys.path.insert(0, str(fp_repo))

        import torch
        import trimesh
        from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor, dr

        self.torch = torch
        self.trimesh = trimesh
        self.FoundationPose = FoundationPose
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        self.est_refine_iter = int(est_refine_iter)
        self.track_refine_iter = int(track_refine_iter)

    def predict_sequence(self, export_dir: Path, seq: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        rgb_files, depth_files = _validate_sequence_assets(export_dir, seq)
        T = int(seq["num_frames"])
        init_idx = int(seq.get("init_frame_idx", 0))
        K = _load_cam_k(export_dir / seq["cam_K"])
        ob_mask = _load_mask_bool(export_dir / seq["first_mask"])
        mesh = self.trimesh.load(str(export_dir / seq["mesh_obj"]), force="mesh")
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32)
        model_pts = np.asarray(mesh.vertices, dtype=np.float32)
        model_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

        est = self.FoundationPose(
            model_pts=model_pts,
            model_normals=model_normals,
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            glctx=self.glctx,
            debug=0,
        )

        T_out = np.full((T, 4, 4), np.nan, dtype=np.float32)
        valid = np.zeros(T, dtype=bool)

        # 1. Register on init_frame_idx
        rgb_init = _load_rgb(rgb_files[init_idx])
        depth_init = _load_depth_m(depth_files[init_idx])
        pose_init = est.register(
            K=K,
            rgb=rgb_init,
            depth=depth_init,
            ob_mask=ob_mask,
            iteration=self.est_refine_iter,
        )
        pose_init_np = _to_numpy_4x4(pose_init)
        T_out[init_idx] = pose_init_np
        valid[init_idx] = np.isfinite(pose_init_np).all()
        saved_pose_last = est.pose_last.clone() if hasattr(est, "pose_last") and est.pose_last is not None else None

        # 2. Track forward: init_idx + 1 .. T - 1
        for t in range(init_idx + 1, T):
            rgb = _load_rgb(rgb_files[t])
            depth = _load_depth_m(depth_files[t])
            pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=self.track_refine_iter)
            pose_np = _to_numpy_4x4(pose)
            T_out[t] = pose_np
            valid[t] = np.isfinite(pose_np).all()

        # 3. Track backward if init_idx > 0
        if init_idx > 0:
            if saved_pose_last is not None:
                est.pose_last = saved_pose_last.clone()
            for t in range(init_idx - 1, -1, -1):
                rgb = _load_rgb(rgb_files[t])
                depth = _load_depth_m(depth_files[t])
                pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=self.track_refine_iter)
                pose_np = _to_numpy_4x4(pose)
                T_out[t] = pose_np
                valid[t] = np.isfinite(pose_np).all()

        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return T_out, valid


def run_remote(
    *,
    export_dir: str | Path,
    out_preds: str | Path,
    fp_repo: str | Path | None = None,
    mock: bool = False,
    dry_run: bool = False,
    resume: bool = True,
    max_sequences: int | None = None,
    max_frames: int | None = None,
    shard: str | None = None,
    est_refine_iter: int = 5,
    track_refine_iter: int = 2,
    mock_noise_m: float = 0.005,
    mock_noise_deg: float = 2.0,
    seed: int = 0,
    log: Any = print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    exp = Path(export_dir).resolve()
    out = Path(out_preds).resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = exp / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Export manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    sequences = [_slice_seq(s, max_frames) for s in manifest["sequences"]]
    if max_sequences is not None:
        sequences = sequences[: int(max_sequences)]
    if shard is not None:
        parts = shard.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --shard {shard!r}; expected 'idx/total', e.g. '0/2'")
        s_idx, s_tot = int(parts[0]), int(parts[1])
        if s_tot <= 0 or not (0 <= s_idx < s_tot):
            raise ValueError(f"Invalid --shard {shard!r}")
        sequences = [s for i, s in enumerate(sequences) if i % s_tot == s_idx]

    use_mock = bool(mock or dry_run)
    runner: _FoundationPoseRunner | None = None
    if not use_mock:
        repo_path = Path(
            fp_repo
            or os.environ.get("FOUNDATIONPOSE_DIR")
            or ("/content/FoundationPose" if Path("/content/FoundationPose").exists() else "/kaggle/working/FoundationPose")
        )
        runner = _FoundationPoseRunner(
            repo_path,
            est_refine_iter=est_refine_iter,
            track_refine_iter=track_refine_iter,
        )

    results: list[dict[str, Any]] = []
    for idx, seq in enumerate(sequences):
        sid = seq["sequence_id"]
        ds = seq.get("dataset", manifest.get("dataset", "hoi4d"))
        first_frame = int(seq.get("first_frame", 0))
        out_clip_dir = out / ds / sid / f"{first_frame:07d}"

        if resume and (out_clip_dir / "annotations.npz").exists() and (out_clip_dir / "meta.json").exists():
            if log is not None:
                log(f"[{idx + 1}/{len(sequences)}] {ds}/{sid} -> skipped (already exists)")
            results.append({"sequence_id": sid, "status": "skipped", "out_dir": str(out_clip_dir.relative_to(out))})
            continue

        ts = time.perf_counter()
        if use_mock:
            T_cam_obj, valid = _predict_mock(
                exp, seq, noise_m=mock_noise_m, noise_deg=mock_noise_deg, seed=seed,
            )
        else:
            assert runner is not None
            T_cam_obj, valid = runner.predict_sequence(exp, seq)

        _write_egoformat_prediction(
            out_clip_dir=out_clip_dir,
            seq=seq,
            export_dir=exp,
            T_cam_obj=T_cam_obj,
            valid=valid,
        )
        dt = time.perf_counter() - ts
        rec = {
            "sequence_id": sid,
            "status": "ok",
            "num_frames": int(seq["num_frames"]),
            "valid_frames": int(valid.sum()),
            "elapsed_s": round(dt, 2),
            "out_dir": str(out_clip_dir.relative_to(out)),
        }
        results.append(rec)
        if log is not None:
            log(
                f"[{idx + 1}/{len(sequences)}] {ds}/{sid} "
                f"({rec['valid_frames']}/{rec['num_frames']} valid, {dt:.2f}s)"
            )

    summary = {
        "mode": "mock" if use_mock else "foundationpose",
        "split": manifest.get("split"),
        "dataset": manifest.get("dataset", "hoi4d"),
        "num_sequences": len(sequences),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run FoundationPose on an exported Month 2 HOI4D split.")
    p.add_argument("--export-dir", required=True,
                   help="Directory produced by scripts/export_month2_split.py (containing manifest.json).")
    p.add_argument("--out-preds", required=True,
                   help="Output egoformat-v1.1 predictions/ directory.")
    p.add_argument("--fp-repo", default=None,
                   help="Path to NVlabs/FoundationPose repository (or set FOUNDATIONPOSE_DIR).")
    p.add_argument("--mock", action="store_true",
                   help="Run deterministic mock inference without CUDA/FoundationPose to test I/O.")
    p.add_argument("--dry-run", action="store_true",
                   help="Alias for --mock (validates assets and writes mock egoformat predictions).")
    p.add_argument("--no-resume", action="store_true",
                   help="Overwrite existing sequence predictions instead of skipping them.")
    p.add_argument("--max-sequences", type=int, default=None,
                   help="Cap number of sequences processed.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Cap number of frames per sequence (e.g. 64 to align with WiLoR/StableHand).")
    p.add_argument("--shard", default=None,
                   help="Optional shard spec 'i/N' (e.g. '0/2' and '1/2') for multi-GPU parallelism.")
    p.add_argument("--est-refine-iter", type=int, default=5,
                   help="FoundationPose register refinement iterations (default: 5).")
    p.add_argument("--track-refine-iter", type=int, default=2,
                   help="FoundationPose track_one refinement iterations (default: 2).")
    p.add_argument("--mock-noise-m", type=float, default=0.005,
                   help="Translation noise std (metres) in --mock mode.")
    p.add_argument("--mock-noise-deg", type=float, default=2.0,
                   help="Rotation noise std (degrees) in --mock mode.")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for --mock mode.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run_remote(
        export_dir=args.export_dir,
        out_preds=args.out_preds,
        fp_repo=args.fp_repo,
        mock=args.mock,
        dry_run=args.dry_run,
        resume=not args.no_resume,
        max_sequences=args.max_sequences,
        max_frames=args.max_frames,
        shard=args.shard,
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        mock_noise_m=args.mock_noise_m,
        mock_noise_deg=args.mock_noise_deg,
        seed=args.seed,
    )
    print(f"\nCompleted {summary['num_sequences']} sequences ({summary['mode']}) "
          f"in {summary['elapsed_s']:.2f}s -> {Path(args.out_preds).resolve()}")


if __name__ == "__main__":
    main()
