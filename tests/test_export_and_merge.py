"""Tests for Month 2 HOI4D rigid export, mock FoundationPose runner, and prediction merger."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image

from robot.data.schema import (
    HAND_SIDES,
    Annotations,
    Clip,
    HandTrack,
    ObjectMesh,
    ObjectTrack,
    SequenceMeta,
)
from robot.eval.metrics import evaluate_clip
from robot.paths import REPO_ROOT


def _load_script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_clip(seq_id: str = "SYN-H1-C2-N01-S01-s01-T1", T: int = 8) -> Clip:
    H, W = 64, 80
    fi = np.arange(T, dtype=np.int64)
    K = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    meta = SequenceMeta(
        dataset="hoi4d",
        sequence_id=seq_id,
        video_path=f"{seq_id}.mp4",
        fps=15.0,
        num_frames=T,
        width=W,
        height=H,
        duration_s=T / 15.0,
        intrinsics=K.tolist(),
        has_hand_pose=True,
        has_object_pose=True,
        has_camera_pose=True,
        tags={"category": "C2", "category_name": "Mug"},
        modalities=["rgb", "depth", "seg", "mesh", "hand_pose", "object_pose", "camera_pose"],
    )

    ann = Annotations.empty(fi, meta.fps)
    ann.T_world_cam = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()

    # Right hand track
    rh = ann.hands["right"]
    rh.valid[:] = True
    base_joints = np.linspace(0.0, 0.08, 21, dtype=np.float32)[:, None] * np.array([1.0, 0.2, 0.1], dtype=np.float32)
    for t in range(T):
        rh.joints_3d[t] = base_joints + np.array([0.05, 0.0, 0.60 + 0.005 * t], dtype=np.float32)
        rh.joints_2d[t] = np.full((21, 2), 32.0, dtype=np.float32)
        rh.mano_pose[t] = 0.0
        rh.mano_betas[t] = 0.0
        rh.mano_trans[t] = rh.joints_3d[t, 0]

    # Object track
    obj = ObjectTrack.empty("2", "Watercup", T)
    obj.valid[:] = True
    obj.dimensions = np.array([0.08, 0.08, 0.10], dtype=np.float32)
    obj.mesh_path = "HOI4D_CAD_Model_for_release/rigid/Mug/001.obj"
    for t in range(T):
        M = np.eye(4, dtype=np.float32)
        M[:3, 3] = np.array([0.0, 0.0, 0.65 + 0.005 * t], dtype=np.float32)
        obj.T_cam_obj[t] = M
    ann.objects = [obj]

    frames = np.full((T, H, W, 3), 128, dtype=np.uint8)
    depth = np.full((T, H, W), 0.65, dtype=np.float32)
    seg = np.zeros((T, H, W), dtype=np.uint8)
    # Frame 0 has empty mask -> tests init_frame_idx fallback to frame 1
    seg[1:, 16:48, 20:60] = 1

    # Simple cube mesh
    verts = np.array(
        [
            [-0.04, -0.04, -0.05],
            [0.04, -0.04, -0.05],
            [0.04, 0.04, -0.05],
            [-0.04, 0.04, -0.05],
            [-0.04, -0.04, 0.05],
            [0.04, -0.04, 0.05],
            [0.04, 0.04, 0.05],
            [-0.04, 0.04, 0.05],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
    meshes = {"2": ObjectMesh(verts, faces, verts.copy(), normals, obj.mesh_path)}

    return Clip(meta=meta, frames=frames, K=K, annotations=ann, depth=depth, seg=seg, meshes=meshes)


class _DummyLoader:
    def __init__(self, clips: dict[str, Clip]) -> None:
        self._clips = clips

    def meta(self, dataset: str, sid: str) -> SequenceMeta:
        return self._clips[sid].meta

    def load_clip(self, dataset: str, sid: str, fi: np.ndarray, with_frames: bool = True) -> Clip:
        return self._clips[sid]


def test_export_mock_fp_merge_and_evaluate(tmp_path: Path, monkeypatch) -> None:
    export_mod = _load_script("export_month2_split.py")
    fp_mod = _load_script("run_foundationpose_remote.py")
    merge_mod = _load_script("merge_predictions.py")

    sid = "SYN-H1-C2-N01-S01-s01-T1"
    clip = _make_synthetic_clip(sid, T=8)

    # Create a fake raw OBJ file under a temporary EGO_DATA_ROOT
    fake_data_root = tmp_path / "data"
    mesh_file = fake_data_root / "HOI4D" / clip.annotations.objects[0].mesh_path
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text(
        "v -0.04 -0.04 -0.05\nv 0.04 -0.04 -0.05\nv 0.04 0.04 -0.05\nf 1 2 3\n"
    )
    monkeypatch.setenv("EGO_DATA_ROOT", str(fake_data_root))

    # Create a synthetic split JSON
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "splits": {
                    "syn_smoke": {
                        "dataset": "hoi4d",
                        "kind": "quantitative",
                        "sequences": [
                            {
                                "sequence_id": sid,
                                "category": "C2",
                                "category_name": "Mug",
                                "rigid": True,
                                "hands": ["right"],
                            },
                            {
                                "sequence_id": "ARTICULATED-SKIP",
                                "category": "C3",
                                "category_name": "Laptop",
                                "rigid": False,
                                "hands": ["right"],
                            },
                        ],
                    }
                }
            }
        )
    )

    # 1. Export rigid-only split
    export_dir = tmp_path / "export"
    manifest = export_mod.export_split(
        splits_file=splits_path,
        split_name="syn_smoke",
        out_dir=export_dir,
        rigid_only=True,
        max_frames=8,
        loader=_DummyLoader({sid: clip}),
        log=None,
    )
    assert manifest["num_sequences"] == 1
    seq = manifest["sequences"][0]
    assert seq["sequence_id"] == sid
    assert seq["init_frame_idx"] == 1  # frame 0 had empty seg mask
    assert seq["init_mask_pixels"] == 32 * 40
    assert seq["object_id"] == "2"

    # Verify exported assets
    assert (export_dir / seq["cam_K"]).exists()
    assert (export_dir / seq["mesh_obj"]).exists()
    assert (export_dir / seq["first_mask"]).exists()
    assert np.asarray(Image.open(export_dir / seq["first_mask"])).max() == 255
    assert len(list((export_dir / seq["rgb_dir"]).glob("*.png"))) == 8
    assert len(list((export_dir / seq["depth_dir"]).glob("*.png"))) == 8
    loaded_export = Clip.load(export_dir / seq["clip_dir"], load_frames=True)
    assert loaded_export.frames is not None and loaded_export.frames.shape == (8, 64, 80, 3)
    assert loaded_export.depth is not None and np.allclose(loaded_export.depth, 0.65, atol=1e-3)

    # 2. Run FoundationPose remote runner in --mock mode
    fp_preds_dir = tmp_path / "fp_preds"
    summary = fp_mod.run_remote(
        export_dir=export_dir,
        out_preds=fp_preds_dir,
        mock=True,
        mock_noise_m=0.002,
        mock_noise_deg=1.0,
        seed=42,
        log=None,
    )
    assert summary["mode"] == "mock"
    assert summary["num_sequences"] == 1
    fp_clip_dir = fp_preds_dir / "hoi4d" / sid / "0000000"
    assert (fp_clip_dir / "annotations.npz").exists()
    assert (fp_clip_dir / "meta.json").exists()

    fp_loaded = Clip.load(fp_clip_dir, load_frames=False)
    assert len(fp_loaded.annotations.objects) == 1
    assert fp_loaded.annotations.objects[0].object_id == "2"
    assert fp_loaded.annotations.objects[0].valid.all()
    assert not fp_loaded.annotations.hands["right"].valid.any()

    # 3. Create a hand-only prediction cache (simulating StableHand) and merge with FoundationPose
    hand_preds_dir = tmp_path / "hand_preds"
    hand_only_ann = Annotations(
        frame_indices=clip.annotations.frame_indices.copy(),
        timestamps=clip.annotations.timestamps.copy(),
        hands=clip.annotations.hands,
        objects=[],
        T_world_cam=clip.annotations.T_world_cam,
    )
    Clip(meta=clip.meta, frames=None, K=clip.K, annotations=hand_only_ann).save(
        hand_preds_dir / "hoi4d" / sid / "0000000"
    )

    merged_dir = tmp_path / "merged_preds"
    merge_summary = merge_mod.merge_prediction_dirs(
        hands_dir=hand_preds_dir,
        objects_dir=fp_preds_dir,
        out_dir=merged_dir,
        strict=True,
        log=None,
    )
    assert merge_summary["merged_both"] == 1
    assert merge_summary["total_written"] == 1

    merged_clip = Clip.load(merged_dir / "hoi4d" / sid / "0000000", load_frames=False)
    assert merged_clip.annotations.hands["right"].valid.all()
    assert len(merged_clip.annotations.objects) == 1
    assert merged_clip.annotations.objects[0].valid.all()
    assert merged_clip.annotations.T_world_cam is not None

    # 4. Round-trip into robot.eval.metrics.evaluate_clip
    res = evaluate_clip(merged_clip.annotations, clip.annotations, clip, use_mano=False, mesh_points=8)
    assert res.metrics["mpjpe_m"] < 1e-5  # GT hands from hand cache
    assert np.isfinite(res.metrics["obj_rot_err_deg"]) and 0.0 < res.metrics["obj_rot_err_deg"] < 10.0
    assert np.isfinite(res.metrics["obj_trans_err_m"]) and 0.0 < res.metrics["obj_trans_err_m"] < 0.02
    assert np.isfinite(res.metrics["obj_adds_m"])


def test_merge_handles_frame_length_mismatch(tmp_path: Path) -> None:
    merge_mod = _load_script("merge_predictions.py")
    clip_long = _make_synthetic_clip("SEQ-A", T=10)
    clip_short = _make_synthetic_clip("SEQ-A", T=6)

    hands_dir = tmp_path / "hands"
    objs_dir = tmp_path / "objs"
    out_dir = tmp_path / "out"

    Clip(meta=clip_long.meta, frames=None, K=clip_long.K, annotations=clip_long.annotations).save(
        hands_dir / "hoi4d" / "SEQ-A" / "0000000"
    )
    Clip(meta=clip_short.meta, frames=None, K=clip_short.K, annotations=clip_short.annotations).save(
        objs_dir / "hoi4d" / "SEQ-A" / "0000000"
    )

    summary = merge_mod.merge_prediction_dirs(hands_dir, objs_dir, out_dir, log=None)
    assert summary["merged_both"] == 1
    merged = Clip.load(out_dir / "hoi4d" / "SEQ-A" / "0000000", load_frames=False)
    assert merged.annotations.num_frames == 6
    assert len(merged.annotations.objects) == 1
    assert merged.annotations.hands["right"].valid.shape == (6,)
