#!/usr/bin/env python3
"""Merge a hand prediction cache and an object 6-DoF prediction cache into one
``egoformat-v1.1`` prediction directory consumable by ``scripts/eval_baseline.py --use-cache``.

Typical Month 2 usage (decoupled FoundationPose + StableHand HOI baseline):
    python scripts/merge_predictions.py \\
        --hands runs/<stablehand_run>/predictions \\
        --objects runs/<foundationpose_run>/predictions \\
        --out runs/fp_plus_stablehand/predictions

    python scripts/eval_baseline.py \\
        --use-cache runs/fp_plus_stablehand/predictions \\
        --split hoi4d_val --max-frames 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from robot.data.schema import (
    HAND_SIDES,
    Annotations,
    Clip,
    HandTrack,
    ObjectTrack,
)


def _discover_clips(root: Path) -> dict[tuple[str, str, str], Path]:
    """Find all ``<dataset>/<sequence_id>/<first_frame>`` clip directories under ``root``."""
    found: dict[tuple[str, str, str], Path] = {}
    if not root.exists():
        raise FileNotFoundError(f"Prediction directory not found: {root}")
    for meta_path in sorted(root.rglob("meta.json")):
        clip_dir = meta_path.parent
        if not (clip_dir / "annotations.npz").exists():
            continue
        rel = clip_dir.relative_to(root)
        if len(rel.parts) != 3:
            continue
        key = (rel.parts[0], rel.parts[1], rel.parts[2])
        found[key] = clip_dir
    return found


def _slice_hand(hand: HandTrack, idx: np.ndarray) -> HandTrack:
    return HandTrack(
        side=hand.side,
        valid=hand.valid[idx].copy(),
        joints_2d=hand.joints_2d[idx].copy(),
        joints_3d=hand.joints_3d[idx].copy(),
        mano_pose=hand.mano_pose[idx].copy(),
        mano_betas=hand.mano_betas[idx].copy(),
        mano_trans=hand.mano_trans[idx].copy(),
        bbox_2d=hand.bbox_2d[idx].copy() if hand.bbox_2d is not None else None,
    )


def _slice_object(obj: ObjectTrack, idx: np.ndarray) -> ObjectTrack:
    return ObjectTrack(
        object_id=obj.object_id,
        label=obj.label,
        valid=obj.valid[idx].copy(),
        T_cam_obj=obj.T_cam_obj[idx].copy(),
        bbox_2d=obj.bbox_2d[idx].copy(),
        dimensions=obj.dimensions.copy(),
        mesh_path=obj.mesh_path,
    )


def merge_clip_annotations(hand_ann: Annotations, obj_ann: Annotations) -> Annotations:
    """Combine ``hands`` from ``hand_ann`` with ``objects`` from ``obj_ann``.

    If ``frame_indices`` differ in length (e.g. hand cache has 300 frames and object cache
    has 128 frames), aligns both onto their sorted common ``frame_indices``.
    """
    h_fi = np.asarray(hand_ann.frame_indices, dtype=np.int64)
    o_fi = np.asarray(obj_ann.frame_indices, dtype=np.int64)

    if np.array_equal(h_fi, o_fi):
        h_idx = np.arange(len(h_fi), dtype=np.int64)
        o_idx = h_idx
        fi = h_fi.copy()
        ts = np.asarray(hand_ann.timestamps, dtype=np.float64).copy()
    else:
        o_map = {int(f): i for i, f in enumerate(o_fi.tolist())}
        pairs = [(i, o_map[int(f)]) for i, f in enumerate(h_fi.tolist()) if int(f) in o_map]
        if not pairs:
            raise ValueError(
                f"No overlapping frame_indices between hand ({len(h_fi)}f) and object ({len(o_fi)}f) caches."
            )
        h_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
        o_idx = np.asarray([p[1] for p in pairs], dtype=np.int64)
        fi = h_fi[h_idx].copy()
        ts = np.asarray(hand_ann.timestamps, dtype=np.float64)[h_idx].copy()

    hands = {
        side: _slice_hand(hand_ann.hands[side], h_idx)
        if side in hand_ann.hands
        else HandTrack.empty(side, len(fi))
        for side in HAND_SIDES
    }
    objects = [_slice_object(o, o_idx) for o in obj_ann.objects]

    T_world_cam = None
    if hand_ann.T_world_cam is not None:
        T_world_cam = np.asarray(hand_ann.T_world_cam, dtype=np.float32)[h_idx].copy()
    elif obj_ann.T_world_cam is not None:
        T_world_cam = np.asarray(obj_ann.T_world_cam, dtype=np.float32)[o_idx].copy()

    gaze_2d = None
    if hand_ann.gaze_2d is not None:
        gaze_2d = np.asarray(hand_ann.gaze_2d, dtype=np.float32)[h_idx].copy()
    elif obj_ann.gaze_2d is not None:
        gaze_2d = np.asarray(obj_ann.gaze_2d, dtype=np.float32)[o_idx].copy()

    actions = hand_ann.actions if hand_ann.actions else obj_ann.actions
    imu = hand_ann.imu if hand_ann.imu is not None else obj_ann.imu

    return Annotations(
        frame_indices=fi,
        timestamps=ts,
        hands=hands,
        objects=objects,
        T_world_cam=T_world_cam,
        actions=list(actions),
        gaze_2d=gaze_2d,
        imu=imu,
    )


def merge_prediction_dirs(
    hands_dir: str | Path,
    objects_dir: str | Path,
    out_dir: str | Path,
    *,
    intersection_only: bool = False,
    strict: bool = False,
    log: Any = print,
) -> dict[str, Any]:
    """Merge hand and object prediction caches into ``out_dir``."""
    h_root = Path(hands_dir).resolve()
    o_root = Path(objects_dir).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    h_clips = _discover_clips(h_root)
    o_clips = _discover_clips(o_root)

    h_keys = set(h_clips)
    o_keys = set(o_clips)
    common = sorted(h_keys & o_keys)
    only_h = sorted(h_keys - o_keys)
    only_o = sorted(o_keys - h_keys)

    if strict and (only_h or only_o):
        raise ValueError(
            f"Strict merge mismatch: {len(only_h)} only in hands, {len(only_o)} only in objects."
        )

    keys_to_write = common if intersection_only else sorted(h_keys | o_keys)
    merged_count = 0
    hands_only_count = 0
    objects_only_count = 0

    for key in keys_to_write:
        ds, sid, ff = key
        dst = out / ds / sid / ff
        in_h = key in h_clips
        in_o = key in o_clips

        if in_h and in_o:
            h_clip = Clip.load(h_clips[key], load_frames=False)
            o_clip = Clip.load(o_clips[key], load_frames=False)
            merged_ann = merge_clip_annotations(h_clip.annotations, o_clip.annotations)
            out_clip = Clip(
                meta=h_clip.meta,
                frames=None,
                K=h_clip.K if h_clip.K is not None else o_clip.K,
                annotations=merged_ann,
            )
            out_clip.save(dst)
            merged_count += 1
        elif in_h:
            h_clip = Clip.load(h_clips[key], load_frames=False)
            Clip(meta=h_clip.meta, frames=None, K=h_clip.K, annotations=h_clip.annotations).save(dst)
            hands_only_count += 1
        else:
            o_clip = Clip.load(o_clips[key], load_frames=False)
            Clip(meta=o_clip.meta, frames=None, K=o_clip.K, annotations=o_clip.annotations).save(dst)
            objects_only_count += 1

    summary = {
        "hands_dir": str(h_root),
        "objects_dir": str(o_root),
        "out_dir": str(out),
        "intersection_only": bool(intersection_only),
        "total_written": len(keys_to_write),
        "merged_both": merged_count,
        "hands_only": hands_only_count,
        "objects_only": objects_only_count,
    }
    (out / "merge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if log is not None:
        log(
            f"Merged {summary['total_written']} clips into {out} "
            f"(both={merged_count}, hands_only={hands_only_count}, objects_only={objects_only_count})"
        )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge hand and object egoformat-v1.1 prediction caches.")
    p.add_argument("--hands", required=True, help="Hand prediction cache directory (e.g. StableHand predictions/).")
    p.add_argument("--objects", required=True, help="Object 6-DoF prediction cache directory (e.g. FoundationPose predictions/).")
    p.add_argument("--out", required=True, help="Output merged prediction cache directory.")
    p.add_argument("--intersection-only", action="store_true",
                   help="Only write sequences present in both --hands and --objects.")
    p.add_argument("--strict", action="store_true",
                   help="Fail if --hands and --objects do not contain the exact same set of sequences.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    merge_prediction_dirs(
        hands_dir=args.hands,
        objects_dir=args.objects,
        out_dir=args.out,
        intersection_only=args.intersection_only,
        strict=args.strict,
    )


if __name__ == "__main__":
    main()
