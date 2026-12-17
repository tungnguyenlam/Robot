#!/usr/bin/env python3
"""Export Month 2 HOI4D evaluation splits into egoformat-v1.1 + FoundationPose-ready assets.

Each exported sequence is written to:
    <out>/clips/<dataset>/<sequence_id>/<first_frame:07d>/
        meta.json, annotations.npz, meshes/*.npz, frames/*, depth/*.png, seg/*.png
        cam_K.txt          (3x3 camera intrinsics, whitespace-separated)
        mesh.obj           (raw HOI4D rigid CAD mesh in metres)
        first_mask.png     (binary uint8 mask 0/255 for object mask ID at init_frame_idx)
        rgb/000000.png ... (hardlinked to frames/ when frame_format=png, for FoundationPose)

And a portable top-level manifest is written to:
    <out>/manifest.json

Examples:
    python scripts/export_month2_split.py --split hoi4d_smoke --rigid-only --max-frames 64 \\
        --out /hdd/Robot/exports/m2_hoi4d_smoke_rigid
    python scripts/export_month2_split.py --split hoi4d_val --rigid-only --max-frames 128 \\
        --out /hdd/Robot/exports/m2_hoi4d_val_rigid
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from robot.data.loader import EgoLoader
from robot.eval.runner import load_eval_split
from robot.paths import data_root

MANIFEST_SCHEMA = "foundationpose-export-v1"


def select_init_frame(
    seg: np.ndarray | None,
    object_mask_id: int = 1,
    min_pixels: int = 100,
) -> tuple[int, int]:
    """Pick the first frame where the object mask has at least ``min_pixels`` pixels.

    Falls back to the frame with the largest non-zero mask area if none reaches ``min_pixels``.
    Returns ``(init_frame_idx, pixel_count)``.
    """
    if seg is None or len(seg) == 0:
        return 0, 0
    counts = np.asarray([(seg[t] == object_mask_id).sum() for t in range(len(seg))], dtype=np.int64)
    above = np.flatnonzero(counts >= min_pixels)
    if len(above) > 0:
        idx = int(above[0])
        return idx, int(counts[idx])
    best = int(np.argmax(counts))
    return best, int(counts[best])


def _resolve_hoi4d_mesh(mesh_path_rel: str | None) -> Path | None:
    if not mesh_path_rel:
        return None
    p = Path(mesh_path_rel)
    if p.is_absolute():
        return p if p.exists() else None
    cand = data_root() / "HOI4D" / p
    return cand if cand.exists() else None


def _write_cam_k(path: Path, K: np.ndarray) -> None:
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    lines = [" ".join(f"{val:.8f}" for val in row) for row in K]
    path.write_text("\n".join(lines) + "\n")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


_WORKER_LOADER: EgoLoader | None = None


def _init_worker() -> None:
    global _WORKER_LOADER
    _WORKER_LOADER = EgoLoader(modalities=["rgb", "depth", "seg", "mesh"])


def _export_one_sequence(
    *,
    dataset: str,
    entry: dict[str, Any],
    out: Path,
    clips_root: Path,
    frame_stride: int,
    max_frames: int | None,
    frame_format: str,
    jpeg_quality: int,
    object_mask_id: int,
    min_mask_pixels: int,
    rigid_only: bool,
    loader: EgoLoader | None = None,
) -> dict[str, Any]:
    active_loader = loader if loader is not None else _WORKER_LOADER
    assert active_loader is not None

    sid = entry["sequence_id"]
    meta = active_loader.meta(dataset, sid)
    fi = np.arange(0, meta.num_frames, frame_stride, dtype=np.int64)
    if max_frames is not None:
        fi = fi[: int(max_frames)]
    first_frame = int(fi[0]) if len(fi) else 0

    clip = active_loader.load_clip(dataset, sid, fi, with_frames=True)
    clip_dir = clips_root / dataset / sid / f"{first_frame:07d}"
    clip.save(clip_dir, frame_format=frame_format, jpeg_quality=jpeg_quality)

    # FoundationPose asset 1: cam_K.txt
    cam_k_path = clip_dir / "cam_K.txt"
    if clip.K is None:
        raise ValueError(f"Sequence {dataset}/{sid} has no camera intrinsics K.")
    _write_cam_k(cam_k_path, clip.K)

    # FoundationPose asset 2: rgb/*.png (hardlinked to frames/ when png, else written as png)
    rgb_dir = clip_dir / "rgb"
    rgb_dir.mkdir(exist_ok=True)
    if clip.frames is not None:
        for i in range(len(clip.frames)):
            dst_png = rgb_dir / f"{i:06d}.png"
            src_frame = clip_dir / "frames" / f"{i:06d}.{frame_format}"
            if frame_format == "png" and src_frame.exists():
                _link_or_copy(src_frame, dst_png)
            else:
                Image.fromarray(clip.frames[i]).save(dst_png)

    # FoundationPose asset 3: first_mask.png (binary 0/255 for object_mask_id)
    init_idx, init_px = select_init_frame(clip.seg, object_mask_id=object_mask_id, min_pixels=min_mask_pixels)
    first_mask_path = clip_dir / "first_mask.png"
    if clip.seg is None:
        raise ValueError(f"Sequence {dataset}/{sid} has no segmentation masks.")
    if init_px == 0:
        raise ValueError(
            f"Sequence {dataset}/{sid} has empty object mask for ID {object_mask_id} across all {len(fi)} frames."
        )
    bin_mask = ((clip.seg[init_idx] == object_mask_id).astype(np.uint8) * 255)
    Image.fromarray(bin_mask).save(first_mask_path)

    # FoundationPose asset 4: mesh.obj copied from raw HOI4D CAD path (for primary rigid object)
    primary_obj = clip.annotations.objects[0] if clip.annotations.objects else None
    mesh_rel = primary_obj.mesh_path if primary_obj is not None else None
    mesh_src = _resolve_hoi4d_mesh(mesh_rel)
    mesh_dst = clip_dir / "mesh.obj"
    mesh_copied = False
    if mesh_src is not None:
        shutil.copy2(mesh_src, mesh_dst)
        mesh_copied = True
    elif rigid_only:
        raise FileNotFoundError(
            f"Rigid sequence {dataset}/{sid} is missing raw CAD mesh (mesh_path={mesh_rel!r})."
        )

    rel_clip_dir = str(clip_dir.relative_to(out))
    return {
        "dataset": dataset,
        "sequence_id": sid,
        "category": entry.get("category"),
        "category_name": entry.get("category_name"),
        "rigid": bool(entry.get("rigid", False)),
        "hands": entry.get("hands", []),
        "first_frame": first_frame,
        "num_frames": int(len(fi)),
        "frame_indices": [int(x) for x in fi.tolist()],
        "fps": float(meta.fps),
        "width": int(clip.frames.shape[2]) if clip.frames is not None else int(meta.width),
        "height": int(clip.frames.shape[1]) if clip.frames is not None else int(meta.height),
        "init_frame_idx": init_idx,
        "init_mask_pixels": init_px,
        "object_mask_id": int(object_mask_id),
        "object_id": primary_obj.object_id if primary_obj is not None else "1",
        "object_label": primary_obj.label if primary_obj is not None else str(entry.get("category_name", "object")),
        "object_dimensions": (
            [float(x) for x in primary_obj.dimensions.tolist()]
            if primary_obj is not None and np.isfinite(primary_obj.dimensions).all()
            else None
        ),
        "mesh_path_rel": mesh_rel,
        "clip_dir": rel_clip_dir,
        "cam_K": str(cam_k_path.relative_to(out)),
        "mesh_obj": str(mesh_dst.relative_to(out)) if mesh_copied else None,
        "first_mask": str(first_mask_path.relative_to(out)),
        "rgb_dir": str(rgb_dir.relative_to(out)),
        "depth_dir": str((clip_dir / "depth").relative_to(out)),
        "seg_dir": str((clip_dir / "seg").relative_to(out)),
    }


def _export_one_worker(kwargs: dict[str, Any]) -> dict[str, Any]:
    return _export_one_sequence(**kwargs)


def export_split(
    *,
    splits_file: str | Path = "configs/data/month2_eval_splits.json",
    split_name: str = "hoi4d_smoke",
    out_dir: str | Path,
    rigid_only: bool = False,
    max_sequences: int | None = None,
    max_frames: int | None = None,
    frame_stride: int = 1,
    frame_format: str = "png",
    jpeg_quality: int = 92,
    object_mask_id: int = 1,
    min_mask_pixels: int = 100,
    workers: int = 1,
    loader: EgoLoader | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Export sequences from ``split_name`` and return the written manifest dictionary."""
    t0 = time.perf_counter()
    dataset, kind, seq_entries = load_eval_split(splits_file, split_name)
    if rigid_only:
        seq_entries = [e for e in seq_entries if e.get("rigid", False)]
    if max_sequences is not None:
        seq_entries = seq_entries[: int(max_sequences)]

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    clips_root = out / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    frame_stride = max(1, int(frame_stride))
    workers = max(1, int(workers))
    manifest_entries: list[dict[str, Any]] = []

    if workers > 1 and loader is None and len(seq_entries) > 1:
        tasks = [
            {
                "dataset": dataset,
                "entry": entry,
                "out": out,
                "clips_root": clips_root,
                "frame_stride": frame_stride,
                "max_frames": max_frames,
                "frame_format": frame_format,
                "jpeg_quality": jpeg_quality,
                "object_mask_id": object_mask_id,
                "min_mask_pixels": min_mask_pixels,
                "rigid_only": rigid_only,
            }
            for entry in seq_entries
        ]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            for idx, seq_record in enumerate(pool.map(_export_one_worker, tasks)):
                manifest_entries.append(seq_record)
                if log is not None:
                    log(
                        f"[{idx + 1}/{len(seq_entries)}] {dataset}/{seq_record['sequence_id']} "
                        f"({seq_record['num_frames']}f, init={seq_record['init_frame_idx']}, "
                        f"mask_px={seq_record['init_mask_pixels']}, "
                        f"mesh={'ok' if seq_record['mesh_obj'] else 'missing'})"
                    )
    else:
        if loader is None:
            loader = EgoLoader(modalities=["rgb", "depth", "seg", "mesh"])
        for idx, entry in enumerate(seq_entries):
            seq_record = _export_one_sequence(
                dataset=dataset,
                entry=entry,
                out=out,
                clips_root=clips_root,
                frame_stride=frame_stride,
                max_frames=max_frames,
                frame_format=frame_format,
                jpeg_quality=jpeg_quality,
                object_mask_id=object_mask_id,
                min_mask_pixels=min_mask_pixels,
                rigid_only=rigid_only,
                loader=loader,
            )
            manifest_entries.append(seq_record)
            if log is not None:
                log(
                    f"[{idx + 1}/{len(seq_entries)}] {dataset}/{seq_record['sequence_id']} "
                    f"({seq_record['num_frames']}f, init={seq_record['init_frame_idx']}, "
                    f"mask_px={seq_record['init_mask_pixels']}, "
                    f"mesh={'ok' if seq_record['mesh_obj'] else 'missing'})"
                )

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "split": split_name,
        "dataset": dataset,
        "kind": kind,
        "rigid_only": bool(rigid_only),
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "frame_format": frame_format,
        "object_mask_id": int(object_mask_id),
        "num_sequences": len(manifest_entries),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sequences": manifest_entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Month 2 HOI4D split for FoundationPose + egoformat-v1.1.")
    p.add_argument("--splits-file", default="configs/data/month2_eval_splits.json",
                   help="Path to month2_eval_splits.json.")
    p.add_argument("--split", default="hoi4d_smoke",
                   help="Split name (e.g. hoi4d_smoke, hoi4d_val).")
    p.add_argument("--rigid-only", action="store_true",
                   help="Only export rigid object sequences (required for FoundationPose).")
    p.add_argument("--max-sequences", type=int, default=None,
                   help="Cap number of sequences exported.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Cap number of frames per sequence.")
    p.add_argument("--frame-stride", type=int, default=1,
                   help="Frame subsampling stride (1 = native 15 fps).")
    p.add_argument("--frame-format", choices=("png", "jpg"), default="png",
                   help="Format for Clip.save frames/ (rgb/ always has PNGs; png avoids duplication via hardlinks).")
    p.add_argument("--object-mask-id", type=int, default=1,
                   help="HOI4D 2Dseg instance ID for the main rigid object (default: 1).")
    p.add_argument("--min-mask-pixels", type=int, default=100,
                   help="Minimum visible mask pixels when choosing init_frame_idx.")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel worker processes for PNG encoding (default: 4).")
    p.add_argument("--out", required=True,
                   help="Output export directory (e.g. /hdd/Robot/exports/m2_hoi4d_smoke_rigid).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = export_split(
        splits_file=args.splits_file,
        split_name=args.split,
        out_dir=args.out,
        rigid_only=args.rigid_only,
        max_sequences=args.max_sequences,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
        frame_format=args.frame_format,
        object_mask_id=args.object_mask_id,
        min_mask_pixels=args.min_mask_pixels,
        workers=args.workers,
    )
    print(f"\nExported {manifest['num_sequences']} sequences to {Path(args.out).resolve()} "
          f"in {manifest['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
