"""Standalone chunked single-sequence inference for the dataset viewer workflow.

Run from the terminal (never inside the web server process) so long egocentric videos
(EPIC-KITCHENS, Ego4D) decode and run in bounded-RAM windows, writing standard
``runs/<timestamp>-infer-.../predictions/<dataset>/<sequence>/<start:07d>/`` clips
and updating ``metrics.json`` after every window. Click **Reload** in the viewer to
discover finished (or in-progress) runs.

Note on chunked diffusion: ``StableHand`` runs each window independently, so slight
motion seams can occur at chunk boundaries. Increase ``--chunk-size`` or run a single
window around the frames of interest when seamless temporal continuity matters.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from robot.data.adapters import get_adapter
from robot.data.geometry import default_intrinsics
from robot.data.index import SequenceIndex
from robot.data.schema import Clip
from robot.data.video import VideoReader
from robot.utils.run import create_run_dir

SUPPORTED_CLI_EXTRACTORS = ("wilor", "wilor_stablehand", "wilor_stablehand_wrist", "stablehand")
DEFAULT_EXTRACTOR = "wilor_stablehand"
# Where a different model measured better than DEFAULT_EXTRACTOR.
DATASET_DEFAULT_EXTRACTOR = {"hoi4d": "wilor_stablehand_wrist"}
DEFAULT_CHUNK_SIZE = 128


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class InferPlan:
    dataset: str
    sequence_id: str
    extractor: str
    start_frame: int
    end_frame: int  # exclusive
    stride: int
    chunk_size: int
    camera_mode: str
    device: str
    n_steps: int
    t_start_mode: str
    windows: tuple[tuple[int, ...], ...]

    @property
    def num_frames(self) -> int:
        return sum(len(w) for w in self.windows)


def plan_windows(
    total_frames: int,
    *,
    start: int = 0,
    max_frames: int | None = None,
    stride: int = 1,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[int, int, tuple[tuple[int, ...], ...]]:
    """Compute bounded-RAM frame windows ``[start, end)`` sampled at ``stride``."""
    if total_frames <= 0:
        raise ValueError(f"Sequence has no frames (total_frames={total_frames})")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if chunk_size < 0:
        raise ValueError(f"chunk_size must be >= 0, got {chunk_size}")
    start_i = int(start)
    if start_i < 0 or start_i >= total_frames:
        raise ValueError(f"start must be in [0, {total_frames - 1}], got {start_i}")
    end = total_frames
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        end = min(total_frames, start_i + int(max_frames))
    all_idx = np.arange(start_i, end, int(stride), dtype=np.int64)
    if len(all_idx) == 0:
        raise ValueError(f"No frames selected for range [{start_i}, {end}) stride={stride}")
    if chunk_size == 0 or len(all_idx) <= chunk_size:
        return start_i, end, (tuple(int(x) for x in all_idx),)
    windows = tuple(
        tuple(int(x) for x in all_idx[i : i + chunk_size])
        for i in range(0, len(all_idx), chunk_size)
    )
    return start_i, end, windows


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s)[:32].strip("-") or "seq"


def _build_extractor(
    name: str,
    *,
    camera_mode: str,
    device: str,
    n_steps: int,
    t_start_mode: str,
    anchor_wrist: bool = False,
    off_axis: bool = False,
) -> tuple[Any, list[Any]]:
    """Instantiate the requested extractor and return ``(extractor, closeables)``."""
    from robot.extractors.stablehand import StableHandExtractor
    from robot.extractors.wilor import WiLoRExtractor

    if name == "wilor":
        ext = WiLoRExtractor(device=device, off_axis=off_axis)
        return ext, [ext]
    if name in ("wilor_stablehand", "wilor_stablehand_wrist"):
        wilor_ext = WiLoRExtractor(device=device, off_axis=off_axis)
        sh_ext = StableHandExtractor(
            proposal_mode="extractor",
            proposal_extractor=wilor_ext,
            hand_source="proposal" if name == "wilor_stablehand_wrist" else "stablehand",
            anchor_to_proposal=anchor_wrist,
            camera_mode=camera_mode,
            n_steps=n_steps,
            t_start_mode=t_start_mode,
            device=device,
        )
        return sh_ext, [wilor_ext]
    if name == "stablehand":
        sh_ext = StableHandExtractor(
            proposal_mode="annotations",
            camera_mode=camera_mode,
            n_steps=n_steps,
            t_start_mode=t_start_mode,
            device=device,
        )
        return sh_ext, []
    raise ValueError(f"Unsupported extractor {name!r}; expected one of {SUPPORTED_CLI_EXTRACTORS}")


def _write_metrics_atomic(run_dir: Path, payload: dict[str, Any]) -> None:
    tmp = run_dir / "metrics.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(run_dir / "metrics.json")


def _replace_dir_atomic(tmp_dir: Path, dst_dir: Path) -> None:
    """Replace ``dst_dir`` with ``tmp_dir`` while keeping a rollback backup until swap completes."""
    backup: Path | None = None
    if dst_dir.exists():
        backup = dst_dir.with_name(f".{dst_dir.name}.bak-{uuid.uuid4().hex[:6]}")
        dst_dir.rename(backup)
    try:
        tmp_dir.rename(dst_dir)
    except Exception:
        if backup is not None and backup.exists() and not dst_dir.exists():
            backup.rename(dst_dir)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def run_sequence_inference(
    *,
    dataset: str,
    sequence_id: str,
    extractor: str | None = None,
    start: int = 0,
    max_frames: int | None = None,
    stride: int = 1,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    camera_mode: str = "auto",
    device: str = "cuda:0",
    n_steps: int = 20,
    t_start_mode: str = "min_all",
    anchor_wrist: bool = False,
    off_axis: bool | None = None,
    run_dir: Path | None = None,
    run_name: str | None = None,
    extractor_instance: Any | None = None,
) -> Path:
    """Run chunked pose inference on one indexed sequence and save viewer-ready clips."""
    if extractor is None:
        extractor = DATASET_DEFAULT_EXTRACTOR.get(dataset, DEFAULT_EXTRACTOR)
    if anchor_wrist and extractor not in ("wilor_stablehand", "wilor_stablehand_wrist"):
        raise ValueError(f"anchor_wrist needs WiLoR and StableHand together, not {extractor!r}")
    if off_axis is None:  # it helps WiLoR alone; docs/WILOR_OFF_AXIS.md
        off_axis = extractor == "wilor"
    if off_axis and "wilor" not in extractor:
        raise ValueError(f"off_axis corrects WiLoR's hands; {extractor!r} does not use WiLoR")
    # Corrected hands do not fit StableHand's wrist path until it is anchored to them.
    anchor_wrist = anchor_wrist or (off_axis and extractor == "wilor_stablehand_wrist")
    idx = SequenceIndex.load(dataset)
    if sequence_id not in idx:
        raise KeyError(f"Unknown sequence {dataset}/{sequence_id}")
    meta = idx[sequence_id]
    adapter = get_adapter(dataset)
    vpath = adapter.video_path(meta)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file missing: {vpath}")

    resolved_cam = ("oracle" if meta.has_camera_pose else "identity") if camera_mode == "auto" else camera_mode
    start_f, end_f, windows = plan_windows(
        int(meta.num_frames),
        start=start,
        max_frames=max_frames,
        stride=stride,
        chunk_size=chunk_size,
    )
    total_selected = sum(len(w) for w in windows)
    K = np.asarray(meta.K, dtype=np.float32) if meta.K is not None else default_intrinsics(meta.width, meta.height)

    cfg_snapshot = {
        "dataset": dataset,
        "sequence_id": sequence_id,
        "extractor": extractor,
        "start": start_f,
        "end": end_f,
        "max_frames": max_frames,
        "stride": stride,
        "chunk_size": chunk_size,
        "camera_mode": resolved_cam,
        "device": device,
        "n_steps": n_steps,
        "t_start_mode": t_start_mode,
        "anchor_wrist": anchor_wrist,
        "off_axis": off_axis,
        "num_windows": len(windows),
        "num_frames": total_selected,
    }
    if run_dir is None:
        short = uuid.uuid4().hex[:4]
        name = run_name or f"infer-{extractor.replace('_', '-')}-{dataset}-{_slug(sequence_id)}-{short}"
        out_run = create_run_dir(name, cfg_snapshot)
    else:
        out_run = Path(run_dir)
        out_run.mkdir(parents=True, exist_ok=True)
        (out_run / "config.json").write_text(json.dumps(cfg_snapshot, indent=2))

    split_desc = (
        f"cli ({start_f}..{end_f - 1}/{meta.num_frames}"
        + (f", stride={stride}" if stride > 1 else "")
        + f", cam={resolved_cam})"
    )
    print(
        f"Run dir : {out_run}\n"
        f"Sequence: {dataset}/{sequence_id} ({total_selected} frames in {len(windows)} "
        f"window{'s' if len(windows) != 1 else ''}, range {start_f}..{end_f - 1}, stride={stride})\n"
        f"Model   : {extractor} (device={device}, cam={resolved_cam}, n_steps={n_steps})",
        flush=True,
    )
    if extractor != "wilor" and len(windows) > 1:
        print(
            "Note    : StableHand runs each chunk independently; slight seams may occur at window boundaries.",
            flush=True,
        )

    t0 = time.time()
    closeables: list[Any] = []
    done_frames = 0
    done_windows = 0

    def write_status(status: str, *, error: str | None = None) -> None:
        payload: dict[str, Any] = {
            "extractor": extractor,
            "split": split_desc,
            "status": status,
            "updated_at": _utc_now_iso(),
            "elapsed_s": round(time.time() - t0, 2),
            "overall": {
                "num_clips": done_windows,
                "num_windows_total": len(windows),
                "frames_done": done_frames,
                "frames_total": total_selected,
            },
            "per_clip": [],
        }
        if error is not None:
            payload["error"] = error
        _write_metrics_atomic(out_run, payload)

    write_status("running")
    try:
        if extractor_instance is not None:
            ext = extractor_instance
        else:
            ext, closeables = _build_extractor(
                extractor,
                camera_mode=resolved_cam,
                device=device,
                n_steps=n_steps,
                t_start_mode=t_start_mode,
                anchor_wrist=anchor_wrist,
                off_axis=off_axis,
            )

        with VideoReader(vpath) as vr:
            for wi, win in enumerate(windows, start=1):
                tw = time.time()
                fi = np.asarray(win, dtype=np.int64)
                frames = vr.read(fi)
                ann_gt = adapter.load_annotations(meta, fi)
                clip = Clip(meta=meta, frames=frames, K=K, annotations=ann_gt)
                ann_pred = ext.extract(clip)

                win_dir = out_run / "predictions" / dataset / sequence_id / f"{int(fi[0]):07d}"
                tmp_dir = win_dir.with_name(f".{win_dir.name}.tmp-{uuid.uuid4().hex[:6]}")
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                Clip(meta=meta, frames=None, K=K, annotations=ann_pred).save(tmp_dir)
                _replace_dir_atomic(tmp_dir, win_dir)

                done_windows = wi
                done_frames += len(fi)
                write_status("running" if wi < len(windows) else "done")
                print(
                    f"  [{wi}/{len(windows)}] frames {int(fi[0])}..{int(fi[-1])} "
                    f"({len(fi)}f) saved in {time.time() - tw:.1f}s "
                    f"[{done_frames}/{total_selected}]",
                    flush=True,
                )
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        try:
            write_status(status, error=f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        raise
    finally:
        for obj in closeables:
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s -> {out_run}\nClick Reload in the dataset viewer to load this run.", flush=True)
    return out_run
