"""Dataset viewer: FastAPI backend over the same adapters and loader used for training.

Every overlay in the browser (hand keypoints, projected MANO joints, 3D object boxes,
camera trajectory, object meshes) is computed by ``EgoLoader`` and ``robot.data.geometry``.

GPU inference intentionally lives outside this server process: copy the generated
``uv run --project <repo> robot infer ...`` command from the UI, run it in your terminal,
then click **Reload** (``POST /api/reload``) so the viewer picks up the new run cleanly.

Run on amdserver, where the data lives:   robot viewer --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import math
import mimetypes
import threading
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from robot.data.adapters import ADAPTERS
from robot.data.contact import DEFAULT_THRESHOLD_M, hand_object_distance
from robot.data.geometry import BOX_EDGES, box_corners, estimate_up, project, transform_points
from robot.data.index import SequenceIndex, index_path
from robot.data.loader import EgoLoader, frame_indices_at
from robot.data.schema import (
    CONTACT_NA,
    CONTACT_NONE,
    CONTACT_UNSEGMENTED,
    CONTACT_UNSURE,
    HAND_PARENTS,
    HAND_SIDES,
    Clip,
)
from robot.data.video import VideoReader
from robot.extractors.infer import (
    DATASET_DEFAULT_EXTRACTOR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EXTRACTOR,
    SUPPORTED_CLI_EXTRACTORS,
)
from robot.paths import REPO_ROOT, runs_root

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
FACET_TAGS = ("participant", "split", "category_name", "human", "task", "scenario", "device")
MAX_ANN_FRAMES = 900
MAX_DEPTH_FRAMES = 30
POSE_DECIMALS = 5  # 0.01 mm; the default 3 decimals make small objects tremble in the 3D view
MANO_VERTS = 778
RUNS_ROOT: Path | None = None

_METRIC_SUMMARY_KEYS = (
    "count", "num_clips", "num_windows_total", "frames_done", "frames_total",
    "mpjpe_m", "pa_mpjpe_m", "rte_m", "w_mpjpe_m", "wa_mpjpe_m", "hand_recall",
    "hand_valid_frames", "obj_trans_err_m", "obj_rot_err_deg", "obj_add_m",
    "obj_adds_m", "obj_recall", "penetration_depth_m", "penetration_mean_m",
    "penetration_frac", "contact_dist_err_m", "contact_gap_m", "contact_precision",
    "contact_recall", "contact_f1", "vel_err_mps", "acc_err_mps2", "jitter_mps2",
)


def _runs_root() -> Path:
    return (RUNS_ROOT if RUNS_ROOT is not None else runs_root()).resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _safe_path_part(part: str, label: str = "path") -> str:
    if not part or "/" in part or "\\" in part or "\x00" in part or part in (".", ".."):
        raise HTTPException(400, f"invalid {label}: {part!r}")
    return part


def _safe_run_dir(run_id: str) -> Path:
    _safe_path_part(run_id, "run_id")
    root = _runs_root()
    p = (root / run_id).resolve()
    if not p.is_relative_to(root) or p == root:
        raise HTTPException(400, f"invalid run_id: {run_id!r}")
    if not p.is_dir():
        raise HTTPException(404, f"unknown run {run_id!r}")
    return p


def _safe_subpath(base: Path, *parts: str) -> Path:
    base_res = base.resolve()
    p = base_res
    for part in parts:
        _safe_path_part(part, "path component")
        p = p / part
    p = p.resolve()
    if not p.is_relative_to(base_res):
        raise HTTPException(400, "invalid path")
    return p


def _find_prediction_clip_dirs(seq_dir: Path) -> list[Path]:
    """Return completed clip directories (ignoring atomic hidden ``.*.tmp`` / ``.bak`` folders)."""
    if not seq_dir.is_dir():
        return []
    if (seq_dir / "meta.json").is_file() and (seq_dir / "annotations.npz").is_file():
        return [seq_dir]
    return sorted(
        d for d in seq_dir.iterdir()
        if d.is_dir()
        and not d.name.startswith(".")
        and (d / "meta.json").is_file()
        and (d / "annotations.npz").is_file()
    )


def _load_run_metrics(run_dir: Path) -> dict[str, Any] | None:
    p = run_dir / "metrics.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else None
    except Exception:
        logger.warning("Failed to parse %s", p, exc_info=True)
        return None


def _summarize_metrics(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    return {k: raw[k] for k in _METRIC_SUMMARY_KEYS if k in raw}


def _clean(x: Any, nd: int = 3) -> Any:
    """Make numpy objects JSON-safe. NaN and inf become null, and floats are rounded (poses more finely)."""
    if isinstance(x, np.ndarray):
        return _clean(x.tolist(), nd)
    if isinstance(x, (list, tuple)):
        return [_clean(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _clean(v, POSE_DECIMALS if k.startswith("T_") else nd) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(x) else round(float(x), nd)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class _KeyLocks:
    """Per-key lock map so unrelated slow loads (IMU, VISOR, prediction chunks) never block each other."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[Any, threading.Lock] = {}

    def get(self, key: Any) -> threading.Lock:
        with self._guard:
            lk = self._locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._locks[key] = lk
            return lk

    def clear(self) -> None:
        with self._guard:
            self._locks.clear()


def _scan_runs(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[str]]]]:
    """Scan ``root`` once for all valid prediction runs and build per-dataset coverage."""
    if not root.is_dir():
        return [], {}
    runs: list[dict[str, Any]] = []
    cov_sets: dict[str, dict[str, set[str]]] = {}

    for run_dir in sorted(
        (d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")),
        key=lambda p: p.name,
        reverse=True,
    ):
        pred_root = run_dir / "predictions"
        if not pred_root.is_dir():
            continue
        seqs: list[dict[str, str]] = []
        seq_windows: dict[tuple[str, str], int] = {}
        for ds_dir in sorted(d for d in pred_root.iterdir() if d.is_dir() and not d.name.startswith(".")):
            for seq_dir in sorted(d for d in ds_dir.iterdir() if d.is_dir() and not d.name.startswith(".")):
                clip_dirs = _find_prediction_clip_dirs(seq_dir)
                if clip_dirs:
                    seqs.append({"dataset": ds_dir.name, "sequence_id": seq_dir.name})
                    seq_windows[(ds_dir.name, seq_dir.name)] = len(clip_dirs)
        if not seqs:
            continue

        metrics = _load_run_metrics(run_dir)
        extractor = metrics.get("extractor") if metrics else None
        model_label = str(extractor) if extractor else run_dir.name
        for s in seqs:
            cov_sets.setdefault(s["dataset"], {}).setdefault(s["sequence_id"], set()).add(model_label)

        per_clip_map: dict[tuple[str, str], dict[str, Any]] = {}
        if metrics:
            for clip_m in metrics.get("per_clip") or []:
                ds_name = clip_m.get("dataset")
                sid = clip_m.get("sequence_id")
                sm = _summarize_metrics(clip_m.get("metrics"))
                if ds_name and sid and sm is not None:
                    per_clip_map[(str(ds_name), str(sid))] = sm

        runs.append({
            "run_id": run_dir.name,
            "extractor": extractor,
            "split": metrics.get("split") if metrics else None,
            "status": metrics.get("status") if metrics else None,
            "updated_at": metrics.get("updated_at") if metrics else None,
            "error": metrics.get("error") if metrics else None,
            "elapsed_s": metrics.get("elapsed_s") if metrics else None,
            "overall": _summarize_metrics(metrics.get("overall") if metrics else None),
            "sequences": seqs,
            "num_sequences": len(seqs),
            "_per_clip": per_clip_map,
            "_seq_windows": seq_windows,
        })

    coverage = {
        ds: {sid: sorted(models) for sid, models in sid_map.items()}
        for ds, sid_map in cov_sets.items()
    }
    return runs, coverage


def _read_window_index(clip_dir: Path) -> tuple[np.ndarray, float]:
    """Read only ``frame_indices`` from a prediction window directory without loading pose arrays."""
    ann_path = clip_dir / "annotations.npz"
    mtime = ann_path.stat().st_mtime
    with np.load(ann_path, allow_pickle=False) as z:
        fi = np.asarray(z["frame_indices"], dtype=np.int64)
    return fi, mtime


class State:
    def __init__(self) -> None:
        self.loader = EgoLoader()
        self._lock = threading.RLock()
        self._mtimes: dict[str, float] = {}
        self._runs_root_seen: Path | None = None
        self._runs_cache: list[dict[str, Any]] = []
        self._coverage_cache: dict[str, dict[str, list[str]]] = {}
        self._loaded_at: str | None = None
        self._mano: Any = None

    def ensure_dataset(self, dataset: str) -> None:
        if dataset not in ADAPTERS:
            raise HTTPException(404, f"unknown dataset {dataset!r}")

    def index(self, dataset: str) -> SequenceIndex | None:
        """Return the index, reloading automatically after ``robot index`` rewrites it."""
        self.ensure_dataset(dataset)
        p = index_path(dataset)
        if not p.exists():
            return None
        with self._lock:
            m = p.stat().st_mtime
            if self._mtimes.get(dataset) != m:
                self.loader._indexes[dataset] = SequenceIndex.load(dataset)
                self._mtimes[dataset] = m
            return self.loader._indexes[dataset]

    def meta(self, dataset: str, sid: str):
        idx = self.index(dataset)
        if idx is None or sid not in idx:
            raise HTTPException(404, f"unknown sequence {dataset}/{sid}")
        return idx[sid]

    def mano_model(self):
        with self._lock:
            if self._mano is None:
                from robot.hands.mano import ManoModel
                try:
                    self._mano = ManoModel()
                except Exception as e:
                    raise HTTPException(503, f"MANO model unavailable: {e}") from e
            return self._mano

    def runs_snapshot(self, *, force: bool = False) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[str]]]]:
        root = _runs_root()
        with self._lock:
            if force or self._runs_root_seen != root or self._loaded_at is None:
                runs, cov = _scan_runs(root)
                self._runs_root_seen = root
                self._runs_cache = runs
                self._coverage_cache = cov
                self._loaded_at = _utc_now_iso()
            return self._runs_cache, self._coverage_cache

    def coverage(self, dataset: str) -> dict[str, list[str]]:
        _, cov = self.runs_snapshot()
        return cov.get(dataset, {})

    def reset_indexes(self) -> None:
        with self._lock:
            self._mtimes.clear()
            self.loader._indexes.clear()

    @property
    def loaded_at(self) -> str | None:
        with self._lock:
            return self._loaded_at


def create_app() -> FastAPI:
    app = FastAPI(title="robot viewer")
    app.add_middleware(GZipMiddleware, minimum_size=4096)
    st = State()
    key_locks = _KeyLocks()
    cache_gen_lock = threading.Lock()
    cache_gen = 0

    def _current_gen() -> int:
        with cache_gen_lock:
            return cache_gen

    # ------------------------------------------------------------------ cached loaders
    @lru_cache(maxsize=32)
    def _raw_annotations(gen: int, dataset: str, sid: str, start: int, end: int):
        _ = gen
        return st.loader.adapter(dataset).load_annotations(st.meta(dataset, sid), np.arange(start, end))

    @lru_cache(maxsize=64)
    def _annotations(gen: int, dataset: str, sid: str, start: int, end: int) -> dict[str, Any]:
        meta = st.meta(dataset, sid)
        fi = np.arange(start, end)
        ann = _raw_annotations(gen, dataset, sid, start, end)
        K = meta.K
        hands: dict[str, Any] = {}
        for side in HAND_SIDES:
            h = ann.hands[side]
            has_box = np.isfinite(h.bbox_2d).all(1)
            if not h.valid.any() and not has_box.any():
                continue
            mano2d = project(h.joints_3d, K) if K is not None and h.valid.any() else None
            hands[side] = {
                "valid": h.valid,
                "joints_2d": h.joints_2d,
                "mano_2d": mano2d if mano2d is not None and np.isfinite(mano2d).any() else None,
                "bbox_2d": h.bbox_2d if has_box.any() else None,
            }
        objects = []
        for o in ann.objects:
            corners = np.full((len(fi), 8, 2), np.nan, np.float32)
            axes = np.full((len(fi), 4, 2), np.nan, np.float32)
            if K is not None:
                c = box_corners(o.dimensions)
                L = float(np.nanmax(o.dimensions)) * 0.6 if np.isfinite(o.dimensions).any() else 0.1
                ax = np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], np.float32)
                for t in np.flatnonzero(o.valid):
                    corners[t] = project(transform_points(o.T_cam_obj[t], c), K)
                    axes[t] = project(transform_points(o.T_cam_obj[t], ax), K)
            pose = np.where(o.valid[:, None, None], o.T_cam_obj, np.nan) if o.mesh_path else None
            objects.append({
                "object_id": o.object_id,
                "label": o.label,
                "valid": o.valid,
                "bbox_2d": o.bbox_2d,
                "corners_2d": corners,
                "axes_2d": axes,
                "dimensions": o.dimensions,
                "mesh_path": o.mesh_path,
                "T_cam_obj": pose[:, :3] if pose is not None else None,
                "depth": [float(o.T_cam_obj[t, 2, 3]) if o.valid[t] else None for t in range(len(fi))],
            })
        contact = None
        if "contact" in meta.modalities and objects:
            d = hand_object_distance(ann)
            contact = {
                "dist": {side: d[s] for s, side in enumerate(HAND_SIDES)},
                "threshold": DEFAULT_THRESHOLD_M,
            }
        T_cw = None
        if ann.T_world_cam is not None and np.isfinite(ann.T_world_cam).any():
            T_cw = np.full((len(fi), 3, 4), np.nan, np.float32)
            ok = np.isfinite(ann.T_world_cam).all(axis=(1, 2))
            T_cw[ok] = np.linalg.inv(ann.T_world_cam[ok])[:, :3]
        return _clean({
            "start": start,
            "end": end,
            "hands": hands,
            "objects": objects,
            "contact": contact,
            "T_cam_world": T_cw,
            "polygons": _polygon_chunk(dataset, sid, start, end),
            "gaze_2d": ann.gaze_2d if ann.gaze_2d is not None and np.isfinite(ann.gaze_2d).any() else None,
        })

    @lru_cache(maxsize=16)
    def _hand_mesh(gen: int, dataset: str, sid: str, start: int, end: int) -> bytes:
        ann = _raw_annotations(gen, dataset, sid, start, end)
        T = len(ann.frame_indices)
        out = np.full((len(HAND_SIDES), T, MANO_VERTS, 3), -32768, np.int16)
        for s, side in enumerate(HAND_SIDES):
            h = ann.hands[side]
            v = h.valid & np.isfinite(h.mano_pose).all(1) & np.isfinite(h.mano_trans).all(1)
            if v.any():
                verts = st.mano_model().forward(
                    side, h.mano_pose[v], np.nan_to_num(h.mano_betas[v]), h.mano_trans[v]
                )[1]
                out[s, v] = np.clip(np.round(verts * 1e4), -32767, 32767)
        return out.tobytes()

    @lru_cache(maxsize=8)
    def _scene(gen: int, dataset: str, sid: str, n: int) -> bytes:
        _ = gen
        meta = st.meta(dataset, sid)
        sc = st.loader.adapter(dataset).load_scene(meta) if "scene" in meta.modalities else None
        if sc is None or not len(sc.xyz):
            raise HTTPException(404, f"no scene cloud for {dataset}/{sid}")
        k = np.random.default_rng(0).permutation(len(sc.xyz))[:n]
        N = len(k)
        return (
            np.uint32(N).tobytes()
            + sc.xyz[k].astype("<f4").tobytes()
            + sc.label[k].astype("<i2").tobytes()
            + sc.rgb[k].astype(np.uint8).tobytes()
        )

    @lru_cache(maxsize=64)
    def _world(gen: int, dataset: str, sid: str) -> dict[str, Any]:
        """Vertical direction of the world frame, and the lowest height any object reaches along it."""
        meta = st.meta(dataset, sid)
        ad = st.loader.adapter(dataset)
        sc = ad.load_scene(meta) if "scene" in meta.modalities else None
        up, support = estimate_up(sc.xyz) if sc is not None and len(sc.xyz) else (None, 0.0)
        out: dict[str, Any] = {"up": [0.0, -1.0, 0.0], "ground": None, "source": "camera"}
        if up is not None:
            out.update(up=up, source="scene", support=support)
        ann = _raw_annotations(gen, dataset, sid, 0, min(meta.num_frames, MAX_ANN_FRAMES))
        if ann.T_world_cam is not None:
            lows = []
            for o in ann.objects:
                c = box_corners(o.dimensions)
                for t in np.flatnonzero(o.valid)[::5]:
                    T = ann.T_world_cam[t] @ o.T_cam_obj[t]
                    if np.isfinite(T).all():
                        lows.append(float((transform_points(T, c) @ np.asarray(out["up"])).min()))
            # A low percentile, so one bad annotated frame does not sink the grid.
            out["ground"] = float(np.percentile(lows, 5)) if lows else None
        return _clean(out, POSE_DECIMALS)

    @lru_cache(maxsize=24)
    def _depth_block(gen: int, dataset: str, sid: str, start: int, end: int, step: int) -> bytes:
        """Gzipped ``uint32 [frames, height, width, step]`` + ``uint16`` millimetres (0 = no reading)."""
        _ = gen
        d = st.loader.adapter(dataset).load_depth(st.meta(dataset, sid), np.arange(start, end))
        if d is None:
            raise HTTPException(404, f"no depth for {dataset}/{sid}")
        mm = np.clip(np.round(d[:, ::step, ::step] * 1000), 0, 65535).astype("<u2")
        return gzip.compress(np.array([*mm.shape, step], "<u4").tobytes() + mm.tobytes(), 1)

    @lru_cache(maxsize=256)
    def _mesh(gen: int, dataset: str, rel: str) -> dict[str, Any]:
        _ = gen
        from robot.data.mesh import load_mesh

        st.ensure_dataset(dataset)
        root = st.loader.adapter(dataset).root.resolve()
        p = (root / rel).resolve()
        if p.suffix != ".obj" or not p.is_relative_to(root) or not p.is_file():
            raise HTTPException(404, f"no mesh {rel}")
        m = load_mesh(p, dataset, rel)
        return {
            "path": rel,
            "vertices": np.round(m.vertices, 4).ravel().tolist(),
            "faces": m.faces.ravel().tolist(),
        }

    @lru_cache(maxsize=16)
    def _imu_summary(gen: int, dataset: str, sid: str, points: int) -> dict[str, Any]:
        _ = gen
        meta = st.meta(dataset, sid)
        imu_data = st.loader.adapter(dataset).load_imu(meta)
        if imu_data is None or len(imu_data.t) < 2:
            return {"t": [], "accel": [], "gyro": [], "frame": None}
        edges = np.linspace(imu_data.t[0], imu_data.t[-1], points + 1)
        b = np.clip(np.searchsorted(edges, imu_data.t, side="right") - 1, 0, points - 1)
        n = np.bincount(b, minlength=points).astype(np.float64)
        n[n == 0] = np.nan
        mean = lambda x: np.stack([np.bincount(b, x[:, k], minlength=points) / n for k in range(3)], 1)  # noqa: E731
        return _clean({
            "t": (edges[:-1] + edges[1:]) / 2,
            "accel": mean(imu_data.accel),
            "gyro": mean(np.nan_to_num(imu_data.gyro)),
            "frame": imu_data.frame,
        })

    # Per-window prediction cache: bounded memory even for 368k-frame Ego4D runs.
    @lru_cache(maxsize=32)
    def _load_window_clip(clip_dir_str: str, mtime: float) -> Clip:
        _ = mtime
        return Clip.load(Path(clip_dir_str), load_frames=False)

    def _prediction_index(run_id: str, dataset: str, sequence_id: str) -> dict[str, Any]:
        """Lightweight frame-to-window map for a run/sequence (never loads full pose arrays)."""
        run_dir = _safe_run_dir(run_id)
        pred_root = run_dir / "predictions"
        if not pred_root.is_dir():
            raise HTTPException(404, f"no predictions in run {run_id!r}")
        seq_dir = _safe_subpath(pred_root, dataset, sequence_id)
        clip_dirs = _find_prediction_clip_dirs(seq_dir)
        if not clip_dirs:
            raise HTTPException(404, f"no predictions for {dataset}/{sequence_id} in run {run_id!r}")

        windows: list[list[int]] = []
        win_entries: list[tuple[Path, float, np.ndarray]] = []
        frame_map: dict[int, tuple[int, int]] = {}
        for ci, d in enumerate(clip_dirs):
            fi, mtime = _read_window_index(d)
            if len(fi):
                windows.append([int(fi.min()), int(fi.max())])
                for li, f_idx in enumerate(fi):
                    frame_map[int(f_idx)] = (ci, li)
            win_entries.append((d, mtime, fi))

        sorted_frames = np.array(sorted(frame_map.keys()), dtype=np.int64)
        idx = st.index(dataset) if dataset in ADAPTERS else None
        meta = idx[sequence_id] if (idx is not None and sequence_id in idx) else None
        K = meta.K if (meta is not None and meta.K is not None) else None
        if K is None and win_entries:
            first_clip = _load_window_clip(str(win_entries[0][0]), win_entries[0][1])
            if first_clip.K is not None:
                K = np.asarray(first_clip.K, dtype=np.float32)
            elif first_clip.meta.K is not None:
                K = first_clip.meta.K

        return {
            "run_dir": run_dir,
            "meta": meta,
            "K": K,
            "frame_indices": sorted_frames,
            "windows": windows,
            "win_entries": win_entries,
            "frame_map": frame_map,
        }

    def _slice_prediction_arrays(
        pidx: dict[str, Any],
        target_frames: np.ndarray,
    ) -> tuple[dict[str, dict[str, np.ndarray]], list[dict[str, Any]]]:
        """Materialize hand and object arrays only for ``target_frames``."""
        T = len(target_frames)
        frame_map = pidx["frame_map"]
        win_entries = pidx["win_entries"]

        needed_ci: set[int] = set()
        for f_idx in target_frames:
            hit = frame_map.get(int(f_idx))
            if hit is not None:
                needed_ci.add(hit[0])
        loaded_clips = {
            ci: _load_window_clip(str(win_entries[ci][0]), win_entries[ci][1])
            for ci in needed_ci
        }

        hands_raw: dict[str, dict[str, np.ndarray]] = {}
        for side in HAND_SIDES:
            valid = np.zeros(T, dtype=bool)
            j2d = np.full((T, 21, 2), np.nan, dtype=np.float32)
            j3d = np.full((T, 21, 3), np.nan, dtype=np.float32)
            mpose = np.full((T, 48), np.nan, dtype=np.float32)
            mbetas = np.full((T, 10), np.nan, dtype=np.float32)
            mtrans = np.full((T, 3), np.nan, dtype=np.float32)
            for out_t, f_idx in enumerate(target_frames):
                ci, li = frame_map[int(f_idx)]
                h = loaded_clips[ci].annotations.hands.get(side)
                if h is None:
                    continue
                valid[out_t] = bool(h.valid[li])
                j2d[out_t] = h.joints_2d[li]
                j3d[out_t] = h.joints_3d[li]
                mpose[out_t] = h.mano_pose[li]
                mbetas[out_t] = h.mano_betas[li]
                mtrans[out_t] = h.mano_trans[li]
            hands_raw[side] = {
                "valid": valid,
                "joints_2d": j2d,
                "joints_3d": j3d,
                "mano_pose": mpose,
                "mano_betas": mbetas,
                "mano_trans": mtrans,
            }

        obj_map: dict[str, dict[str, Any]] = {}
        for out_t, f_idx in enumerate(target_frames):
            ci, li = frame_map[int(f_idx)]
            for o in loaded_clips[ci].annotations.objects:
                entry = obj_map.get(o.object_id)
                if entry is None:
                    entry = {
                        "object_id": o.object_id,
                        "label": o.label,
                        "valid": np.zeros(T, dtype=bool),
                        "T_cam_obj": np.full((T, 4, 4), np.nan, dtype=np.float32),
                        "bbox_2d": np.full((T, 4), np.nan, dtype=np.float32),
                        "dimensions": np.asarray(o.dimensions, dtype=np.float32),
                        "mesh_path": o.mesh_path,
                    }
                    obj_map[o.object_id] = entry
                entry["valid"][out_t] = bool(o.valid[li])
                entry["T_cam_obj"][out_t] = o.T_cam_obj[li]
                entry["bbox_2d"][out_t] = o.bbox_2d[li]

        return hands_raw, list(obj_map.values())

    def _clear_all_caches() -> None:
        nonlocal cache_gen
        with cache_gen_lock:
            cache_gen += 1
        _raw_annotations.cache_clear()
        _annotations.cache_clear()
        _hand_mesh.cache_clear()
        _scene.cache_clear()
        _world.cache_clear()
        _depth_block.cache_clear()
        _mesh.cache_clear()
        _imu_summary.cache_clear()
        _load_window_clip.cache_clear()
        key_locks.clear()

    def _polygon_masks(dataset: str, sid: str):
        meta = st.meta(dataset, sid)
        return st.loader.adapter(dataset).load_polygon_masks(meta) if "seg_sparse" in meta.modalities else None

    def _polygon_summary(dataset: str, sid: str) -> dict[str, Any] | None:
        pm = _polygon_masks(dataset, sid)
        if pm is None:
            return None
        interp = pm.frames[~pm.manual]
        runs = []
        if len(interp):
            cut = np.flatnonzero(np.diff(interp) > 1)
            runs = np.stack([interp[np.r_[0, cut + 1]], interp[np.r_[cut, len(interp) - 1]]], 1)
        return {
            "names": pm.names,
            "manual": pm.frames[pm.manual],
            "interpolated": runs,
            "contact_codes": {
                "na": CONTACT_NA,
                "none": CONTACT_NONE,
                "unsegmented": CONTACT_UNSEGMENTED,
                "unsure": CONTACT_UNSURE,
            },
        }

    def _polygon_chunk(dataset: str, sid: str, start: int, end: int) -> list | None:
        pm = _polygon_masks(dataset, sid)
        if pm is None:
            return None
        return [
            [
                f["frame"] - start,
                f["manual"],
                [[m["entity"], m["contact"], *(p.reshape(-1).tolist() for p in m["polygons"])] for m in f["masks"]],
            ]
            for f in pm.window(start, end)
        ]

    # ------------------------------------------------------------------ viewer meta & reload
    @app.get("/api/viewer/config")
    def viewer_config() -> Any:
        runs, _ = st.runs_snapshot()
        return {
            "extractors": list(SUPPORTED_CLI_EXTRACTORS),
            "default_extractor": DEFAULT_EXTRACTOR,
            "dataset_default_extractor": DATASET_DEFAULT_EXTRACTOR,
            "default_chunk_size": DEFAULT_CHUNK_SIZE,
            "max_chunk_frames": MAX_ANN_FRAMES,
            "repo_root": str(REPO_ROOT),
            "runs_root": str(_runs_root()),
            "num_runs": len(runs),
            "loaded_at": st.loaded_at,
        }

    @app.post("/api/reload")
    def reload_viewer() -> Any:
        """Invalidate all server caches and re-scan ``RUNS_ROOT`` and dataset indexes."""
        prev_runs, _ = st.runs_snapshot()
        prev_ids = {r["run_id"] for r in prev_runs}

        st.reset_indexes()
        _clear_all_caches()
        runs, cov = st.runs_snapshot(force=True)
        new_ids = sorted(r["run_id"] for r in runs if r["run_id"] not in prev_ids)

        ds_summary: dict[str, dict[str, int]] = {}
        for name in ADAPTERS:
            idx = st.index(name)
            ds_summary[name] = {
                "sequences": len(idx.metas) if idx is not None else 0,
                "with_pred": len(cov.get(name, {})),
            }

        return {
            "reloaded_at": st.loaded_at,
            "runs_count": len(runs),
            "prev_runs_count": len(prev_runs),
            "new_runs_count": len(new_ids),
            "new_run_ids": new_ids,
            "datasets": ds_summary,
        }

    # ------------------------------------------------------------------ datasets
    @app.get("/api/datasets")
    def datasets() -> Any:
        out = []
        for name, cls in ADAPTERS.items():
            ad = st.loader.adapter(name)
            idx = st.index(name)
            cov = st.coverage(name)
            info: dict[str, Any] = {
                "name": name,
                "display_name": cls.display_name,
                "description": cls.description,
                "status": ad.status(),
                "indexed": idx is not None,
            }
            if idx is not None:
                ms = idx.metas
                info.update(
                    sequences=len(ms),
                    hours=sum(m.duration_s for m in ms) / 3600,
                    frames=sum(m.num_frames for m in ms),
                    with_hand_pose=sum(m.has_hand_pose for m in ms),
                    with_object_pose=sum(m.has_object_pose for m in ms),
                    with_camera_pose=sum(m.has_camera_pose for m in ms),
                    with_actions=sum(m.has_actions for m in ms),
                    with_pred=sum(1 for m in ms if m.sequence_id in cov),
                    modalities=Counter(x for m in ms for x in m.modalities).most_common(),
                    facets={
                        t: Counter(str(m.tags[t]) for m in ms if t in m.tags).most_common(60)
                        for t in FACET_TAGS
                        if any(t in m.tags for m in ms[:50])
                    },
                )
            out.append(info)
        return _clean(out)

    @app.get("/api/sequences")
    def sequences(
        dataset: str,
        q: str | None = None,
        require: list[str] = Query(default=[]),
        tag: list[str] = Query(default=[]),
        modality: list[str] = Query(default=[]),
        has_pred: bool | None = None,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Any:
        st.ensure_dataset(dataset)
        idx = st.index(dataset)
        if idx is None:
            return {"total": 0, "items": [], "with_pred": 0}
        cov = st.coverage(dataset)
        tags = dict(t.split(":", 1) for t in tag if ":" in t)
        ms = [
            m for m in idx.filter(query=q, require=require)
            if all(str(m.tags.get(k)) == v for k, v in tags.items())
            and all(x in m.modalities for x in modality)
            and (has_pred is None or ((m.sequence_id in cov) == has_pred))
        ]
        items = []
        for m in ms[offset:offset + limit]:
            d = m.to_dict()
            models = cov.get(m.sequence_id, [])
            d["has_pred"] = bool(models)
            d["pred_models"] = models
            items.append(d)
        return _clean({
            "total": len(ms),
            "items": items,
            "with_pred": sum(1 for m in ms if m.sequence_id in cov),
        })

    @app.get("/api/sequence/{dataset}/{sid}")
    def sequence(dataset: str, sid: str) -> Any:
        meta = st.meta(dataset, sid)
        ad = st.loader.adapter(dataset)
        acts = ad.actions(meta)
        traj = None
        if meta.has_camera_pose and hasattr(ad, "camera_poses"):
            poses = ad.camera_poses(meta)
            traj = [[int(k), *v[:3, 3].tolist()] for k, v in sorted(poses.items())]
        return _clean({
            "meta": meta.to_dict(),
            "actions": [a.__dict__ for a in acts],
            "camera_trajectory": traj,
            "video_url": f"/video/{dataset}/{sid}",
            "hand_parents": HAND_PARENTS,
            "box_edges": BOX_EDGES,
            "polygons": _polygon_summary(dataset, sid),
        })

    @app.get("/api/hand_faces")
    def hand_faces() -> Any:
        m = st.mano_model()
        return {side: m.faces(side).ravel().tolist() for side in HAND_SIDES}

    @app.get("/api/sequence/{dataset}/{sid}/handmesh")
    def handmesh(dataset: str, sid: str, start: int = 0, end: int | None = None) -> Response:
        meta = st.meta(dataset, sid)
        if not meta.has_hand_pose:
            raise HTTPException(404, f"no hand pose for {dataset}/{sid}")
        s_i = max(start, 0)
        e_i = min(end if end is not None else meta.num_frames, meta.num_frames, s_i + MAX_ANN_FRAMES)
        if s_i >= e_i:
            return Response(b"", media_type="application/octet-stream")
        gen = _current_gen()
        with key_locks.get(("handmesh", gen, dataset, sid, s_i, e_i)):
            payload = _hand_mesh(gen, dataset, sid, s_i, e_i)
        return Response(payload, media_type="application/octet-stream", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/scene/{dataset}/{sid}")
    def scene(dataset: str, sid: str, n: int = 40000) -> Response:
        n_clamped = int(min(max(n, 1000), 200000))
        gen = _current_gen()
        with key_locks.get(("scene", gen, dataset, sid, n_clamped)):
            payload = _scene(gen, dataset, sid, n_clamped)
        return Response(payload, media_type="application/octet-stream", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/world/{dataset}/{sid}")
    def world(dataset: str, sid: str) -> Any:
        gen = _current_gen()
        with key_locks.get(("world", gen, dataset, sid)):
            return JSONResponse(_world(gen, dataset, sid))

    @app.get("/api/depth/{dataset}/{sid}")
    def depth(dataset: str, sid: str, start: int = 0, end: int | None = None, step: int = 3) -> Response:
        """Raw metric depth for a few frames, sampled every ``step`` pixels of the RGB grid."""
        meta = st.meta(dataset, sid)
        if "depth" not in meta.modalities:
            raise HTTPException(404, f"no depth for {dataset}/{sid}")
        s_i = min(max(start, 0), meta.num_frames - 1)
        e_i = min(max(end if end is not None else s_i + 1, s_i + 1), meta.num_frames, s_i + MAX_DEPTH_FRAMES)
        gen, step_i = _current_gen(), min(max(step, 1), 16)
        with key_locks.get(("depth", gen, dataset, sid, s_i, e_i, step_i)):
            payload = _depth_block(gen, dataset, sid, s_i, e_i, step_i)
        return Response(
            payload,
            media_type="application/octet-stream",
            headers={"Content-Encoding": "gzip", "Cache-Control": "max-age=3600"},
        )

    @app.get("/api/mesh/{dataset}")
    def mesh(dataset: str, path: str) -> Any:
        st.ensure_dataset(dataset)
        gen = _current_gen()
        with key_locks.get(("mesh", gen, dataset, path)):
            payload = _mesh(gen, dataset, path)
        return JSONResponse(payload)

    @app.get("/api/sequence/{dataset}/{sid}/annotations")
    def annotations(dataset: str, sid: str, start: int = 0, end: int | None = None) -> Any:
        meta = st.meta(dataset, sid)
        s_i = max(start, 0)
        e_i = min(end if end is not None else meta.num_frames, meta.num_frames, s_i + MAX_ANN_FRAMES)
        if s_i >= e_i:
            return JSONResponse({
                "start": s_i, "end": s_i, "hands": {}, "objects": [],
                "contact": None, "T_cam_world": None, "polygons": None, "gaze_2d": None,
            })
        gen = _current_gen()
        with key_locks.get(("ann", gen, dataset, sid, s_i, e_i)):
            payload = _annotations(gen, dataset, sid, s_i, e_i)
        return JSONResponse(payload)

    @app.get("/api/sequence/{dataset}/{sid}/clip")
    def clip(dataset: str, sid: str, start_s: float = 0.0, num: int = 8, fps: float | None = None) -> Any:
        meta = st.meta(dataset, sid)
        n = min(max(int(num), 1), 64)
        fi = frame_indices_at(meta, max(0.0, start_s), n, fps)
        c = st.loader.load_clip(dataset, sid, fi, with_frames=False)
        a = c.annotations
        arrays, sidecar = a.to_arrays()
        return _clean({
            "frame_indices": a.frame_indices,
            "timestamps": a.timestamps,
            "K": c.K,
            "arrays": {
                k: {
                    "shape": list(v.shape),
                    "dtype": str(v.dtype),
                    "finite": int(np.isfinite(v).sum()) if v.dtype.kind == "f" else None,
                }
                for k, v in arrays.items()
            },
            "objects": sidecar["objects"],
            "actions": sidecar["actions"],
            "valid": {
                **{f"hand_{s}": int(a.hands[s].valid.sum()) for s in HAND_SIDES},
                **{f"obj_{o.label}": int(o.valid.sum()) for o in a.objects},
                "camera": int(np.isfinite(a.T_world_cam).all(axis=(1, 2)).sum())
                if a.T_world_cam is not None else 0,
            },
        })

    @app.get("/api/modality/{dataset}/{sid}/{kind}/{index}")
    def modality_image(dataset: str, sid: str, kind: str, index: int, w: int = 640) -> Response:
        from PIL import Image

        from robot.data.adapters.hoi4d import voc_palette

        meta = st.meta(dataset, sid)
        if kind not in ("depth", "seg") or kind not in meta.modalities:
            raise HTTPException(404, f"{kind} not available for {dataset}/{sid}")
        ad = st.loader.adapter(dataset)
        i = np.array([min(max(index, 0), meta.num_frames - 1)])
        if kind == "depth":
            d = ad.load_depth(meta, i)[0]
            x = np.clip((d - 0.2) / 1.8, 0, 1)
            rgb = (_turbo(x) * 255).astype(np.uint8)
            alpha = np.where(d > 0, 255, 0).astype(np.uint8)
        else:
            ids = ad.load_seg(meta, i)[0]
            rgb = voc_palette()[ids]
            alpha = np.where(ids > 0, 255, 0).astype(np.uint8)
        img = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
        w_clamped = min(max(w, 64), 1920)
        img.thumbnail((w_clamped, w_clamped), Image.NEAREST)
        buf = io.BytesIO()
        # Depth is a colour picture here (numbers come from /api/depth), so lossy is fine and 11x smaller.
        # Segment colours are labels: keep them exact.
        fmt, opts = ("webp", {"quality": 80, "method": 0}) if kind == "depth" else ("png", {})
        img.save(buf, fmt, **opts)
        return Response(buf.getvalue(), media_type=f"image/{fmt}", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/sequence/{dataset}/{sid}/imu")
    def imu(dataset: str, sid: str, points: int = 1500) -> Any:
        meta = st.meta(dataset, sid)
        if "imu" not in meta.modalities:
            raise HTTPException(404, "no IMU for this sequence")
        pts = min(max(points, 50), 5000)
        gen = _current_gen()
        with key_locks.get(("imu", gen, dataset, sid, pts)):
            payload = _imu_summary(gen, dataset, sid, pts)
        return JSONResponse(payload)

    # ------------------------------------------------------------------ predictions
    @app.get("/api/runs")
    def list_runs(dataset: str | None = None, sequence_id: str | None = None) -> Any:
        runs, _ = st.runs_snapshot()
        out = []
        for r in runs:
            seqs = r["sequences"]
            if dataset is not None and sequence_id is not None:
                if (dataset, sequence_id) not in r["_seq_windows"]:
                    continue
            elif dataset is not None:
                if not any(s["dataset"] == dataset for s in seqs):
                    continue
            elif sequence_id is not None:
                if not any(s["sequence_id"] == sequence_id for s in seqs):
                    continue

            entry: dict[str, Any] = {
                "run_id": r["run_id"],
                "extractor": r["extractor"],
                "split": r["split"],
                "status": r["status"],
                "updated_at": r["updated_at"],
                "error": r["error"],
                "elapsed_s": r["elapsed_s"],
                "overall": r["overall"],
                "sequences": seqs,
                "num_sequences": r["num_sequences"],
            }
            if dataset is not None and sequence_id is not None:
                sm = r["_per_clip"].get((dataset, sequence_id))
                if sm is not None:
                    entry["sequence_metrics"] = sm
                entry["num_windows"] = r["_seq_windows"].get((dataset, sequence_id), 0)
            out.append(entry)
        return _clean(out)

    @app.get("/api/prediction/{run_id}/{dataset}/{sequence_id}")
    def prediction(
        run_id: str,
        dataset: str,
        sequence_id: str,
        start: int | None = None,
        end: int | None = None,
        summary_only: bool = False,
    ) -> Any:
        """Frame-aligned prediction overlay & summary.

        For huge runs (> ``MAX_ANN_FRAMES``), pass ``summary_only=true`` once for metadata,
        windows, and error stats, then fetch chunks via ``?start=<f>&end=<f>``.
        """
        with key_locks.get(("pidx", run_id, dataset, sequence_id)):
            pidx = _prediction_index(run_id, dataset, sequence_id)
        run_dir: Path = pidx["run_dir"]
        meta = pidx["meta"]
        K = pidx["K"]
        all_fi: np.ndarray = pidx["frame_indices"]
        total_T = len(all_fi)

        range_requested = start is not None or end is not None
        if range_requested:
            s_i = max(0, int(start or 0))
            e_i = int(end) if end is not None else s_i + MAX_ANN_FRAMES
            e_i = min(e_i, s_i + MAX_ANN_FRAMES)
            mask = (all_fi >= s_i) & (all_fi < e_i)
            fi = all_fi[mask]
        elif summary_only or total_T > MAX_ANN_FRAMES:
            fi = np.empty(0, dtype=np.int64)
        else:
            fi = all_fi

        T = len(fi)
        hands_out: dict[str, Any] = {}
        objects_out: list[dict[str, Any]] = []
        mpjpe_mm: list[float | None] = []
        rte_mm: list[float | None] = []
        gt_error: str | None = None
        has_any_mano = False
        hands_present: list[str] = []
        objects_present = False

        if T > 0:
            hands_raw, objs_raw = _slice_prediction_arrays(pidx, fi)
            for side in HAND_SIDES:
                h = hands_raw[side]
                if not h["valid"].any():
                    continue
                hands_present.append(side)
                j3d = h["joints_3d"]
                j2d_fallback = h["joints_2d"]
                if K is not None and np.isfinite(j3d).any():
                    proj = project(j3d, K)
                    j2d = np.where(np.isfinite(proj), proj, j2d_fallback)
                else:
                    j2d = j2d_fallback
                has_mano = bool(
                    (h["valid"] & np.isfinite(h["mano_pose"]).all(1) & np.isfinite(h["mano_trans"]).all(1)).any()
                )
                has_any_mano = has_any_mano or has_mano
                hands_out[side] = {
                    "valid": h["valid"],
                    "joints_2d": j2d,
                    "joints_3d": j3d,
                    "has_mano": has_mano,
                }

            for o in objs_raw:
                if not o["valid"].any():
                    continue
                objects_present = True
                corners = np.full((T, 8, 2), np.nan, dtype=np.float32)
                if K is not None and np.isfinite(o["dimensions"]).all():
                    c = box_corners(o["dimensions"])
                    for t in np.flatnonzero(o["valid"]):
                        if np.isfinite(o["T_cam_obj"][t]).all():
                            corners[t] = project(transform_points(o["T_cam_obj"][t], c), K)
                objects_out.append({
                    "object_id": o["object_id"],
                    "label": o["label"],
                    "valid": o["valid"],
                    "corners_2d": corners,
                    "bbox_2d": o["bbox_2d"],
                    "dimensions": o["dimensions"],
                    "mesh_path": o["mesh_path"],
                    "T_cam_obj": np.where(o["valid"][:, None, None], o["T_cam_obj"], np.nan)[:, :3],
                    "depth": [
                        float(o["T_cam_obj"][t, 2, 3])
                        if (o["valid"][t] and np.isfinite(o["T_cam_obj"][t, 2, 3]))
                        else None
                        for t in range(T)
                    ],
                })

            mpjpe_mm = [None] * T
            rte_mm = [None] * T
            if meta is not None and meta.has_hand_pose:
                try:
                    gt_ann = st.loader.adapter(dataset).load_annotations(meta, fi)
                    for t in range(T):
                        m_vals: list[float] = []
                        r_vals: list[float] = []
                        for side in HAND_SIDES:
                            ph = hands_raw[side]
                            gh = gt_ann.hands.get(side)
                            if gh is None or not (ph["valid"][t] and gh.valid[t]):
                                continue
                            jp = ph["joints_3d"][t]
                            jg = gh.joints_3d[t]
                            if not (np.isfinite(jp).all() and np.isfinite(jg).all()):
                                continue
                            diff = np.linalg.norm(jp.astype(np.float64) - jg.astype(np.float64), axis=-1)
                            m_vals.append(float(diff.mean() * 1000.0))
                            r_vals.append(float(diff[0] * 1000.0))
                        if m_vals:
                            mpjpe_mm[t] = float(np.mean(m_vals))
                            rte_mm[t] = float(np.mean(r_vals))
                except Exception as exc:
                    gt_error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "Failed to compute per-frame GT error for %s/%s/%s",
                        run_id, dataset, sequence_id, exc_info=True,
                    )
        elif pidx["win_entries"]:
            # Summary-only fast peek at first window for layer availability (no full-run load).
            first = _load_window_clip(str(pidx["win_entries"][0][0]), pidx["win_entries"][0][1])
            for side in HAND_SIDES:
                h = first.annotations.hands.get(side)
                if h is not None and h.valid.any():
                    hands_present.append(side)
                    if (h.valid & np.isfinite(h.mano_pose).all(1) & np.isfinite(h.mano_trans).all(1)).any():
                        has_any_mano = True
            objects_present = any(o.valid.any() for o in first.annotations.objects)

        metrics = _load_run_metrics(run_dir)
        seq_metrics = None
        if metrics:
            for clip_m in metrics.get("per_clip") or []:
                if clip_m.get("dataset") == dataset and clip_m.get("sequence_id") == sequence_id:
                    seq_metrics = _summarize_metrics(clip_m.get("metrics"))
                    break
        if seq_metrics is None and mpjpe_mm:
            valid_m = [v for v in mpjpe_mm if v is not None]
            valid_r = [v for v in rte_mm if v is not None]
            if valid_m:
                seq_metrics = {
                    "mpjpe_m": float(np.mean(valid_m)) / 1000.0,
                    "rte_m": float(np.mean(valid_r)) / 1000.0,
                    "hand_valid_frames": len(valid_m),
                }

        return _clean({
            "run_id": run_id,
            "dataset": dataset,
            "sequence_id": sequence_id,
            "extractor": metrics.get("extractor") if metrics else None,
            "split": metrics.get("split") if metrics else None,
            "status": metrics.get("status") if metrics else None,
            "updated_at": metrics.get("updated_at") if metrics else None,
            "error": metrics.get("error") if metrics else None,
            "K": K,
            "frame_indices": fi if range_requested else all_fi,
            "total_frames": total_T,
            "truncated": (not range_requested) and (summary_only or total_T > MAX_ANN_FRAMES),
            "max_chunk_frames": MAX_ANN_FRAMES,
            "windows": pidx["windows"],
            "has_hands": hands_present,
            "has_mano": has_any_mano,
            "has_objects": objects_present,
            "hands": hands_out,
            "objects": objects_out,
            "per_frame": {"mpjpe_mm": mpjpe_mm, "rte_mm": rte_mm},
            "gt_error": gt_error,
            "sequence_metrics": seq_metrics,
            "overall_metrics": _summarize_metrics(metrics.get("overall") if metrics else None),
        })

    @app.get("/api/prediction/{run_id}/{dataset}/{sequence_id}/handmesh")
    def prediction_handmesh(
        run_id: str,
        dataset: str,
        sequence_id: str,
        start: int | None = None,
        end: int | None = None,
    ) -> Response:
        """Predicted MANO vertices as little-endian int16 ``(2, T, 778, 3)`` in 0.1 mm.

        Pass ``start`` & ``end`` (clamped to ``MAX_ANN_FRAMES``) for bounded memory on long runs.
        """
        with key_locks.get(("pidx", run_id, dataset, sequence_id)):
            pidx = _prediction_index(run_id, dataset, sequence_id)
        all_fi: np.ndarray = pidx["frame_indices"]
        if start is not None or end is not None:
            s_i = max(0, int(start or 0))
            e_i = min(int(end) if end is not None else s_i + MAX_ANN_FRAMES, s_i + MAX_ANN_FRAMES)
            fi = all_fi[(all_fi >= s_i) & (all_fi < e_i)]
        else:
            if len(all_fi) > MAX_ANN_FRAMES:
                raise HTTPException(
                    400,
                    f"Run has {len(all_fi)} frames; pass ?start=&end= (max {MAX_ANN_FRAMES} frames per request)",
                )
            fi = all_fi

        if len(fi) == 0:
            raise HTTPException(404, f"no predicted frames in requested range for {run_id}/{dataset}/{sequence_id}")

        hands_raw, _ = _slice_prediction_arrays(pidx, fi)
        T = len(fi)
        out = np.full((len(HAND_SIDES), T, MANO_VERTS, 3), -32768, np.int16)
        any_mano = False
        for s, side in enumerate(HAND_SIDES):
            h = hands_raw[side]
            v = h["valid"] & np.isfinite(h["mano_pose"]).all(1) & np.isfinite(h["mano_trans"]).all(1)
            if v.any():
                any_mano = True
                verts = st.mano_model().forward(
                    side, h["mano_pose"][v], np.nan_to_num(h["mano_betas"][v]), h["mano_trans"][v]
                )[1]
                out[s, v] = np.clip(np.round(verts * 1e4), -32767, 32767)
        if not any_mano:
            raise HTTPException(404, f"no predicted MANO hand mesh for {run_id}/{dataset}/{sequence_id}")
        return Response(
            out.tobytes(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-cache"},
        )

    # ------------------------------------------------------------------ media
    @app.get("/api/frame/{dataset}/{sid}/{index}.webp")
    def frame(dataset: str, sid: str, index: int, w: int = 480) -> Response:
        from PIL import Image

        meta = st.meta(dataset, sid)
        with VideoReader(st.loader.adapter(dataset).video_path(meta)) as vr:
            img = Image.fromarray(vr.read_frame(min(max(index, 0), meta.num_frames - 1)))
        w_clamped = min(max(w, 64), 1920)
        img.thumbnail((w_clamped, w_clamped))
        buf = io.BytesIO()
        img.save(buf, "WEBP", quality=80, method=2)
        return Response(buf.getvalue(), media_type="image/webp", headers={"Cache-Control": "max-age=86400"})

    @app.api_route("/video/{dataset}/{sid}", methods=["GET", "HEAD"])
    def video(dataset: str, sid: str, request: Request) -> Response:
        meta = st.meta(dataset, sid)
        path = st.loader.adapter(dataset).video_path(meta)
        if not path.exists():
            raise HTTPException(404, "video missing")
        return _range_response(path, request.headers.get("range"), head_only=(request.method == "HEAD"))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def root() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


def _turbo(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)[..., None]
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip(np.concatenate([r, g, b], -1), 0, 1)


def _range_response(
    path: Path,
    range_header: str | None,
    chunk: int = 1 << 20,
    *,
    head_only: bool = False,
) -> Response:
    size = path.stat().st_size
    ctype = mimetypes.guess_type(path.name)[0] or "video/mp4"
    start, end = 0, size - 1
    status = 200
    if range_header and range_header.startswith("bytes="):
        s, _, e = range_header[6:].split(",")[0].strip().partition("-")
        try:
            if s:
                start = int(s)
                end = int(e) if e else size - 1
            elif e:
                start = max(size - int(e), 0)
            else:
                raise ValueError("empty byte range")
        except ValueError:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        end = min(end, size - 1)
        if start < 0 or start > end:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        status = 206

    headers = {"Accept-Ranges": "bytes", "Content-Length": str(end - start + 1)}
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    if head_only:
        return Response(status_code=status, media_type=ctype, headers=headers)

    def body():
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                data = f.read(min(chunk, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(body(), status_code=status, media_type=ctype, headers=headers)
