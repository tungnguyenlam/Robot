"""Evaluation runner: executes a registered ``PoseExtractor`` over a Month 2 eval split,
caches predicted clips with ``Clip.save`` (or loads cached predictions via ``--use-cache``),
computes all metrics and bottleneck profiles, and writes ``metrics.json`` + ``report.md``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot.data.contact import DEFAULT_THRESHOLD_M
from robot.data.loader import EgoLoader
from robot.data.schema import Clip
from robot.eval.metrics import ClipEvalResult, evaluate_clip
from robot.eval.profiler import compute_frame_strata, profile_results, write_report
from robot.extractors.base import EXTRACTORS, PoseExtractor
from robot.paths import REPO_ROOT
from robot.utils.run import create_run_dir


@dataclass
class EvalRunResult:
    run_dir: Path
    metrics_path: Path
    report_path: Path
    profile: dict[str, Any]
    elapsed_s: float


def load_eval_split(splits_file: str | Path, split_name: str) -> tuple[str, str, list[dict[str, Any]]]:
    """Load one named split from ``month2_eval_splits.json`` (or ``.yaml``).

    Returns ``(dataset, kind, sequence_entries)``.
    """
    p = Path(splits_file)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    raw = json.loads(p.read_text()) if p.suffix == ".json" else yaml.safe_load(p.read_text())
    splits = raw.get("splits", raw)
    if split_name not in splits:
        raise KeyError(f"Unknown eval split {split_name!r}; available: {sorted(splits)}")
    spec = splits[split_name]
    return str(spec["dataset"]), str(spec.get("kind", "quantitative")), list(spec["sequences"])


def build_extractor(name: str, kwargs: dict[str, Any] | None = None) -> PoseExtractor:
    """Instantiate a registered ``PoseExtractor`` by name."""
    # Ensure extractor package modules are imported if any self-register on import.
    import robot.extractors  # noqa: F401
    import robot.extractors.base  # noqa: F401

    if name not in EXTRACTORS:
        raise KeyError(f"Unknown extractor {name!r}; registered: {sorted(EXTRACTORS)}")
    return EXTRACTORS[name](**(kwargs or {}))


def _prediction_clip_dir(base_dir: Path, dataset: str, sequence_id: str, first_frame: int) -> Path:
    return base_dir / dataset / sequence_id / f"{first_frame:07d}"


def run_evaluation(
    cfg: dict[str, Any],
    *,
    run_dir: str | Path | None = None,
    extractor: PoseExtractor | None = None,
    run_name: str | None = None,
    log: Any = print,
) -> EvalRunResult:
    """Run evaluation end-to-end according to ``cfg`` and write outputs into ``run_dir``."""
    t0 = time.perf_counter()
    ev = cfg.get("eval", {})
    data_cfg = cfg.get("data", {})

    splits_file = ev.get("splits_file", "configs/data/month2_eval_splits.json")
    split_name = str(ev.get("split", "hoi4d_val"))
    ext_name = extractor.name if extractor is not None else str(ev.get("extractor", "ground_truth"))
    ext_kwargs = dict(ev.get("extractor_kwargs") or {})
    frame_stride = max(1, int(ev.get("frame_stride", 1)))
    max_frames = ev.get("max_frames")
    max_sequences = ev.get("max_sequences")
    load_frames = bool(ev.get("load_frames", True))
    save_predictions = bool(ev.get("save_predictions", True))
    save_prediction_frames = bool(ev.get("save_prediction_frames", False))
    use_cache = ev.get("use_cache")
    use_mano = bool(ev.get("use_mano", True))
    mesh_points = int(ev.get("mesh_points", 1024))
    contact_threshold = float(ev.get("contact_threshold", data_cfg.get("contact_threshold", DEFAULT_THRESHOLD_M)))
    worst_k = int(ev.get("worst_k", 5))
    occ_iou = float(ev.get("occlusion_iou_threshold", 0.15))
    cam_buckets = ev.get("camera_motion_buckets")

    dataset, kind, seq_entries = load_eval_split(splits_file, split_name)
    if max_sequences is not None:
        seq_entries = seq_entries[: int(max_sequences)]

    if extractor is None and not use_cache:
        extractor = build_extractor(ext_name, ext_kwargs)

    if run_dir is None:
        name = run_name or f"eval-{ext_name}-{split_name}"
        out_dir = create_run_dir(name, cfg)
    else:
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    pred_cache_out = out_dir / "predictions"
    cache_in = Path(use_cache).resolve() if use_cache else None

    # Build loader with requested modalities. Skip RGB decode if not needed.
    need_rgb = load_frames and (cache_in is None) and (ext_name != "ground_truth")
    modalities = list(data_cfg.get("modalities", ["rgb", "mesh", "seg"]))
    if not need_rgb and "rgb" in modalities:
        modalities = [m for m in modalities if m != "rgb"]
    loader = EgoLoader(
        modalities=modalities,
        adapter_kwargs=dict(data_cfg.get("adapter_kwargs") or {}),
    )

    clip_results: list[ClipEvalResult] = []
    clip_strata: list[dict[int, dict[str, str]]] = []

    for idx, entry in enumerate(seq_entries):
        sid = entry["sequence_id"]
        meta = loader.meta(dataset, sid)
        fi = np.arange(0, meta.num_frames, frame_stride, dtype=np.int64)
        if max_frames is not None:
            fi = fi[: int(max_frames)]
        first_frame = int(fi[0]) if len(fi) else 0

        clip = loader.load_clip(dataset, sid, fi, with_frames=need_rgb)

        pred_ann = None
        if cache_in is not None:
            cdir = _prediction_clip_dir(cache_in, dataset, sid, first_frame)
            if (cdir / "meta.json").exists():
                pred_ann = Clip.load(cdir, load_frames=False).annotations
            elif extractor is None:
                raise FileNotFoundError(f"Cached prediction not found at {cdir} and no extractor instantiated.")

        if pred_ann is None:
            assert extractor is not None
            pred_ann = extractor.extract(clip)
            if save_predictions:
                save_clip = Clip(
                    meta=clip.meta,
                    frames=clip.frames if save_prediction_frames else None,
                    K=clip.K,
                    annotations=pred_ann,
                )
                save_clip.save(_prediction_clip_dir(pred_cache_out, dataset, sid, first_frame))

        res = evaluate_clip(
            pred_ann,
            clip.annotations,
            clip,
            use_mano=use_mano,
            mesh_points=mesh_points,
            contact_threshold=contact_threshold,
        )
        strata = compute_frame_strata(
            clip.annotations,
            clip,
            contact_threshold=contact_threshold,
            occlusion_iou_threshold=occ_iou,
            camera_motion_buckets=cam_buckets,
        )
        clip_results.append(res)
        clip_strata.append(strata)
        if log is not None:
            mpjpe = res.metrics.get("mpjpe_m", float("nan"))
            mpjpe_s = f"{mpjpe * 1000:.2f} mm" if np.isfinite(mpjpe) else "n/a"
            log(f"[{idx + 1}/{len(seq_entries)}] {dataset}/{sid} ({len(fi)} frames) MPJPE={mpjpe_s}")

    profile = profile_results(clip_results, clip_strata, worst_k=worst_k)
    profile["split_kind"] = kind
    profile["dataset"] = dataset
    metrics_path, report_path = write_report(
        out_dir, profile, extractor_name=ext_name, split_name=split_name,
    )
    elapsed = time.perf_counter() - t0
    return EvalRunResult(
        run_dir=out_dir,
        metrics_path=metrics_path,
        report_path=report_path,
        profile=profile,
        elapsed_s=elapsed,
    )
