#!/usr/bin/env python3
"""Evaluate a registered ``PoseExtractor`` on a Month 2 evaluation split and generate
stratified bottleneck reports under ``runs/<timestamp>-<name>/``.

Examples:
    python scripts/eval_baseline.py --extractor ground_truth --split hoi4d_smoke
    python scripts/eval_baseline.py --extractor ground_truth --split hoi4d_val --frame-stride 2
    python scripts/eval_baseline.py --use-cache runs/20261206-120000-eval-ground_truth-hoi4d_smoke/predictions --split hoi4d_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from robot.config import load_config
from robot.eval.runner import run_evaluation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Month 2 baseline evaluation and bottleneck profiling.")
    p.add_argument("--config", default="configs/experiment/month2_eval.yaml",
                   help="Path to experiment YAML config.")
    p.add_argument("--extractor", default=None,
                   help="Registered PoseExtractor name (overrides eval.extractor).")
    p.add_argument("--split", default=None,
                   help="Split name in month2_eval_splits.json (overrides eval.split).")
    p.add_argument("--use-cache", default=None,
                   help="Path to a cached predictions/ directory to skip extractor inference.")
    p.add_argument("--max-sequences", type=int, default=None,
                   help="Cap number of sequences evaluated.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Cap number of frames per sequence.")
    p.add_argument("--frame-stride", type=int, default=None,
                   help="Frame subsampling stride (1 = native rate).")
    p.add_argument("--no-frames", action="store_true",
                   help="Skip RGB video decoding (useful for annotation-only or cached runs).")
    p.add_argument("--no-save", action="store_true",
                   help="Do not save predicted clips under runs/<run>/predictions/.")
    p.add_argument("--run-name", default=None,
                   help="Optional run directory suffix.")
    p.add_argument("--run-dir", default=None,
                   help="Explicit output directory (bypasses timestamped create_run_dir).")
    p.add_argument("overrides", nargs="*",
                   help="Additional dotted config overrides, e.g. eval.worst_k=10.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    overrides = list(args.overrides)
    if args.extractor is not None:
        overrides.append(f"eval.extractor={args.extractor}")
    if args.split is not None:
        overrides.append(f"eval.split={args.split}")
    if args.use_cache is not None:
        overrides.append(f"eval.use_cache={args.use_cache}")
    if args.max_sequences is not None:
        overrides.append(f"eval.max_sequences={args.max_sequences}")
    if args.max_frames is not None:
        overrides.append(f"eval.max_frames={args.max_frames}")
    if args.frame_stride is not None:
        overrides.append(f"eval.frame_stride={args.frame_stride}")
    if args.no_frames:
        overrides.append("eval.load_frames=false")
    if args.no_save:
        overrides.append("eval.save_predictions=false")

    cfg = load_config(args.config, overrides)
    res = run_evaluation(
        cfg,
        run_dir=Path(args.run_dir) if args.run_dir else None,
        run_name=args.run_name,
    )
    ov = res.profile["overall"]
    print(f"\nRun directory: {res.run_dir}")
    print(f"Metrics JSON : {res.metrics_path}")
    print(f"Report MD    : {res.report_path}")
    print(f"Elapsed      : {res.elapsed_s:.2f}s")
    if ov.get("mpjpe_m") is not None:
        print(f"Summary      : MPJPE={ov['mpjpe_m']*1000:.2f}mm  PA-MPJPE={ov['pa_mpjpe_m']*1000:.2f}mm  "
              f"RTE={ov['rte_m']*1000:.2f}mm  Contact-F1={ov.get('contact_f1', float('nan')):.3f}")


if __name__ == "__main__":
    main()
