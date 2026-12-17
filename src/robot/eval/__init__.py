"""Month 2 evaluation and bottleneck-profiling suite for ``egoformat-v1.1``."""

from robot.eval.metrics import (
    ClipEvalResult,
    compute_hand_metrics,
    compute_object_metrics,
    compute_physics_metrics,
    compute_temporal_metrics,
    evaluate_clip,
    procrustes_align,
    rotation_error_deg,
)
from robot.eval.profiler import (
    compute_frame_strata,
    profile_results,
    render_markdown_report,
    write_report,
)
from robot.eval.runner import (
    EvalRunResult,
    build_extractor,
    load_eval_split,
    run_evaluation,
)

__all__ = [
    "ClipEvalResult",
    "EvalRunResult",
    "build_extractor",
    "compute_frame_strata",
    "compute_hand_metrics",
    "compute_object_metrics",
    "compute_physics_metrics",
    "compute_temporal_metrics",
    "evaluate_clip",
    "load_eval_split",
    "procrustes_align",
    "profile_results",
    "render_markdown_report",
    "rotation_error_deg",
    "run_evaluation",
    "write_report",
]
