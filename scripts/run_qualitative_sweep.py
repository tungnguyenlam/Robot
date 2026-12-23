#!/usr/bin/env python3
"""Month 2 in-the-wild qualitative baseline sweep: WiLoR vs WiLoR -> StableHand
on ``epic_qual`` (8 EPIC-KITCHENS VISOR sequences) and ``ego4d_qual`` (8 Ego4D FHO sequences).

For each split, this script:
1. Selects a 64-frame active manipulation window per sequence centered on:
   - EPIC-KITCHENS: VISOR manual contact frames (stride=2 -> ~25-30 fps, matching StableHand).
   - Ego4D: FHO contact/PNR keyframes with GT hand boxes (stride=1 -> 30 fps).
2. Runs ``WiLoRExtractor`` and ``StableHandExtractor(checkpoint="arctic", camera_mode="identity",
   proposal_mode="extractor", proposal_extractor=...)`` on each window using identical
   ``default_intrinsics(W, H)`` so 2D projections are directly comparable.
3. Saves predicted ``Clip``s under:
   - ``runs/<timestamp>-wilor-epic-qual/predictions/``
   - ``runs/<timestamp>-wilor-stablehand-epic-qual/predictions/``
   - ``runs/<timestamp>-wilor-ego4d-qual/predictions/``
   - ``runs/<timestamp>-wilor-stablehand-ego4d-qual/predictions/``
   - ``runs/<timestamp>-wilor-stablehand-wrist-{epic,ego4d}-qual/predictions/`` (WiLoR's hand on
     StableHand's wrist, from the same StableHand output)
   so the web viewer automatically discovers and overlays all runs.
4. Computes in-the-wild proxy diagnostics (temporal jitter, detection rate, Ego4D FHO 2D box
   alignment, EPIC VISOR hand-mask alignment) and writes ``metrics.json`` + ``report.md`` per run.
5. Renders 2x2 dark-theme visual comparison PNGs:
   - ``runs/<timestamp>-wilor-stablehand-epic-qual/epic_qual_comparison.png``
   - ``runs/<timestamp>-wilor-stablehand-ego4d-qual/ego4d_qual_comparison.png``
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from robot.data.geometry import default_intrinsics
from robot.data.loader import EgoLoader
from robot.data.schema import (
    Annotations,
    Clip,
    HAND_PARENTS,
    HAND_SIDES,
    PolygonMasks,
)
from robot.eval.metrics import compute_temporal_metrics
from robot.eval.runner import load_eval_split
from robot.extractors.base import PoseExtractor
from robot.extractors.stablehand import StableHandExtractor, anchor_to_wrists, keep_proposal_hands
from robot.extractors.wilor import WiLoRExtractor
from robot.utils.run import create_run_dir

# --------------------------------------------------------------------------- helpers


class _CachedProposalExtractor(PoseExtractor):
    """Lightweight in-memory wrapper passing already-computed WiLoR proposals to StableHand."""

    name = "wilor_cached_mem"
    needs_intrinsics = False

    def __init__(self) -> None:
        self._ann: Annotations | None = None
        self.last_conf_by_side: dict[str, np.ndarray] | None = None
        self.last_visual_by_side: dict[str, np.ndarray] | None = None
        self.last_upstream_wrist_by_side: dict[str, np.ndarray] | None = None
        self.last_uncorrected_hands: dict[str, Any] | None = None

    def set_cached(self, ann: Annotations, source: WiLoRExtractor) -> None:
        """Cache ``ann`` with every side output StableHand reads from ``source``."""
        self._ann = ann
        self.last_conf_by_side = source.last_conf_by_side
        self.last_visual_by_side = source.last_visual_by_side
        self.last_upstream_wrist_by_side = source.last_upstream_wrist_by_side
        self.last_uncorrected_hands = source.last_uncorrected_hands

    def extract(self, clip: Clip) -> Annotations:
        assert self._ann is not None, "Cached WiLoR proposals must be set before StableHand.extract()"
        return self._ann


def _wrist_mode(sh_ann: Annotations, wilor_ann: Annotations, K: np.ndarray, *, anchor: bool) -> Annotations:
    """``wilor_stablehand_wrist`` from results already computed."""
    out = copy.deepcopy(sh_ann)
    if anchor:
        out = anchor_to_wrists(out, {s: h.joints_3d[:, 0] for s, h in wilor_ann.hands.items()}, K)
    return keep_proposal_hands(out, wilor_ann.hands, K)


def _safe_mean(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _prediction_clip_dir(base_dir: Path, dataset: str, sequence_id: str, first_frame: int) -> Path:
    return base_dir / dataset / sequence_id / f"{first_frame:07d}"


def _fmt_pct(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val * 100.0:.1f}%"


def _fmt_float(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:.{decimals}f}{suffix}"


# --------------------------------------------------------------------------- window selection


def select_epic_window(
    pm: PolygonMasks,
    num_frames: int,
    window_len: int = 64,
    stride: int = 2,
) -> tuple[np.ndarray, int]:
    """Select a ``window_len``-frame window at ``stride`` centered on VISOR manual contact frames."""
    span = window_len * stride
    hand_ids = {i for i, n in enumerate(pm.names) if n in ("left hand", "right hand")}
    candidates: list[tuple[int, int]] = []
    for j in np.flatnonzero(pm.manual):
        ms = range(int(pm.frame_start[j]), int(pm.frame_start[j + 1]))
        has_contact = any(int(pm.contact[m]) >= 0 for m in ms)
        n_hands = sum(1 for m in ms if int(pm.entity[m]) in hand_ids)
        if has_contact and n_hands >= 1:
            candidates.append((int(pm.frames[j]), n_hands))
    if not candidates:
        # Fallback to any manual frame with a hand
        for j in np.flatnonzero(pm.manual):
            ms = range(int(pm.frame_start[j]), int(pm.frame_start[j + 1]))
            n_hands = sum(1 for m in ms if int(pm.entity[m]) in hand_ids)
            if n_hands >= 1:
                candidates.append((int(pm.frames[j]), n_hands))
    if not candidates:
        start = max(0, (num_frames - span) // 2)
        fi = np.arange(start, min(num_frames, start + span), stride, dtype=np.int64)[:window_len]
        return fi, int(fi[len(fi) // 2])

    manual_set = set(int(f) for f in pm.frames[pm.manual])
    all_set = set(int(f) for f in pm.frames)
    best: tuple[tuple[int, int, int], np.ndarray, int] | None = None
    half = span // 2
    for c, nh in candidates:
        start = max(0, min(c - half, num_frames - span))
        if (c - start) % stride != 0:
            start = max(0, start - ((c - start) % stride))
        fi = np.arange(start, min(num_frames, start + span), stride, dtype=np.int64)[:window_len]
        if len(fi) < window_len:
            continue
        fi_set = set(fi.tolist())
        n_man = sum(1 for f in fi_set if f in manual_set)
        n_all = sum(1 for f in fi_set if f in all_set)
        score = (n_man, nh, n_all)
        if best is None or score > best[0]:
            best = (score, fi, c)

    assert best is not None
    return best[1], best[2]


def select_ego4d_window(
    fho_actions: list[dict[str, Any]],
    num_frames: int,
    window_len: int = 64,
    stride: int = 1,
) -> tuple[np.ndarray, int, set[int]]:
    """Select a ``window_len``-frame window centered on FHO contact/PNR boxed keyframes."""
    span = window_len * stride
    hand_frames: dict[int, set[str]] = {}
    cp_frames: set[int] = set()
    for a in fho_actions:
        cf = a.get("critical_frames") or {}
        for k in ("contact_frame", "pnr_frame"):
            if cf.get(k) is not None:
                cp_frames.add(int(cf[k]))
        for b in a.get("boxes", []):
            if b.get("type") in ("left_hand", "right_hand"):
                hand_frames.setdefault(int(b["frame"]), set()).add(b["type"])

    cand = sorted(hand_frames.keys())
    if not cand:
        start = max(0, (num_frames - span) // 2)
        fi = np.arange(start, min(num_frames, start + span), stride, dtype=np.int64)[:window_len]
        return fi, int(fi[len(fi) // 2]), cp_frames

    best: tuple[tuple[int, int, int], np.ndarray, int] | None = None
    half = span // 2
    for c in cand:
        start = max(0, min(c - half, num_frames - span))
        fi = np.arange(start, min(num_frames, start + span), stride, dtype=np.int64)[:window_len]
        if len(fi) < window_len:
            continue
        fi_set = set(fi.tolist())
        in_win = [f for f in cand if f in fi_set]
        n_cp = sum(1 for f in in_win if f in cp_frames)
        n_bi = sum(1 for f in in_win if len(hand_frames[f]) == 2)
        score = (len(in_win), n_cp, n_bi)
        if best is None or score > best[0]:
            best = (score, fi, c)

    assert best is not None
    return best[1], best[2], cp_frames


# --------------------------------------------------------------------------- proxy metrics


def compute_detection_and_jitter(pred: Annotations, gt: Annotations) -> dict[str, float]:
    """Compute detection rates and temporal jitter (m/s^2) on predicted 3D joints."""
    T = pred.num_frames
    valid_by_side: dict[str, np.ndarray] = {}
    for side in HAND_SIDES:
        h = pred.hands.get(side)
        if h is None:
            valid_by_side[side] = np.zeros(T, dtype=bool)
        else:
            valid_by_side[side] = h.valid[:T] & np.isfinite(h.joints_3d[:T]).all(axis=(1, 2))

    any_hand = valid_by_side["left"] | valid_by_side["right"]
    both_hands = valid_by_side["left"] & valid_by_side["right"]
    slot_rate = float((valid_by_side["left"].sum() + valid_by_side["right"].sum()) / max(1, 2 * T))

    temp_s, _ = compute_temporal_metrics(pred, gt)
    return {
        "detected_frame_rate": float(any_hand.mean()) if T > 0 else float("nan"),
        "detected_hand_slot_rate": slot_rate,
        "detected_left_rate": float(valid_by_side["left"].mean()) if T > 0 else float("nan"),
        "detected_right_rate": float(valid_by_side["right"].mean()) if T > 0 else float("nan"),
        "detected_bimanual_rate": float(both_hands.mean()) if T > 0 else float("nan"),
        "jitter_mps2": float(temp_s["jitter_mps2"]),
    }


def _rasterize_polys(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for p in polys:
        if len(p) >= 3:
            pts = np.asarray(p, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 1)
    return mask


def compute_epic_visor_metrics(
    pred: Annotations,
    pm: PolygonMasks,
    height: int,
    width: int,
) -> tuple[dict[str, float], dict[int, dict[str, Any]]]:
    """Compute VISOR hand-mask recall and fraction of projected 2D joints inside GT hand mask."""
    fi = pred.frame_indices
    pos = {int(f): t for t, f in enumerate(fi)}
    name_to_side = {"left hand": "left", "right hand": "right"}
    entity_to_side = {i: name_to_side[n] for i, n in enumerate(pm.names) if n in name_to_side}

    win_entries = pm.window(int(fi.min()), int(fi.max()) + 1)

    all_gt = 0
    all_rec = 0
    all_in_mask: list[float] = []
    man_gt = 0
    man_rec = 0
    man_in_mask: list[float] = []
    per_t: dict[int, dict[str, Any]] = {}

    for entry in win_entries:
        f_src = int(entry["frame"])
        t = pos.get(f_src)
        if t is None:
            continue
        is_manual = bool(entry["manual"])
        frame_info: dict[str, Any] = {
            "source_frame": f_src,
            "manual": is_manual,
            "sides": {},
            "masks": entry["masks"],
        }

        for m in entry["masks"]:
            side = entity_to_side.get(int(m["entity"]))
            if side is None:
                continue
            polys = m["polygons"]
            if not polys:
                continue
            all_gt += 1
            if is_manual:
                man_gt += 1

            ph = pred.hands.get(side)
            ok = (
                ph is not None
                and bool(ph.valid[t])
                and bool(np.isfinite(ph.joints_2d[t]).all())
            )
            if not ok:
                frame_info["sides"][side] = {"recalled": False, "in_mask": float("nan")}
                continue

            all_rec += 1
            if is_manual:
                man_rec += 1

            mask = _rasterize_polys(polys, height, width)
            j2d = ph.joints_2d[t]
            u = np.round(j2d[:, 0]).astype(np.int32)
            v = np.round(j2d[:, 1]).astype(np.int32)
            in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            hits = np.zeros(len(u), dtype=bool)
            hits[in_bounds] = mask[v[in_bounds], u[in_bounds]] > 0
            frac = float(hits.mean())
            all_in_mask.append(frac)
            if is_manual:
                man_in_mask.append(frac)
            frame_info["sides"][side] = {"recalled": True, "in_mask": frac}

        if frame_info["sides"]:
            per_t[t] = frame_info

    metrics = {
        "visor_gt_hand_masks": float(all_gt),
        "visor_hand_recall": float(all_rec / all_gt) if all_gt > 0 else float("nan"),
        "visor_joints_in_mask": _safe_mean(all_in_mask),
        "visor_manual_gt_hand_masks": float(man_gt),
        "visor_manual_hand_recall": float(man_rec / man_gt) if man_gt > 0 else float("nan"),
        "visor_manual_joints_in_mask": _safe_mean(man_in_mask),
    }
    return metrics, per_t


def compute_ego4d_fho_metrics(
    pred: Annotations,
    gt: Annotations,
) -> tuple[dict[str, float], dict[int, dict[str, Any]]]:
    """Compute Ego4D FHO 2D hand-box recall, joints-in-box fraction, and center distance."""
    T = min(pred.num_frames, gt.num_frames)
    gt_boxes = 0
    recalled = 0
    in_box_fracs: list[float] = []
    center_px: list[float] = []
    center_norm: list[float] = []
    per_t: dict[int, dict[str, Any]] = {}

    for t in range(T):
        frame_sides: dict[str, dict[str, Any]] = {}
        for side in HAND_SIDES:
            gh = gt.hands.get(side)
            if gh is None or gh.bbox_2d is None or not np.isfinite(gh.bbox_2d[t]).all():
                continue
            x1, y1, x2, y2 = [float(v) for v in gh.bbox_2d[t]]
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            diag = float(math.hypot(bw, bh))
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gt_boxes += 1

            ph = pred.hands.get(side)
            ok = (
                ph is not None
                and bool(ph.valid[t])
                and bool(np.isfinite(ph.joints_2d[t]).all())
            )
            if not ok:
                frame_sides[side] = {
                    "recalled": False,
                    "in_box": float("nan"),
                    "center_px": float("nan"),
                    "center_norm": float("nan"),
                    "bbox": [x1, y1, x2, y2],
                }
                continue

            recalled += 1
            j2d = ph.joints_2d[t]
            inside = (
                (j2d[:, 0] >= x1)
                & (j2d[:, 0] <= x2)
                & (j2d[:, 1] >= y1)
                & (j2d[:, 1] <= y2)
            )
            frac = float(inside.mean())
            pcx, pcy = float(j2d[:, 0].mean()), float(j2d[:, 1].mean())
            dist_px = float(math.hypot(pcx - cx, pcy - cy))
            dist_n = float(dist_px / diag)

            in_box_fracs.append(frac)
            center_px.append(dist_px)
            center_norm.append(dist_n)
            frame_sides[side] = {
                "recalled": True,
                "in_box": frac,
                "center_px": dist_px,
                "center_norm": dist_n,
                "bbox": [x1, y1, x2, y2],
            }

        if frame_sides:
            per_t[t] = {"source_frame": int(gt.frame_indices[t]), "sides": frame_sides}

    metrics = {
        "fho_gt_hand_boxes": float(gt_boxes),
        "fho_hand_recall": float(recalled / gt_boxes) if gt_boxes > 0 else float("nan"),
        "fho_joints_in_box": _safe_mean(in_box_fracs),
        "fho_center_dist_px": _safe_mean(center_px),
        "fho_center_dist_norm": _safe_mean(center_norm),
    }
    return metrics, per_t


# --------------------------------------------------------------------------- report writing


def write_qual_run_outputs(
    run_dir: Path,
    *,
    extractor_name: str,
    split_name: str,
    dataset: str,
    per_clip: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Aggregate per-clip metrics and write ``metrics.json`` and ``report.md``."""
    # Compute overall averages across clips (unweighted mean of finite clip metrics + summed counts)
    all_keys = sorted({k for c in per_clip for k in c["metrics"].keys()})
    count_keys = {"visor_gt_hand_masks", "visor_manual_gt_hand_masks", "fho_gt_hand_boxes"}
    overall: dict[str, float] = {}
    for k in all_keys:
        vals = [c["metrics"][k] for c in per_clip if k in c["metrics"] and np.isfinite(c["metrics"][k])]
        if k in count_keys:
            overall[k] = float(sum(vals))
        else:
            overall[k] = float(np.mean(vals)) if vals else float("nan")

    # Also compute micro-averaged recalls when counts exist
    if dataset == "epic_kitchens":
        gt_all = sum(c["metrics"].get("visor_gt_hand_masks", 0.0) for c in per_clip)
        rec_all = sum(
            c["metrics"].get("visor_gt_hand_masks", 0.0) * c["metrics"].get("visor_hand_recall", 0.0)
            for c in per_clip
            if np.isfinite(c["metrics"].get("visor_hand_recall", float("nan")))
        )
        if gt_all > 0:
            overall["visor_hand_recall_micro"] = float(rec_all / gt_all)
        gt_man = sum(c["metrics"].get("visor_manual_gt_hand_masks", 0.0) for c in per_clip)
        rec_man = sum(
            c["metrics"].get("visor_manual_gt_hand_masks", 0.0) * c["metrics"].get("visor_manual_hand_recall", 0.0)
            for c in per_clip
            if np.isfinite(c["metrics"].get("visor_manual_hand_recall", float("nan")))
        )
        if gt_man > 0:
            overall["visor_manual_hand_recall_micro"] = float(rec_man / gt_man)
    elif dataset == "ego4d":
        gt_all = sum(c["metrics"].get("fho_gt_hand_boxes", 0.0) for c in per_clip)
        rec_all = sum(
            c["metrics"].get("fho_gt_hand_boxes", 0.0) * c["metrics"].get("fho_hand_recall", 0.0)
            for c in per_clip
            if np.isfinite(c["metrics"].get("fho_hand_recall", float("nan")))
        )
        if gt_all > 0:
            overall["fho_hand_recall_micro"] = float(rec_all / gt_all)

    payload = {
        "extractor": extractor_name,
        "split": split_name,
        "split_kind": "qualitative",
        "dataset": dataset,
        "num_clips": len(per_clip),
        "total_frames": sum(c["num_frames"] for c in per_clip),
        "overall": overall,
        "per_clip": per_clip,
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(_clean_json(payload), indent=2))

    # Build concise Markdown report
    lines = [
        f"# Qualitative Baseline Report: `{extractor_name}` on `{split_name}`",
        "",
        f"- **Dataset:** `{dataset}` ({len(per_clip)} clips, {payload['total_frames']} frames total)",
        f"- **Extractor:** `{extractor_name}`",
        "",
        "## Overall Proxy Diagnostics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Detected-frame rate (>=1 hand) | {_fmt_pct(overall.get('detected_frame_rate'))} |",
        f"| Detected hand-slot rate (L+R) | {_fmt_pct(overall.get('detected_hand_slot_rate'))} |",
        f"| Temporal jitter (m/s^2) | {_fmt_float(overall.get('jitter_mps2'), 2)} |",
    ]
    if dataset == "epic_kitchens":
        lines += [
            f"| VISOR hand recall (all frames, micro) | {_fmt_pct(overall.get('visor_hand_recall_micro'))} |",
            f"| VISOR joints-in-mask (all frames) | {_fmt_pct(overall.get('visor_joints_in_mask'))} |",
            f"| VISOR hand recall (manual frames, micro) | {_fmt_pct(overall.get('visor_manual_hand_recall_micro'))} |",
            f"| VISOR joints-in-mask (manual frames) | {_fmt_pct(overall.get('visor_manual_joints_in_mask'))} |",
            f"| VISOR GT hand masks evaluated (all / manual) | {int(overall.get('visor_gt_hand_masks', 0))} / {int(overall.get('visor_manual_gt_hand_masks', 0))} |",
        ]
    elif dataset == "ego4d":
        lines += [
            f"| FHO hand-box recall (micro) | {_fmt_pct(overall.get('fho_hand_recall_micro'))} |",
            f"| FHO joints-in-box | {_fmt_pct(overall.get('fho_joints_in_box'))} |",
            f"| FHO center distance (px) | {_fmt_float(overall.get('fho_center_dist_px'), 1, ' px')} |",
            f"| FHO center distance (norm by box diag) | {_fmt_float(overall.get('fho_center_dist_norm'), 3)} |",
            f"| FHO GT hand boxes evaluated | {int(overall.get('fho_gt_hand_boxes', 0))} |",
        ]

    lines += ["", "## Per-Sequence Breakdown", ""]
    if dataset == "epic_kitchens":
        lines += [
            "| Sequence | Window (src frames) | Det Frame | Jitter (m/s^2) | VISOR Recall | Joints-in-Mask | Manual Recall | Manual In-Mask |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in per_clip:
            m = c["metrics"]
            w0, w1 = c["frame_range"]
            lines.append(
                f"| `{c['sequence_id']}` | `{w0}..{w1}` (s={c['stride']}) | "
                f"{_fmt_pct(m.get('detected_frame_rate'))} | {_fmt_float(m.get('jitter_mps2'), 2)} | "
                f"{_fmt_pct(m.get('visor_hand_recall'))} | {_fmt_pct(m.get('visor_joints_in_mask'))} | "
                f"{_fmt_pct(m.get('visor_manual_hand_recall'))} | {_fmt_pct(m.get('visor_manual_joints_in_mask'))} |"
            )
    else:
        lines += [
            "| Sequence | Scenario | Window (src frames) | Det Frame | Jitter (m/s^2) | FHO Recall | Joints-in-Box | Center Dist (px / norm) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in per_clip:
            m = c["metrics"]
            w0, w1 = c["frame_range"]
            scen = c.get("tags", {}).get("scenario", "?")
            lines.append(
                f"| `{c['sequence_id'][:12]}` | {scen} | `{w0}..{w1}` | "
                f"{_fmt_pct(m.get('detected_frame_rate'))} | {_fmt_float(m.get('jitter_mps2'), 2)} | "
                f"{_fmt_pct(m.get('fho_hand_recall'))} | {_fmt_pct(m.get('fho_joints_in_box'))} | "
                f"{_fmt_float(m.get('fho_center_dist_px'), 1)} / {_fmt_float(m.get('fho_center_dist_norm'), 3)} |"
            )

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return metrics_path, report_path


# --------------------------------------------------------------------------- visualization


@dataclass
class _VisualCandidate:
    sequence_id: str
    label: str
    t: int
    source_frame: int
    rgb: np.ndarray
    wilor_ann: Annotations
    sh_ann: Annotations
    gt_ann: Annotations
    visor_masks: list[dict[str, Any]] | None
    visor_names: list[str] | None
    tag: str
    subtitle: str
    score: float
    kind: str  # "infill" | "drift" | "misalign" | "bimanual"


def _compute_crop_box(
    h: int,
    w: int,
    pts_list: list[np.ndarray],
    target_aspect: float = 16.0 / 10.0,
    min_w: int = 640,
    pad_frac: float = 0.35,
) -> tuple[int, int, int, int]:
    """Compute a clean crop (x0, y0, x1, y1) around all GT/pred geometry without clipping."""
    valid_pts = []
    for p in pts_list:
        p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
        ok = np.isfinite(p).all(axis=1)
        if ok.any():
            q = p[ok]
            # Clip outlier predictions that fly wildly outside the image
            q[:, 0] = np.clip(q[:, 0], 0, w - 1)
            q[:, 1] = np.clip(q[:, 1], 0, h - 1)
            valid_pts.append(q)
    if not valid_pts:
        return 0, 0, w, h

    all_pts = np.concatenate(valid_pts, axis=0)
    x_min, y_min = all_pts.min(axis=0)
    x_max, y_max = all_pts.max(axis=0)
    bw = max(x_max - x_min, 120.0)
    bh = max(y_max - y_min, 120.0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    cw = max(bw * (1.0 + 2.0 * pad_frac), float(min_w))
    ch = max(bh * (1.0 + 2.0 * pad_frac), cw / target_aspect)
    if cw / ch < target_aspect:
        cw = ch * target_aspect
    else:
        ch = cw / target_aspect

    cw = min(cw, float(w))
    ch = min(ch, float(h))

    x0 = int(round(cx - 0.5 * cw))
    y0 = int(round(cy - 0.5 * ch))
    x0 = max(0, min(x0, w - int(round(cw))))
    y0 = max(0, min(y0, h - int(round(ch))))
    x1 = min(w, x0 + int(round(cw)))
    y1 = min(h, y0 + int(round(ch)))
    return x0, y0, x1, y1


def _draw_skeleton(
    ax: plt.Axes,
    joints_2d: np.ndarray,
    x0: int,
    y0: int,
    color: str,
    lw: float = 2.0,
    ms: float = 3.2,
    alpha: float = 0.95,
    zorder: int = 10,
) -> None:
    if not np.isfinite(joints_2d).all():
        return
    u = joints_2d[:, 0] - x0
    v = joints_2d[:, 1] - y0
    for j, p in enumerate(HAND_PARENTS):
        if p < 0:
            continue
        ax.plot(
            [u[p], u[j]],
            [v[p], v[j]],
            color=color,
            linewidth=lw,
            alpha=alpha,
            solid_capstyle="round",
            zorder=zorder,
        )
    ax.scatter(
        u,
        v,
        c=color,
        s=ms ** 2 * 2.2,
        edgecolors="#0d1117",
        linewidths=0.5,
        alpha=alpha,
        zorder=zorder + 1,
    )


def _select_four_diverse(candidates: list[_VisualCandidate]) -> list[_VisualCandidate]:
    """Pick 4 candidates from 4 distinct sequences covering diverse failure modes."""
    chosen: list[_VisualCandidate] = []
    used_seqs: set[str] = set()
    for wanted_kind in ("infill", "misalign", "drift", "bimanual"):
        pool = [c for c in candidates if c.kind == wanted_kind and c.sequence_id not in used_seqs]
        if pool:
            pool.sort(key=lambda c: c.score, reverse=True)
            chosen.append(pool[0])
            used_seqs.add(pool[0].sequence_id)
    # Fill any remaining slots with highest-scoring unused sequences
    rem = sorted((c for c in candidates if c.sequence_id not in used_seqs), key=lambda c: c.score, reverse=True)
    for c in rem:
        if len(chosen) >= 4:
            break
        if c.sequence_id in used_seqs:
            continue
        chosen.append(c)
        used_seqs.add(c.sequence_id)
    return chosen[:4]


def render_epic_comparison(candidates: list[_VisualCandidate], out_path: Path) -> None:
    """Render a 2x2 dark-theme EPIC-KITCHENS VISOR comparison figure."""
    panels = _select_four_diverse(candidates)
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=170, facecolor="#0d1117")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.03, wspace=0.06, hspace=0.16)

    for ax, cand in zip(axes.flat, panels):
        ax.set_facecolor("#161b22")
        img = cand.rgb.copy()
        H, W = img.shape[:2]
        overlay = img.copy()

        # Collect points for crop box
        pts_for_crop: list[np.ndarray] = []
        hand_ids = set()
        contact_obj_ids = set()
        if cand.visor_masks and cand.visor_names:
            for m in cand.visor_masks:
                ename = cand.visor_names[int(m["entity"])]
                if ename in ("left hand", "right hand"):
                    hand_ids.add(int(m["entity"]))
                    if int(m["contact"]) >= 0:
                        contact_obj_ids.add(int(m["contact"]))

            # Fill translucent VISOR polygons on RGB overlay
            for m in cand.visor_masks:
                eid = int(m["entity"])
                if eid in hand_ids:
                    col = (34, 197, 94) if cand.visor_names[eid] == "left hand" else (132, 204, 22)
                    alpha_fill = 0.34
                elif eid in contact_obj_ids:
                    col = (245, 158, 11)
                    alpha_fill = 0.28
                else:
                    continue
                for poly in m["polygons"]:
                    if len(poly) >= 3:
                        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
                        cv2.fillPoly(overlay, [pts], col)
                        pts_for_crop.append(np.asarray(poly, dtype=np.float64))
                img = cv2.addWeighted(overlay, alpha_fill, img, 1.0 - alpha_fill, 0)
                overlay = img.copy()

            # Draw crisp polygon outlines
            for m in cand.visor_masks:
                eid = int(m["entity"])
                if eid in hand_ids:
                    col = (74, 222, 128) if cand.visor_names[eid] == "left hand" else (190, 242, 100)
                elif eid in contact_obj_ids:
                    col = (251, 191, 36)
                else:
                    continue
                for poly in m["polygons"]:
                    if len(poly) >= 3:
                        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(img, [pts], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)

        t = cand.t
        for ann in (cand.wilor_ann, cand.sh_ann):
            for side in HAND_SIDES:
                h_tr = ann.hands[side]
                if h_tr.valid[t] and np.isfinite(h_tr.joints_2d[t]).all():
                    pts_for_crop.append(h_tr.joints_2d[t])

        x0, y0, x1, y1 = _compute_crop_box(H, W, pts_for_crop, target_aspect=1.55, min_w=700, pad_frac=0.32)
        crop = img[y0:y1, x0:x1]
        ax.imshow(crop)

        for side in HAND_SIDES:
            wh = cand.wilor_ann.hands[side]
            if wh.valid[t]:
                _draw_skeleton(ax, wh.joints_2d[t], x0, y0, color="#00e5ff", lw=2.3, ms=3.4, alpha=0.95, zorder=10)
            sh = cand.sh_ann.hands[side]
            if sh.valid[t]:
                _draw_skeleton(ax, sh.joints_2d[t], x0, y0, color="#ff2bd6", lw=1.9, ms=2.8, alpha=0.92, zorder=12)

        ax.set_xlim(0, x1 - x0)
        ax.set_ylim(y1 - y0, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")
            sp.set_linewidth(1.4)

        ax.set_title(
            f"{cand.sequence_id}  (f{cand.source_frame})  •  {cand.tag}",
            color="#f0f6fc",
            fontsize=10.2,
            fontweight="bold",
            pad=6,
            loc="left",
        )
        ax.text(
            0.015,
            0.025,
            cand.subtitle,
            transform=ax.transAxes,
            color="#e6edf3",
            fontsize=8.2,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0d1117", edgecolor="#30363d", alpha=0.84),
            zorder=20,
        )

    fig.suptitle(
        "EPIC-KITCHENS VISOR (epic_qual) — WiLoR vs WiLoR → StableHand (camera=identity)",
        color="#ffffff",
        fontsize=14.5,
        fontweight="bold",
        y=0.965,
    )
    legend_handles = [
        mpatches.Patch(facecolor="#22c55e", edgecolor="#4ade80", alpha=0.6, label="VISOR Left Hand Mask"),
        mpatches.Patch(facecolor="#84cc16", edgecolor="#bef264", alpha=0.6, label="VISOR Right Hand Mask"),
        mpatches.Patch(facecolor="#f59e0b", edgecolor="#fbbf24", alpha=0.5, label="VISOR Contact Object"),
        plt.Line2D([0], [0], color="#00e5ff", lw=2.6, marker="o", ms=5, label="WiLoR (per-frame)"),
        plt.Line2D([0], [0], color="#ff2bd6", lw=2.4, marker="o", ms=4.5, label="WiLoR → StableHand (ARCTIC, identity cam)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.928),
        ncol=5,
        frameon=True,
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
        fontsize=9.2,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_ego4d_comparison(candidates: list[_VisualCandidate], out_path: Path) -> None:
    """Render a 2x2 dark-theme Ego4D FHO comparison figure."""
    panels = _select_four_diverse(candidates)
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=170, facecolor="#0d1117")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.03, wspace=0.06, hspace=0.16)

    for ax, cand in zip(axes.flat, panels):
        ax.set_facecolor("#161b22")
        img = cand.rgb.copy()
        H, W = img.shape[:2]
        t = cand.t

        pts_for_crop: list[np.ndarray] = []
        # Gather GT boxes
        gt_hand_boxes: list[tuple[str, np.ndarray]] = []
        for side in HAND_SIDES:
            gh = cand.gt_ann.hands.get(side)
            if gh is not None and gh.bbox_2d is not None and np.isfinite(gh.bbox_2d[t]).all():
                b = gh.bbox_2d[t]
                gt_hand_boxes.append((side, b))
                pts_for_crop.append(np.array([[b[0], b[1]], [b[2], b[3]]], dtype=np.float64))

        gt_obj_boxes: list[tuple[str, np.ndarray]] = []
        for o in cand.gt_ann.objects:
            if o.valid[t] and np.isfinite(o.bbox_2d[t]).all():
                b = o.bbox_2d[t]
                gt_obj_boxes.append((o.label, b))
                pts_for_crop.append(np.array([[b[0], b[1]], [b[2], b[3]]], dtype=np.float64))

        for ann in (cand.wilor_ann, cand.sh_ann):
            for side in HAND_SIDES:
                h_tr = ann.hands[side]
                if h_tr.valid[t] and np.isfinite(h_tr.joints_2d[t]).all():
                    pts_for_crop.append(h_tr.joints_2d[t])

        x0, y0, x1, y1 = _compute_crop_box(H, W, pts_for_crop, target_aspect=1.55, min_w=700, pad_frac=0.35)
        crop = img[y0:y1, x0:x1]
        ax.imshow(crop)

        # Draw GT object boxes (amber dashed)
        for olabel, b in gt_obj_boxes:
            rect = mpatches.Rectangle(
                (b[0] - x0, b[1] - y0),
                b[2] - b[0],
                b[3] - b[1],
                linewidth=2.0,
                edgecolor="#f59e0b",
                facecolor=(245 / 255, 158 / 255, 11 / 255, 0.08),
                linestyle="--",
                zorder=5,
            )
            ax.add_patch(rect)
            ax.text(
                b[0] - x0 + 4,
                max(b[1] - y0 - 4, 12),
                olabel[:20],
                color="#fbbf24",
                fontsize=8.0,
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", facecolor="#0d1117", edgecolor="none", alpha=0.72),
                zorder=6,
            )

        # Draw GT hand boxes (green solid)
        for side, b in gt_hand_boxes:
            rect = mpatches.Rectangle(
                (b[0] - x0, b[1] - y0),
                b[2] - b[0],
                b[3] - b[1],
                linewidth=2.2,
                edgecolor="#22c55e",
                facecolor=(34 / 255, 197 / 255, 94 / 255, 0.10),
                zorder=7,
            )
            ax.add_patch(rect)
            ax.text(
                b[0] - x0 + 4,
                max(b[1] - y0 - 4, 12),
                f"GT {side[0].upper()}-hand",
                color="#4ade80",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", facecolor="#0d1117", edgecolor="none", alpha=0.75),
                zorder=8,
            )

        # Draw predicted skeletons
        for side in HAND_SIDES:
            wh = cand.wilor_ann.hands[side]
            if wh.valid[t]:
                _draw_skeleton(ax, wh.joints_2d[t], x0, y0, color="#00e5ff", lw=2.3, ms=3.4, alpha=0.95, zorder=10)
            sh = cand.sh_ann.hands[side]
            if sh.valid[t]:
                _draw_skeleton(ax, sh.joints_2d[t], x0, y0, color="#ff2bd6", lw=1.9, ms=2.8, alpha=0.92, zorder=12)

        ax.set_xlim(0, x1 - x0)
        ax.set_ylim(y1 - y0, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")
            sp.set_linewidth(1.4)

        ax.set_title(
            f"{cand.label}  (f{cand.source_frame})  •  {cand.tag}",
            color="#f0f6fc",
            fontsize=10.2,
            fontweight="bold",
            pad=6,
            loc="left",
        )
        ax.text(
            0.015,
            0.025,
            cand.subtitle,
            transform=ax.transAxes,
            color="#e6edf3",
            fontsize=8.2,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0d1117", edgecolor="#30363d", alpha=0.84),
            zorder=20,
        )

    fig.suptitle(
        "Ego4D FHO (ego4d_qual) — WiLoR vs WiLoR → StableHand (camera=identity)",
        color="#ffffff",
        fontsize=14.5,
        fontweight="bold",
        y=0.965,
    )
    legend_handles = [
        mpatches.Patch(facecolor=(34 / 255, 197 / 255, 94 / 255, 0.2), edgecolor="#22c55e", lw=2.0, label="GT FHO Hand Box"),
        mpatches.Patch(facecolor=(245 / 255, 158 / 255, 11 / 255, 0.2), edgecolor="#f59e0b", lw=2.0, ls="--", label="GT FHO Object/Tool Box"),
        plt.Line2D([0], [0], color="#00e5ff", lw=2.6, marker="o", ms=5, label="WiLoR (per-frame)"),
        plt.Line2D([0], [0], color="#ff2bd6", lw=2.4, marker="o", ms=4.5, label="WiLoR → StableHand (ARCTIC, identity cam)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.928),
        ncol=4,
        frameon=True,
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
        fontsize=9.2,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# --------------------------------------------------------------------------- sweep runners


def run_epic_qual(
    wilor_ext: WiLoRExtractor,
    sh_ext: StableHandExtractor,
    cached_prop: _CachedProposalExtractor,
    *,
    splits_file: str,
    window_len: int,
    stride: int,
    max_sequences: int | None,
) -> dict[str, Any]:
    dataset, _, seq_entries = load_eval_split(splits_file, "epic_qual")
    if max_sequences is not None:
        seq_entries = seq_entries[:max_sequences]

    tag = "-off-axis" if wilor_ext.off_axis else ""
    cfg_w = {"split": "epic_qual", "extractor": "wilor", "off_axis": wilor_ext.off_axis, "window_len": window_len, "stride": stride}
    cfg_s = {
        "split": "epic_qual",
        "extractor": "wilor_stablehand",
        "checkpoint": "arctic",
        "camera_mode": "identity",
        "off_axis": wilor_ext.off_axis,
        "window_len": window_len,
        "stride": stride,
    }
    run_w = create_run_dir(f"wilor{tag}-epic-qual", cfg_w)
    run_s = create_run_dir(f"wilor-stablehand{tag}-epic-qual", cfg_s)
    run_h = create_run_dir(f"wilor-stablehand-wrist{tag}-epic-qual", {**cfg_s, "extractor": "wilor_stablehand_wrist"})

    loader = EgoLoader(modalities=["rgb", "seg_sparse"])
    adapter = loader.adapter("epic_kitchens")

    per_clip_w: list[dict[str, Any]] = []
    per_clip_s: list[dict[str, Any]] = []
    per_clip_h: list[dict[str, Any]] = []
    vis_candidates: list[_VisualCandidate] = []

    print(f"\n=== Running epic_qual ({len(seq_entries)} sequences, W={window_len}, stride={stride}) ===")
    for idx, entry in enumerate(seq_entries):
        sid = entry["sequence_id"]
        t0 = time.perf_counter()
        meta = loader.meta(dataset, sid)
        pm = adapter.load_polygon_masks(meta)
        assert pm is not None, f"Missing VISOR polygon masks for {sid}"
        fi, anchor_frame = select_epic_window(pm, meta.num_frames, window_len=window_len, stride=stride)
        first_frame = int(fi[0])

        clip = loader.load_clip(dataset, sid, fi, with_frames=True)
        assert clip.frames is not None
        H, W = clip.frames.shape[1:3]
        if clip.K is None:
            clip.K = default_intrinsics(W, H)

        wilor_ann = wilor_ext.extract(clip)
        cached_prop.set_cached(wilor_ann, wilor_ext)
        sh_ann = sh_ext.extract(clip)
        wrist_ann = _wrist_mode(sh_ann, wilor_ann, clip.K, anchor=wilor_ext.off_axis)

        # Save predictions (no RGB JPEGs to keep disk footprint light; viewer streams video directly)
        Clip(meta=clip.meta, frames=None, K=clip.K, annotations=wilor_ann).save(
            _prediction_clip_dir(run_w / "predictions", dataset, sid, first_frame)
        )
        Clip(meta=clip.meta, frames=None, K=clip.K, annotations=sh_ann).save(
            _prediction_clip_dir(run_s / "predictions", dataset, sid, first_frame)
        )
        Clip(meta=clip.meta, frames=None, K=clip.K, annotations=wrist_ann).save(
            _prediction_clip_dir(run_h / "predictions", dataset, sid, first_frame)
        )

        mw = compute_detection_and_jitter(wilor_ann, clip.annotations)
        ms = compute_detection_and_jitter(sh_ann, clip.annotations)
        mh = compute_detection_and_jitter(wrist_ann, clip.annotations)
        vw, per_t_w = compute_epic_visor_metrics(wilor_ann, pm, H, W)
        vs, per_t_s = compute_epic_visor_metrics(sh_ann, pm, H, W)
        mw.update(vw)
        ms.update(vs)
        mh.update(compute_epic_visor_metrics(wrist_ann, pm, H, W)[0])

        base_entry = {
            "dataset": dataset,
            "sequence_id": sid,
            "num_frames": len(fi),
            "stride": stride,
            "anchor_frame": anchor_frame,
            "frame_range": [int(fi[0]), int(fi[-1])],
            "tags": dict(entry),
        }
        per_clip_w.append({**base_entry, "metrics": mw})
        per_clip_s.append({**base_entry, "metrics": ms})
        per_clip_h.append({**base_entry, "metrics": mh})

        # Collect visual comparison candidates on VISOR manual frames (or dense frames if needed)
        for t, fw in per_t_w.items():
            fs = per_t_s.get(t, {})
            if not fw.get("manual", False):
                continue
            src_f = int(fw["source_frame"])
            ts_s = float(clip.annotations.timestamps[t])
            act_label = next(
                (a.label for a in clip.annotations.actions if a.start_s <= ts_s <= a.end_s),
                "",
            )
            w_sides = fw["sides"]
            s_sides = fs.get("sides", {})
            w_in = [v["in_mask"] for v in w_sides.values() if np.isfinite(v["in_mask"])]
            s_in = [v["in_mask"] for v in s_sides.values() if np.isfinite(v["in_mask"])]
            w_rec_n = sum(1 for v in w_sides.values() if v["recalled"])
            s_rec_n = sum(1 for v in s_sides.values() if v["recalled"])
            gt_n = len(w_sides)

            # Compute 2D joint shift between WiLoR and StableHand
            shifts = []
            for side in HAND_SIDES:
                if wilor_ann.hands[side].valid[t] and sh_ann.hands[side].valid[t]:
                    d = np.linalg.norm(
                        wilor_ann.hands[side].joints_2d[t] - sh_ann.hands[side].joints_2d[t],
                        axis=-1,
                    ).mean()
                    if np.isfinite(d):
                        shifts.append(float(d))
            mean_shift = float(np.mean(shifts)) if shifts else 0.0

            w_in_m = float(np.mean(w_in)) if w_in else float("nan")
            s_in_m = float(np.mean(s_in)) if s_in else float("nan")
            act_str = f" | \"{act_label[:36]}\"" if act_label else ""

            if w_rec_n < s_rec_n:
                kind = "infill"
                tag = "WiLoR miss → StableHand infill"
                score = 100.0 + (s_rec_n - w_rec_n) * 30.0 + (s_in_m if np.isfinite(s_in_m) else 0.0) * 20.0
            elif np.isfinite(w_in_m) and w_in_m < 0.75:
                kind = "misalign"
                tag = "Occlusion / mask misalignment"
                score = 80.0 + (1.0 - w_in_m) * 40.0 + min(mean_shift, 80.0) * 0.2
            elif mean_shift > 15.0:
                kind = "drift"
                tag = f"Bimanual / temporal shift ({mean_shift:.0f}px)"
                score = 60.0 + min(mean_shift, 120.0)
            else:
                kind = "bimanual"
                tag = "Bimanual kitchen contact"
                score = 40.0 + gt_n * 15.0 + mean_shift * 0.3

            sub = (
                f"WiLoR: rec {w_rec_n}/{gt_n}, in-mask {_fmt_pct(w_in_m)}  |  "
                f"SH: rec {s_rec_n}/{gt_n}, in-mask {_fmt_pct(s_in_m)}  |  Δ2D={mean_shift:.1f}px{act_str}"
            )
            vis_candidates.append(
                _VisualCandidate(
                    sequence_id=sid,
                    label=sid,
                    t=t,
                    source_frame=src_f,
                    rgb=clip.frames[t].copy(),
                    wilor_ann=wilor_ann,
                    sh_ann=sh_ann,
                    gt_ann=clip.annotations,
                    visor_masks=fw["masks"],
                    visor_names=pm.names,
                    tag=tag,
                    subtitle=sub,
                    score=score,
                    kind=kind,
                )
            )

        dt = time.perf_counter() - t0
        print(
            f"  [{idx + 1}/{len(seq_entries)}] {sid} [{fi[0]}..{fi[-1]}] ({dt:.1f}s) | "
            f"WiLoR: det={_fmt_pct(mw['detected_frame_rate'])}, jit={mw['jitter_mps2']:.1f}, "
            f"in-mask={_fmt_pct(mw['visor_joints_in_mask'])} | "
            f"SH: det={_fmt_pct(ms['detected_frame_rate'])}, jit={ms['jitter_mps2']:.1f}, "
            f"in-mask={_fmt_pct(ms['visor_joints_in_mask'])}"
        )

    m_w, r_w = write_qual_run_outputs(
        run_w, extractor_name="wilor", split_name="epic_qual", dataset=dataset, per_clip=per_clip_w
    )
    m_s, r_s = write_qual_run_outputs(
        run_s, extractor_name="wilor_stablehand", split_name="epic_qual", dataset=dataset, per_clip=per_clip_s
    )
    write_qual_run_outputs(
        run_h, extractor_name="wilor_stablehand_wrist", split_name="epic_qual", dataset=dataset, per_clip=per_clip_h
    )
    png_path = run_s / "epic_qual_comparison.png"
    render_epic_comparison(vis_candidates, png_path)
    print(f"  Saved EPIC comparison PNG -> {png_path}")
    return {
        "wilor_run": run_w,
        "wilor_metrics": m_w,
        "wilor_report": r_w,
        "sh_run": run_s,
        "sh_metrics": m_s,
        "sh_report": r_s,
        "png": png_path,
    }


def run_ego4d_qual(
    wilor_ext: WiLoRExtractor,
    sh_ext: StableHandExtractor,
    cached_prop: _CachedProposalExtractor,
    *,
    splits_file: str,
    window_len: int,
    stride: int,
    max_sequences: int | None,
) -> dict[str, Any]:
    dataset, _, seq_entries = load_eval_split(splits_file, "ego4d_qual")
    if max_sequences is not None:
        seq_entries = seq_entries[:max_sequences]

    tag = "-off-axis" if wilor_ext.off_axis else ""
    cfg_w = {"split": "ego4d_qual", "extractor": "wilor", "off_axis": wilor_ext.off_axis, "window_len": window_len, "stride": stride}
    cfg_s = {
        "split": "ego4d_qual",
        "extractor": "wilor_stablehand",
        "checkpoint": "arctic",
        "camera_mode": "identity",
        "off_axis": wilor_ext.off_axis,
        "window_len": window_len,
        "stride": stride,
    }
    run_w = create_run_dir(f"wilor{tag}-ego4d-qual", cfg_w)
    run_s = create_run_dir(f"wilor-stablehand{tag}-ego4d-qual", cfg_s)
    run_h = create_run_dir(f"wilor-stablehand-wrist{tag}-ego4d-qual", {**cfg_s, "extractor": "wilor_stablehand_wrist"})

    loader = EgoLoader(modalities=["rgb"])
    adapter = loader.adapter("ego4d")

    per_clip_w: list[dict[str, Any]] = []
    per_clip_s: list[dict[str, Any]] = []
    per_clip_h: list[dict[str, Any]] = []
    vis_candidates: list[_VisualCandidate] = []

    print(f"\n=== Running ego4d_qual ({len(seq_entries)} sequences, W={window_len}, stride={stride}) ===")
    for idx, entry in enumerate(seq_entries):
        sid = entry["sequence_id"]
        scen = entry.get("scenario", "?")
        t0 = time.perf_counter()
        meta = loader.meta(dataset, sid)
        cache = adapter._ann_cache(sid)
        fho_actions = [a for a in cache["actions"] if a["source"] == "fho"]
        fi, anchor_frame, cp_frames = select_ego4d_window(
            fho_actions, meta.num_frames, window_len=window_len, stride=stride
        )
        first_frame = int(fi[0])

        clip = loader.load_clip(dataset, sid, fi, with_frames=True)
        assert clip.frames is not None
        H, W = clip.frames.shape[1:3]
        if clip.K is None:
            clip.K = default_intrinsics(W, H)

        wilor_ann = wilor_ext.extract(clip)
        cached_prop.set_cached(wilor_ann, wilor_ext)
        sh_ann = sh_ext.extract(clip)
        wrist_ann = _wrist_mode(sh_ann, wilor_ann, clip.K, anchor=wilor_ext.off_axis)

        Clip(meta=clip.meta, frames=None, K=clip.K, annotations=wilor_ann).save(
            _prediction_clip_dir(run_w / "predictions", dataset, sid, first_frame)
        )
        Clip(meta=clip.meta, frames=None, K=clip.K, annotations=sh_ann).save(
            _prediction_clip_dir(run_s / "predictions", dataset, sid, first_frame)
        )
        Clip(meta=clip.meta, frames=None, K=clip.K, annotations=wrist_ann).save(
            _prediction_clip_dir(run_h / "predictions", dataset, sid, first_frame)
        )

        mw = compute_detection_and_jitter(wilor_ann, clip.annotations)
        ms = compute_detection_and_jitter(sh_ann, clip.annotations)
        mh = compute_detection_and_jitter(wrist_ann, clip.annotations)
        fw, per_t_w = compute_ego4d_fho_metrics(wilor_ann, clip.annotations)
        fs, per_t_s = compute_ego4d_fho_metrics(sh_ann, clip.annotations)
        mw.update(fw)
        ms.update(fs)
        mh.update(compute_ego4d_fho_metrics(wrist_ann, clip.annotations)[0])

        base_entry = {
            "dataset": dataset,
            "sequence_id": sid,
            "num_frames": len(fi),
            "stride": stride,
            "anchor_frame": anchor_frame,
            "frame_range": [int(fi[0]), int(fi[-1])],
            "tags": dict(entry),
        }
        per_clip_w.append({**base_entry, "metrics": mw})
        per_clip_s.append({**base_entry, "metrics": ms})
        per_clip_h.append({**base_entry, "metrics": mh})

        # Collect visual comparison candidates on FHO contact/PNR keyframes (or any boxed keyframe)
        for t, w_info in per_t_w.items():
            src_f = int(w_info["source_frame"])
            is_cp = src_f in cp_frames
            s_info = per_t_s.get(t, {})
            w_sides = w_info["sides"]
            s_sides = s_info.get("sides", {})

            w_rec_n = sum(1 for v in w_sides.values() if v["recalled"])
            s_rec_n = sum(1 for v in s_sides.values() if v["recalled"])
            gt_n = len(w_sides)
            w_in = [v["in_box"] for v in w_sides.values() if np.isfinite(v["in_box"])]
            s_in = [v["in_box"] for v in s_sides.values() if np.isfinite(v["in_box"])]
            w_in_m = float(np.mean(w_in)) if w_in else float("nan")
            s_in_m = float(np.mean(s_in)) if s_in else float("nan")

            shifts = []
            for side in HAND_SIDES:
                if wilor_ann.hands[side].valid[t] and sh_ann.hands[side].valid[t]:
                    d = np.linalg.norm(
                        wilor_ann.hands[side].joints_2d[t] - sh_ann.hands[side].joints_2d[t],
                        axis=-1,
                    ).mean()
                    if np.isfinite(d):
                        shifts.append(float(d))
            mean_shift = float(np.mean(shifts)) if shifts else 0.0

            ts_s = float(clip.annotations.timestamps[t])
            act_label = next(
                (a.label for a in clip.annotations.actions if a.extra.get("source") == "fho" and a.start_s <= ts_s <= a.end_s),
                "",
            )
            act_str = f" | \"{act_label[:34]}\"" if act_label else ""
            cp_bonus = 25.0 if is_cp else 0.0

            if w_rec_n < s_rec_n:
                kind = "infill"
                tag = "WiLoR hand miss → StableHand infill"
                score = 100.0 + cp_bonus + (s_rec_n - w_rec_n) * 30.0
            elif np.isfinite(w_in_m) and (w_in_m < 0.78 or (np.isfinite(s_in_m) and s_in_m < 0.75)):
                kind = "misalign"
                tag = "Wide-FOV / box misalignment"
                score = 80.0 + cp_bonus + (1.0 - min(w_in_m, s_in_m if np.isfinite(s_in_m) else 1.0)) * 45.0
            elif mean_shift > 15.0:
                kind = "drift"
                tag = f"Identity-cam drift ({mean_shift:.0f}px)"
                score = 65.0 + cp_bonus + min(mean_shift, 120.0)
            else:
                kind = "bimanual"
                tag = "FHO contact/PNR keyframe"
                score = 40.0 + cp_bonus + gt_n * 15.0 + mean_shift * 0.3

            sub = (
                f"WiLoR: rec {w_rec_n}/{gt_n}, in-box {_fmt_pct(w_in_m)}  |  "
                f"SH: rec {s_rec_n}/{gt_n}, in-box {_fmt_pct(s_in_m)}  |  Δ2D={mean_shift:.1f}px{act_str}"
            )
            vis_candidates.append(
                _VisualCandidate(
                    sequence_id=sid,
                    label=f"{scen} ({sid[:8]})",
                    t=t,
                    source_frame=src_f,
                    rgb=clip.frames[t].copy(),
                    wilor_ann=wilor_ann,
                    sh_ann=sh_ann,
                    gt_ann=clip.annotations,
                    visor_masks=None,
                    visor_names=None,
                    tag=tag,
                    subtitle=sub,
                    score=score,
                    kind=kind,
                )
            )

        dt = time.perf_counter() - t0
        print(
            f"  [{idx + 1}/{len(seq_entries)}] {sid[:12]} ({scen}) [{fi[0]}..{fi[-1]}] ({dt:.1f}s) | "
            f"WiLoR: rec={_fmt_pct(mw['fho_hand_recall'])}, jit={mw['jitter_mps2']:.1f}, "
            f"in-box={_fmt_pct(mw['fho_joints_in_box'])} | "
            f"SH: rec={_fmt_pct(ms['fho_hand_recall'])}, jit={ms['jitter_mps2']:.1f}, "
            f"in-box={_fmt_pct(ms['fho_joints_in_box'])}"
        )

    m_w, r_w = write_qual_run_outputs(
        run_w, extractor_name="wilor", split_name="ego4d_qual", dataset=dataset, per_clip=per_clip_w
    )
    m_s, r_s = write_qual_run_outputs(
        run_s, extractor_name="wilor_stablehand", split_name="ego4d_qual", dataset=dataset, per_clip=per_clip_s
    )
    write_qual_run_outputs(
        run_h, extractor_name="wilor_stablehand_wrist", split_name="ego4d_qual", dataset=dataset, per_clip=per_clip_h
    )
    png_path = run_s / "ego4d_qual_comparison.png"
    render_ego4d_comparison(vis_candidates, png_path)
    print(f"  Saved Ego4D comparison PNG -> {png_path}")
    return {
        "wilor_run": run_w,
        "wilor_metrics": m_w,
        "wilor_report": r_w,
        "sh_run": run_s,
        "sh_metrics": m_s,
        "sh_report": r_s,
        "png": png_path,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run Month 2 in-the-wild qualitative sweeps (EPIC + Ego4D).")
    p.add_argument("--splits-file", default="configs/data/month2_eval_splits.json")
    p.add_argument("--splits", nargs="+", default=["epic_qual", "ego4d_qual"], choices=["epic_qual", "ego4d_qual"])
    p.add_argument("--window-len", type=int, default=64)
    p.add_argument("--epic-stride", type=int, default=2)
    p.add_argument("--ego4d-stride", type=int, default=1)
    p.add_argument("--max-sequences", type=int, default=None)
    p.add_argument("--device", default="auto", help="'auto' (cuda:0 if >=3 GiB free else cpu), 'cuda:0', or 'cpu'.")
    p.add_argument("--off-axis", action=argparse.BooleanOptionalAction, default=True,
                   help="correct WiLoR (and wrist mode) for hands away from the image centre")
    args = p.parse_args(argv)

    device = args.device
    if device == "auto":
        device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info(0)
                if free_b >= 3 * 1024**3:
                    device = "cuda:0"
                else:
                    print(
                        f"[device=auto] GPU 0 has only {free_b / 1024**3:.2f} GiB free "
                        f"(<3.0 GiB required); falling back to CPU."
                    )
        except Exception:
            pass

    wilor_dtype = "float16" if device.startswith("cuda") else "float32"
    print(f"Using device={device} (wilor_dtype={wilor_dtype})")

    t_start = time.perf_counter()
    wilor_ext = WiLoRExtractor(device=device, dtype=wilor_dtype, persistent=True, off_axis=args.off_axis)
    cached_prop = _CachedProposalExtractor()
    sh_ext = StableHandExtractor(
        checkpoint="arctic",
        camera_mode="identity",
        proposal_mode="extractor",
        proposal_extractor=cached_prop,
        device=device,
    )

    try:
        results: dict[str, Any] = {}
        if "epic_qual" in args.splits:
            results["epic_qual"] = run_epic_qual(
                wilor_ext,
                sh_ext,
                cached_prop,
                splits_file=args.splits_file,
                window_len=args.window_len,
                stride=args.epic_stride,
                max_sequences=args.max_sequences,
            )
        if "ego4d_qual" in args.splits:
            results["ego4d_qual"] = run_ego4d_qual(
                wilor_ext,
                sh_ext,
                cached_prop,
                splits_file=args.splits_file,
                window_len=args.window_len,
                stride=args.ego4d_stride,
                max_sequences=args.max_sequences,
            )
    finally:
        wilor_ext.close()

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Qualitative sweep complete in {elapsed:.1f}s ===")
    for sp, info in results.items():
        print(f"  [{sp}]")
        print(f"    WiLoR report     : {info['wilor_report']}")
        print(f"    StableHand report: {info['sh_report']}")
        print(f"    Comparison PNG   : {info['png']}")


if __name__ == "__main__":
    main()
