#!/usr/bin/env python3
"""Contact sheet of true vs predicted hands on chosen HOI4D frames (rows) for several runs (columns).

    uv run python scripts/plot_hoi4d_comparison.py --out docs/images/hoi4d_hands.webp \
        --runs WiLoR=runs/<run> StableHand=runs/<run> --frames <sequence_id>:40 <sequence_id>:25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robot.data.loader import EgoLoader
from robot.data.schema import HAND_PARENTS, HAND_SIDES, Clip

TRUE_COLOR = "#35d07f"
PRED_COLOR = {"left": "#4cc2ff", "right": "#ff8a3d"}


def draw(ax: plt.Axes, joints: np.ndarray, color: str) -> None:
    for j, p in enumerate(HAND_PARENTS):
        if p >= 0:
            ax.plot(*joints[[p, j]].T, color=color, lw=1.8, solid_capstyle="round")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=RUN_DIR")
    ap.add_argument("--frames", nargs="+", required=True, metavar="SEQUENCE:FRAME")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs = [r.split("=", 1) for r in args.runs]
    loader = EgoLoader(modalities=["rgb"])
    fig, axes = plt.subplots(len(args.frames), len(runs), figsize=(4.6 * len(runs), 3.1 * len(args.frames)), squeeze=False)
    for row, spec in zip(axes, args.frames):
        sid, t = spec.rsplit(":", 1)
        clip = loader.load_clip("hoi4d", sid, np.array([int(t)]), with_frames=True)
        H, W = clip.frames.shape[1:3]
        for ax, (name, run) in zip(row, runs):
            pred = Clip.load(Path(run) / "predictions" / "hoi4d" / sid / "0000000").annotations
            i = int(np.flatnonzero(pred.frame_indices == int(t))[0])
            ax.imshow(clip.frames[0])
            err = []
            for side in HAND_SIDES:
                g, h = clip.annotations.hands[side], pred.hands[side]
                if h.valid[i]:
                    draw(ax, h.joints_2d[i], PRED_COLOR[side])
                if g.valid[0]:
                    draw(ax, g.joints_2d[0], TRUE_COLOR)
                    if h.valid[i]:
                        err.append(np.linalg.norm(h.joints_3d[i] - g.joints_3d[0], axis=-1).mean() * 1000)
            ax.set_title(f"{name}: " + (f"{np.mean(err):.0f} mm" if err else "true hand missed"), fontsize=10)
            ax.set(xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[])
    fig.suptitle("True hand green, predicted right hand orange, predicted left hand blue", fontsize=11)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110, pil_kwargs={"quality": 82, "method": 6})


if __name__ == "__main__":
    main()
