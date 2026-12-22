"""How much of WiLoR's wrist error can a known object and known contact remove? (Month 3 go/no-go)

Oracle test on HOI4D val. Each WiLoR hand keeps its rotation, fingers and shape; only its position
moves. The object pose and the contact labels are ground truth; the hand position never is, except
in the rows marked "ceiling". Information given in contact frames, weakest first:

  object    the object pose only: do not go through it (control, no contact label)
  touch     which hand touches which object (the binary label a contact detector would give)
  parts     also which hand vertices touch (a per-vertex contact map)
  spots     also where on the object each of those vertices touches (ceiling)

Usage: uv run python scripts/contact_wrist_test.py [--wilor-run runs/<run>] [--out runs/<name>]
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from robot.data.contact import hand_object_contact
from robot.data.geometry import project
from robot.data.loader import EgoLoader
from robot.data.schema import HAND_SIDES, Clip
from robot.eval.metrics import (
    _hand_points_at,
    compute_hand_metrics,
    compute_physics_metrics,
    compute_temporal_metrics,
)
from robot.extractors.stablehand import move_wrists

WILOR_RUN = "runs/20261222-155743-wilor-hoi4d-val-5060ti"
TOUCH_M = 0.005                 # a true-hand vertex this close to the surface counts as touching
OVERLAP_M = 0.005               # overlap allowed before it is penalised (true hands: 5.5 mm in contact)
TOLERANCE_M = 0.010             # how tightly contact is enforced: about WiLoR's own hand-shape error (PA 9 mm)
SIGMA_RAY, SIGMA_SIDE = 0.060, 0.025  # expected WiLoR error along / across the camera ray
RAY_GRID = np.arange(-0.20, 0.2001, 0.005)


class Surface:
    """Signed distance (negative inside) from camera-frame points to a set of posed objects."""

    def __init__(self, objects, meshes, t):
        self.parts = []
        for ob in objects:
            m = meshes[ob.object_id]
            T = np.asarray(ob.T_cam_obj[t], float)
            self.parts.append((_tree(m), np.asarray(m.points, float), np.asarray(m.normals, float),
                               T[:3, :3], T[:3, 3], np.asarray(ob.dimensions, float) / 2))

    def query(self, x):
        """Signed distance (N,) and nearest surface point (N, 3), over all parts."""
        best, near = np.full(len(x), np.inf), np.zeros_like(x)
        for tree, pts, nrm, R, p, half in self.parts:
            local = (x - p) @ R
            d, i = tree.query(local)
            inside = (np.einsum("ij,ij->i", local - pts[i], nrm[i]) < 0) & (np.abs(local) <= half).all(1)
            d = np.where(inside, -d, d)
            take = d < best
            best[take], near[take] = d[take], (pts[i] @ R.T + p)[take]
        return best, near


_TREES: dict[int, cKDTree] = {}


def _tree(mesh):
    if id(mesh) not in _TREES:
        _TREES[id(mesh)] = cKDTree(np.asarray(mesh.points, float))
    return _TREES[id(mesh)]


def ray_basis(wrist):
    """Rows: unit camera ray through the wrist, then two sideways directions."""
    u = wrist / np.linalg.norm(wrist)
    a = np.cross(u, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    return np.stack([u, a, np.cross(u, a)])


def slide_to_touch(verts, u, target, overlap):
    """Smallest move along the ray that leaves the deepest vertex ``overlap`` inside the surface.
    None when no placement within the grid touches (the ray misses the object)."""
    f = np.array([target.query(verts + s * u)[0].min() for s in RAY_GRID]) + overlap
    hits = np.flatnonzero(np.sign(f[:-1]) != np.sign(f[1:]))
    if len(hits) == 0:
        return None
    s = RAY_GRID[hits] + (RAY_GRID[1] - RAY_GRID[0]) * f[hits] / (f[hits] - f[hits + 1])
    return s[np.argmin(np.abs(s))], s


def fit(frames, tolerance, use_touch=True):
    """One move, in (ray, side, side) metres, shared by all ``frames``: the most likely one given
    contact, no deep overlap, and WiLoR's usual error pattern. Each frame is a tuple
    (vertices, ray basis, touched surface, all surfaces, touching vertices or None)."""
    scale = np.array([SIGMA_RAY, SIGMA_SIDE, SIGMA_SIDE])

    def residuals(z):
        out = []
        for verts, basis, target, everything, parts in frames:
            x = verts + (z * scale) @ basis
            if use_touch:
                d = target.query(x)[0]
                touch = d[parts] / np.sqrt(len(parts)) if parts is not None else np.array([max(d.min(), 0.0)])
                out.append(touch / tolerance)
            out.append([np.maximum(-everything.query(x)[0] - OVERLAP_M, 0.0).max() / tolerance])
        return np.concatenate([np.concatenate(out) / np.sqrt(len(frames)), z])

    starts = sorted((float((residuals(np.array([s / SIGMA_RAY, 0, 0])) ** 2).sum()), s) for s in RAY_GRID[::2])
    fits = [least_squares(residuals, [s / SIGMA_RAY, 0, 0], diff_step=1e-2, max_nfev=40) for _, s in starts[:3]]
    return min(fits, key=lambda r: r.cost).x * scale


def run_clip(sid, path, tolerance):
    clip = EgoLoader(modalities=["rgb", "mesh", "seg"]).load_clip("hoi4d", sid, np.arange(64), with_frames=False)
    gt, wilor = clip.annotations, Clip.load(path).annotations
    contact, _ = hand_object_contact(gt)
    T = gt.num_frames
    moves: dict[str, dict[str, np.ndarray]] = {}
    rows = []

    def put(name, side, t, d):
        moves.setdefault(name, {s: np.full((T, 3), np.nan) for s in HAND_SIDES})[side][t] = d

    for si, side in enumerate(HAND_SIDES):
        both = np.flatnonzero(wilor.hands[side].valid & gt.hands[side].valid)
        if len(both) == 0:
            continue
        frames = {"object only": {}, "touch": {}, "parts": {}}
        V, G = _hand_points_at(wilor, side, both)[0], _hand_points_at(gt, side, both)[0]
        for t in both:
            w, g = (h.hands[side].joints_3d[t, 0].astype(float) for h in (wilor, gt))
            err, B = g - w, ray_basis(w)
            touched = [o for o, c in zip(gt.objects, contact[si, :, t]) if c]
            row = {"clip": sid, "side": side, "t": int(t), "contact": bool(touched), "before": err @ B.T}
            rows.append(row)
            if not touched:
                continue
            target = Surface(touched, clip.meshes, t)
            everything = Surface([o for o in gt.objects if o.valid[t]], clip.meshes, t)
            dg, near = target.query(G[t])
            parts = np.flatnonzero(np.abs(dg) < TOUCH_M)
            row.update(true_gap=float(dg.min()), parts=len(parts), wilor_gap=float(target.query(V[t])[0].min()))
            for name, overlap in (("touch: slide", 0.0), ("touch: slide, 5 mm overlap", OVERLAP_M)):
                r = slide_to_touch(V[t], B[0], target, overlap)
                put(name, side, t, r[0] * B[0] if r else np.zeros(3))
                if overlap:
                    row["slide_hit"] = r is not None
                    s = r[1] if r else np.zeros(1)
                    put("touch: slide, best of all touching depths (ceiling)", side, t, s[np.argmin(np.abs(s - err @ B[0]))] * B[0])
                    # The same rule on the true hand: it should not move.
                    q = slide_to_touch(G[t], g / np.linalg.norm(g), target, overlap)
                    row["true_moves"] = abs(float(q[0])) if q else np.nan
            plain = (V[t], B, target, everything, None)
            frames["object only"][t] = frames["touch"][t] = plain
            # The label says contact but the true hand is off the mesh: fall back to the plain label.
            frames["parts"][t] = (*plain[:4], parts) if len(parts) else plain
            for level, known in frames.items():
                put(f"{level}: fit", side, t, fit([known[t]], tolerance, use_touch=level != "object only") @ B)
            put("spots (ceiling)", side, t, (near[parts] - V[t][parts]).mean(0) if len(parts) else moves["touch: fit"][side][t])
            put("best possible shift (ceiling)", side, t, (gt.hands[side].joints_3d[t] - wilor.hands[side].joints_3d[t]).mean(0))
            put("true depth only (ceiling)", side, t, (err @ B[0]) * B[0])

        for level, known in frames.items():  # one shift for the whole clip
            ts = list(known)
            if ts:
                some = [known[ts[i]] for i in np.unique(np.linspace(0, len(ts) - 1, 16).astype(int))]
                shift = fit(some, tolerance, use_touch=level != "object only")
                for t in ts:
                    put(f"{level}: one shift per clip", side, t, shift @ known[t][1])

    variants = {"WiLoR": (wilor, None)}
    for name, by_side in moves.items():
        for spread in (False, True):
            ann = copy.deepcopy(wilor)
            for side, d in by_side.items():
                known = np.isfinite(d).all(1)
                if not known.any():
                    continue
                full = np.zeros((T, 3))
                if spread:  # carry the correction to frames without contact
                    for k in range(3):
                        full[:, k] = np.interp(np.arange(T), np.flatnonzero(known), d[known, k])
                else:
                    full[known] = d[known]
                h = ann.hands[side]
                h = move_wrists({side: h}, {side: h.joints_3d[:, 0] + full})[side]
                h.joints_2d = h.joints_2d.copy()
                h.joints_2d[h.valid] = project(h.joints_3d[h.valid], np.asarray(clip.K))
                ann.hands[side] = h
            variants[name + (" + spread" if spread else "")] = (ann, by_side)
    scores = {}
    for name, (ann, _) in variants.items():
        hand, phys, temp = (compute_hand_metrics(ann, gt)[0], compute_physics_metrics(ann, gt, clip)[0], compute_temporal_metrics(ann, gt)[0])
        scores[name] = [hand["mpjpe_m"] * 1e3, hand["rte_m"] * 1e3, phys["penetration_depth_m"] * 1e3, phys["contact_f1"], temp["jitter_mps2"]]
        for r in rows:
            jg, jp = (x.hands[r["side"]].joints_3d[r["t"]].astype(float) for x in (gt, ann))
            r[name + "/mpjpe"] = np.linalg.norm(jg - jp, axis=1).mean() * 1e3
            r[name] = (gt.hands[r["side"]].joints_3d[r["t"], 0] - ann.hands[r["side"]].joints_3d[r["t"], 0]).astype(float)
    return sid, rows, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tolerance", type=float, default=TOLERANCE_M, help="metres")
    ap.add_argument("--wilor-run", type=Path, default=Path(WILOR_RUN), help="run whose hands are moved")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    paths = {p.parent.name: p for p in sorted(args.wilor_run.glob("predictions/*/*/*"))}
    ids = list(paths)[: args.clips]
    with ProcessPoolExecutor(args.workers) as ex:
        done = list(ex.map(run_clip, ids, [paths[i] for i in ids], [args.tolerance] * len(ids)))
    rows = [r for _, rs, _ in done for r in rs]
    J = lambda n: np.array([r.get(n + "/mpjpe", r["WiLoR/mpjpe"]) for r in rows])
    good = np.array([r["contact"] and r["parts"] > 0 for r in rows])  # true hand really on the mesh
    names = [n for n in max((s for *_, s in done), key=len)]
    con = np.array([r["contact"] for r in rows])
    clips = np.array([r["clip"] for r in rows])
    # A clip without contact frames has no variant of its own: it stays plain WiLoR.
    E = {n: np.array([r.get(n, r["WiLoR"]) for r in rows]) * 1e3 for n in names}
    N = {n: np.linalg.norm(e, axis=1) for n, e in E.items()}
    before = np.array([r["before"] for r in rows]) * 1e3
    rng = np.random.default_rng(0)
    uniq = np.unique(clips[con])
    draws = [np.concatenate([np.flatnonzero(con & (clips == c)) for c in rng.choice(uniq, len(uniq))]) for _ in range(1000)]
    table = {}
    print(f"{len(rows)} hand-frames, {con.sum()} in contact, {len(uniq)} clips with contact")
    print(f"{'':58s} contact: wrist  median  removed% [95% CI]   better%  | all: wrist | clip means: MPJPE RTE pen F1 jitter")
    for n in names:
        cut = [100 * (1 - N[n][i].mean() / N["WiLoR"][i].mean()) for i in draws]
        lo, hi = np.percentile(cut, [2.5, 97.5])
        s = np.nanmean([d[2].get(n, d[2]["WiLoR"]) for d in done], axis=0)
        table[n] = dict(contact_wrist_mm=N[n][con].mean(), contact_wrist_median_mm=np.median(N[n][con]),
                        removed_pct=100 * (1 - N[n][con].mean() / N["WiLoR"][con].mean()), ci95=[lo, hi],
                        contact_mpjpe_mm=J(n)[con].mean(), wrist_true_labels_mm=N[n][good].mean(),
                        frames_better_pct=100 * (N[n][con] < N["WiLoR"][con]).mean(), all_wrist_mm=N[n].mean(),
                        mpjpe_mm=s[0], rte_mm=s[1], penetration_mm=s[2], contact_f1=s[3], jitter=s[4])
        v = table[n]
        print(f"{n:58s} {v['contact_wrist_mm']:6.1f} {v['contact_wrist_median_mm']:6.1f}  {v['removed_pct']:6.1f} [{lo:5.1f},{hi:5.1f}]  {v['frames_better_pct']:5.1f} mpjpe {v['contact_mpjpe_mm']:5.1f} good-label {v['wrist_true_labels_mm']:5.1f} | {v['all_wrist_mm']:6.1f} | " + " ".join(f"{x:.3f}" for x in s))
    C = [r for r in rows if r["contact"]]
    facts = dict(
        ray_mm=float(np.abs(before[con, 0]).mean()), side_mm=float(np.linalg.norm(before[con, 1:], axis=1).mean()),
        true_hand_off_mesh_pct=100 * float(np.mean([r["parts"] == 0 for r in C])),
        wilor_already_touching_pct=100 * float(np.mean([r["wilor_gap"] <= 0 for r in C])),
        ray_misses_object_pct=100 * float(np.mean([not r["slide_hit"] for r in C])),
        true_hand_moves_mm=1e3 * float(np.nanmean([r["true_moves"] for r in C])),
    )
    print(json.dumps(facts, indent=1))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "contact_wrist_test.json").write_text(json.dumps(
            {"wilor_run": str(args.wilor_run), "tolerance_m": args.tolerance, "facts": facts, "variants": table}, indent=1, default=float))
        np.savez_compressed(args.out / "per_frame.npz", clip=clips, contact=con, before_mm=before, **{f"err_{i}": E[n] for i, n in enumerate(names)}, names=np.array(names))


if __name__ == "__main__":
    main()
