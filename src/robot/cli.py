"""``robot`` command line.

    robot status                                   # what is downloaded and indexed
    robot index --dataset all                      # (re)build the sequence indexes
    robot prepare --dataset epic_kitchens          # pre-parse slow modalities (EPIC IMU + VISOR)
    robot modalities                               # per-dataset modality coverage
    robot export --dataset hoi4d --limit 2 --out exports/demo --clip-len 32 --resize 512
    robot infer --dataset hoi4d --sequence <id> --extractor wilor_stablehand_wrist
    robot viewer --host 0.0.0.0 --port 8765        # dataset web viewer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from robot.data.adapters import ADAPTERS, get_adapter
from robot.data.index import SequenceIndex, build_index, index_path


def cmd_status(args: argparse.Namespace) -> None:
    for name in ADAPTERS:
        st = get_adapter(name).status()
        ip = index_path(name)
        st["indexed_sequences"] = len(SequenceIndex.load(name)) if ip.exists() else None
        print(f"== {name}\n{json.dumps(st, indent=2, ensure_ascii=False)}")


def cmd_index(args: argparse.Namespace) -> None:
    names = list(ADAPTERS) if args.dataset == "all" else [args.dataset]
    for name in names:
        ad = get_adapter(name)
        if not ad.available():
            print(f"{name}: skipped (no data at {ad.root})")
            continue
        build_index(name)


def cmd_prepare(args: argparse.Namespace) -> None:
    """Fill per-sequence caches that are slow to build on first access: EPIC IMU (parsing reads
    the whole video file), EPIC VISOR masks (dense JSON up to 1.4 GB per video) and object meshes
    (HOI4D CAD parsing, simplification and surface sampling). Safe to interrupt and rerun:
    finished items are skipped."""
    from concurrent.futures import ThreadPoolExecutor

    ad = get_adapter(args.dataset, **({"mano": False} if args.dataset == "hoi4d" else {}))
    metas = [m for m in SequenceIndex.load(args.dataset).metas if {"imu", "mesh", "seg_sparse"} & set(m.modalities)]

    def one(m):
        out = []
        if "imu" in m.modalities:
            t = ad.load_imu(m)
            out.append(f"{len(t.t) if t is not None else 0} IMU samples")
        if "seg_sparse" in m.modalities:
            pm = ad.load_polygon_masks(m)
            out.append(f"{len(pm.frames) if pm is not None else 0} VISOR frames")
        if "mesh" in m.modalities:
            ms = ad.load_meshes(m, ad.load_annotations(m, [0])) or {}
            out.append(f"{len(ms)} meshes")
        return m.sequence_id, ", ".join(out)

    with ThreadPoolExecutor(args.workers) as pool:
        for k, (sid, msg) in enumerate(pool.map(one, metas)):
            print(f"[{k + 1}/{len(metas)}] {sid}: {msg}", flush=True)


def cmd_modalities(args: argparse.Namespace) -> None:
    from collections import Counter

    from robot.data.modalities import MODALITIES

    names = list(MODALITIES)
    print(f"{'modality':12s}" + "".join(f"{n:>15s}" for n in ADAPTERS))
    counts, totals = {}, {}
    for name in ADAPTERS:
        ip = index_path(name)
        ms = SequenceIndex.load(name).metas if ip.exists() else []
        counts[name] = Counter(x for m in ms for x in m.modalities)
        totals[name] = len(ms)
    for mod in names:
        print(f"{mod:12s}" + "".join(f"{counts[n][mod]:>9d}/{totals[n]:<5d}" for n in ADAPTERS))


def cmd_export(args: argparse.Namespace) -> None:
    from robot.data.loader import EgoLoader, sample_windows
    from robot.data.transforms import build_transforms

    loader = EgoLoader(transform=build_transforms(
        {"resize": args.resize, "center_crop": args.center_crop}), modalities=args.modalities)
    idx = loader.index(args.dataset)
    metas = idx.filter(query=args.query, require=args.require)[: args.limit]
    windows = sample_windows(metas, args.clip_len, fps=args.fps, stride_s=args.stride_s,
                             mode=args.sampling, adapters={args.dataset: loader.adapter(args.dataset)})
    if args.max_clips:
        windows = windows[: args.max_clips]
    out = Path(args.out)
    for k, w in enumerate(windows):
        clip = loader.load_window(w)
        d = clip.save(out / w.dataset / w.sequence_id / f"{w.frame_indices[0]:07d}")
        print(f"[{k + 1}/{len(windows)}] {d}")


def cmd_infer(args: argparse.Namespace) -> None:
    from robot.extractors.infer import run_sequence_inference

    run_sequence_inference(
        dataset=args.dataset,
        sequence_id=args.sequence,
        extractor=args.extractor,
        start=args.start,
        max_frames=args.max_frames,
        stride=args.stride,
        chunk_size=args.chunk_size,
        camera_mode=args.camera_mode,
        device=args.device,
        n_steps=args.n_steps,
        t_start_mode=args.t_start_mode,
        anchor_wrist=args.anchor_wrist,
        off_axis=args.off_axis,
        run_name=args.run_name,
    )


def cmd_viewer(args: argparse.Namespace) -> None:
    import uvicorn

    from robot.viewer.app import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="robot")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status").set_defaults(fn=cmd_status)

    s = sub.add_parser("index")
    s.add_argument("--dataset", default="all", choices=["all", *ADAPTERS])
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("export", help="write clips in the standard on-disk format")
    s.add_argument("--dataset", required=True, choices=list(ADAPTERS))
    s.add_argument("--out", required=True)
    s.add_argument("--query", default=None, help="substring filter on sequence id or tags")
    s.add_argument("--require", nargs="*", default=[], help="flags, e.g. has_hand_pose has_object_pose")
    s.add_argument("--limit", type=int, default=1, help="max sequences")
    s.add_argument("--max-clips", type=int, default=0)
    s.add_argument("--clip-len", type=int, default=32)
    s.add_argument("--fps", type=float, default=None, help="resample rate (default: native)")
    s.add_argument("--stride-s", type=float, default=None)
    s.add_argument("--sampling", choices=["sliding", "actions"], default="sliding")
    s.add_argument("--resize", type=int, default=None, help="short side in pixels")
    s.add_argument("--center-crop", type=int, nargs=2, default=None, metavar=("W", "H"))
    s.add_argument("--modalities", nargs="*", default=["rgb"],
                   help="on-request modalities to export, e.g. rgb depth seg audio imu gaze scene")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("prepare", help="pre-build slow per-sequence caches (EPIC GoPro IMU and VISOR masks, HOI4D meshes)")
    s.add_argument("--dataset", default="epic_kitchens", choices=list(ADAPTERS))
    s.add_argument("--workers", type=int, default=2, help="parallel files (the data disk is an HDD)")
    s.set_defaults(fn=cmd_prepare)

    sub.add_parser("modalities", help="which modalities each indexed dataset has").set_defaults(fn=cmd_modalities)

    from robot.extractors.infer import DEFAULT_CHUNK_SIZE, SUPPORTED_CLI_EXTRACTORS

    s = sub.add_parser("infer", help="run chunked pose inference on one sequence for the viewer")
    s.add_argument("--dataset", required=True, choices=list(ADAPTERS))
    s.add_argument("--sequence", required=True, help="sequence_id from the dataset index")
    s.add_argument("--extractor", default=None, choices=list(SUPPORTED_CLI_EXTRACTORS),
                   help="default: wilor_stablehand_wrist on hoi4d, wilor_stablehand elsewhere")
    s.add_argument("--start", type=int, default=0, help="start frame index (inclusive)")
    s.add_argument("--max-frames", type=int, default=None, help="max raw frames from --start (omit = full video)")
    s.add_argument("--stride", type=int, default=1, help="frame sampling stride (1 = native fps)")
    s.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                   help=f"frames per saved window (default {DEFAULT_CHUNK_SIZE}; 0 = single pass; "
                        "StableHand runs each window independently)")
    s.add_argument("--camera-mode", default="auto", choices=["auto", "oracle", "identity"])
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--n-steps", type=int, default=20, help="StableHand diffusion steps")
    s.add_argument("--t-start-mode", default="min_all", choices=["min_all", "min_detected"])
    s.add_argument("--anchor-wrist", action="store_true",
                   help="shift StableHand's wrist path to WiLoR's median position (removes its constant offset)")
    s.add_argument("--off-axis", action=argparse.BooleanOptionalAction, default=None,
                   help="correct WiLoR's orientation and depth for hands away from the image centre "
                        "(default: on for wilor, off for wilor_stablehand*; turns on --anchor-wrist "
                        "for wilor_stablehand_wrist)")
    s.add_argument("--run-name", default=None, help="optional run directory suffix")
    s.set_defaults(fn=cmd_infer)

    s = sub.add_parser("viewer")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=cmd_viewer)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
