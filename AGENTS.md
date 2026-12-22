## Machine

- Read `CURRENT_MACHINE.md` first. It's a per-machine file, untracked via
  the shared `.gitignore`, that gives this machine's hardware, its role, and the fleet layout
  (macmini, thinkbook, amdserver). Datasets live on amdserver.

## Git

- Work only on `main`. Don't create feature branches or worktrees; commit straight to
  `main`. The old `data-modalities` and `revert-viewer-upgrade` branches are merged and
  no longer used.

## Worklog

- Append decisions and results to the bottom of `WORKLOG.md` with `cat >> WORKLOG.md`
  (oldest entry first). Start each entry with `## YYYY-MM-DD - title`, keep it under
  ~20 lines, and put long detail in a report under the run directory (`runs/<id>/`) or
  `results/` that the entry links to.
- Log every decision that changes code, defaults, or the experiment plan, and every
  experiment result (run id, config delta, WER, what it rules in/out).
- Never read `WORKLOG.md` or any file over ~300 lines in full. Read the newest entries
  from the bottom up:

```bash
grep -n '^## ' WORKLOG.md | tail -15                                  # index of recent entries
tac WORKLOG.md | awk '/^## /{if(++n==2){print; exit}} {print}' | tac  # last 2 entries in full
sed -n '120,150p' WORKLOG.md                                         # one entry by line range
grep -n -i 'projector' WORKLOG.md docs/worklog_archive/*.md | tail   # older history by keyword
```

## Code

- Package `robot` (`src/robot`); layout in `docs/ARCHITECTURE.md`, data schema in
  `docs/DATA_FORMAT.md`. Data and the GPU (RTX 5060 Ti 16 GB, CUDA) are on amdserver: edit
  anywhere, push with `scripts/sync_to_server.sh`, then run `uv run pytest -q` there.
- The environment is managed by uv (`pyproject.toml` + committed `uv.lock`, env in `.venv`).
  Add dependencies with `uv add`, not pip. Baseline wrappers (`stablehand`, `wilor`) call
  their own conda envs under `~/miniforge3/envs/`; leave those as they are.
- Dataset raw layouts are known only to `src/robot/data/adapters/`; everything else uses
  `Clip`/`Annotations`. Rebuild indexes (`robot index`) after data changes.

## Storage formats

- Exact values stay lossless, and compressed losslessly where possible: training and evaluation
  inputs (source video, depth in mm, masks and label ids, poses, MANO parameters, camera
  intrinsics, IMU, timestamps), model predictions, metrics, and checkpoints. Use
  `np.savez_compressed`, 16-bit PNG or gzip, and never decode and re-encode the source video.
- Everything that is only looked at uses small lossy files: WebP (quality about 80) for figures,
  previews and thumbnails.
