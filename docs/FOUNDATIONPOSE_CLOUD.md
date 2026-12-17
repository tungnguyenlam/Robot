# FoundationPose Cloud Runbook (Month 2 Decoupled HOI Baseline)

This runbook produces the **FoundationPose + StableHand** decoupled HOI baseline on HOI4D rigid sequences:
1. **Export** rigid HOI4D clips + FoundationPose assets on `amdserver` (`scripts/export_month2_split.py`).
2. **Run FoundationPose** (`NVlabs/FoundationPose`, CUDA + `nvdiffrast`) on **Kaggle** or **Google Colab** NVIDIA GPU (`scripts/run_foundationpose_remote.py`).
3. **Pull & Merge** predicted object 6-DoF (`T_cam_obj`) with local StableHand hand predictions (`scripts/merge_predictions.py`).
4. **Evaluate** jointly on `amdserver` (`scripts/eval_baseline.py --use-cache`).

---

## 0. Cloud CLI Status on `amdserver` (checked 2026-12-06)

| Cloud | CLI / Dispatcher | Auth Status | Notes |
|---|---|---|---|
| **Kaggle** | `/home/nguyenlt/miniforge3/bin/kaggle`, `kaggle-dispatch`, `kaggle-interactive` | **Authenticated & ready** (`kaggle kernels list --mine` succeeds) | Free Dual Tesla T4 (`NvidiaTeslaT4`, 2×15 GB) or P100 (`NvidiaTeslaP100`, 16 GB), 30 hrs/week, ~20 GB `/kaggle/working`. |
| **Google Colab** | `/home/nguyenlt/.local/bin/colab`, `colab-dispatch` | **Needs one-time interactive OAuth** (`colab sessions` prompts for browser auth code; ADC file exists at `~/.config/gcloud/application_default_credentials.json` without active `colab-cli` token) | Run `colab sessions` (or `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`) interactively once to authorize. |

---

## 1. Export HOI4D Rigid Splits on `amdserver`

```bash
# Smoke split (3 rigid sequences, 64 frames each)
/home/nguyenlt/miniforge3/envs/egograph/bin/python scripts/export_month2_split.py \
    --split hoi4d_smoke --rigid-only --max-frames 64 \
    --out /hdd/Robot/exports/m2_hoi4d_smoke_rigid

# Validation split (30 rigid sequences, 128 frames each)
/home/nguyenlt/miniforge3/envs/egograph/bin/python scripts/export_month2_split.py \
    --split hoi4d_val --rigid-only --max-frames 128 \
    --out /hdd/Robot/exports/m2_hoi4d_val_rigid
```

Each sequence directory `<out>/clips/hoi4d/<sequence_id>/<first_frame:07d>/` contains both `egoformat-v1.1` (`meta.json`, `annotations.npz`, `frames/`, `depth/`, `seg/`, `meshes/`) and FoundationPose-ready assets (`cam_K.txt`, `mesh.obj`, `first_mask.png`, `rgb/*.png`, `depth/*.png`), indexed by `<out>/manifest.json` (including `init_frame_idx` — the first frame where object mask ID `1` is visible).

### Pack a lightweight upload archive (FoundationPose assets only)

To minimize upload size to Colab/Kaggle, pack only `manifest.json` and the files FoundationPose reads (`cam_K.txt`, `mesh.obj`, `first_mask.png`, `rgb/`, `depth/`, `meta.json`, `annotations.npz`):

```bash
tar -C /hdd/Robot/exports -cf /tmp/m2_hoi4d_smoke_rigid.tar \
    --exclude='frames' --exclude='seg' --exclude='meshes' \
    m2_hoi4d_smoke_rigid
```

---

## 2. Run FoundationPose on Cloud NVIDIA GPU

`scripts/run_foundationpose_remote.py` is **100% self-contained** (no `robot` package dependency). It reads `<export_dir>/manifest.json`, runs `FoundationPose.register` at `init_frame_idx` and `track_one` across all frames (forward and backward if `init_frame_idx > 0`), supports `--resume` across disconnects, and writes directly to `egoformat-v1.1` prediction cache format.

### Option A — Kaggle GPU (Batch Kernel + Private Dataset, Verified for PyTorch 2.11 / CUDA 13.0)

Kaggle's current GPU image ships **PyTorch 2.11 + CUDA 13.0** on Dual Tesla T4 (`sm_75`; `NvidiaTeslaP100` is retired and CUDA 13.0 drops `sm_60`). Use a private Kaggle dataset (`kaggle datasets create -r tar -t`) mounted read-only at `/kaggle/input/datasets/<user>/<slug>/` and clone/build FoundationPose in `/tmp/` so `/kaggle/working/` stays clean for `fp_preds.tar.gz`.

Key build/runtime fixes verified on Kaggle CUDA 13.0:
1. **`nvdiffrast`:** set `TORCH_CUDA_ARCH_LIST="7.5"` and install with `pip install --no-build-isolation --no-deps git+https://github.com/NVlabs/nvdiffrast.git`.
2. **`pytorch3d`:** `pytorch3d@stable` fails compiling C++ extensions against PyTorch 2.11/CUDA 13.0, and FoundationPose inference only calls two pure-PyTorch functions (`so3_exp_map`, `rotation_6d_to_matrix` in `pytorch3d.transforms`). Clone `facebookresearch/pytorch3d` to `/tmp/pytorch3d`, add it to `PYTHONPATH`, and comment out the unused `from pytorch3d.renderer...` / `from pytorch3d.structures...` lines in `FoundationPose/Utils.py`.
3. **`mycpp`:** install `apt-get install -y libeigen3-dev libboost-system-dev libboost-program-options-dev ninja-build` and pass `-Dpybind11_DIR=$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')` to `cmake`.
4. **Pretrained weights:** download from HuggingFace mirror `gpue/foundationpose-weights` (`huggingface_hub.snapshot_download`) into `FoundationPose/weights/` (avoids Google Drive `gdown` rate limits).
5. **`Utils.py:613` dtype mismatch:** patch `projected = (K@pts.reshape(-1,3).T).T` to `projected = (K.to(dtype=pts.dtype, device=pts.device)@pts.reshape(-1,3).T).T` so float32 `K` and float64 `pts` match under PyTorch 2.11.
6. **64-frame alignment & Dual-T4 sharding:** pass `--max-frames 64` to match `wilor`/`wilor_stablehand` runs, and `--shard 0/2` / `--shard 1/2` across `CUDA_VISIBLE_DEVICES=0` and `1`.

```bash
# Example: run on Kaggle GPU (omit machine_shape in kernel-metadata.json, set enable_gpu: true)
python3 /tmp/run_foundationpose_remote.py \
    --export-dir /kaggle/input/datasets/<user>/hoi4d-m2-val-rigid-64f \
    --out-preds /tmp/fp_preds \
    --fp-repo /tmp/FoundationPose \
    --max-frames 64 --shard 0/2
```

### Option B — Google Colab GPU (`T4` or `L4`, after one-time OAuth)

```bash
# One-time auth (interactive browser prompt):
colab sessions

# Provision managed session
colab new -s fp-hoi4d --gpu L4

# Upload script + export tarball
colab upload -s fp-hoi4d scripts/run_foundationpose_remote.py /content/
colab upload -s fp-hoi4d /tmp/m2_hoi4d_smoke_rigid.tar /content/

# Setup & run (non-interactive)
colab console -s fp-hoi4d <<'REMOTE'
set -euo pipefail
cd /content
tar -xf m2_hoi4d_smoke_rigid.tar
if [ ! -d FoundationPose ]; then
  git clone --depth 1 https://github.com/NVlabs/FoundationPose.git
  pip install -q trimesh open3d omegaconf joblib scikit-image einops timm kornia gdown \
      git+https://github.com/NVlabs/nvdiffrast.git
  gdown --folder https://drive.google.com/drive/folders/1DFezOAX0taomsPOagsMWi-Felixofedv -O FoundationPose/weights
  (cd FoundationPose && bash build_all.sh)
fi
python3 /content/run_foundationpose_remote.py \
    --export-dir /content/m2_hoi4d_smoke_rigid \
    --out-preds /content/fp_preds_smoke \
    --fp-repo /content/FoundationPose
REMOTE

# Download predictions and ALWAYS stop the session to avoid idle compute burn
colab download -s fp-hoi4d /content/fp_preds_smoke runs/fp_hoi4d_smoke/predictions
colab stop -s fp-hoi4d
```

---

## 3. Merge with StableHand & Evaluate on `amdserver`

Once FoundationPose predictions are downloaded (e.g. `runs/fp_hoi4d_val/predictions`):

```bash
# 1. Merge StableHand hands + FoundationPose objects
/home/nguyenlt/miniforge3/envs/egograph/bin/python scripts/merge_predictions.py \
    --hands runs/<stablehand_run>/predictions \
    --objects runs/fp_hoi4d_val/predictions \
    --out runs/fp_plus_stablehand_hoi4d_val/predictions

# 2. Evaluate jointly on HOI4D (computes hand, object RRE/RTE/ADD-S, PD, and Contact-F1)
/home/nguyenlt/miniforge3/envs/egograph/bin/python scripts/eval_baseline.py \
    --use-cache runs/fp_plus_stablehand_hoi4d_val/predictions \
    --split hoi4d_val --max-frames 128 --no-frames \
    --run-name fp-plus-stablehand-hoi4d-val
```

---

## 4. Local Dry-Run / Mock Verification (No CUDA)

Test the entire export → remote runner → merger → `eval_baseline.py` pipeline on `amdserver`:

```bash
/home/nguyenlt/miniforge3/envs/egograph/bin/python scripts/run_foundationpose_remote.py \
    --export-dir /hdd/Robot/exports/m2_hoi4d_smoke_rigid \
    --out-preds /tmp/fp_mock_preds --mock --no-resume

/home/nguyenlt/miniforge3/envs/egograph/bin/python scripts/merge_predictions.py \
    --hands /hdd/Robot/exports/m2_hoi4d_smoke_rigid/clips \
    --objects /tmp/fp_mock_preds \
    --out /tmp/fp_merged_preds --intersection-only
```
