# Reproduction guide

## Inspect saved results without a GPU

All aggregate tables, locked protocol JSONs, and research figures are committed at the repository root.

- Use [02_per_domain_metrics.csv](../results/02_per_domain_metrics.csv): select primary scope and default rule, exclude ProGAN, average AP over the remaining 12 domains separately for each model, multiply by 100, and subtract `B3` from `clean_42_39987` to recover the **17.1811-point** gap.
- Use [00_main_results_percent.csv](../results/00_main_results_percent.csv) for pre-formatted seed-42 percentages.
- Use [06_seed_summary.csv](../results/06_seed_summary.csv) for three-seed averages and low-data (`n = 400`) summaries.
- Use [09_paired_model_differences.csv](../results/09_paired_model_differences.csv) for paired source-group bootstrap intervals.
- Use [17_robustness_confidence_intervals.csv](../results/17_robustness_confidence_intervals.csv) for robustness contrasts across the six unseen domains.
- Inspect [split_summary.json](../results/protocols/split_summary.json), [evaluation_summary.json](../results/protocols/evaluation_summary.json), and [environment.json](../results/protocols/environment.json) for locked protocol identifiers and recorded Colab versions.

## Experiment dependencies (Google Colab)

The sanitized [master notebook](../notebooks/CSE429_Beyond_ProGAN_GPU.ipynb) (27 cells, outputs stripped) resumes from prepared Google Drive artifacts below `/content/drive/MyDrive/CSE429`. **A fresh clone alone cannot re-run the full training or evaluation pipeline.** Cell 1 expects the `phase1` and `phase2a` outputs for `train_0d1040db24b43592`. Recover the original training archive (`progan40k_f287cf3c3e_42.zip`) before rerunning extraction — a folder of unpacked images does not satisfy an archive digest check.

| Cells | Purpose |
|---|---|
| 1–5 | Stage inputs, screen overlap, lock groups and fit baselines |
| 6–8 | Fit probes, compare training sizes and fine-tune ResNet-50 |
| 9–10 | Freeze models and select thresholds on calibration data |
| 11–14 | Score test images, estimate uncertainty and audit metadata |
| 15–18 | Evaluate paired corruptions and bootstrap differences |
| 19–21 | Analyze errors and export figures and tables |
| 22–26 | Back up assets and check restored decisions |

The locked run uses **39,987 training**, **3,980 selection**, and **3,985 calibration** images. Test evaluation covers **31,996 entries** with **25,953 distinct pixel IDs**. Preserve shared source groups across domains during resampling. Cell 12 flags in `evaluation_summary.json` describe the state before later bootstrap and robustness cells completed; Tables 09 and 17 provide the final estimates. Recomputing bootstrap intervals requires per-image scores and group IDs, which are excluded from Git.

### Earlier preparation scripts and missing prerequisites

Four Colab preparation scripts are preserved under `scripts/` (in execution order from the repository root):

1. [01_prepare_features.py](../scripts/01_prepare_features.py) — pins OpenAI CLIP `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`, fetches seven ProGAN training volumes from `sywang/CNNDetection` (~75 GB download, ~165 GB free local disk for a cold start), unpacks the nested `progan_train.zip`, excludes exact duplicates, builds `progan40k_f287cf3c3e_42.zip`, and caches CLIP features.
2. [02_verify_features.py](../scripts/02_verify_features.py) — CPU integrity verification of the Phase 1 feature cache and manifests.
3. [03_audit_pixels.py](../scripts/03_audit_pixels.py) — decodes all 48,000 development images, computes exact pixel hashes and radius-4 pHash candidates, caches `progan_val_f287cf3c3e.zip`, and writes `phase2a/.../audit_v1/`.
4. [04_pack_heldout.py](../scripts/04_pack_heldout.py) — prepares held-out test pixel archives and screens overlap against Phase 2A hashes. Requires the authors' `diffusion_datasets.zip` release archive (can also be supplied locally at `/content/drive/MyDrive/CSE429/diffusion_datasets.zip`).

Users who already hold the verified Drive archives and caches should skip all four preparation scripts. **These reconstructed standalone scripts have not been re-run end-to-end on the full dataset.** Stop on any manifest, digest, or split mismatch.

## Local demonstration (Windows, offline)

The public code under `demo/` includes the web server, inference engine, pinned OpenAI CLIP image-encoder source ([model.py](../demo/vendor_clip/model.py), [MIT LICENSE](../demo/vendor_clip/LICENSE), [ATTRIBUTION.md](../demo/vendor_clip/ATTRIBUTION.md)), verification script, and PowerShell launcher.

### Public code vs. team-only local assets

**A clean clone cannot run live inference without the team-only local model assets.** Trained weights, pretrained backbones, raw evaluation scores, and private example images are excluded from Git via `.gitignore`. To enable live inference, obtain these local files separately and place them under `<assets-root>/Original_Drive/`:

- `Original_Drive/final_backup_v1/CSE429_Final_Models_v1.zip` (SHA-256 `1805995b06a5cfe705c22259d1de45ebc0c396ce2c47d103351a5cc5bc6cd137`)
- `Original_Drive/final_backup_v1/pretrained/ViT-L-14.pt` (SHA-256 `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`) and `pretrained_manifest.json`
- `Original_Drive/final_backup_v1/deployment/inference_config.json`, `demo_sample_manifest.csv`, and `demo_samples/` (18 local examples)
- *For reference consistency verification only:* `Original_Drive/master/train_0d1040db24b43592/v1/locked_f5c479837b0d7662/evaluation_v1/test_v1/test_scores.csv`

Without those assets, the demo starts cleanly in clearly labeled **Fallback Mode** / unavailable state rather than claiming live inference.

### Virtual environment bootstrap (Windows PowerShell)

Create an isolated virtual environment at `.venv/` using the pinned package list in [requirements.txt](../requirements.txt):

```powershell
python -m venv .\.venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r .\requirements.txt
```

`demo/config.py` resolves `Original_Drive/` in order:
1. `$env:CSE429_WORKSPACE_ROOT` (if set),
2. repository root (`./Original_Drive/`, gitignored),
3. parent directory (`../Original_Drive/`, for sibling-folder workspaces).

### Verify 36/36 reference decision consistency

Run from the repository root:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:CSE429_WORKSPACE_ROOT = "<path-containing-Original_Drive>"  # omit if Original_Drive is at repo root or parent
.\.venv\Scripts\python.exe -m demo.verify_demo_18 --device auto
```

On the tested Windows laptop (Python `3.15.2`, `torch==2.14.1+cu130`, NVIDIA RTX 3050 4 GB VRAM), [verify_demo_18.py](../demo/verify_demo_18.py) matched **36 / 36** default decisions across two models and 18 local examples. This checks decision consistency only — it is **not** a generalization accuracy estimate. The separate Colab reload test also evaluated `9-NN` and observed one calibrated boundary disagreement.

### Launch the Phase 3 offline demo

```powershell
$env:CSE429_WORKSPACE_ROOT = "<path-containing-Original_Drive>"  # omit if Original_Drive is at repo root or parent
powershell -ExecutionPolicy Bypass -File .\demo\launch_demo.ps1
```

Open `http://127.0.0.1:8000`. The first prediction includes lazy model loading (~9 s cold on RTX 3050; warm predictions run in tens of milliseconds). Press `Ctrl+C` in the terminal to stop.

### Runtime architecture note

The Phase 3 server (`demo/app.py`) uses a threaded loopback HTTP server (`SafeThreadingHTTPServer` with `Connection: close` and cached instant `/api/health`) paired with a single persistent daemon worker (`SingleThreadInferenceWorker` in `demo/inference.py`) that executes all PyTorch/CUDA/NumPy/Pillow work sequentially via `queue.Queue`. This prevents browser connection stalls while preserving Windows/Python 3.15 thread safety. Earlier Phase 2 single-threaded `HTTPServer` notes are historical.
