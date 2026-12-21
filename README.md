# Beyond ProGAN — AI-Generated Image Detection
**CSE 429 · Computer Vision and Pattern Recognition · E-JUST · Dr. Ahmed Gomaa**

Can a detector trained on ProGAN recognize images from generators it never saw during downstream training?

A frozen CLIP ViT-L/14 encoder with a linear classifier achieved **96.91% macro average precision** across 12 unseen domains. A fully fine-tuned ResNet-50 achieved **79.73%**. Both scored above 99.98% AP on ProGAN. The unseen domains reveal the difference.

[Compare the detectors](docs/Comparison.md) · [Understand failures](docs/Discussion.md) · [Inspect the experiment](notebooks/CSE429_Beyond_ProGAN_GPU.ipynb) · [Reproduce & run the demo](docs/Reproduction.md)

![ProGAN and unseen-domain average precision for the main detectors](figures/01_seen_vs_unseen.png)

## Team
- Asser Alaa
- Mohamed Ehab Mohamed Elsaadany
- Hussein Youssef

## What the comparison measures

Fake is the positive class. AP evaluates ranking. Balanced accuracy (BA) averages real and fake recall at a fixed threshold. Each unseen domain receives equal weight. The primary comparison uses seed 42 and default thresholds.

| Detector | ProGAN AP | Unseen AP | Unseen BA | Fake recall |
|---|---:|---:|---:|---:|
| Clean CLIP linear probe | 99.9998% | 96.91% | 89.02% | 82.55% |
| Augmented CLIP linear probe | 99.9996% | 95.40% | 83.67% | 69.18% |
| CLIP 1-NN | 99.9771% | 92.40% | 83.48% | 79.58% |
| Fine-tuned ResNet-50 | 99.9868% | 79.73% | 62.82% | 27.66% |
| Frozen ResNet-50 linear probe | 97.7503% | 76.43% | 66.17% | 42.47% |
| File metadata only | 52.8713% | 84.23% | 66.05% | 51.45% |

[All nine methods](results/00_main_results_percent.csv) · [Paired comparisons](results/09_paired_model_differences.csv) · [Protocol JSONs](results/protocols/) · [Figure captions](figures/figure_captions.csv)

The seed-42 AP gap was **17.18 percentage points** (pointwise 95% paired source-group bootstrap interval 15.70–18.53). This interval conditions on the observed domains and trained models. Across three independent probe seeds, mean Clean CLIP AP reached 96.94% with 39,987 downstream examples and 94.18% with only 400. ResNet-50 was trained once.

## Where the detectors fail

- On Guided, Clean CLIP missed 538 of 1,000 generated images at the default threshold despite 88.50% AP.
- Across six unseen domains and ten corruptions, augmentation improved mean corrupted AP by 1.43 points while reducing default BA by 2.72 points. Performance depended on the transformation.
- In eight domains, real files were JPEG and generated files were PNG. The image models consume decoded pixels, but encoding artifacts may remain. Architecture, pretraining and training strategy also differ between models.

## Run the local comparison

The Windows demo compares **`CLIP ViT-L/14`** and **`Fine-tuned ResNet-50`** on one image completely offline on `127.0.0.1:8000`. Follow [docs/Reproduction.md](docs/Reproduction.md) for environment and local asset setup. Trained weights and private examples are excluded from Git. Both models label a nonnegative raw decision score as AI-generated; scores are uncalibrated signed margins, not probabilities, and their magnitudes are not comparable across models.

## Prerequisites, tested setup & reproducibility limits

- **Required external model weights (excluded from Git):** Live inference requires `CSE429_Final_Models_v1.zip`, pretrained OpenAI CLIP `ViT-L-14.pt`, and local deployment config/samples under `Original_Drive/final_backup_v1/` (resolved via `$env:CSE429_WORKSPACE_ROOT`, `./Original_Drive/`, or `../Original_Drive/`). Without these local files, a clean clone cannot run live inference and starts in clearly labeled fallback/unavailable mode.
- **Dataset availability & prerequisites:** Public benchmark sources are Hugging Face `sywang/CNNDetection` (revision `f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2`, ~75 GB ProGAN training volumes plus testsets) and the UniversalFakeDetect `diffusion_datasets.zip` release. Full Colab re-extraction requires ~165 GB free scratch disk and prepared Google Drive artifacts under `/content/drive/MyDrive/CSE429` (`phase1` / `phase2a`, including `progan40k_f287cf3c3e_42.zip`).
- **Tested local demo configuration:** Verified offline on Windows 11, Python `3.15.2`, `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM). Matched **36 / 36** default reference decisions across 18 local examples (`demo/verify_demo_18.py`) and passed offline browser acceptance checks (`demo/launch_demo.ps1`).
- **Limitations of end-to-end reproducibility:** A clean clone alone cannot re-run full model training, paired bootstrap resampling (requires excluded per-image scores and group IDs), or live inference without external datasets and weights. Reconstructed preparation scripts (`scripts/01_prepare_features.py` to `04_pack_heldout.py`) have not been re-run end-to-end on the full dataset, and `progan40k_f287cf3c3e_42.zip` must be recovered or rebuilt before re-running Cell 7 extraction.

## Repository structure

- `docs/` — [Comparison](docs/Comparison.md), [Discussion](docs/Discussion.md), and [Reproduction](docs/Reproduction.md)
- `notebooks/` — sanitized [master experiment notebook](notebooks/CSE429_Beyond_ProGAN_GPU.ipynb) (27 cells, outputs stripped)
- `scripts/` — Colab [preparation scripts](scripts/) (`01_prepare_features.py` to `04_pack_heldout.py`)
- `demo/` — offline localhost Phase 3 demo ([app.py](demo/app.py), launcher, verification script, pinned CLIP image-encoder source & MIT license)
- `results/` — 29 aggregate CSV tables and [protocols/](results/protocols/) (8 locked protocol JSONs + Colab `environment.json`)
- `figures/` — 11 research figure PNGs and [figure_captions.csv](figures/figure_captions.csv) (includes reviewed Figure 11 caption)
- `requirements.txt` — pinned Windows/CUDA demo dependencies
- `report/`, `poster/`, `slides/`, `reviews/` — course submission folders (currently empty `.gitkeep` placeholders)

*Earlier exploratory team branches and commits remain preserved in Git history.*

## Research basis

This project reproduces and extends the approach of [Ojha, Li and Lee, CVPR 2023](https://github.com/WisconsinAIVision/UniversalFakeDetect) (*Towards Universal Fake Image Detectors That Generalize Across Generative Models*). We trained our own classifiers on a reduced dataset using [OpenAI CLIP](https://github.com/openai/CLIP), TorchVision ResNet-50, and public benchmark data from [CNNDetection](https://github.com/PeterWang512/CNNDetection) and UniversalFakeDetect. The study does not establish reliability on arbitrary real-world images.
