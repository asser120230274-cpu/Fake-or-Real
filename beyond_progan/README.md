# Beyond ProGAN

CSE 429 • Controlled reproduction and extensions of [Ojha, Li and Lee, CVPR 2023](https://arxiv.org/abs/2302.10174).

We train on ProGAN and evaluate a frozen CLIP ViT-L/14 representation against frozen and fully fine-tuned ImageNet ResNet-50 baselines. Higher scores predict fake. ProGAN is reported separately.

| Method | Unseen macro AP (%) | Default balanced accuracy (%) |
|---|---:|---:|
| Fine-tuned ResNet-50 | 79.73 | 62.82 |
| CLIP 1-NN | 92.40 | 83.48 |
| Clean CLIP, three-seed mean | 96.94 | 89.18 |
| Augmented CLIP, three-seed mean | 95.63 | 83.66 |

![Generalization comparison for seed 42](figures/01_seen_vs_unseen.png)

## Reading the evidence

[Main table](results/00_main_results_percent.csv) uses seed 42. [Seed summary](results/06_seed_summary.csv) uses seeds 42, 123 and 2026. The primary measure weights 12 unseen domains equally. Shared source groups are resampled jointly in 1,000 paired bootstrap replicates. Intervals describe the observed domains conditional on the fitted models.

Training used 39,987 records, selection used 3,980, and threshold calibration used 3,985. The test contains 31,996 entries for 25,953 pixel IDs. The [robustness analysis](results/16_robustness_progan.csv) separates ProGAN from [six unseen domains](results/12_robustness_unseen_macro.csv). Across ten transformations, augmented probes gained 1.43 AP points on corrupted inputs but lost 2.72 default BA points compared with clean probes.

The experiment uses a reduced training set and one CNN seed. Encoded bytes per pixel predict labels in several domains. Compression artifacts and pretraining overlap remain possible confounds. An 18-image reload test reproduced 234/234 default decisions and 233/234 calibrated decisions. One 9-NN vote changed after feature re-extraction. Cached retrieval reproduced the original vote.

## Reproduction in Colab

[Master notebook](notebooks/Beyond_ProGAN.ipynb) contains the experiment cells. Mount Drive at /content/drive and use a GPU for feature extraction and model fitting. Existing project users with the verified archives and caches can skip all four preparation scripts. Keep the original Drive folder structure. For a fresh build use a separate Drive workspace and run these lines in order from this directory in Colab using IPython. Check source access and usage rights first.

    %run scripts/01_prepare_features.py
    %run scripts/02_verify_features.py
    %run scripts/03_audit_pixels.py
    %run scripts/04_pack_heldout.py

The first script may fetch seven training volumes totaling about 75 GB and needs about 165 GB of free local disk for a cold start. It extracts the nested ZIP and creates the 40k pilot cache. The obsolete pilot fit is omitted. The fourth script requires the authors' release archive, which may also be supplied as MyDrive/CSE429/diffusion_datasets.zip. External availability and exact image decoding depend on the source and environment. Stop on any manifest or split mismatch. The reconstructed preparation scripts have not been rerun end to end on the full dataset.

Run master cells 1–5 for the audit and locked baselines, 6–10 for training and calibration, 11–14 for evaluation, 15–19 for robustness and errors, and 20–24 for exports. Cells 25–26 are historical diagnostics tied to the original archive checksum and one specific discrepancy. Skip these on independent runs. Original data, private backups and checkpoints are excluded. See the environment snapshot for recorded package versions. The notebook installs the pinned CLIP revision.

