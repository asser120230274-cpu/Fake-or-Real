cat << 'EOF' > README.md
# Fake or Real: Beyond ProGAN

CSE 429, Computer Vision and Pattern Recognition, E-JUST, Fall 2026. Instructor: Dr. Ahmed Gomaa.

**Team:** Asser Alaa (120230274) · Mohamed Ehab Mohamed Elsaadany (120230060) · Hussein Youssef (120230244)

## Problem

Input: an RGB image. Output: a score and a label, real or AI-generated (higher score means stronger evidence of generation).

**Research question:** can a detector trained only on real images and ProGAN outputs recognize fakes from generators it has never seen?

## Paper implemented

Ojha, Li and Lee, *Towards Universal Fake Image Detectors That Generalize Across Generative Models*, CVPR 2023 (single paper approved by the instructor). Official code: https://github.com/WisconsinAIVision/UniversalFakeDetect

This is a controlled, smaller-scale reproduction with a different training set size, preprocessing and optimization than the paper. The comparison with the paper uses the 12 domains both studies share (report, Table 2 and Table 3).

## What we compared

| Model | Description |
|---|---|
| Clean CLIP | Frozen CLIP ViT-L/14 (768 features) + linear head (769 parameters), seeds 42, 123, 2026 |
| Augmented CLIP | Same probe, trained with flips, blur and JPEG views |
| CLIP k-NN | Exact cosine nearest neighbor, k = 1, 3, 5, 9 |
| ResNet-50 | Frozen ImageNet features + linear head, and a fully fine-tuned network (6 epochs, seed 42) |
| Metadata baseline | Logistic regression on image size, aspect ratio, file format and bytes per pixel |

## Data and protocol

| Split | Images | Use |
|---|---|---|
| Train | 39,987 | Fit models |
| Selection | 3,980 | Choose learning rates and checkpoints |
| Calibration | 3,985 | Choose thresholds (ProGAN only) |
| Test | 31,996 | ProGAN (8,000) + 12 unseen domains (23,996) |

Sources: ProGAN training and validation archives, CNNDetection test sets and the authors' diffusion release (see the UniversalFakeDetect repository for download instructions). Duplicates were screened with decoded-pixel comparison and perceptual hashes; 48 development records were excluded and 4 duplicate test entries removed. Splits were frozen before testing.

**Datasets are not stored in this repository.** Check each dataset's terms before redistributing any images.

## Results

Equal-weight means over the 12 unseen domains. Probes use seed 42; BA = balanced accuracy at the default threshold.

| Method | AP (%) | BA (%) |
|---|---|---|
| Metadata | 84.23 | 66.05 |
| Frozen ResNet-50 | 76.43 | 66.17 |
| Fine-tuned ResNet-50 | 79.73 | 62.82 |
| CLIP 1-NN | 92.40 | 83.48 |
| **Clean CLIP** | **96.91** | **89.02** |
| Augmented CLIP | 95.40 | 83.67 |

Across three seeds, clean CLIP reached **96.94% AP** and **89.18% BA**, and beat the fine-tuned ResNet-50 by 17.22 points of AP (paired 95% interval 15.74 to 18.56).

Main findings:

- Frozen CLIP features transfer far better than a fine-tuned CNN, which reached 99.99% AP on ProGAN but caught only 27.66% of unseen fakes at its default threshold.
- High AP hides decision errors: clean CLIP missed 538 of 1,000 Guided fakes at the default cutoff, and calibrating the threshold on ProGAN did not help (BA 89.02% to 88.68%).
- Augmentation raised AP by 1.43 points over ten corruption settings but lowered default BA by 2.72 points.
- Metadata alone reached 84.23% AP (real files are JPEG and fakes PNG in eight non-GAN domains), so we do not claim the detectors found generation artifacts alone.

Full tables are in `results/` and the full discussion is in `report/`.

### Sanity check with the paper's released weights

Member 2 ran the paper's released linear classifier (`pretrained_weights/fc_weights.pth`) on a separate 2,000-image ProGAN sample (1,000 real, 1,000 fake). This is a pipeline check, not a transfer test, and is **not** part of the 12-domain table above. Outputs are in `results/pretrained/`.

| Condition | Accuracy |
|---|---|
| Clean | 99.85% |
| JPEG quality 90 / 70 / 50 | 99.15% / 98.30% / 97.80% |
| Gaussian blur σ = 1 / 2 / 3 | 99.50% / 96.00% / 88.90% |

A random-guess baseline on the same images scored 51.6%.

## Repository layout
