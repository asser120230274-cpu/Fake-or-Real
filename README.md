# Beyond ProGAN

**Cross-Generator Generalization and Robustness of AI-Generated Image Detectors**

CSE 429 · Computer Vision and Pattern Recognition · E-JUST · Fall 2026 · Dr. Ahmed Gomaa

Mohamed Ehab Mohamed Elsaadany · Asser Alaa · Hussein Youssef

[**Read the report**](report/Beyond_ProGAN_Report_v2.pdf) · [Poster](poster/Beyond_ProGAN_Poster_v2.pdf) · [Slides](slides/Beyond_ProGAN_Presentation_v3.pdf) · [PowerPoint](slides/Beyond_ProGAN_Presentation_v3.pptx) · [Proposal](proposal/CSE429_Proposal.pdf)

## Can a detector trained on ProGAN recognize images from unseen generators?

Both detectors exceeded 99.98% average precision (AP) on held-out ProGAN images. Across 12 domains unseen during downstream training, **a linear probe on frozen CLIP features reached 96.91% macro AP**. A fully fine-tuned ResNet-50 reached **79.73%** and missed 72.34% of generated images at its default threshold.

![Average precision on ProGAN and across 12 unseen domains](figures/01_seen_vs_unseen.png)

## Results

Generated images are the positive class. AP measures ranking. Balanced accuracy (BA) averages real and fake recall at a fixed threshold. Each unseen domain receives equal weight. The primary comparison uses seed 42 and default decision rules.

| Detector | ProGAN AP | Unseen AP | Unseen BA | Fake recall |
|---|---:|---:|---:|---:|
| Clean CLIP linear probe | 99.9998% | 96.91% | 89.02% | 82.55% |
| Augmented CLIP linear probe | 99.9996% | 95.40% | 83.67% | 69.18% |
| CLIP 1-NN | 99.9771% | 92.40% | 83.48% | 79.58% |
| Fine-tuned ResNet-50 | 99.9868% | 79.73% | 62.82% | 27.66% |
| Frozen ResNet-50 linear probe | 97.7503% | 76.43% | 66.17% | 42.47% |
| File metadata only | 52.8713% | 84.23% | 66.05% | 51.45% |

[All nine methods](results/00_main_results_percent.csv) · [Paired comparisons](results/09_paired_model_differences.csv) · [Protocol JSONs](results/protocols/) · [Figure captions](figures/figure_captions.csv)

The paired AP difference was **+17.18 percentage points** (95% interval **15.70 to 18.53**). The bootstrap resampled 17,732 unseen source groups 1,000 times, keeping related entries together across models and domains. The interval conditions on the fitted models and observed domains. ResNet-50 was fine-tuned once.

Across [three probe seeds](results/06_seed_summary.csv), Clean CLIP averaged 96.94% AP and 89.18% BA. Even with only 400 downstream examples, the linear probe averaged 94.18% AP. These runs all used the pretrained encoder.

### Where the detectors fail

- **Threshold transfer.** Clean CLIP ranked [Guided images](results/22_domain_errors.csv) at 88.50% AP but missed 538 of 1,000 generated images. Calibration on ProGAN reduced [unseen BA](results/10_threshold_transfer_intervals.csv) from 89.02% to 88.68%.
- **Corruptions.** Across six unseen domains and ten conditions, augmentation improved mean corrupted AP by 1.43 points and reduced default BA by 2.72 points. [Paired comparisons](results/17_robustness_confidence_intervals.csv) show gains in ranking under JPEG compression and blur, with losses under resampling.
- **Dataset bias.** In [eight domains](results/28_format_distribution.csv), real images were JPEG and generated images were PNG. File properties alone achieved 84.23% macro AP. Decoded RGB pixels can retain compression artifacts.

[Detector comparison](docs/Comparison.md) · [Failure analysis and limitations](docs/Discussion.md)

## Approach

We implemented and extended the approach of Ojha, Li and Lee, [*Towards Universal Fake Image Detectors That Generalize Across Generative Models*](https://arxiv.org/abs/2302.10174) (CVPR 2023). We trained our own classifiers on a reduced benchmark. Architecture, pretraining and adaptation strategy differ across pipelines, so the observed gap cannot be attributed to architecture alone.

| Method | Implementation |
|---|---|
| Clean and augmented CLIP | Frozen [OpenAI CLIP](https://github.com/openai/CLIP) ViT-L/14, 768 projected features, 769 trainable linear parameters. Seeds 42, 123 and 2026. Augmented training mixes clean and cached flip, blur and JPEG views. |
| CLIP retrieval | Exact cosine similarity on normalized embeddings. 1-NN uses the best fake similarity minus the best real similarity. For k = 3, 5 and 9 the score is the fake vote fraction. |
| ResNet-50 | ImageNet-pretrained backbone with a frozen-feature linear probe or six epochs of full fine-tuning. |
| Baselines | Logistic regression on file properties and constant predictions (50% BA). |

## Data and evaluation

We screened decoded pixel identities and perceptual hashes before fitting the final models. Screening excluded 48 development records, including 13 training entries. We froze model choices and thresholds before scoring the test set.

| Split | Entries | Purpose |
|---|---:|---|
| Training | 39,987 | Fit classifiers and build the retrieval bank |
| Selection | 3,980 | Select learning rates and checkpoints |
| Calibration | 3,985 | Select thresholds on ProGAN |
| ProGAN test | 8,000 | Evaluate in-domain performance separately |
| Unseen test | 23,996 | Average across 12 domains from eight generator families |

The 31,996 test entries contain 25,953 distinct pixel identities and 25,688 source groups. The unseen domains contain 17,996 distinct identities, including 43 real images shared with the ProGAN test set through StyleGAN. Active development and test groups are disjoint.

The [robustness study](results/protocols/robustness_protocol.json) applied ten corruptions to 3,500 entries across seven domains. The primary contrasts use 3,000 entries from six unseen domains (2,818 groups). ProGAN is reported separately.

## Inspect or reproduce the study

- **Review without a GPU.** Browse the [29 aggregate tables](results/), [figures](figures/) and [master notebook](notebooks/CSE429_Beyond_ProGAN_GPU.ipynb). The notebook contains the research code with outputs removed.
- **Colab experiment.** Training used an NVIDIA L4. See the [recorded environment](results/protocols/environment.json), [preparation scripts](scripts/) and [reproduction guide](docs/Reproduction.md). Data sources include [CNNDetection](https://huggingface.co/datasets/sywang/CNNDetection) and [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect).
- **External assets.** A complete rerun requires prepared Drive artifacts, including the original 40k training archive. The reconstructed preparation scripts have not been validated end to end on a fresh download. Repeating the bootstrap requires per-image predictions and group IDs excluded from Git.

## Offline demo

The [Windows demo](demo/app.py) returns a raw score and a label for each model. It decodes one RGB image, resizes the short side to 224 pixels, takes a 224 × 224 center crop and applies model-specific normalization. A nonnegative logit predicts a generated image.

Follow the [setup guide](docs/Reproduction.md) for the local model archive, CLIP weights, configuration, samples and virtual environment. [requirements.txt](requirements.txt) pins the Windows demo dependencies. A clone alone cannot perform live inference.

Once configured, run from the repository root in PowerShell.

```powershell
powershell -ExecutionPolicy Bypass -File .\demo\launch_demo.ps1
```

Open `http://127.0.0.1:8000`. On an RTX 3050 Laptop GPU (4 GB), both models matched all 36 saved default decisions across 18 selected examples. This checks prediction consistency. Classification performance is measured on the held-out benchmark above.
