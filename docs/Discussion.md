# Beyond ProGAN — Discussion, Limitations & Demo Guide

**Companion Document**: See [Comparison.md](Comparison.md) for all verified quantitative tables and exact source citations.

---

## 1. Observations vs. Hypotheses

### Verified Observations (Directly Supported by CSV Evidence)
1. **Substantial unseen-domain margin**: On seed 42, frozen CLIP ViT-L/14 (`clean_42_39987`) exceeds fine-tuned ResNet-50 (`B3`) by **+17.1811 pp** in unseen macro AP (`96.9063%` vs `79.7251%`) and **+26.2009 pp** in default BA (`89.0241%` vs `62.8232%`). Model agreement across 23,996 unseen entries ([23_model_agreement.csv](../results/23_model_agreement.csv)): both correct `59.92%`, CLIP only `29.10%`, CNN only `2.90%`, both wrong `8.08%`.
2. **Low fake recall at fixed thresholds for `B3` and hard diffusion domains**: Although `B3` achieves `99.9868%` AP on seen ProGAN, its unseen fake recall collapses to **`27.6635%`** (`97.9829%` real recall). Even Clean CLIP misses `538 / 1,000` Guided fakes (`71.60%` BA) despite `88.50%` AP.
3. **High low-data efficiency**: With only **400** ProGAN downstream images, the 3-seed frozen CLIP linear probe reaches **94.18%** (`94.1772%`) unseen macro AP ([06_seed_summary.csv](../results/06_seed_summary.csv)).
4. **Strong benchmark metadata signal**: Metadata-only logistic regression (`B1`, using width, height, aspect ratio, encoded bytes per pixel and format, with nonzero fitted coefficients only for the last two features in Table 20) scores **`52.8713%` AP on ProGAN** (near random) yet **`84.2337%` unseen macro AP** (`98.87%–100.00%` on all diffusion and DALL-E domains, [02_per_domain_metrics.csv](../results/02_per_domain_metrics.csv)).
5. **Selective robustness trade-off**: Adding horizontal flips, JPEG and blur augmentations during probe training raises overall corrupted unseen AP (`+1.4345 pp`) via JPEG (`+3.4828 pp`) and blur (`+1.6793 pp`) gains, while **hurting** resampling (`−1.5414 pp` AP, `−7.2000 pp` BA) and lowering overall clean unseen AP (`−1.3121 pp`) and corrupted default BA (`−2.7178 pp`).

### Hypotheses (Interpretive — Not Proven by This Experiment)
- *Representation generality*: A frozen web-scale contrastive embedding may preserve broader visual cues than a binary CNN fine-tuned end-to-end on a single generator (ProGAN), reducing overfitting to ProGAN-specific artifacts. **Do not make causal claims about architecture alone (ViT vs. CNN)** because pretraining data, scale, and objectives differ drastically between OpenAI CLIP ViT-L/14 and ImageNet-pretrained ResNet-50 (TorchVision IMAGENET1K_V2).
- *Shortcut non-claim*: Table 28 shows that file format perfectly separates the classes in eight domains. Table 20 shows that encoded bytes per pixel has the largest absolute fitted coefficient. The experiment does not isolate the causal effect of compression. It does **not** prove that CLIP or ResNet-50 relies on file metadata directly (image detectors receive decoded RGB tensors, though visual JPEG artifacts can still leak encoding differences).
- *Resampling trade-off*: Training augmentations matched JPEG and blur perturbations but omitted downscale-restore resampling, which plausibly explains why Augmented CLIP degraded on `scale_0.75/0.50` while improving on JPEG/blur.

---

## 2. Methodological Reproduction vs. Exact Replication

This work is a **methodological reproduction and extension** of Ojha, Li, and Lee (*Towards Universal Fake Image Detectors That Generalize Across Generative Models*, CVPR 2023) — **not** an exact numerical replication:
- We did **not** load or test the original authors' released classifier weights.
- Training uses a curated **39,987-image** ProGAN subset after conservative overlap exclusion (see [split_summary.json](../results/protocols/split_summary.json)). Across training, selection and calibration combined, 38 rows matched test pixels exactly, 8 were flagged as possible relatives and 2 were excluded following an earlier training review. The 8 candidates are unconfirmed. The training split itself decreased from 40,000 to 39,987 images.
- Baselines use TorchVision `ResNet50_Weights.IMAGENET1K_V2`, pinned OpenAI CLIP commit `d05afc43...`, cached augmentation views, fixed default/calibration thresholds, and explicit paired source-group bootstrap CIs.

---

## 3. Limitations & Audit Disclosures

1. **Metadata / Format Confounder**: In all 8 diffusion and autoregressive unseen domains (`dalle`, `guided`, `ldm_*`, `glide_*`), real images are 100% JPEG and fake images are 100% PNG; GAN domains and ProGAN are 100% PNG for both classes. Real-world deployment requires testing format-matched samples.
2. **Pretraining Overlap**: OpenAI CLIP ViT-L/14 was pretrained on proprietary internet data; overlap with real photographs in the evaluation benchmarks cannot be ruled out.
3. **Bootstrap Scope**: The 1,000 paired source-group bootstrap CIs condition on the **fixed trained models** and observed domains. They do **not** capture variance from retraining `B3` or changing benchmark generator families.
4. **Independent Colab Reload (`9-NN` boundary)**: Cell 25 verification achieved **234/234 default** matches and **233/234 calibrated** matches. The single calibrated disagreement occurred on `9-NN` for `glide_100_27` (`95eb8947...`), where the 9th and 10th neighbor cosine similarities differed by `0.0002189` (`8/9` vs `7/9` fake votes with a strict greater-than rule, so the restored 7/9 score equaled the stored threshold and was classified Real). Cached retrieval reproduced the original vote; the **precise root cause** of the reload floating-point drift remains unconfirmed.
5. **Stale Pipeline Status Flags**: `evaluation_summary.json` (written in Cell 12) retains `"bootstrap_completed": false` and `"robustness_completed": false`, and `robustness_metrics_complete.json` (Cell 17) retains `"bootstrap_completed": false`. Both bootstrap suites were completed afterward by Cells 13 and 18 (`bootstrap_complete.json` confirms `"status": "complete"`).

---

## 4. Short Live Demo Walkthrough (~3 minutes)

See [Reproduction.md](Reproduction.md) for virtual environment and team-only local asset setup.

1. Launch locally from the repository root via `powershell -ExecutionPolicy Bypass -File .\demo\launch_demo.ps1` and open `http://127.0.0.1:8000` (100% offline, loopback-only).
2. Confirm the top status cluster displays **`Live Inference Ready`**, your GPU/CPU badge, and **`Offline · Localhost`** (or clearly labeled **`Fallback Mode`** if required local runtime packages or model weights are absent).
3. Select the curated **`LDM-200`** thumbnail (`Curated 1`) and click **`Analyze Image`**: **`CLIP ViT-L/14`** predicts **`AI-GENERATED`** while **`Fine-tuned ResNet-50`** predicts **`REAL`** (`Models Disagree`), and ground truth reveals post-prediction.
4. Select **`BigGAN`** (`Curated 2`) or **`DALL-E`** (`Curated 3`) to show honest detector failures (and expand **`Show All 18 Examples`** to browse every local example neutrally). Point out that raw decision scores are uncalibrated signed margins centered at `0.0` — **not probabilities** and **not comparable in magnitude across models**.
5. Click **`Reset`**, upload any local image (processed strictly in memory with no ground-truth label), click **`Analyze Image`**, and optionally open collapsible **`Technical Details`** to show checkpoint IDs (`clean_42_39987`, `B3`), active compute device, preprocessing, and SHA-256 verification status.

---

## 5. Five Likely Technical Questions & Evidence-Based Answers

1. **Why did fine-tuned ResNet-50 (`B3`) score 99.99% AP on ProGAN but collapse on unseen generators?**
   `B3` achieved `99.99%` AP / `99.52%` BA on seen ProGAN but dropped to `79.73%` unseen AP and `27.66%` fake recall (`62.82%` BA). The detector predicted Real too often at its fixed operating point. Reliance on ProGAN-specific patterns is one plausible explanation. The experiment did not isolate the cause.
2. **Does the 84.23% Metadata AP (`B1`) invalidate your CLIP findings?**
   It reveals a real dataset confounder (JPEG real vs PNG fake in diffusion/AR domains), which we explicitly disclose. However, on **all-PNG** unseen GAN domains (`biggan`, `cyclegan`, `gaugan`, `stylegan`), `B1` drops to `46.07%–61.54%` AP while Clean CLIP still reaches `97.49%–99.98%` AP ([02_per_domain_metrics.csv](../results/02_per_domain_metrics.csv)). That said, we cannot rule out indirect compression cues on diffusion subsets.
3. **Why is Guided AP 88.50% when Balanced Accuracy is only 71.60%?**
   AP measures ranking across all thresholds, whereas BA evaluates a single frozen threshold (`0.0`). On Guided, Clean CLIP ranked many fakes above reals (`88.50%` AP) but misclassified `538 / 1,000` fakes as Real (`46.2%` fake recall vs `97.0%` real recall), pulling BA down to `71.60%`.
4. **Did adding JPEG/blur data augmentations make CLIP strictly better?**
   No. Overall unseen corrupted AP rose by **`+1.4345 pp`** (driven by JPEG `+3.48 pp` and blur `+1.68 pp`), but augmentation **lowered** clean unseen AP (`−1.3121 pp`), degraded resampling AP (`−1.5414 pp`), and reduced overall corrupted default BA (`−2.7178 pp`).
5. **Does this prove Vision Transformers are inherently superior to CNNs for deepfake detection?**
   No. Because CLIP ViT-L/14 and ImageNet-pretrained ResNet-50 (TorchVision IMAGENET1K_V2) differ in pretraining dataset scale, pretraining objective, and fine-tuning status (frozen linear probe vs full fine-tuning), this experiment cannot isolate architecture as the sole cause.
