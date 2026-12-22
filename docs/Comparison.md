# Beyond ProGAN — Quantitative Comparison

**Source Archive**: `CSE429_Beyond_ProGAN_Team_Results_v1.zip` (SHA-256 verified: `6e27303839645685babfe8ed30bf0f9c2e5d48037821d03a73e6deb9255e5e8e`).
**Split Protocol**: Locked split `f5c479837b0d7662306177d340d00fccbbf7992245715880645c7f00299b6e88`. Development data comprises **39,987 training**, **3,980 selection**, and **3,985 calibration** ProGAN images. Held-out test evaluation covers **31,996 active domain entries** (**25,953 distinct pixel IDs**; 4 within-domain duplicates removed in CycleGAN). Primary unseen metrics assign **equal weight to 12 unseen domains across 8 generator families** (GLIDE and LDM variants reported per domain here; family-macro sensitivity checks are in Table 04). Seen **ProGAN** (8,000 entries) is reported separately. **Zero threshold tuning occurs on test data.**

---

## 1. Main Cross-Generator Results (Primary Seed-42 & Three-Seed Summary)

All metrics are percentages (`%`); differences and intervals are percentage points (`pp`). **AP** (Average Precision) is a threshold-free ranking metric, whereas **BA** (Balanced Accuracy) averages real and fake recall at fixed decision rules (default `logit >= 0.0` for linear/CNN probes, `> 0.0` for 1-NN, `> 0.5` for 3-, 5- and 9-NN).

| Model | ProGAN AP (%) | Unseen Macro AP (%) | Unseen AUROC (%) | Default BA (%) | Calibrated BA (%) | Real Recall (%) | Fake Recall (%) | Family AP (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean CLIP (`clean_42_39987`, seed 42)** | 99.9998 | **96.9063** | 96.6246 | **89.0241** | 88.6826 | 95.4983 | 82.5499 | 96.9105 |
| Fine-tuned ResNet-50 (`B3`, seed 42) | 99.9868 | 79.7251 | 80.4738 | 62.8232 | 62.8232 | 97.9829 | 27.6635 | 82.3868 |
| Frozen ResNet-50 (`B2_0.003`, seed 42) | 97.7503 | 76.4327 | 77.0470 | 66.1715 | 66.5673 | 89.8703 | 42.4728 | 76.3249 |
| CLIP 1-NN | 99.9771 | 92.4043 | 91.6367 | 83.4816 | 82.7367 | 87.3799 | 79.5832 | 92.5082 |
| Augmented CLIP (`aug_42`, seed 42) | 99.9996 | 95.3967 | 94.9240 | 83.6705 | 81.5997 | 98.1578 | 69.1831 | 96.2672 |
| Metadata (`B1`, shortcut diagnostic) | 52.8713 | 84.2337 | 84.9383 | 66.0512 | 65.9804 | 80.6552 | 51.4472 | 76.3720 |
| CLIP 3-NN | 99.4384 | 87.7007 | 89.8918 | 85.1773 | 83.2326 | 87.3630 | 82.9916 | 87.2940 |
| CLIP 5-NN | 99.6404 | 89.9770 | 91.3722 | 85.3105 | 81.8661 | 86.3957 | 84.2252 | 89.6109 |
| CLIP 9-NN | 99.8362 | 91.9499 | 92.5101 | 85.4769 | 84.4825 | 85.4538 | 85.5000 | 91.5117 |

*Source: [00_main_results_percent.csv](../results/00_main_results_percent.csv) (Recall columns reflect default rule).*

The seed-42 AP gap was 17.18 pp under equal domain weighting. Under equal family weighting, the gap was 14.52 pp (96.91% versus 82.39%). Excluding pilot-exposed groups left 31,935 test entries and a 17.18 pp gap (96.9190% versus 79.7421%). The direction holds under both checks. A constant prediction gives 50% BA on this task.

### Paired Differences & Three-Seed Metric Averages

| Comparison | Metric | Difference (pp) | 95% Paired Bootstrap CI (pp) | Excludes Zero |
|---|---|---:|---:|---|
| `clean_42_39987` − `B3` (seed-42 primary) | Unseen Macro AP | **+17.1811** | [15.6975, 18.5286] | Yes |
| `clean_42_39987` − `B3` (seed-42 primary) | Default BA | **+26.2009** | [25.5555, 26.8146] | Yes |
| `clean_42_39987` − `B2_0.003` | Unseen Macro AP | +20.4736 | [19.0748, 21.8747] | Yes |
| `clean_42_39987` − `1NN` | Unseen Macro AP | +4.5019 | [3.9427, 5.0871] | Yes |
| `aug_42` − `clean_42_39987` | Unseen Macro AP | −1.5096 | [−1.8513, −1.1839] | Yes |
| Clean CLIP 3-seed mean − `B3` (single run) | Unseen Macro AP | **+17.2170** | [15.7423, 18.5629] | Yes |
| Aug 3-seed mean − Clean 3-seed mean | Unseen Macro AP | −1.3121 | [−1.6241, −1.0021] | Yes |

*Source: [09_paired_model_differences.csv](../results/09_paired_model_differences.csv) (1,000 paired source-group bootstrap replicates over 17,732 groups, with pointwise intervals and no multiple-comparison adjustment; intervals are conditional on fixed trained models and observed domains and do **not** quantify uncertainty from retraining `B3`).*

**Three-seed & data-efficiency summary** (averages of per-seed metrics, **not** an ensemble):
- **Clean CLIP (n = 39,987, seeds 42/123/2026)**: Unseen macro AP = **96.9422%** (SD `0.0674 pp`), Default BA = **89.1769%** (SD `0.1938 pp`), Calibrated BA = 88.6632% (SD `0.0488 pp`).
- **Augmented CLIP (n = 39,987, 3 seeds)**: Unseen macro AP = **95.6300%** (SD `0.2280 pp`), Default BA = **83.6552%** (SD `0.3065 pp`).
- **Low-data Clean CLIP (n = 400 downstream training images, 3 seeds, frozen ViT-L/14 encoder)**: Unseen macro AP = **94.18%** (`94.1772%`, SD `0.2699 pp`), Default BA = **83.97%** (`83.9671%`, SD `1.1378 pp`).

*Source: [06_seed_summary.csv](../results/06_seed_summary.csv).*

---

## 2. Per-Domain Performance & the Guided Failure Case

| Domain | Type | Clean CLIP AP (%) | Clean CLIP BA (%) | `B3` AP (%) | `B3` BA (%) | `B1` Metadata AP (%) |
|---|---|---:|---:|---:|---:|---:|
| ProGAN | Seen | 100.00 | 99.94 | 99.99 | 99.52 | 52.87 |
| BigGAN | Unseen (GAN) | 99.32 | 95.25 | 86.83 | 61.40 | 57.63 |
| CycleGAN | Unseen (GAN) | 99.68 | 94.64 | 97.31 | 89.13 | 46.96 |
| GauGAN | Unseen (GAN) | 99.98 | 96.10 | 98.58 | 84.90 | 46.07 |
| StyleGAN | Unseen (GAN) | 97.49 | 86.05 | 94.48 | 64.80 | 61.54 |
| DALL-E | Unseen (AR) | 96.52 | 88.90 | 67.74 | 54.35 | 100.00 |
| Guided | Unseen (Diff.) | **88.50** | **71.60** | 65.36 | 52.15 | 98.87 |
| LDM-100 | Unseen (Diff.) | 98.30 | 92.65 | 82.17 | 61.70 | 100.00 |
| LDM-200 | Unseen (Diff.) | 98.18 | 92.35 | 82.23 | 61.45 | 100.00 |
| LDM-200-CFG | Unseen (Diff.) | 91.02 | 77.00 | 73.13 | 56.70 | 100.00 |
| GLIDE-50-27 | Unseen (Diff.) | 98.37 | 92.35 | 70.14 | 56.00 | 99.88 |
| GLIDE-100-10 | Unseen (Diff.) | 97.76 | 90.70 | 68.80 | 54.85 | 99.91 |
| GLIDE-100-27 | Unseen (Diff.) | 97.76 | 90.70 | 69.94 | 56.45 | 99.96 |

*Source: [02_per_domain_metrics.csv](../results/02_per_domain_metrics.csv) (seed 42, default threshold).*

**Seed-42 Guided failure case ([22_domain_errors.csv](../results/22_domain_errors.csv))**: On `guided` (1,000 real, 1,000 fake), Clean CLIP correctly detected **462 of 1,000** generated images (FN = 538, fake recall `46.2%`) while recognizing **970 of 1,000** real images (FP = 30, real recall `97.0%`), yielding **`71.6%` BA** (`B3` detected only 69/1,000 fakes, `52.15%` BA). This illustrates why **AP ≠ BA**: Clean CLIP still ranks many Guided fakes above reals (`88.50%` AP), yet the threshold stays fixed at `0.0` and the detector predicts Real too often, missing over half of Guided fakes.

---

## 3. Robustness & Augmentation Trade-Off

The paired robustness subset samples **3,500 entries** (3,317 unique pixel IDs) across **7 domains** (`progan` seen + 6 unseen: `biggan`, `dalle`, `glide_100_27`, `guided`, `ldm_200`, `stylegan`) under **10 transformations** (JPEG Q95/75/50/30, Gaussian blur radius = 0.5/1.0/2.0, bicubic downscale+restore 0.75/0.50/0.25). Primary contrasts cover the **6 unseen domains** only (ProGAN is separate).

| Condition (6 unseen domains) | Metric | Augmented − Clean on Corrupted (pp) | 95% Bootstrap CI (pp) | Reduction in Drop (pp) |
|---|---|---:|---:|---:|
| **Overall (10 transformations)** | Corrupted AP | **+1.4345** | [0.7026, 2.0363] | +2.6723 [2.1187, 3.1594] |
| **Overall (10 transformations)** | Default BA | **−2.7178** | [−3.5640, −1.8951] | +2.4489 [1.5262, 3.3674] |
| Mean JPEG (Q95/75/50/30) | Corrupted AP | +3.4828 | [2.4995, 4.2560] | +4.7206 [3.8519, 5.4809] |
| Mean Blur (radius = 0.5/1.0/2.0) | Corrupted AP | +1.6793 | [0.8860, 2.3483] | +2.9172 [2.2822, 3.5062] |
| **Mean Scale (0.75/0.50/0.25)** | Corrupted AP | **−1.5414** | [−2.4190, −0.7622] | −0.3035 [−0.9612, +0.2807] |
| **Mean Scale (0.75/0.50/0.25)** | Default BA | **−7.2000** | [−8.4500, −5.9915] | −2.0333 [−3.3178, −0.8534] |

*Source: [17_robustness_confidence_intervals.csv](../results/17_robustness_confidence_intervals.csv) (1,000 paired bootstrap replicates over 2,818 source groups, 3-seed means).*

Augmentation does **not** improve every transformation: it degrades AP on `blur_0.5` (`−0.7686 pp`), `scale_0.75` (`−1.7835 pp`), and `scale_0.50` (`−1.8964 pp`), is indistinguishable from zero on `jpeg_95` (`+0.3936 pp`, CI crosses zero) and `scale_0.25` (`−0.9443 pp`), and lowers absolute corrupted default BA overall (`−2.7178 pp`) despite shrinking Clean CLIP's clean-to-corrupted drop.

Per-domain mean corrupted performance ([11_robustness_per_domain.csv](../results/11_robustness_per_domain.csv), 3-seed average across 10 conditions, default rule): `progan` (seen) Clean `98.97%` vs Aug `99.62%` AP; unseen `biggan` `89.25%` vs `92.27%`, `dalle` `87.22%` vs `88.61%`, `glide_100_27` `88.54%` vs `88.21%`, `guided` `88.72%` vs `87.12%`, `ldm_200` `89.48%` vs `93.33%`, `stylegan` `91.81%` vs `94.10%`.

---

## 4. Confusion matrices

![Row-normalized confusion matrices across 12 unseen domains](../figures/11_confusion_matrices.png)

> **Figure 11.** Row-normalized confusion matrices for fine-tuned ResNet-50, CLIP 1-NN, Clean CLIP and Augmented CLIP at default thresholds. Each cell is averaged equally over 12 unseen domains. Rows show true classes and columns show predictions. Linear probes use seed 42.

*(Note: [figure_captions.csv](../figures/figure_captions.csv) in this publication copy includes the reviewed Figure 11 caption alongside figures 01–10; the locked Team Results archive retains its original 10-row caption file unchanged.)*
