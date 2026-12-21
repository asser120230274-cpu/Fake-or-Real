# E5 and E6 | Do the four detectors generalize?

[Report](results/p3_final/E5-E6-report.pdf) · [E5 chart](results/p3_final/E5_comparison.png) · [E6 examples](results/p3_final/E6.png) · [Source manifest](results/p3/sources.csv) · [All results](results/p3_final/)

The original head correctly classified 51 of 100 external images. The best team head, trained with blur and JPEG augmentation, classified 45 correctly. All four exceeded 99.7% on the team's ProGAN test. This sample gives little evidence of reliable transfer to new sources.

## E5 | Matched comparison

The team's three checkpoints were trained on ProGAN. We used the clean ProGAN test as the in-domain reference. No CIFAKE-trained checkpoint or matched CIFAKE test result was available. We kept the earlier resized pilot separate.

| Linear head | ProGAN accuracy | External accuracy | AP | Precision | Recall | F1 | False alarms | Missed fakes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published Ojha | 99.81% | 51% | .586 | .514 | .360 | .424 | 17 | 32 |
| 6.4k clean | 99.94% | 30% | .408 | .357 | .500 | .417 | 45 | 25 |
| 40k clean | 99.96% | 30% | .404 | .348 | .460 | .397 | 43 | 27 |
| 40k augmented | 99.76% | 45% | .585 | .439 | .360 | .396 | 23 | 32 |

- **Primary input.** Take the middle 224 × 224 pixels directly from each source PNG, without resizing. Convert to RGB, scale to [0, 1], normalize with the OpenAI CLIP constants and run the frozen ViT-L/14 encoder in float32. Reuse each unnormalized 768-dimensional embedding across all four one-logit heads. Predict Fake for sigmoid scores ≥ 0.5. No threshold or weights were fitted on the external set.
- **Cases.** We sampled 50 photo IDs using seed 429 from the sorted intersection of 999 IDs in six mirror folders. In draw order we assigned DALL-E 3, Midjourney v5, Adobe Firefly, Stable Diffusion 2 and SDXL in rotation. Each RAISE photo has a matching generated image based on a description of its scene. They share a source ID but may differ in composition. The [manifest](results/p3/sources.csv) lists original URLs, sizes and file hashes. Its rgb_sha256 column identifies the earlier resized view. The [native hashes](results/p3_final/native_pixels.csv) identify the actual E5 and E6 inputs.
- **References.** We recomputed metrics from the team's [prediction files](https://github.com/asser120230274-cpu/Fake-or-Real/tree/72fc9f860e0a555543f6f34b8b1fa441a99da999/results/predictions) for the same 8,000 ProGAN rows and 16,000 pooled rows across eight other domains per model. External scores were computed in this experiment. The original checkpoint came from [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect/tree/030495aea3300a8b54c0ec37ec7fe1dd7e63c619). Three team heads came from [checkpoints](https://github.com/asser120230274-cpu/Fake-or-Real/tree/72fc9f860e0a555543f6f34b8b1fa441a99da999/checkpoints). The 40k label refers to 39,988 training samples after deduplication.
- **Controls.** The resized view uses bicubic short-side resizing to 224 followed by center cropping. The 32-pixel view downsamples that crop and restores it to 224. These conditions measure sensitivity to framing and interpolation. They do not reproduce CIFAKE. Resizing first gave 55%, 43%, 40% and 56% respectively. It changed 30 to 43 decisions per model. The two clean heads called every 32-pixel control image fake, scoring 50% on this balanced set.
- **Uncertainty.** In 10,000 paired bootstrap replicates we drew ten complete scene pairs with replacement within each generator, sharing the draws across all heads. The original scored 51% (95% percentile interval 43–58%). The augmented head trailed by six percentage points (paired interval −11 to −2). Ten examples per generator limit precision. The data sources, resolution, framing and generators change together. A new source mixture may change the ranking.
- **Why framing matters.** The same 224-square crop covers a median of 0.31% of photo pixels and 4.79% of synthetic pixels. Different amounts of scene context may affect predictions. A follow-up could use multiple fixed crops per scene and match effective scale across classes.

## E6 | Qualitative analysis

The [gallery](results/p3_final/E6.png) shows three unique scenes per outcome. We used a seeded ordering and rotated heads to include each model. The [case table](results/p3_final/E6_cases.csv) gives source IDs, true labels, predictions, fake scores and predicted-class scores. The displayed scores are uncalibrated. The frequency of errors in the gallery is set by design.

- The original and augmented heads caught the same 18 fakes. Augmentation produced six additional false alarms relative to the original. Compared with the team's 40k clean head, the augmented model reduced false alarms from 43 to 23 while detecting five fewer fakes.
- The 40k clean head mislabeled a blurred camera detail (r0603031et) as fake at 90.3%. The original labeled a generated DALL-E 3 balance scale (r13b45303t) as real at 99.7%. Limited context and image texture are possible explanations. The examples alone do not establish causality.
- Every head missed all ten DALL-E 3 images, while each detected at least nine of the ten Firefly examples. On SDXL, the augmented head both detected a textured hill (r066ef803t) and missed a gear assembly (r00d161b7t). One additional correct detection changes recall for a generator by ten percentage points.

## Reproduce from this branch

Python 3.13, Git and curl were used. Run from the repository root. Keep the private images, feature caches and weights under the ignored data directory. Use a fresh output directory for each repeat. The reference archive below also works before this branch is merged.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r src/p3/requirements.txt scikit-learn
mkdir -p data/p3_reference
git fetch origin main
git archive 72fc9f860e0a555543f6f34b8b1fa441a99da999 checkpoints results/predictions | tar -x -C data/p3_reference
git clone https://github.com/WisconsinAIVision/UniversalFakeDetect.git data/ufd
git -C data/ufd checkout 030495aea3300a8b54c0ec37ec7fe1dd7e63c619
curl -fL https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt -o data/ViT-L-14.pt
python src/p3/native_views.py
python src/p3/native_embed.py data/ufd data/ViT-L-14.pt
python src/p3/fetch.py
python src/p3/embed.py data/ufd data/ViT-L-14.pt
python src/p3/compare.py --team data/p3_reference --out results/p3_repeat
python src/p3/figures.py results/p3_repeat
python src/p3/verify_comparison.py results/p3_repeat --team data/p3_reference
```

For a quick rerun, open [P3-Final.ipynb](notebooks/P3-Final.ipynb) and upload the unmodified P3-rerun-private.zip in a private Colab session. The bundle includes both crop sets, cached features, four public heads and the reference predictions. For an offline rerun, follow RUN.md inside that bundle. The full rebuild above works without the private bundle. The old P3-Colab notebook and p3_pilot folder cover the earlier single-head resized experiment only.

## Results and sources

[Summary JSON](results/E5.json) mirrors the detailed run JSON. [Metrics](results/p3_final/metrics.csv) uses fractions, with Fake as the positive class. [Predictions](results/p3_final/predictions.csv) has 1,200 rows across four heads and three conditions. [Paired intervals](results/p3_final/paired_intervals.csv) uses percent and percentage points. [Source breakdown](results/p3_final/by_source.csv) shows fake recall or camera specificity.

- U. Ojha, Y. Li and Y. J. Lee, [Towards Universal Fake Image Detectors that Generalize Across Generative Models](https://arxiv.org/abs/2302.10174), CVPR 2023.
- Q. Bammey, [Synthbuster](https://zenodo.org/records/10066460), 2023. [Pinned image mirror](https://huggingface.co/datasets/Irma-5/Synthbuster_compressed/tree/1700f49972824b70c21eaf32fdb83ebc1989e134/orig).
- D.-T. Dang-Nguyen, C. Pasquini, V. Conotter and G. Boato, [RAISE – A Raw Images Dataset for Digital Image Forensics](https://loki.disi.unitn.it/RAISE/), ACM Multimedia Systems, 2015.
