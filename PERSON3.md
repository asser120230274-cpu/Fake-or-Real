# Person 3 • Generalization and error analysis

**Question.** How does a frozen CIFAKE-trained detector behave on images from other sources? Use its saved E2 head and threshold on the external set exactly once. The separate pilot uses the published Ojha head. It tests the pipeline and supplies a baseline.

## Fast path with the private bundle

The local environment used Python 3.13. Open the extracted project folder. The bundle includes all 100 image crops and their frozen features. No GPU is required to evaluate a one-logit linear head. Keep the checkpoint outside Git.

1. Ask Person 1 for the exact E2 checkpoint and the official CIFAKE test metrics. Confirm OpenAI CLIP ViT-L/14 at 224 px, standard CLIP normalization, and raw visual output (768 dimensions). Confirm the label sign, feature normalization and threshold. A different encoder, center-padding policy or fine-tuned backbone requires fresh features. If only the head is available, omit the reference option until the metrics arrive.
2. The reference JSON should include top-level `accuracy`, optionally `average_precision` or `ap`, and `n`. Supply metrics as fractions from 0 to 1. When provided, `checkpoint_sha256`, `threshold`, `positive_logit` and `l2` are checked. Preserve the team's original JSON. Make a separate reference copy if field names differ.
3. From the folder containing this file, run the following commands with the actual file paths.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r src/p3/requirements.txt
python src/p3/evaluate.py /path/to/E2.pth --confirm-transform --reference /path/to/E2.json
```

The default is FAKE for sigmoid output strictly above 0.5. Use `--l2` only for a head trained on unit vectors. Use `--positive real` if the logit represents REAL. The threshold is applied to the **fake** score after any sign reversal. Use `--threshold` to match a prespecified E2 threshold. The loader supports common one-output state dictionaries and loads with `weights_only=True`. Never tune on the external examples. The code refuses to use the original authors' checkpoint as E2 or overwrite a run directory. For another run, add `--output results/p3_repeat` with a fresh name.

## Files for the team

- `results/p3/sources.csv` records relative path, binary label, pair ID, dataset, generator, pinned file URL, source dimensions and checksums.
- `results/p3_e2/E5.json` contains primary and control metrics, confusion matrices and model metadata. `comparison.csv` contains the CIFAKE row only if E2 metrics were supplied. The accuracy difference is external minus CIFAKE, in percentage points.
- `by_source.csv` reports specificity on 50 photos and recall on 10 images per generator. These are class-conditional rates. The only full accuracy comparisons use both classes.
- `predictions.csv` and `control32.csv` retain every prediction. `E6.png` and `E6_cases.csv` target three examples per outcome, then distribute unused slots across outcomes with remaining examples. `E6_resolution.png` shows the same scenes before and after the 32-pixel control. Each score belongs to the displayed prediction. A high score can accompany an error. Scores have not been calibrated.
- `summary.md` gives a short quantitative interpretation. Review the images before adding visual hypotheses. If a category is absent, report its zero count. Do not substitute examples from the pilot.
- `results/p3_pilot/` contains the separate upstream run only. Keep its figures and metrics separate from E2. The review in `reviews/` is each member's own work.

## Study design

We used Python's random seed 429 to draw 50 IDs without replacement from the sorted intersection of 999 filenames available in the six selected folders of a [pinned Synthbuster mirror](https://huggingface.co/datasets/Irma-5/Synthbuster_compressed/tree/1700f49972824b70c21eaf32fdb83ebc1989e134/orig). In draw order we cycled through DALL-E 3, Midjourney v5, Firefly, Stable Diffusion 2 and Stable Diffusion XL. Each ID links a camera photo to one generated image based on a description of that scene. The pairs are loosely related in content. They are not pixel-aligned.

Both classes followed the same RGB conversion, bicubic short-side resize to 224, center crop to 224 square and lossless PNG save. These are processed views of mirror files. We used the OpenAI CLIP mean and standard deviation, extracted the unnormalized projected image token and fixed the decision rule before scoring. The auxiliary condition shrinks the same crop to 32 pixels per side and restores it to 224 with bicubic interpolation. This tests resolution sensitivity. It does not recreate the full CIFAKE JPEG pipeline.

Accuracy is the fraction of correct labels. AP treats FAKE as positive and groups tied scores. The 95% accuracy interval uses 5,000 bootstrap samples of **pairs** drawn with replacement within each generator, using seed 429. The interval describes variation within this small sample design. It does not cover new generators. Subject mix, source encoding, resolution and generator all differ from CIFAKE. The comparison cannot isolate a causal generator effect.

## Rebuild from the repository

The repository excludes the full dataset, feature cache and model weights. Start from the repository root in the environment above. The fetcher restores only the selected files via curl and verifies source and crop hashes. The encoder uses the authors' visual transformer at the pinned revision, in float32 evaluation mode. See `src/p3/embed.py` for checksum verification. Paths below assume a new local checkout.

```sh
python src/p3/fetch.py
git clone https://github.com/WisconsinAIVision/UniversalFakeDetect.git data/ufd
git -C data/ufd checkout 030495aea3300a8b54c0ec37ec7fe1dd7e63c619
curl -fL https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt -o data/ViT-L-14.pt
python src/p3/embed.py data/ufd data/ViT-L-14.pt
python src/p3/evaluate.py data/ufd/pretrained_weights/fc_weights.pth --pilot --output results/p3_pilot_repeat
```

## References

- U. Ojha, Y. Li and Y. J. Lee, [Towards Universal Fake Image Detectors that Generalize Across Generative Models](https://arxiv.org/abs/2302.10174), CVPR 2023. [Code and head](https://github.com/WisconsinAIVision/UniversalFakeDetect/tree/030495aea3300a8b54c0ec37ec7fe1dd7e63c619).
- Q. Bammey, [Synthbuster](https://zenodo.org/records/10066460), 2023. The fake images were generated from edited descriptions of RAISE-1k photographs.
- D.-T. Dang-Nguyen, C. Pasquini, V. Conotter and G. Boato, [RAISE – A Raw Images Dataset for Digital Image Forensics](https://loki.disi.unitn.it/RAISE/), ACM Multimedia Systems, 2015.
- J. J. Bird and A. Lotfi, [CIFAKE](https://arxiv.org/abs/2303.14126). The team supplies its own E2 metrics.
