"""Configurable, workspace-relative paths and integrity constants for the local demo."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

MODEL_ZIP_SHA256 = "1805995b06a5cfe705c22259d1de45ebc0c396ce2c47d103351a5cc5bc6cd137"
TEAM_RESULTS_ZIP_SHA256 = "6e27303839645685babfe8ed30bf0f9c2e5d48037821d03a73e6deb9255e5e8e"
TARGET_MODELS = ("clean_42_39987", "B3")
CLIP_CHECKPOINT_MEMBER = "models/clean_clip_42.pt"
B3_CHECKPOINT_MEMBER = "models/finetuned_resnet50.pt"

MODEL_DISPLAY_NAMES = {
    "clean_42_39987": "CLIP ViT-L/14",
    "B3": "Fine-tuned ResNet-50",
}

MODEL_SUBTITLES = {
    "clean_42_39987": "Vision-language linear probe",
    "B3": "End-to-end CNN detector",
}

DOMAIN_LABELS = {
    "biggan": "BigGAN",
    "cyclegan": "CycleGAN",
    "dalle": "DALL-E",
    "glide_50_27": "GLIDE (50-27)",
    "glide_100_10": "GLIDE (100-10)",
    "glide_100_27": "GLIDE (100-27)",
    "guided": "Guided Diffusion",
    "ldm_100": "LDM-100",
    "ldm_200": "LDM-200",
    "ldm_200_cfg": "LDM-200 (CFG)",
    "progan": "ProGAN",
    "stargan": "StarGAN",
    "stylegan": "StyleGAN",
}


def format_domain_label(domain: str) -> str:
    key = (domain or "").strip().lower()
    if key in DOMAIN_LABELS:
        return DOMAIN_LABELS[key]
    return key.replace("_", " ").title() if key else "Unknown"


# Curated quick-select filenames covering successes and detector failure modes.
# Live UI uses neutral ui_label/ui_subtitle so ground truth is never spoiled before prediction.
# `title`/`tag` are retained for the clearly labeled saved-example fallback table only.
# Inference NEVER uses filenames, labels, or metadata.
CURATED_DEMO_CASES = [
    {
        "filename": "CLIP_correct_CNN_wrong_ldm_200_9459944beff3.png",
        "domain": "ldm_200",
        "ui_label": "LDM-200",
        "ui_subtitle": "Curated 1",
        "title": "LDM-200 Fake (CLIP Right, B3 Wrong)",
        "tag": "Cross-generator",
    },
    {
        "filename": "CNN_correct_CLIP_wrong_biggan_d695a8c44727.png",
        "domain": "biggan",
        "ui_label": "BigGAN",
        "ui_subtitle": "Curated 2",
        "title": "BigGAN Fake (B3 Right, CLIP Fails)",
        "tag": "CLIP failure",
    },
    {
        "filename": "FN_dalle_a13f33b510e3.png",
        "domain": "dalle",
        "ui_label": "DALL-E",
        "ui_subtitle": "Curated 3",
        "title": "DALL-E Fake (Missed by Both)",
        "tag": "Shared failure",
    },
    {
        "filename": "FP_cyclegan_1cdcc1151ca1.png",
        "domain": "cyclegan",
        "ui_label": "CycleGAN",
        "ui_subtitle": "Curated 4",
        "title": "CycleGAN Real (False Positive)",
        "tag": "False positive",
    },
    {
        "filename": "TN_dalle_692d9f7ce694.jpg",
        "domain": "dalle",
        "ui_label": "DALL-E",
        "ui_subtitle": "Curated 5",
        "title": "DALL-E Real (True Negative)",
        "tag": "Real image",
    },
    {
        "filename": "TP_guided_24c0fc1a655a.png",
        "domain": "guided",
        "ui_label": "Guided Diffusion",
        "ui_subtitle": "Curated 6",
        "title": "Guided Fake (Detected by CLIP)",
        "tag": "Hard domain",
    },
]


@dataclass(frozen=True)
class ProjectPaths:
    workspace_root: Path
    backup_dir: Path
    model_zip: Path
    deployment_dir: Path
    inference_config: Path
    demo_manifest: Path
    demo_samples_dir: Path
    pretrained_dir: Path
    vit_l14_path: Path
    pretrained_manifest: Path
    test_scores_csv: Path
    prediction_details_csv: Path
    prediction_comparison_csv: Path
    delivery_dir: Path
    verification_output_json: Path


def get_workspace_root() -> Path:
    env_root = os.environ.get("CSE429_WORKSPACE_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    # Clean root layout: demo/config.py -> parents[1] is repository root
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / "Original_Drive").is_dir():
        return repo_root
    # Fallback: sibling Original_Drive/ in parent workspace folder
    return Path(__file__).resolve().parents[2]


def get_paths(workspace_root: Path | None = None) -> ProjectPaths:
    root = (workspace_root or get_workspace_root()).resolve()
    backup = root / "Original_Drive" / "final_backup_v1"
    deployment = backup / "deployment"
    pretrained = backup / "pretrained"
    verification = backup / "verification"
    test_scores = (
        root
        / "Original_Drive"
        / "master"
        / "train_0d1040db24b43592"
        / "v1"
        / "locked_f5c479837b0d7662"
        / "evaluation_v1"
        / "test_v1"
        / "test_scores.csv"
    )
    delivery = Path(__file__).resolve().parents[1]
    return ProjectPaths(
        workspace_root=root,
        backup_dir=backup,
        model_zip=backup / "CSE429_Final_Models_v1.zip",
        deployment_dir=deployment,
        inference_config=deployment / "inference_config.json",
        demo_manifest=deployment / "demo_sample_manifest.csv",
        demo_samples_dir=deployment / "demo_samples",
        pretrained_dir=pretrained,
        vit_l14_path=pretrained / "ViT-L-14.pt",
        pretrained_manifest=pretrained / "pretrained_manifest.json",
        test_scores_csv=test_scores,
        prediction_details_csv=verification / "prediction_details.csv",
        prediction_comparison_csv=verification / "prediction_comparison.csv",
        delivery_dir=delivery,
        verification_output_json=delivery / "demo" / "verification_results_local.json",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rel_path(path: Path, workspace_root: Path) -> str:
    try:
        return path.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return path.name
