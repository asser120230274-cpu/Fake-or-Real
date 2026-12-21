"""Strictly isolated saved-example fallback loader.

Used ONLY when live PyTorch/CLIP inference is unavailable or fails at runtime.
The live inference module (demo.inference) never imports or calls this module.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .config import (
    CURATED_DEMO_CASES,
    MODEL_DISPLAY_NAMES,
    TARGET_MODELS,
    ProjectPaths,
)


def load_saved_fallback_examples(paths: ProjectPaths) -> dict:
    """Return clearly labeled saved verification scores for curated examples."""
    curated_order = [c["filename"] for c in CURATED_DEMO_CASES]
    curated_meta = {c["filename"]: c for c in CURATED_DEMO_CASES}

    manifest_rows = {}
    if paths.demo_manifest.is_file():
        with open(paths.demo_manifest, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                manifest_rows[row["filename"]] = row

    scores: dict[tuple[str, str], float] = {}
    source_name = ""
    if paths.prediction_details_csv.is_file():
        source_name = "Original_Drive/final_backup_v1/verification/prediction_details.csv"
        with open(paths.prediction_details_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("model") in TARGET_MODELS and row.get("filename") in curated_meta:
                    scores[(row["filename"], row["model"])] = float(row["expected_score"])

    examples = []
    for fn in curated_order:
        if fn not in manifest_rows:
            continue
        meta = curated_meta[fn]
        mrow = manifest_rows[fn]
        models_out = []
        for mid in TARGET_MODELS:
            val = scores.get((fn, mid))
            if val is None:
                continue
            pred = "AI-Generated" if val >= 0.0 else "Real"
            models_out.append(
                {
                    "model_id": mid,
                    "display_name": MODEL_DISPLAY_NAMES[mid],
                    "prediction": pred,
                    "raw_logit": val,
                    "decision_rule": "AI-Generated when logit >= 0.0 (frozen default threshold)",
                    "threshold": 0.0,
                    "comparison": ">=",
                }
            )
        examples.append(
            {
                "filename": fn,
                "title": meta["title"],
                "tag": meta["tag"],
                "domain": mrow.get("domain", ""),
                "ground_truth_label": int(mrow["label"]) if mrow.get("label", "").isdigit() else None,
                "models": models_out,
            }
        )

    return {
        "mode": "SAVED_FALLBACK_NOT_LIVE_INFERENCE",
        "banner": "SAVED VERIFICATION EXAMPLES — NOT LIVE INFERENCE",
        "source": source_name or "unavailable",
        "note": (
            "These pre-recorded Colab L4 reference logits are displayed solely as an "
            "offline fallback because live PyTorch/CLIP inference could not run in this environment."
        ),
        "examples": examples,
    }
