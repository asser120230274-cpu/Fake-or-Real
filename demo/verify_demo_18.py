"""Fresh-process offline verification across all 18 original demo images.

Follows Cell 25 join logic for POST-HOC comparison only:
  demo_sample_manifest.csv LEFT JOIN evaluation_v1/test_v1/test_scores.csv on (domain, id)
Falls back to verification/prediction_details.csv (or prediction_comparison.csv) if
test_scores.csv is absent; otherwise reports agreement as unverified.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import time
from typing import Any

from .config import TARGET_MODELS, get_paths, rel_path, sha256_bytes
from .inference import (
    InferenceUnavailableError,
    OfflineDetectorEngine,
    check_runtime_dependencies,
    verify_artifacts,
)


def _load_expected_scores(paths) -> tuple[dict[tuple[str, str], float], str]:
    """Return {(filename, model): expected_score} and source label."""
    manifest_rows = []
    with open(paths.demo_manifest, "r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    # Primary: Cell 25 join logic against test_scores.csv on (domain, id)
    if paths.test_scores_csv.is_file():
        lookup_keys = {(r["domain"], r["id"]) for r in manifest_rows}
        matched: dict[tuple[str, str], dict[str, float]] = {}
        with open(paths.test_scores_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["domain"], row["id"])
                if key in lookup_keys:
                    matched[key] = {m: float(row[m]) for m in TARGET_MODELS}
        out: dict[tuple[str, str], float] = {}
        for r in manifest_rows:
            vals = matched.get((r["domain"], r["id"]))
            if vals:
                for m in TARGET_MODELS:
                    out[(r["filename"], m)] = vals[m]
        if len(out) == len(manifest_rows) * len(TARGET_MODELS):
            return out, rel_path(paths.test_scores_csv, paths.workspace_root)

    # Fallback 1: verification/prediction_details.csv
    if paths.prediction_details_csv.is_file():
        out = {}
        with open(paths.prediction_details_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("model") in TARGET_MODELS:
                    out[(row["filename"], row["model"])] = float(row["expected_score"])
        if out:
            return out, rel_path(paths.prediction_details_csv, paths.workspace_root)

    # Fallback 2: verification/prediction_comparison.csv (if it holds filename+model rows)
    if paths.prediction_comparison_csv.is_file():
        out = {}
        with open(paths.prediction_comparison_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            if {"filename", "model", "expected_score"}.issubset(fields):
                for row in reader:
                    if row.get("model") in TARGET_MODELS:
                        out[(row["filename"], row["model"])] = float(row["expected_score"])
        if out:
            return out, rel_path(paths.prediction_comparison_csv, paths.workspace_root)

    return {}, "unverified"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify clean_42_39987 and B3 on 18 demo images.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()

    paths = get_paths()
    deps = check_runtime_dependencies()
    print("Runtime dependency check:", json.dumps(deps, indent=2), flush=True)

    verified = verify_artifacts(paths)
    print(
        f"Artifacts verified: model_zip SHA-256={verified['model_zip_sha256']} | "
        f"ViT-L-14.pt SHA-256={verified['vit_l14_sha256']}",
        flush=True,
    )

    with open(paths.demo_manifest, "r", encoding="utf-8", newline="") as f:
        samples = list(csv.DictReader(f))
    if len(samples) != 18:
        raise RuntimeError(f"Expected 18 demo samples, found {len(samples)}")

    # Verify raw file SHA-256 and decoded RGB pixel hash for all 18 samples
    from PIL import Image

    sample_bytes: dict[str, bytes] = {}
    for row in samples:
        fn = row["filename"]
        raw = (paths.demo_samples_dir / fn).read_bytes()
        if sha256_bytes(raw) != row["sha256"]:
            raise RuntimeError(f"File SHA-256 mismatch for {fn}")
        with Image.open(io.BytesIO(raw)) as src:
            im = src.convert("RGB")
        pix_hash = sha256_bytes(str(im.size).encode("utf-8") + im.tobytes())
        if pix_hash != row["id"]:
            raise RuntimeError(f"Decoded pixel hash mismatch for {fn}")
        sample_bytes[fn] = raw
    print("All 18 demo images verified (file SHA-256 and decoded RGB pixel hash).", flush=True)

    expected_scores, ref_source = _load_expected_scores(paths)
    print(f"Post-hoc reference source: {ref_source}", flush=True)

    if not deps["ready"]:
        report = {
            "status": "BLOCKED_MISSING_RUNTIME",
            "python": platform.python_version(),
            "missing_packages": deps["missing"],
            "artifacts_verified": True,
            "model_zip_sha256": verified["model_zip_sha256"],
            "vit_l14_sha256": verified["vit_l14_sha256"],
            "demo_image_hashes_verified": len(samples),
            "reference_source": ref_source,
            "default_matches": None,
            "total_pairs": len(samples) * len(TARGET_MODELS),
        }
        paths.verification_output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved blocked verification status to {rel_path(paths.verification_output_json, paths.workspace_root)}")
        return 2

    engine = OfflineDetectorEngine(paths=paths, prefer_device=args.device)
    t_start = time.perf_counter()
    details: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    per_model_diffs: dict[str, list[float]] = {m: [] for m in TARGET_MODELS}
    per_model_lat: dict[str, list[float]] = {m: [] for m in TARGET_MODELS}
    per_model_matches: dict[str, int] = {m: 0 for m in TARGET_MODELS}
    devices_seen: set[str] = set()

    for row in samples:
        fn = row["filename"]
        out = engine.predict_bytes(sample_bytes[fn])
        devices_seen.add(out["device"])
        for m in out["models"]:
            mid = m["model_id"]
            got = float(m["raw_logit"])
            per_model_lat[mid].append(float(m["latency_ms"]))
            exp = expected_scores.get((fn, mid))
            diff = abs(got - exp) if exp is not None else None
            match = ((got >= 0.0) == (exp >= 0.0)) if exp is not None else None
            if diff is not None:
                per_model_diffs[mid].append(diff)
            if match is True:
                per_model_matches[mid] += 1
            elif match is False:
                mismatches.append(
                    {
                        "filename": fn,
                        "model": mid,
                        "expected_score": exp,
                        "local_score": got,
                        "abs_diff": diff,
                    }
                )
            details.append(
                {
                    "filename": fn,
                    "domain": row["domain"],
                    "model": mid,
                    "local_score": got,
                    "expected_score": exp,
                    "abs_diff": diff,
                    "default_match": match,
                    "device": m["device"],
                    "latency_ms": m["latency_ms"],
                }
            )

    total_sec = time.perf_counter() - t_start
    total_pairs = len(samples) * len(TARGET_MODELS)
    total_matches = sum(per_model_matches.values()) if expected_scores else None
    model_stats = {}
    for mid in TARGET_MODELS:
        diffs = per_model_diffs[mid]
        lats = per_model_lat[mid]
        model_stats[mid] = {
            "images": len(samples),
            "default_matches": per_model_matches[mid] if expected_scores else None,
            "max_abs_diff": max(diffs) if diffs else None,
            "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else None,
            "mean_latency_ms": sum(lats) / len(lats) if lats else None,
            "max_latency_ms": max(lats) if lats else None,
        }

    report = {
        "status": "PASS" if (total_matches == total_pairs) else ("UNVERIFIED" if total_matches is None else "MISMATCH"),
        "python": platform.python_version(),
        "versions": deps["versions"],
        "devices_used": sorted(devices_seen),
        "fallback_reason": engine._fallback_reason,
        "artifacts_verified": True,
        "model_zip_sha256": verified["model_zip_sha256"],
        "vit_l14_sha256": verified["vit_l14_sha256"],
        "checkpoint_sha256": verified["checkpoint_sha256"],
        "demo_image_hashes_verified": len(samples),
        "reference_source": ref_source,
        "default_matches": total_matches,
        "total_pairs": total_pairs,
        "total_elapsed_sec": round(total_sec, 3),
        "per_model": model_stats,
        "mismatches": mismatches,
        "details": details,
    }
    paths.verification_output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== LOCAL 18-IMAGE VERIFICATION SUMMARY ===")
    print(f"Status: {report['status']} | Device(s): {report['devices_used']} | Total time: {total_sec:.2f}s")
    print(f"Default decision matches: {total_matches} / {total_pairs}")
    for mid, st in model_stats.items():
        print(
            f"  {mid:15s} | matches={st['default_matches']}/18 | "
            f"max_diff={st['max_abs_diff']:.6f} | mean_diff={st['mean_abs_diff']:.6f} | "
            f"mean_lat={st['mean_latency_ms']:.1f}ms"
        )
    if mismatches:
        print("MISMATCHES:", json.dumps(mismatches, indent=2))
    print(f"Report written to {rel_path(paths.verification_output_json, paths.workspace_root)}")
    return 0 if report["status"] in ("PASS", "UNVERIFIED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
