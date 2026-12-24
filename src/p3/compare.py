"""Evaluate all four fixed CLIP heads on the same external examples."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from embed import CACHE, COMMIT, MODEL_SHA
from evaluate import UPSTREAM_HEAD, csvfile, head
from fetch import DATA, INDEX, ROOT, sha
from native_views import NATIVE
from PIL import Image

REV = "72fc9f860e0a555543f6f34b8b1fa441a99da999"
MODELS = ["Original", "6.4k clean", "40k clean", "40k augmented"]
WEIGHTS = ["fc_weights", "our_linear_classifier", "our_lc_40k_clean", "our_lc_40k_aug"]
HASHES = [
    UPSTREAM_HEAD,
    "88e91ee1bbee24bb1ed5d79bdf6779296fa35a6d3ef4be40217ba34c21222523",
    "f9d341256829ef25c130e764b714699d8b8e655fb954ee5a64439e3cbe792af8",
    "dad31e4c15bc3da86a59f85e88cf81bf315d9ad8df9f94b0a58f282981969759",
]
PROGAN = [
    "pretrained_clean",
    "trained_clean",
    "trained_40k_clean_progan",
    "trained_40k_aug_progan",
]
OTHER = [
    "diffusion_pretrained_clean",
    "diffusion_trained_6.4k_clean",
    "diffusion_trained_40k_clean",
    "diffusion_trained_40k_aug",
]
VIEWS = ["native", "resized", "small32"]
LABELS = ["Real", "Fake"]


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def measure(y, s):
    """Use FAKE=1 and include scores equal to 0.5 as in the team inference script."""
    p = (s >= 0.5).astype(int)
    tn, fp, fn, tp = np.bincount(2 * y + p, minlength=4).tolist()
    order = np.argsort(-s, kind="stable")
    targets = y[order]
    ends = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])
    hits = targets.cumsum()[ends]
    ap = (np.diff(np.r_[0, hits]) * (hits / (ends + 1))).sum() / y.sum()
    # Tied scores get half credit for the pairwise ROC statistic.
    negative = np.sort(s[y == 0])
    l = np.searchsorted(negative, s[y == 1], side="left")
    r = np.searchsorted(negative, s[y == 1], side="right")
    return dict(
        n=len(y),
        accuracy=float((y == p).mean()),
        ap=float(ap),
        roc_auc=float(((l + r) * 0.5).mean() / len(negative)),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        specificity=tn / (tn + fp),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def reference(path, keys):
    all_metrics = {}
    expected = None
    for model, key in zip(MODELS, keys):
        rows = table(path / (key + ".csv"))
        # Sort by ID to avoid assuming identical CSV order.
        rows.sort(key=lambda r: r["image_id"])
        ids = [(r["image_id"], r["true_label"]) for r in rows]
        assert len(set(i for i, _ in ids)) == len(ids)
        if expected is not None:
            assert ids == expected
        expected = ids
        y = np.array([int(r["true_label"]) for r in rows])
        s = np.array([float(r["fake_score"]) for r in rows])
        assert len(y) == (8000 if keys == PROGAN else 16000) and y.sum() * 2 == len(y)
        assert np.all((s >= 0) & (s <= 1))
        assert np.array_equal(s >= 0.5, [int(r["predicted_label"]) for r in rows])
        all_metrics[model] = measure(y, s)
    return all_metrics


def embeddings(rows):
    native = np.load(NATIVE / "features.npz", allow_pickle=False)
    other = np.load(CACHE, allow_pickle=False)
    assert (
        str(native["encoder"])
        == json.loads(str(other["metadata"]))["model_sha256"]
        == MODEL_SHA
    )
    for folder, cache in [(DATA, other), (NATIVE, native)]:
        assert (
            list(cache["paths"]) == [r["path"] for r in rows]
            and len(set(cache["digests"])) == 100
        )
        for row, d in zip(rows, cache["digests"]):
            with Image.open(folder / row["path"]) as im:
                assert im.size == (224, 224) and sha(im.convert("RGB").tobytes()) == d
            if folder == DATA:
                assert d == row["rgb_sha256"]
    x = [native["x"], other["primary"], other["small32"]]
    assert all(a.shape == (100, 768) and np.isfinite(a).all() for a in x)
    return dict(zip(VIEWS, x))


def paired(rows, correct):
    """Resample intact real/fake pairs within generator, using shared draws for all heads."""
    pos = {r["pair_id"]: i for i, r in enumerate(rows) if r["label"] == "0"}
    groups = {}
    for i, r in enumerate(rows):
        if r["label"] == "1":
            groups.setdefault(r["generator"], []).append([pos[r["pair_id"]], i])
    index = np.array([groups[k] for k in sorted(groups)])
    assert index.shape == (5, 10, 2) and sorted(index.ravel()) == list(range(100))
    draws = np.random.default_rng(429).integers(0, 10, size=(10000, 5, 10))
    means = []
    for mask in correct:
        rates = mask[index].mean(axis=-1)
        means.append(rates[np.arange(5)[None, :, None], draws].mean(axis=(1, 2)))

    def interval(a):
        return np.round(np.quantile(a, [0.025, 0.975]) * 100, 3).tolist()

    records = []
    for i, m in enumerate(MODELS):
        lo, hi = interval(means[i])
        dlo, dhi = interval(means[i] - means[0])
        records.append(
            dict(
                model=m,
                accuracy_pct=int(correct[i].sum()),
                low_pct=lo,
                high_pct=hi,
                delta_vs_original_pp=int(correct[i].sum()) - int(correct[0].sum()),
                delta_low_pp=dlo,
                delta_high_pp=dhi,
                wins_vs_original=int((correct[i] & ~correct[0]).sum()),
                losses_vs_original=int((~correct[i] & correct[0]).sum()),
            )
        )
    return records


def run(team, upstream, out):
    torch.set_num_threads(2)
    rows = table(INDEX)
    assert len(rows) == 100 and len({r["source_sha256"] for r in rows}) == 100
    y = np.array([int(r["label"]) for r in rows])
    assert y.sum() == 50 and all(
        r["path"].startswith(("0_real/", "1_fake/")[i]) for r, i in zip(rows, y)
    )
    matrices = embeddings(rows)
    summary = {
        "team_commit": REV,
        "authors_commit": COMMIT,
        "clip_sha256": MODEL_SHA,
        "source_manifest_sha256": sha(INDEX.read_bytes()),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "primary": "native",
        "positive": "fake",
        "rule": "sigmoid(logit) >= 0.5",
        "feature_l2_normalized": False,
        "units": "Metrics are fractions. Differences use percentage points.",
        "conditions": {
            "native": "224 center crop from original pixels",
            "resized": "Bicubic short side to 224, then center crop",
            "small32": "Resized view reduced to 32 square and restored to 224",
        },
        "checkpoints": {},
        "results": {},
    }
    refs = team / "results/predictions"
    summary["results"]["progan"] = reference(refs, PROGAN)
    summary["results"]["team_8_domains"] = reference(refs, OTHER)
    scores = {}
    for i, (model, name) in enumerate(zip(MODELS, WEIGHTS)):
        p = (team / "checkpoints" if i else upstream / "pretrained_weights") / (
            name + ".pth"
        )
        digest = sha(p.read_bytes())
        if digest != HASHES[i]:
            raise ValueError(f"Unknown weights for {model}")
        if i:
            meta = json.loads(p.with_name(name + "_meta.json").read_text())
            assert (
                meta["checkpoint_sha256"] == digest
                and meta["backbone_frozen"]
                and meta["backbone"] == "CLIP:ViT-L/14"
            )
        summary["checkpoints"][model] = dict(
            file=p.name,
            sha256=digest,
            training_samples=meta["training_samples"] if i else None,
        )
        w, b = head(p)
        layer = torch.nn.Linear(768, 1)
        layer.load_state_dict({"weight": w[None, :], "bias": torch.tensor([b])})
        layer.eval()
        with torch.inference_mode():
            for view, x in matrices.items():
                v = layer(torch.from_numpy(x).float()).ravel().sigmoid().numpy()
                assert np.isfinite(v).all()
                scores[view, model] = v
                stats = measure(y, v)
                summary["results"].setdefault(view, {})[model] = stats
                print(view, model, stats)
    preds = []
    source = []
    comparisons = []
    for view in VIEWS:
        for m in MODELS:
            v = scores[view, m]
            for r, t, s in zip(rows, y, v):
                pred = int(s >= 0.5)
                preds.append(
                    dict(
                        condition=view,
                        model=m,
                        path=r["path"],
                        pair_id=r["pair_id"],
                        generator=r["generator"],
                        label=int(t),
                        prediction=pred,
                        score_fake=float(s),
                        confidence=float(s) if pred else 1 - float(s),
                        outcome=["TN", "FP", "FN", "TP"][2 * t + pred],
                    )
                )
            for g in sorted({r["generator"] for r in rows}):
                ix = [i for i, r in enumerate(rows) if r["generator"] == g]
                hits = int(((v[ix] >= 0.5) == y[ix]).sum())
                source.append(
                    dict(
                        condition=view,
                        model=m,
                        source=g,
                        n=len(ix),
                        correct=hits,
                        metric="specificity" if g == "Camera" else "fake_recall",
                        rate=hits / len(ix),
                    )
                )
    ci = paired(rows, [(scores["native", m] >= 0.5) == y for m in MODELS])
    summary["paired_bootstrap"] = {
        "strata": "generator",
        "unit": "scene pair",
        "replicates": 10000,
        "seed": 429,
        "interval": "95% percentile",
        "native": ci,
    }
    for m in MODELS:
        metric = {k: summary["results"][k][m]["accuracy"] for k in summary["results"]}
        comparisons.append(
            dict(
                model=m,
                **metric,
                native_minus_progan_pp=round(
                    100 * (metric["native"] - metric["progan"]), 4
                ),
                changed_native_vs_resized=int(
                    np.sum(
                        (scores["native", m] >= 0.5) != (scores["resized", m] >= 0.5)
                    )
                ),
            )
        )
    summary["comparisons"] = comparisons
    summary["native_by_source"] = [r for r in source if r["condition"] == "native"]
    out.mkdir(parents=True, exist_ok=False)
    csvfile(out / "predictions.csv", preds)
    csvfile(
        out / "metrics.csv",
        [
            dict(condition=k, model=m, **s)
            for k, b in summary["results"].items()
            for m, s in b.items()
        ],
    )
    csvfile(out / "comparison.csv", comparisons)
    csvfile(out / "by_source.csv", source)
    csvfile(out / "paired_intervals.csv", ci)
    (out / "E5.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team", type=Path, default=ROOT)
    p.add_argument("--upstream", type=Path, default=ROOT / "data/ufd")
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
