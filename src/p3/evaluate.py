"""Score the 100 held-out images with a frozen one-logit CLIP head."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from embed import CACHE, MODEL_SHA
from fetch import DATA, INDEX, ROOT, sha
from PIL import Image

UPSTREAM_HEAD = "477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847"
LABEL = ["Real", "Fake"]


def csvfile(path, records):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def head(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model", "fc", "classifier"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    for prefix in (
        "",
        "fc.",
        "module.fc.",
        "model.fc.",
        "linear.",
        "classifier.",
        "module.",
    ):
        if all(prefix + k in state for k in ("weight", "bias")):
            a, b = [
                state[prefix + k].detach().cpu().float() for k in ("weight", "bias")
            ]
            if (
                a.shape == (1, 768)
                and b.numel() == 1
                and a.isfinite().all()
                and b.isfinite().all()
            ):
                return a.reshape(-1), b.item()
    raise ValueError(
        "Supply a PyTorch state_dict with [1,768] weight and one bias. Do not load arbitrary pickles."
    )


def metrics(rows):
    y = np.array([r["label"] for r in rows])
    p = np.array([r["prediction"] for r in rows])
    tn, fp, fn, tp = np.bincount(2 * y + p, minlength=4).tolist()
    n = len(rows)
    acc = (tn + tp) / n
    # Bootstrap 50 entire pairs, keeping each generator at 10 pairs.
    group_ids = sorted(set(r["pair_id"] for r in rows))
    vals = []
    for key in group_ids:
        pair = [r for r in rows if r["pair_id"] == key]
        gen = next(r["generator"] for r in pair if r["label"])
        vals.append((gen, sum(r["label"] == r["prediction"] for r in pair) / 2))
    strata = np.array(
        [[v for g, v in vals if g == gen] for gen in sorted(set(g for g, _ in vals))]
    )
    idx = np.random.default_rng(429).integers(0, 10, (5000, 5, 10))
    bootstrap = strata[np.arange(5)[None, :, None], idx].mean((1, 2))
    ap = 0.0
    count = hits = 0
    rank = sorted(rows, key=lambda r: -r["score_fake"])
    for _, group in groupby(rank, key=lambda r: r["score_fake"]):
        labels = [r["label"] for r in group]
        count += len(labels)
        hits += sum(labels)
        ap += sum(labels) / (fn + tp) * hits / count
    return dict(
        n=n,
        accuracy=acc,
        accuracy_pair_bootstrap_95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        average_precision=ap,
        confusion_matrix=[[tn, fp], [fn, tp]],
        real_specificity=tn / (tn + fp),
        fake_recall=tp / (tp + fn),
        fake_precision=tp / (tp + fp) if tp + fp else None,
        fake_f1=2 * tp / (2 * tp + fp + fn),
        false_positives=fp,
        false_negatives=fn,
    )


def classify(rows, x, w, b, args):
    x = torch.from_numpy(x).float()
    if args.l2:
        x = torch.nn.functional.normalize(x, dim=1)
    logits = x @ w + b
    if args.positive == "real":
        logits = -logits
    probabilities = logits.double().sigmoid().tolist()
    result = []
    for r, s in zip(rows, probabilities):
        pred = int(s > args.threshold)
        y = int(r["label"])
        result.append(
            dict(
                path=r["path"],
                pair_id=r["pair_id"],
                generator=r["generator"],
                label=y,
                prediction=pred,
                score_fake=s,
                confidence=s if pred else 1 - s,
                outcome=["TN", "FP", "FN", "TP"][y * 2 + pred],
            )
        )
    return result


def display_score(score):
    if score > 0.999:
        return ">99.9%"
    if score < 0.001:
        return "<0.1%"
    return f"{score:.1%}"


def show_control(main, small, out, tag):
    """Display the strongest score changes per true class, never mix conditions."""
    import matplotlib.pyplot as plt

    examples = []
    for label in [0, 1]:
        pairs = [(a, b) for a, b in zip(main, small) if a["label"] == label]
        pairs.sort(
            key=lambda ab: (
                ab[0]["prediction"] != ab[1]["prediction"],
                abs(ab[0]["score_fake"] - ab[1]["score_fake"]),
            ),
            reverse=True,
        )
        examples.extend(pairs[:2])
    fig = plt.figure(figsize=(12, 8.5), facecolor="#fafaf7")
    fig.text(
        0.045,
        0.93,
        "How does resolution affect the same scene?",
        fontsize=22,
        fontweight="bold",
        color="#142b40",
    )
    fig.text(
        0.045,
        0.89,
        tag + "   /   Two examples per true class   /   Scores are uncalibrated",
        fontsize=11,
        color="#405469",
    )
    for col, (a, b) in enumerate(examples):
        x = 0.045 + col * 0.232
        fig.text(
            x,
            0.828,
            LABEL[a["label"]] + "  /  " + a["pair_id"],
            fontsize=11,
            fontweight="bold",
            color="#142b40",
        )
        fig.text(x, 0.8, a["generator"], fontsize=10, color="#405469")
        with Image.open(DATA / a["path"]) as image:
            original = image.convert("RGB")
        low = original.resize((32, 32), Image.Resampling.BICUBIC).resize(
            (224, 224), Image.Resampling.BICUBIC
        )
        for y, img, row, setting in [
            (0.49, original, a, "224"),
            (0.123, low, b, "32 → 224"),
        ]:
            ax = fig.add_axes([x, y, 0.199, 0.281])
            ax.imshow(img)
            ax.axis("off")
            c = "#006557" if row["prediction"] == row["label"] else "#b03e21"
            fig.text(
                x,
                y - 0.03,
                f"{setting}   /   {LABEL[row['prediction']]}   {display_score(row['confidence'])}",
                fontsize=10,
                fontweight="bold",
                color=c,
            )
    fig.text(
        0.045,
        0.035,
        "Prediction changes are shown first, then the largest shifts in fake score. Green indicates correct labels. Red indicates errors.",
        fontsize=9.8,
        color="#405469",
    )
    fig.savefig(out / "E6_resolution.png", dpi=150)
    plt.close(fig)


def show_cases(records, out, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    categories = ["TN", "FP", "TP", "FN"]
    rng = np.random.default_rng(429)
    pools = {k: [r for r in records if r["outcome"] == k] for k in categories}
    for pool in pools.values():
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < 12:
        for k in categories:
            if pools[k] and len(chosen) < 12:
                chosen.append(pools[k].pop())
    chosen.sort(key=lambda r: categories.index(r["outcome"]))
    csvfile(out / "E6_cases.csv", chosen)
    fig = plt.figure(figsize=(12, 12.8), facecolor="#fafaf7")
    fig.text(
        0.049,
        0.952,
        "Which images fooled the detector?",
        fontsize=24,
        fontweight="bold",
        color="#142b40",
    )
    fig.text(
        0.05,
        0.923,
        tag
        + "   /   Fixed sample of predictions by outcome   /   Scores are uncalibrated",
        fontsize=11,
        color="#405469",
    )
    for j, row in enumerate(chosen):
        col, line = j % 4, j // 4
        x, y = 0.05 + 0.232 * col, 0.697 - line * 0.276
        ax = fig.add_axes([x, y, 0.204, 0.191])
        with Image.open(DATA / row["path"]) as image:
            ax.imshow(image)
        ax.axis("off")
        good = row["label"] == row["prediction"]
        color = "#006557" if good else "#b03e21"
        title = f"{LABEL[row['label']]} → {LABEL[row['prediction']]}   {display_score(row['confidence'])}"
        fig.text(x, y - 0.018, title, fontsize=11, fontweight="bold", color=color)
        fig.text(
            x,
            y - 0.036,
            row["generator"] + "  /  " + row["pair_id"],
            fontsize=8.2,
            color="#405469",
        )
    counts = "     ".join(
        f"{k}   {sum(r['outcome'] == k for r in records)}" for k in categories
    )
    fig.text(
        0.05,
        0.067,
        "Full test set     " + counts,
        fontsize=11,
        fontweight="bold",
        color="#142b40",
    )
    fig.text(
        0.05,
        0.045,
        "True class → predicted class and its score. Examples illustrate outcomes. Their proportions do not estimate accuracy.",
        fontsize=10,
        color="#405469",
    )
    fig.savefig(out / "E6.png", dpi=160)
    plt.close(fig)


def run(args):
    rows = list(csv.DictReader(INDEX.open(encoding="utf8")))
    digest = sha(args.weights.read_bytes())
    w, b = head(args.weights)
    pilot = digest == UPSTREAM_HEAD
    if pilot != args.pilot:
        raise ValueError(
            "Only the unmodified official checkpoint can be used with --pilot. It cannot be reported as E2."
        )
    if not pilot and not args.confirm_transform:
        raise ValueError(
            "First confirm CLIP ViT-L/14 and RGB bicubic resize/crop with Person 1. Then add --confirm-transform."
        )
    if not 0 < args.threshold < 1:
        raise ValueError(
            "Use a fixed probability threshold strictly between zero and one."
        )
    with np.load(CACHE, allow_pickle=False) as cache:
        meta = json.loads(str(cache["metadata"]))
        if meta["model_sha256"] != MODEL_SHA or list(cache["paths"]) != [
            r["path"] for r in rows
        ]:
            raise ValueError("Cache and manifest mismatch")
        if len(rows) != 100 or len(set(cache["digests"])) != 100:
            raise ValueError("Expected 100 unique images")
        for r, d in zip(rows, cache["digests"]):
            with Image.open(DATA / r["path"]) as img:
                if (
                    img.size != (224, 224)
                    or sha(img.convert("RGB").tobytes()) != d
                    or r["rgb_sha256"] != d
                ):
                    raise ValueError(r["path"])
        groups = {}
        for r in rows:
            groups.setdefault(r["pair_id"], []).append(int(r["label"]))
        if len(groups) != 50 or any(sorted(v) != [0, 1] for v in groups.values()):
            raise ValueError("Malformed pairs")
        for key in ("primary", "small32"):
            if cache[key].shape != (100, 768) or not np.isfinite(cache[key]).all():
                raise ValueError("Bad features")
        main, small = [
            classify(rows, cache[k], w, b, args) for k in ("primary", "small32")
        ]
    tag = (
        "Pilot only · original Ojha head" if pilot else "E5–E6 · CIFAKE-trained E2 head"
    )
    summary = dict(
        run=tag,
        checkpoint_sha256=digest,
        cache_sha256=sha(CACHE.read_bytes()),
        encoder=meta,
        positive_logit=args.positive,
        threshold=args.threshold,
        l2=args.l2,
        score="P(fake) from sigmoid, uncalibrated",
        confusion_order="rows truth, columns prediction, order real then fake",
        primary=metrics(main),
        small32=metrics(small),
    )
    reference = None
    if args.reference:
        if pilot:
            raise ValueError("E2 reference is only for the E2 head")
        reference = json.loads(args.reference.read_text(encoding="utf8"))
        if reference.get("checkpoint_sha256", digest) != digest:
            raise ValueError("E2 checkpoint mismatch")
        if reference.get("threshold", args.threshold) != args.threshold:
            raise ValueError("E2 threshold mismatch")
        if reference.get("l2", args.l2) != args.l2:
            raise ValueError("E2 normalization mismatch")
        if reference.get("positive_logit", args.positive) != args.positive:
            raise ValueError("E2 label convention mismatch")
        acc = reference["accuracy"]
        ap = reference.get("average_precision", reference.get("ap"))
        if not 0 <= acc <= 1 or (ap is not None and not 0 <= ap <= 1):
            raise ValueError("Use fractions for E2 metrics")
        reference = dict(
            dataset="CIFAKE E2",
            n=reference.get("n", ""),
            accuracy=acc,
            average_precision=ap,
        )
        summary["cifake_reference"] = reference
        summary["external_minus_cifake_pp"] = 100 * (
            summary["primary"]["accuracy"] - acc
        )
    out = ROOT / "results" / ("p3_pilot" if pilot else "p3_e2")
    if args.output:
        out = args.output
    out.mkdir(parents=True, exist_ok=False)
    csvfile(out / "predictions.csv", main)
    csvfile(out / "control32.csv", small)
    by_source = []
    for gen in sorted({r["generator"] for r in main}):
        group = [r for r in main if r["generator"] == gen]
        correct = sum(r["prediction"] == r["label"] for r in group)
        by_source.append(
            dict(
                source=gen,
                n=len(group),
                correct=correct,
                rate=correct / len(group),
                metric="specificity" if gen == "Camera" else "fake recall",
            )
        )
    csvfile(out / "by_source.csv", by_source)
    summary["by_source"] = by_source
    csvfile(
        out / "comparison.csv",
        ([reference] if reference else [])
        + [
            dict(
                dataset=name,
                **{k: summary[key][k] for k in ("n", "accuracy", "average_precision")},
            )
            for key, name in [
                ("primary", "External 224"),
                ("small32", "External 32 to 224"),
            ]
        ],
    )
    (out / ("pilot.json" if pilot else "E5.json")).write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    show_cases(main, out, tag)
    show_control(main, small, out, tag)
    m = summary["primary"]
    lo, hi = m["accuracy_pair_bootstrap_95"]
    diff = summary["small32"]["accuracy"] - m["accuracy"]
    report = [
        f"# {tag}",
        "",
        f"Accuracy was {m['accuracy']:.1%} on 50 real and 50 generated images (stratified pair-bootstrap interval {lo:.1%} to {hi:.1%}). Average precision for the fake class was {m['average_precision']:.3f}.",
        "",
        f"The detector flagged {m['false_positives']} of 50 photos as fake and missed {m['false_negatives']} of 50 generated images. The 32-pixel control changed accuracy by {100 * diff:+.1f} percentage points. This resampling test changes detail and interpolation together.",
        "",
        f"The decision changed on {sum(a['prediction'] != b['prediction'] for a, b in zip(main, small))} of 100 images. Check the paired predictions before attributing an error to detail loss.",
    ]
    if reference:
        report += [
            "",
            f"External accuracy minus CIFAKE accuracy was {summary['external_minus_cifake_pp']:+.1f} percentage points. The data sources, subjects, resolution and generators all change together.",
        ]
    if pilot:
        report += [
            "",
            "This preliminary run uses the published head. It cannot answer the E2 generalization question.",
        ]
    report += [
        "",
        "Each generator has ten examples. One error changes that group’s recall by ten percentage points. The examples are sampled by outcome and their scores are uncalibrated.",
    ]
    (out / "summary.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print(out, m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--confirm-transform", action="store_true")
    p.add_argument("--positive", choices=["real", "fake"], default="fake")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--l2", action="store_true")
    p.add_argument("--reference", type=Path, help="CIFAKE E2 metrics in fractions")
    p.add_argument("--output", type=Path, help="A new, unused output directory")
    run(p.parse_args())
