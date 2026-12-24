"""Make E5 charts and a deterministic E6 example grid from saved predictions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare import LABELS, MODELS, csvfile, table
from matplotlib.patches import Rectangle
from native_views import NATIVE
from PIL import Image

ink = "#122C40"
muted = "#465E6B"
good = "#096C5E"
bad = "#B34022"
paper = "#FBFBF8"


def score(value):
    if value > 0.999:
        return ">99.9%"
    return f"{value:.1%}"


def chart(out, summary):
    """Use true class on rows and predicted class on columns in all panels."""
    fig = plt.figure(figsize=(13.2, 7.45), facecolor=paper)
    fig.text(
        0.046,
        0.915,
        "What changed outside ProGAN?",
        fontsize=24,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.047,
        0.859,
        "Accuracy on the team benchmark and the same 100 external images under three image treatments",
        fontsize=12,
        color=muted,
    )
    cols = ["progan", "native", "resized", "small32"]
    labels = ["ProGAN test", "Native crop", "Resize first", "32 px control"]
    ax = fig.add_axes([0.078, 0.47, 0.88, 0.32])
    ax.set_facecolor(paper)
    x = np.arange(4)
    for j, (k, col) in enumerate(zip(cols, ["#8A9EAD", good, "#376FAD", "#C36A34"])):
        values = [summary["results"][k][m]["accuracy"] * 100 for m in MODELS]
        bars = ax.bar(
            x + (j - 1.5) * 0.199,
            values,
            width=0.18,
            color=col,
            label=labels[j],
            zorder=3,
        )
        ax.bar_label(
            bars,
            labels=[f"{v:.2f}" if j == 0 else f"{v:.0f}" for v in values],
            padding=3,
            color=ink,
            fontsize=9,
        )
    ax.set(
        ylim=(0, 117),
        xticks=x,
        xticklabels=MODELS,
        yticks=[0, 50, 100],
        yticklabels=["0%", "50%", "100%"],
    )
    ax.spines[:].set_visible(False)
    ax.axhline(50, color="#A8B2B3", lw=1, ls="--", zorder=0)
    ax.tick_params(length=0, pad=6, labelcolor=ink, labelsize=11)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.046,
        0.349,
        "Native crop  /  confusion matrices",
        fontsize=14,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.953,
        0.35,
        "Rows show the true class. Columns show the prediction.",
        ha="right",
        fontsize=10,
        color=muted,
    )
    for j, m in enumerate(MODELS):
        ax = fig.add_axes([0.082 + j * 0.232, 0.111, 0.16, 0.164])
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        q = summary["results"]["native"][m]
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            n = q[["tn", "fp", "fn", "tp"][2 * a + b]]
            c = good if a == b else bad
            ax.add_patch(
                Rectangle((b, a), 1, 1, facecolor=c, alpha=0.06 + 0.25 * n / 50)
            )
            ax.text(
                b + 0.5,
                a + 0.5,
                str(n),
                ha="center",
                va="center",
                color=c,
                fontsize=15,
                weight="bold",
            )
        ax.spines[:].set_visible(False)
        ax.set(
            xticks=[0.5, 1.5], yticks=[0.5, 1.5], xticklabels=LABELS, yticklabels=LABELS
        )
        ax.tick_params(length=0, labelsize=9, labelcolor=muted)
        ax.set_title(m, fontsize=11, color=ink, weight="bold", pad=7)
    fig.text(
        0.045,
        0.026,
        "Fake score ≥ 0.5   /   Native = center 224 × 224 with no resize   /   32 px = shrink and restore the resized crop   /   Dashed line = 50% chance",
        color=muted,
        fontsize=10,
    )
    fig.savefig(out / "E5_comparison.png", dpi=170)
    plt.close(fig)


def gallery(out, preds):
    # Rotate heads within each outcome and never reuse a scene.
    rng = np.random.default_rng(429)
    candidates = [r for r in preds if r["condition"] == "native"]
    rng.shuffle(candidates)
    order = ["TN", "FP", "TP", "FN"]
    picked = {}
    used = set()
    for k in sorted(order, key=lambda o: sum(r["outcome"] == o for r in candidates)):
        for j in range(3):
            idx = (j + order.index(k)) % 4
            pool = [
                r for r in candidates if r["outcome"] == k and r["pair_id"] not in used
            ]
            if not pool:
                raise ValueError("Insufficient distinct scenes for " + k)
            case = min(pool, key=lambda r: (MODELS.index(r["model"]) - idx) % 4)
            used.add(case["pair_id"])
            picked[j, k] = case
    chosen = [picked[j, k] for j in range(3) for k in order]
    csvfile(out / "E6_cases.csv", chosen)
    fig = plt.figure(figsize=(12.8, 12.4), facecolor=paper)
    fig.text(
        0.039,
        0.950,
        "Which predictions went wrong?",
        fontsize=24,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.04,
        0.919,
        "Native 224 px crops   /   Each caption names the model and gives its predicted-class score.",
        fontsize=12,
        color=muted,
    )
    for col, (title, subtitle) in enumerate(
        [
            ("Real → Real", "Correct photo"),
            ("Real → Fake", "False alarm"),
            ("Fake → Fake", "Detected fake"),
            ("Fake → Real", "Missed fake"),
        ]
    ):
        x = 0.04 + col * 0.237
        c = good if col % 2 == 0 else bad
        fig.text(x, 0.876, title, fontsize=16, color=c, weight="bold")
        fig.text(x, 0.857, subtitle, fontsize=10, color=muted)
    for j, row in enumerate(chosen):
        line, col = divmod(j, 4)
        x = 0.04 + col * 0.237
        y = 0.642 - line * 0.266
        ax = fig.add_axes([x, y, 0.194, 0.2003])
        with Image.open(NATIVE / row["path"]) as im:
            ax.imshow(im)
        ax.axis("off")
        c = good if col % 2 == 0 else bad
        fig.text(x, y - 0.018, row["model"], color=ink, fontsize=10.6, weight="bold")
        fig.text(
            x + 0.194,
            y - 0.018,
            score(float(row["confidence"])),
            ha="right",
            color=c,
            weight="bold",
            fontsize=10.6,
        )
        fig.text(
            x,
            y - 0.035,
            row["generator"] + "  /  " + row["pair_id"],
            fontsize=8.5,
            color=muted,
        )
    fig.text(
        0.04,
        0.026,
        "Selected by outcome across the four models. Scores are uncalibrated. The grid does not represent error rates.",
        fontsize=10.4,
        color=muted,
    )
    fig.savefig(out / "E6.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    d = p.parse_args().out
    chart(d, json.loads((d / "E5.json").read_text()))
    gallery(d, table(d / "predictions.csv"))
