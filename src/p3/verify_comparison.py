"""Cross-check exported metrics and predictions against scikit-learn and NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare import MODELS, OTHER, PROGAN, VIEWS, WEIGHTS, embeddings, head, table
from fetch import INDEX, ROOT
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def verify(folder, team, upstream):
    rows = table(INDEX)
    meta = json.loads((folder / "E5.json").read_text())
    pred = table(folder / "predictions.csv")
    assert len(pred) == 1200
    features = embeddings(rows)
    for j, m in enumerate(MODELS):
        path = (team / "checkpoints" if j else upstream / "pretrained_weights") / (
            WEIGHTS[j] + ".pth"
        )
        w, b = head(path)
        for view in VIEWS + ["progan", "team_8_domains"]:
            if view in VIEWS:
                sub = [
                    row
                    for row in pred
                    if row["condition"] == view and row["model"] == m
                ]
                assert [r["path"] for r in sub] == [r["path"] for r in rows]
                y = np.array([int(r["label"]) for r in rows])
                scores = np.array([float(r["score_fake"]) for r in sub])
                logits = (
                    features[view].astype(np.float64) @ w.numpy().astype(np.float64) + b
                )
                np.testing.assert_allclose(
                    scores, 1 / (1 + np.exp(-logits)), atol=2e-6, rtol=0
                )
                assert np.array_equal(logits >= 0, [int(r["prediction"]) for r in sub])
                np.testing.assert_allclose(
                    np.maximum(scores, 1 - scores),
                    [float(r["confidence"]) for r in sub],
                )
            else:
                stem = PROGAN[j] if view == "progan" else OTHER[j]
                ref = table(team / "results/predictions" / (stem + ".csv"))
                scores = np.array([float(r["fake_score"]) for r in ref])
                y = np.array([int(r["true_label"]) for r in ref])
            p = scores >= 0.5
            data = meta["results"][view][m]
            np.testing.assert_allclose(
                [
                    accuracy_score(y, p),
                    average_precision_score(y, scores),
                    roc_auc_score(y, scores),
                    precision_score(y, p, zero_division=0),
                    recall_score(y, p),
                    f1_score(y, p),
                    recall_score(y, p, pos_label=0),
                ],
                [
                    data[k] or 0
                    for k in [
                        "accuracy",
                        "ap",
                        "roc_auc",
                        "precision",
                        "recall",
                        "f1",
                        "specificity",
                    ]
                ],
                atol=1e-10,
                rtol=0,
            )
            assert confusion_matrix(y, p).ravel().tolist() == [
                data[k] for k in ["tn", "fp", "fn", "tp"]
            ]
    cases = table(folder / "E6_cases.csv")
    assert len(cases) == len({r["pair_id"] for r in cases}) == 12
    assert all(r in pred and r["condition"] == "native" for r in cases)
    assert all(
        sum(r["outcome"] == k for r in cases) == 3 for k in ["TP", "TN", "FP", "FN"]
    )
    print("Verified 1,200 external scores, 20 metric sets and 12 E6 examples.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--team", type=Path, default=ROOT)
    p.add_argument("--upstream", type=Path, default=ROOT / "data/ufd")
    verify(**vars(p.parse_args()))
