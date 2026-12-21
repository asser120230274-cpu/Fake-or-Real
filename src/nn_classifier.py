"""
Cosine-Distance Nearest Neighbor (k-NN) detector on frozen CLIP features.
Implements Section 4 (Nearest Neighbor) of Ojha et al. (CVPR 2023).
"""

import numpy as np
import torch
import torch.nn.functional as F


class CosineNNDetector:
    """Non-parametric k-NN real-vs-fake classifier using L2-normalized CLIP embeddings."""

    def __init__(self, features: np.ndarray, labels: np.ndarray, device: str | None = None):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        feats_t = torch.from_numpy(features).float().to(self.device)
        self.bank_all = F.normalize(feats_t, p=2, dim=1)
        self.labels = torch.from_numpy(labels).long().to(self.device)
        self.bank_real = self.bank_all[self.labels == 0]
        self.bank_fake = self.bank_all[self.labels == 1]

    @torch.no_grad()
    def predict(
        self,
        query_features: np.ndarray,
        k: int = 9,
        chunk_size: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (predicted_labels, fake_scores in [0, 1]) for query embeddings.
        - predicted_labels: majority vote among top-k closest cosine neighbors.
        - fake_scores: continuous ranking score derived from top-k fake vs. real similarity.
        """
        Q = F.normalize(torch.from_numpy(query_features).float().to(self.device), p=2, dim=1)
        preds, scores = [], []

        for i in range(0, len(Q), chunk_size):
            q = Q[i:i + chunk_size]
            _, idx = torch.topk(q @ self.bank_all.T, k=k, dim=1, largest=True, sorted=True)
            pred_b = (self.labels[idx].sum(dim=1) > (k / 2.0)).long().cpu().numpy()

            sim_r, _ = torch.topk(q @ self.bank_real.T, k=k, dim=1, largest=True, sorted=True)
            sim_f, _ = torch.topk(q @ self.bank_fake.T, k=k, dim=1, largest=True, sorted=True)
            diff = (sim_f.mean(dim=1) - sim_r.mean(dim=1)).cpu().numpy()
            score_b = np.clip(0.5 * (1.0 + diff), 0.0, 1.0)

            preds.append(pred_b)
            scores.append(score_b)

        return np.concatenate(preds), np.concatenate(scores)
