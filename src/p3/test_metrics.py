"""Small deterministic unit tests. No CLIP, images or network needed."""

import unittest

from evaluate import metrics


def pairs():
    return [
        dict(
            pair_id=str(i),
            generator=f"g{i % 5}" if y else "Camera",
            label=y,
            prediction=y,
            score_fake=float(y),
        )
        for i in range(50)
        for y in (0, 1)
    ]


class MetricsTest(unittest.TestCase):
    def test_perfect(self):
        m = metrics(pairs())
        self.assertEqual(m["confusion_matrix"], [[50, 0], [0, 50]])
        self.assertEqual(m["accuracy_pair_bootstrap_95"], [1, 1])
        self.assertAlmostEqual(m["average_precision"], 1)

    def test_all_tied(self):
        rows = pairs()
        for r in rows:
            r.update(score_fake=0.5, prediction=0)
        m = metrics(rows)
        self.assertEqual(m["confusion_matrix"], [[50, 0], [50, 0]])
        self.assertAlmostEqual(m["average_precision"], 0.5)
        self.assertIsNone(m["fake_precision"])
        self.assertEqual(m["accuracy_pair_bootstrap_95"], [0.5, 0.5])

    def test_wrong_real_is_a_false_positive(self):
        rows = pairs()
        rows[0].update(prediction=1, score_fake=1)
        m = metrics(rows)
        self.assertEqual(m["false_positives"], 1)
        self.assertEqual(m["false_negatives"], 0)
        self.assertAlmostEqual(m["average_precision"], 50 / 51)


if __name__ == "__main__":
    unittest.main()
