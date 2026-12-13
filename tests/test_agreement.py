"""Check pairing, score direction, ties and the published experiment table."""

import unittest
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from experiments.agreement import METRICS, SCORES, read_scores, summarize


class AgreementTest(unittest.TestCase):
    def test_direction_and_ties(self):
        values = np.array([[[1, 2, 2, 1, 1], [2, 2, 1, 2, 2], [3, 1, 0, 2, 2]]])
        rho, matching, _ = summarize(values)
        self.assertAlmostEqual(rho[0, 2], 1.0)
        self.assertEqual(matching[0, 2], 1)
        self.assertEqual(matching[0, 3], 0)  # One shared winner, different top sets.
        self.assertEqual(matching[3, 4], 1)
        with self.assertRaises(ValueError):
            summarize(np.ones_like(values))

    def test_published_table(self):
        scores = read_scores(SCORES)
        self.assertEqual(scores.shape, (20, 4, 5))
        rho, matching, _ = summarize(scores)
        for i, j in combinations(range(len(METRICS)), 2):
            correlations = []
            matches = 0
            for scene in scores:
                a, b = (scene[:, k] * (-1 if METRICS[k] == "NIQE" else 1) for k in (i, j))
                correlations.append(spearmanr(a, b).statistic)
                matches += set(np.flatnonzero(a == max(a))) == set(np.flatnonzero(b == max(b)))
            self.assertAlmostEqual(rho[i, j], np.mean(correlations))
            self.assertAlmostEqual(matching[i, j], matches / len(scores))
        self.assertAlmostEqual(rho[0, 1], 0.71)
        self.assertAlmostEqual(matching[0, 1], 7 / 20)
        self.assertAlmostEqual(rho[1, 2], -0.71)
        self.assertEqual(matching[1, 2], 0)
