import unittest

import numpy as np

from grokking.data import all_pairs, make_split, split_indices


class TestData(unittest.TestCase):
    def test_all_pairs_distinct(self):
        pairs = all_pairs()
        self.assertEqual(len(pairs), 113 * 113)
        self.assertEqual(len(np.unique(pairs, axis=0)), 113 * 113)

    def test_labels_and_one_hot(self):
        (x, y, _), _ = make_split(seed=0)
        a = x[:, :113].argmax(1)
        b = x[:, 113:].argmax(1)
        self.assertTrue(bool(((a + b) % 113 == y).all()))
        self.assertTrue(bool((x.sum(1) == 2).all()))

    def test_disjoint_split(self):
        (tr, _), (te, _) = split_indices(seed=1)
        self.assertEqual(len(tr), 7661)
        self.assertEqual(len(tr) + len(te), 113 * 113)
        self.assertEqual(len(np.intersect1d(tr, te)), 0)

    def test_split_is_seeded(self):
        self.assertTrue(np.array_equal(split_indices(3)[0][0], split_indices(3)[0][0]))
        self.assertFalse(np.array_equal(split_indices(3)[0][0], split_indices(4)[0][0]))

    def test_sampled_split_leaks(self):
        (tr, ctr), (te, cte) = split_indices(seed=0, sampled=100_000)
        self.assertEqual(ctr.sum(), 60_000)
        self.assertEqual(cte.sum(), 40_000)
        leaked = cte[np.isin(te, tr)].sum() / cte.sum()
        self.assertGreater(leaked, 0.98)

    def test_weights_sum_to_one(self):
        for _, _, w in make_split(seed=0, sampled=100_000):
            self.assertAlmostEqual(float(w.sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
