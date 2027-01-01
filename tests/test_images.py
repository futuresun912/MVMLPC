"""Test image transforms on synthetic inputs, without network or data files."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_images import transform, fit_pca


class ImageTests(unittest.TestCase):
    def test_histograms(self):
        raw = np.array([[1, 3, 4], [5, 15, 20], [0, 0, 0]], dtype=np.uint32)
        h = transform(raw)
        np.testing.assert_allclose(h[0] ** 2, raw[0] / raw[0].sum(), atol=1e-7)
        np.testing.assert_array_equal(h[0], h[1])
        np.testing.assert_array_equal(h[2], np.zeros(3))
        np.testing.assert_array_equal(transform(raw, gist=True), raw)
        with self.assertRaises(ValueError):
            transform(np.array([[-1, 2]]))

    def test_pca(self):
        g = np.random.default_rng(57)
        raw = g.random((450, 70))
        train = g.permutation(len(raw))[:270]
        x = transform(raw)
        z, m, b, r = fit_pca(x, train)
        a = x[train].astype(float)
        s = np.linalg.svd(a - a.mean(0), compute_uv=False) ** 2
        frac = np.cumsum(s) / s.sum()
        k = 1 + np.searchsorted(frac, 0.9)
        self.assertEqual(k, len(r))
        np.testing.assert_allclose(frac[:k], r, atol=5e-6)
        np.testing.assert_allclose(a.mean(0), m, atol=1e-7)
        np.testing.assert_allclose(b.T @ b, np.eye(k), atol=5e-5)
        np.testing.assert_allclose((x - m) @ b, z, atol=1e-6)
        np.testing.assert_allclose(z[train].mean(0), 0, atol=1e-6)
        x[np.setdiff1d(np.arange(len(x)), train)] *= 4
        z2, m2, b2, r2 = fit_pca(x, train)
        for src, dst in ((z[train], z2[train]), (m, m2), (b, b2), (r, r2)):
            np.testing.assert_allclose(src, dst, atol=1e-6)
        short, _, _, rr = fit_pca(x, train, limit=5)
        self.assertEqual(short.shape[1], 5)
        self.assertLess(rr[-1], 0.9)


if __name__ == '__main__':
    unittest.main()
