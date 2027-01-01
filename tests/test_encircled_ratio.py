import unittest
from decimal import Decimal, localcontext

import numpy as np

from OLBtools import gaussian_beam_encircled_ratio


class EncircledRatioTest(unittest.TestCase):
    def test_small_apertures(self):
        # At the waist, a unit beam radius makes the aperture radius equal to c.
        radii = np.array([1e-9, 1e-6, 0.01, 0.5, 1.0, 10.0])
        with localcontext() as ctx:
            ctx.prec = 50
            expected = [float(1 - (-2 * Decimal(str(r)) ** 2).exp()) for r in radii]
        actual = gaussian_beam_encircled_ratio(1.0, 1.55e-6, 0.0, radii)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)

    def test_finite_distance(self):
        # A small receiver in the far field collects a positive fraction.
        ratio = gaussian_beam_encircled_ratio(0.01, 1.55e-6, 1e9, 1e-4)
        self.assertGreater(ratio, 0)
        self.assertEqual(gaussian_beam_encircled_ratio(0.01, 1.55e-6, 1e9, 0.0), 0)
