"""Tests for the v1 cooldown shape."""
import math
import unittest

from train import COOLDOWN_SHAPES, wsd_lr

TOTAL, STAGE1, WARMUP = 18_310, 12_817, 62
LAST = TOTAL - 1
QUARTER = STAGE1 + (TOTAL - STAGE1 - 1) // 4


def lr(step, shape):
    return wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP, shape)


class CooldownShapeTest(unittest.TestCase):
    def test_default_is_linear_control(self):
        for step in (0, 61, 62, STAGE1 - 1, STAGE1, QUARTER, LAST):
            self.assertEqual(wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP), lr(step, "linear"))

    def test_warmup_and_stable_are_unchanged(self):
        for step in range(0, STAGE1, 97):
            self.assertEqual(lr(step, "1-sqrt"), lr(step, "linear"))

    def test_endpoints(self):
        for shape in COOLDOWN_SHAPES:
            self.assertEqual(lr(STAGE1, shape), 1.0)
            self.assertEqual(lr(LAST, shape), 0.0)

    def test_quarter_point(self):
        self.assertAlmostEqual(lr(QUARTER, "linear"), 0.75)
        self.assertAlmostEqual(lr(QUARTER, "1-sqrt"), 0.5)

    def test_1sqrt_is_monotone_and_below_linear(self):
        previous = math.inf
        for step in range(STAGE1, TOTAL):
            value = lr(step, "1-sqrt")
            self.assertLessEqual(value, previous)
            self.assertLessEqual(value, lr(step, "linear") + 1e-12)
            previous = value

    def test_unknown_shape_rejected(self):
        with self.assertRaises(ValueError):
            lr(STAGE1, "cosine")


if __name__ == "__main__":
    unittest.main()
