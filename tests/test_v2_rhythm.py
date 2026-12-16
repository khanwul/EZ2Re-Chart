"""Exact finite grids; uncertainty and physical ambiguity remain visible."""
from fractions import Fraction as F
import unittest

from ez2rc.v2.contracts import ratio, read_ratio
from ez2rc.v2.rhythm import DEFAULT_SUBDIVISIONS, RhythmGrid, grid_candidates


def domain(lo, hi, left=True, right=True):
    return {'lower': ratio(F(lo)), 'upper': ratio(F(hi)),
            'lower_inclusive': left, 'upper_inclusive': right}


class RhythmTest(unittest.TestCase):
    def test_grid_union_deduplicates_equal_rationals_and_retains_support(self):
        actual = grid_candidates(domain(0, 1), RhythmGrid([2, 3]))
        self.assertEqual([read_ratio(c['beat']) for c in actual], [F(0), F(1,3), F(1,2), F(2,3), F(1)])
        self.assertEqual(actual[0]['subdivisions'], [2, 3])
        self.assertEqual(actual[2]['subdivisions'], [2])

    def test_negative_beats_and_open_boundaries(self):
        grid = RhythmGrid([3])
        self.assertEqual([read_ratio(c['beat']) for c in grid_candidates(domain(-1, F(1,3), False, False), grid)],
                         [F(-2,3), F(-1,3), F(0)])
        self.assertEqual(grid_candidates(domain(0, 0, False), grid), [])
        self.assertEqual(grid_candidates(domain(F(1,10), F(1,5)), grid), [])
        self.assertIsNone(grid_candidates(None, grid))
