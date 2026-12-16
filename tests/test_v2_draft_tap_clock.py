"""Independent checks of the common phase and scale for translated taps."""

from fractions import Fraction as F
from itertools import combinations
from random import Random
from types import SimpleNamespace
import unittest

from ez2rc.v2.draft_color_taps import _common_scale, _windows, check_translation
from ez2rc.v2.spatial_constraints import intersect_scale


class TapClockTest(unittest.TestCase):
    def test_window_envelope_matches_all_contiguous_means(self):
        rng = Random(211)
        for size in (8, 15, 16, 25, 40):
            frames = range(size)
            times = {f: F(7*f, 2) for f in frames}
            centers = [7*f + rng.randint(-2, 2) for f in frames]
            edges = [(v-1, v+1) for v in centers]
            bands = list(_windows('edge', frames, edges, times, F(200)))
            self.assertTrue(bands)
            for scale in (F(375), F(400), F(428)):
                limits = [times[f]/200 - centers[f]/scale for f in frames]
                averages = [sum(limits[a:b])/(b-a) for a in frames for b in range(a+8, size+1)]
                self.assertEqual(max(t+a/scale for _, t, a, _ in bands), max(averages)-1/scale)
                self.assertEqual(min(t+b/scale for _, t, _, b in bands), min(averages)+1/scale)

    def test_phase_projection_matches_exhaustive_interval_intersections(self):
        rng = Random(801)
        beats = {'x': F(1, 8), 'y': F(2, 3)}
        for drift in (0, 1, 4, 9):
            rows = []
            for i in range(27):
                key = 'xy'[i % 2]
                t = F(i, 20)
                y = 480*(t-beats[key]) + rng.randint(-drift, drift)
                rows.append((key, t, -y-2, -y+2))
            scale = F(470), F(490)
            expected = scale
            for (a, t, low, high), (b, u, lo, hi) in combinations(rows, 2):
                expected = intersect_scale(expected, lo-high, hi-low, t-u-beats[a]+beats[b])
                if expected is None:
                    break
            self.assertEqual(_common_scale(rows, beats, scale), expected)

    def test_unresolved_tie_and_incompatible_spatial_scale_are_vetoes(self):
        times = {i: 10*i for i in range(170)}
        track = {'edge': {i: 10+(i-50)*8 for i in range(50, 74)}}
        references = [SimpleNamespace(name=str(k), beat=float(k), first=50*k, last=50*k+23,
                                      edges=[(9+8*j, 11+8*j) for j in range(24)]) for k in (0, 2)]

        def fit(other, error, scale=(F(390), F(410))):
            return check_translation(track, {'edge': [[1, 1], other]}, {'edge': F(1)}, references,
                                     times, '120', (F(390), F(410)), F(error), scale)

        self.assertIsNotNone(fit([17, 16], 1))
        self.assertIsNone(fit([65, 64], 10))
        limiting = F(1625, 4)
        self.assertIsNotNone(fit([17, 16], 1, (limiting, F(410))))
        self.assertIsNone(fit([17, 16], 1, (limiting+F(1, 1000), F(410))))

    def test_opposite_drift_in_two_halves_cannot_cancel_out(self):
        frames = range(24)
        times = {f: 10*f for f in frames}
        centers = [10*f + (4 if f < 12 else -4) for f in frames]
        edges = [(v-1, v+1) for v in centers]
        rows = list(_windows('tap', frames, edges, times, F(500)))
        self.assertIsNone(_common_scale(rows, {'tap': F(0)}, (F(499), F(501))))
