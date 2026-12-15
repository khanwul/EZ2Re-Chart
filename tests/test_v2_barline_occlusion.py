"""Measure lines peeking out below otherwise opaque chords."""
from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

from ez2rc.v2.barline_grid import independent_assignments, infer_barline_grid


class CoveredCrossingTests(unittest.TestCase):
    def setUp(self):
        # One beat is 32 frames or 160 pixels. Put the reference row away
        # from zero so that the test also checks local image coordinates.
        ids = np.arange(190)
        lanes = [dict(roi=[10*i, 7, 10*i+10, 127]) for i in range(3)]
        profile = dict(lanes=lanes, judge_y=139, effect_top=127)
        params = dict(barline_min_brightness=30., barline_max_brightness=170.,
                      barline_max_thickness=3, brightness_threshold=40., edge_threshold=10.)
        self.field = np.zeros((len(ids), 3, 120))
        self.light = 100 - (ids-13) % 32 * 3
        self.line = np.array([43., 123., 59.])
        self.start = 74
        self.time = ids.astype(float)*10
        self.time[::2] += .25
        for beat in (0, 1, 4, 5):
            for j in range(23):
                self.field[2+32*beat+j, :, 5*(j+1)] = self.line
        self.chord(self.start, .7*self.line)
        self.obs = SimpleNamespace(id='obs', chunks=lambda: iter([
            dict(frame_id=ids[a:b], timestamp_ms=self.time[a:b], projection=self.field[a:b],
                 beat_brightness=self.light[a:b]) for a, b in [(0, 83), (83, len(ids))]]),
            manifest=dict(metadata=dict(profile=profile), key=dict(parameters=dict(algorithm=params))))
        self.links = np.array([[i, i-1, 0, 0, 0, 0, 5, 1, 0] for i in ids[1:]], dtype=float)
        self.motion = SimpleNamespace(id='motion', chunks=lambda: iter([
            dict(frame_id=ids, timestamp_ms=self.time, scroll_px=5*ids, reference_frame=ids-1,
                 step_error_px=ids*0, status=ids*0+1, links=self.links)]),
            manifest=dict(key=dict(parents=['obs'], parameters=dict(
                match_tolerance_px=.01, max_speed_px_per_ms=1.))))

    def chord(self, frame, strip):
        for j in range(23):
            y = 5*(j+1)
            self.field[frame+j, :, max(0, y-8):y] = 230
            self.field[frame+j, :, y] = strip

    def infer(self):
        return infer_barline_grid(self.obs, self.motion, '187.5', None, observed_meter=True)

    def assert_gap(self):
        result = self.infer()
        self.assertEqual(result['uncertain_measure_spans'], [[[1, 1], [4, 1]]])
        self.assertFalse(any('exposed_strip' in t for t in result['tracks']))

    def test_irregular_measures_and_exact_crossing_with_variable_frame_times(self):
        grid = self.infer()
        self.assertEqual(grid['barline_beats'], [[0, 1], [1, 1], [9, 4], [4, 1], [5, 1]])
        self.assertFalse(grid['uncertain_measure_spans'])
        covered = grid['tracks'][-1]
        self.assertEqual(covered['observations'][0]['visible_range_px'], [10.5, 12.5])
        self.assertEqual(covered['exposed_strip']['strong_frames'], [11, 11])
        self.assertEqual(grid['crossing_markers'][2]['id'], covered['id'])
        self.assertIn('crossing_band_ms_exact', grid['crossing_markers'][2])
        anchors = independent_assignments(grid['hypotheses'][0])
        self.assertEqual([v['beat'] for v in anchors], [[0, 1], [1, 1], [4, 1], [5, 1]])

    def test_opaque_and_blurred_chords_and_an_inconsistent_lane(self):
        for strip in (0, 10, 65, [37, 100, 95]):
            with self.subTest(strip=strip):
                self.chord(self.start, strip)
                self.assert_gap()

    def test_cut_occlusion_and_overlapping_candidates(self):
        original = self.field.copy()
        self.field[self.start+6] = 0
        self.assert_gap()
        self.field[:] = original
        self.field[self.start+6, :, 73:78] = 240
        self.field[self.start+6, :, 78] = self.line
        self.assert_gap()
        self.field[:] = original
        self.field[self.start+4, 0, 25] = 90
        self.assert_gap()

    def test_missing_rise_or_contradictory_displacement(self):
        original = self.light.copy()
        self.light[77:109] = 10
        self.assert_gap()
        self.light[:] = original
        self.links[self.start+8, 6] += 5
        self.assert_gap()

    def test_insufficient_support_in_half_of_the_field(self):
        self.field[self.start:self.start+4] = 0
        self.assert_gap()

    def test_a_partial_recovery_does_not_assume_the_remaining_meter(self):
        self.field[self.start:self.start+23] = 0
        self.chord(66, .7*self.line)
        grid = self.infer()
        self.assertIn([2, 1], grid['barline_beats'])
        self.assertEqual(grid['uncertain_measure_spans'], [[[2, 1], [4, 1]]])
        self.assertIsNone(grid['hypotheses'][0]['assignments'][-1]['measure_index'])

    def test_fixed_meter_never_uses_the_search(self):
        grid = infer_barline_grid(self.obs, self.motion, '187.5', Fraction(1))
        self.assertEqual(len(grid['crossing_markers']), 4)
        self.assertFalse(any('exposed_strip' in t for t in grid['tracks']))
