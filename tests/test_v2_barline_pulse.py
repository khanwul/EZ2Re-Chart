"""Moving lines seen through independent flashes of the beat indicator."""
from fractions import Fraction as F
import unittest

import numpy as np

from ez2rc.v2.barline_grid import independent_assignments
from ez2rc.v2.barline_pulse import pulse_bracket
from ez2rc.v2.barline_spacing import recover_disconnected_crossings


class PulseBracketTests(unittest.TestCase):
    def setUp(self):
        self.times = {f: F(f*10) for f in range(79)}
        self.lights = {f: 110 - 5*((f-10) % 20) for f in self.times}
        self.scale = F(98), F(102)
        self.tracks = []
        for start, offset in ((0, 0), (20, 25), (60, 0)):
            rows = []
            for j in range(19):
                # A change of speed after the last flash invalidates the
                # common row clock without invalidating the reset itself.
                y = 10 + 5*j + offset + (12 if start == 60 and j >= 12 else 0)
                rows.append(dict(frame_id=start+j, y_px=y, visible_range_px=np.array([y-.5, y+.5])))
            self.tracks.append(rows)

    def fit(self):
        return pulse_bracket(self.tracks, (F(0), F(3)), F(200), 55, self.times, self.lights, self.scale)

    def test_fractional_position_preserves_clock_disagreement_and_anchor_independence(self):
        markers = [dict(id=i, timestamp_interval_ms=[f*10, (f+1)*10])
                   for i, f in zip('abc', (9, 24, 69))]
        tracks = [dict(id=i, observations=rows) for i, rows in zip('abc', self.tracks)]
        labels = [dict(marker_id='a', beat=[0, 1]), dict(marker_id='c', beat=[3, 1])]
        trace = {'reason': 'disconnected_line_motion'}
        evidence = dict(status='conditional', crossings={'b': trace}, scale_px_per_beat=[[98, 1], [102, 1]])
        args = markers, tracks, labels, evidence, self.times, F(200), 55
        self.assertFalse(recover_disconnected_crossings(*args))
        self.assertEqual(recover_disconnected_crossings(*args, self.lights), {'b': F(3, 4)})
        self.assertTrue(trace['conflicting_anchor_rows'])
        self.assertEqual(trace['indicator_pulse']['reset_frames'], [10, 30, 50, 70])
        self.assertEqual(trace['indicator_pulse']['anchors'], ['a', 'c'])
        extra = dict(marker_id='b', beat=[3, 4], basis='indicator_pulse')
        self.assertEqual(independent_assignments({'assignments': labels + [extra]}), labels)

    def test_missing_extra_or_weak_pulses_are_not_cycles(self):
        original = self.lights
        for edits in ({f: 15 for f in range(50, 70)}, {39: 10, 40: 110}, {f: 1 for f in original}):
            self.lights = original | edits
            self.assertIsNone(self.fit())
        self.lights = original.copy()
        del self.lights[49]
        self.assertIsNone(self.fit())

    def test_inconsistent_reset_clock_or_anchors(self):
        self.times[30] += 12
        self.times[29] += 12
        self.times[31] += 6
        self.assertIsNone(self.fit())
        self.times = {f: F(f*10) for f in range(79)}
        for row in self.tracks[-1]:
            row['y_px'] += 15
            row['visible_range_px'] = [v+15 for v in row['visible_range_px']]
        self.assertIsNone(self.fit())

    def test_incomplete_or_ambiguous_sweep_keeps_review(self):
        self.tracks[1][5]['association_conflict'] = True
        self.assertIsNone(self.fit())
        self.tracks[1][5]['association_conflict'] = False
        for row in self.tracks[1][9:11]:
            row['visible_range_px'] = [row['y_px']-30, row['y_px']+30]
        self.assertIsNone(self.fit())
        del self.tracks[1][9]
        self.assertIsNone(self.fit())
