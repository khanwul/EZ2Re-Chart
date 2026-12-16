"""A single spatial scale must explain different kinds of recovered lines."""
from types import SimpleNamespace
import unittest

import numpy as np
from ez2rc.v2.barline_grid import infer_barline_grid


def scene(shoulder, cap):
    # Only the last two numbered lines have a continuous motion path.
    # The first line changes speed after its flash and center crossing,
    # so its row clock conflicts with the next independent one.
    ids = np.arange(320)
    fields = np.zeros((len(ids), 3, 120))
    line = np.array([43., 123., 59.])
    times = ids.astype(float)*10
    lights = 100 - (ids-13) % 32 * 3
    for beat in (0, 4, 5, 8, 9):
        for j in range(23):
            y = 5*(j+1)
            if beat == 0 and 15 <= j <= 21:
                y += 3*min(j-14, 22-j)
            fields[2+32*beat+j, :, y] = line
    # A visible line is disconnected from both neighbors. A later
    # chord leaves a strip on the last row of a different line.
    for j in range(28):
        y = cap+4*j+min(j, 2)
        fields[75+j, :, y] = line
    for j in range(23):
        y = shoulder+5*j
        fields[200+j, :, max(0, y-8):y] = 230
        fields[200+j, :, y] = .7*line
    lanes = [dict(roi=[10*i, 0, 10*i+10, 120]) for i in range(3)]
    profile = dict(lanes=lanes, judge_y=132, effect_top=120)
    params = dict(barline_min_brightness=30., barline_max_brightness=170.,
                  barline_max_thickness=3, brightness_threshold=40., edge_threshold=10.)
    obs = SimpleNamespace(id='obs', chunks=lambda: iter([
        dict(frame_id=ids, timestamp_ms=times, projection=fields, beat_brightness=lights)]),
        manifest=dict(metadata=dict(profile=profile), key=dict(parameters=dict(algorithm=params))))
    links = np.array([[i, i-1, 0, 0, 0, 0, 5, 1, 0] for i in range(258, 320)], dtype=float)
    motion = SimpleNamespace(id='motion', chunks=lambda: iter([
        dict(frame_id=ids, timestamp_ms=times, scroll_px=5*ids, reference_frame=ids-1,
             step_error_px=ids*0, status=(ids>=258).astype(int), links=links)]),
        manifest=dict(key=dict(parents=['obs'], parameters=dict(
            match_tolerance_px=.35, max_speed_px_per_ms=1.))))
    return infer_barline_grid(obs, motion, '187.5', None, observed_meter=True)


class JointBarlineScaleTest(unittest.TestCase):
    def test_independent_positions_with_disjoint_scales_do_not_close_a_gap(self):
        grid = scene(3, 3)
        pulse = grid['line_spacing']['crossings']['barline:1']['indicator_pulse']
        self.assertEqual(pulse['scale_px_per_beat'][0], [164, 1])
        self.assertEqual(grid['barline_beats'], [[0, 1], [9, 4], [4, 1], [5, 1], [8, 1], [9, 1]])
        self.assertEqual(grid['uncertain_measure_spans'], [[[5, 1], [8, 1]]])
        self.assertFalse(any('exposed_strip' in t for t in grid['tracks']))

    def test_one_shared_scale_at_either_endpoint_suffices(self):
        for shoulder, cap, shared in [(3, 5, 156), (1, 3, 164)]:
            with self.subTest(shared=shared):
                grid = scene(shoulder, cap)
                pulse = grid['line_spacing']['crossings']['barline:1']['indicator_pulse']
                exposed = grid['tracks'][-1]['exposed_strip']['indicator_pulse']
                self.assertEqual(pulse['scale_px_per_beat'][0], [shared, 1])
                self.assertEqual(exposed['scale_px_per_beat'][1], [shared, 1])
                self.assertIn([25, 4], grid['barline_beats'])
                self.assertFalse(grid['uncertain_measure_spans'])
