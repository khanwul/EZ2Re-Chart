"""Procedural line crossings observed through the sides of bright lanes."""

from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

from ez2rc.v2.barline_grid import independent_assignments, infer_barline_grid
from ez2rc.v2.barline_occlusion import _compatible
from ez2rc.v2.barline_seams import capture_phase


class SeamCrossingTests(unittest.TestCase):
    def setUp(self):
        self.scene()

    def scene(self):
        # Each beat lasts 32 frames. Each frame moves the field five pixels.
        ids = np.arange(452)
        self.lanes = [dict(roi=[40*i, 7, 40*i+40, 127]) for i in range(3)]
        profile = dict(lanes=self.lanes, judge_y=139, effect_top=127)
        params = dict(barline_min_brightness=30., barline_max_brightness=170.,
                      barline_max_thickness=3, brightness_threshold=40., edge_threshold=10.)
        self.field = np.zeros((len(ids), 3, 120))
        self.sides = np.zeros((len(ids), 3, 120, 2), np.uint8)
        self.lights = 100 - (ids-13) % 32 * 3
        self.times = ids.astype(float)*10
        self.line = [44., 128., 61.]
        self.profile = np.array([[0, 5], [11, 12], [5, 0]])
        self.legacy = False
        for beat in (*range(9), 12, 13):
            for j in range(23):
                f, y = 2+32*beat+j, 5*(j+1)
                self.field[f, :, y] = self.line
                self.sides[f, :, y, :] = np.array(self.line)[:, None]
                if beat < 6:
                    # A visible line outside one covered lane calibrates
                    # that lane's response at the same row.
                    self.body(f, y, beat % 3, self.profile[beat % 3])
        self.first = 2+32*9+8
        self.hidden(self.first)
        links = np.array([[i, i-1, 0, 0, 0, 0, 5, 1, 0] for i in ids[1:]], dtype=float)
        self.motion = SimpleNamespace(id='motion', chunks=lambda: iter([
            dict(frame_id=ids, timestamp_ms=self.times, scroll_px=5*ids, reference_frame=ids-1,
                 step_error_px=ids*0, status=ids*0+1, links=links)]),
            manifest=dict(key=dict(parents=['obs'], parameters=dict(
                match_tolerance_px=.01, max_speed_px_per_ms=1.))))
        self.ids = ids
        self.obs = SimpleNamespace(id='obs', chunks=self.chunks,
                                   manifest=dict(metadata=dict(profile=profile), key=dict(parameters=dict(algorithm=params))))

    def body(self, f, y, lane, strength):
        self.field[f, lane] = 217
        self.field[f, lane, y] += sum(strength)/40
        self.sides[f, lane] = [107, 93]
        self.sides[f, lane, y] = self.sides[f, lane, y]+strength

    def hidden(self, start):
        for j in range(23):
            for lane, strength in enumerate([[0, 4], [9, 10], [4, 0]]):
                self.body(start+j, 5*(j+1), lane, strength)

    def chunks(self):
        for section in np.array_split(self.ids, 9):
            chunk = dict(frame_id=section, timestamp_ms=self.times[section],
                         projection=self.field[section], beat_brightness=self.lights[section])
            if not self.legacy:
                chunk['lane_sides'] = self.sides[section]
            yield chunk

    def infer(self):
        return infer_barline_grid(self.obs, self.motion, '187.5', None, observed_meter=True)

    def assert_unresolved(self):
        result = self.infer()
        self.assertEqual(result['uncertain_measure_spans'], [[[8, 1], [12, 1]]])
        self.assertFalse(any('covered_seams' in track for track in result['tracks']))

    def test_only_independent_lines_can_calibrate_and_bracket_an_irregular_crossing(self):
        result = self.infer()
        track = result['tracks'][-1]
        proof = track['covered_seams']
        self.assertEqual(proof['beat'], [37, 4])
        self.assertEqual(proof['strong_frames'], [11, 11])
        self.assertEqual(proof['anchors'], ['barline:8', 'barline:9'])
        self.assertEqual(len(proof['frame_phase_px']), 2)
        self.assertEqual(track['observations'][0]['y_px'], 12)
        self.assertEqual(len(proof['reference_peaks']), 4)
        for column in proof['reference_peaks']:
            self.assertEqual(len(column), 2)
            self.assertFalse(column.keys() & set(proof['anchors']))
        rows = result['hypotheses'][0]
        self.assertEqual(len(independent_assignments(rows)), 11)
        self.assertNotIn(track['id'], {r['marker_id'] for r in independent_assignments(rows)})
        self.assertEqual(result['barline_beats'][-3:], [[37, 4], [12, 1], [13, 1]])
        self.assertFalse(result['uncertain_measure_spans'])

    def test_two_occlusion_types_use_the_original_brackets(self):
        for j in range(23):
            f, y = 2+32*11+j, 5*(j+1)
            self.field[f, :, max(0, y-8):y] = 227
            self.field[f, :, y] = .7*np.array(self.line)
        result = self.infer()
        self.assertFalse(result['uncertain_measure_spans'])
        self.assertEqual(result['barline_beats'][-4:], [[37, 4], [11, 1], [12, 1], [13, 1]])
        self.assertEqual(len(independent_assignments(result['hypotheses'][0])), 11)
        strip, seam = result['tracks'][-2:]
        self.assertEqual(strip['exposed_strip']['anchors'], seam['covered_seams']['anchors'])

    def test_incomplete_coverage_competing_tracks_and_wrong_signatures_are_withheld(self):
        for problem in ('legacy', 'gap', 'exposed', 'flat', 'quantized', 'lost', 'double', 'two_lines',
                        'full_flash', 'unrelated', 'wrong_speed', 'no_clock', 'too_short', 'no_calibration',
                        'inconsistent_halves', 'constant_profile'):
            with self.subTest(problem=problem):
                self.scene()
                if problem == 'legacy':
                    self.legacy = True
                if problem == 'gap':
                    self.lanes[1]['roi'][0] += 1
                if problem == 'exposed':
                    self.field[self.first+10, 1] = 84
                if problem in ('flat', 'quantized', 'unrelated'):
                    for j in range(23):
                        f, y = self.first+j, 5*(j+1)
                        self.sides[f, :, y] = self.sides[f, :, y-1]+6
                        if problem == 'quantized':
                            self.sides[f, 1, y, 0] = self.sides[f, 1, y-1, 0]+1
                        if problem == 'unrelated':
                            self.sides[f, 2, y, 0] += 12
                if problem == 'lost':
                    self.sides[self.first+7, 1, 40, 0] = 107
                if problem == 'double':
                    self.sides[self.first+8, :, 68] = self.sides[self.first+8, :, 45]
                if problem == 'two_lines':
                    self.hidden(self.first+48)
                if problem == 'full_flash':
                    self.field[self.first+4, :, 25] += 6
                if problem == 'wrong_speed':
                    for j in range(23):
                        f = self.first+j
                        self.sides[f] = np.roll(self.sides[f], 2*(11-j), axis=1)
                if problem == 'inconsistent_halves':
                    for j in range(12, 23):
                        f, y = self.first+j, 5*(j+1)
                        self.sides[f, 1, y] = [112, 98]
                        self.sides[f, 0, y, 1] = 95
                        self.sides[f, 2, y, 0] = 109
                if problem == 'constant_profile':
                    for beat in range(6):
                        for j in range(23):
                            self.body(2+32*beat+j, 5*(j+1), beat % 3, [8, 8])
                if problem == 'no_clock':
                    self.lights[:] = 10
                if problem == 'too_short':
                    self.sides[self.first:self.first+4] = 0
                if problem == 'no_calibration':
                    self.sides[2:25, 0] = 91
                self.assert_unresolved()

    def test_phase_must_fit_the_entire_scale_interval(self):
        frames = {j: Fraction(j*10) for j in range(15)}
        rows = [dict(frame_id=j, visible_range_px=[j*3, j*3]) for j in range(1, 13)]

        def fit(s):
            return capture_phase([rows], (Fraction(0),), Fraction(500), frames, (Fraction(150), Fraction(s)))

        self.assertIsNotNone(fit(165))
        self.assertIsNone(fit(166))

    def test_joint_crossing_vetoes_do_not_depend_on_detection_order(self):
        times = {j: Fraction(j*10) for j in range(100)}

        def item(beat, reset, vertical):
            frames = [{'frame_id': f} for f in range(reset-10, reset+10)]
            crossing = dict(frame_id=reset, cycle=reset//32, height_px=[[vertical, 1], [vertical+1, 1]])
            return Fraction(beat), frames, dict(crossings=[None, crossing, None])

        def accepts(first, second):
            for order in ([first, second], [second, first]):
                yield _compatible(order, times, Fraction(320), (Fraction(159), Fraction(161)))

        first = item(1, 40, 50)
        self.assertEqual(list(accepts(first, item(2, 72, 51))), [True, True])
        for conflict in [item(2, 72, 52), item(2, 74, 50), item(1, 72, 50), item(2, 55, 50)]:
            self.assertEqual(list(accepts(first, conflict)), [False, False])
