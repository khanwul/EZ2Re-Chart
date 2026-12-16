"""Synthetic sweeps through a color ramp with independently numbered lines."""
from fractions import Fraction as F
from types import SimpleNamespace
import unittest

import numpy as np

from ez2rc.v2.contracts import ratio, read_ratio
from ez2rc.v2.draft_color_taps import confirm_color_taps, joint_starts
from ez2rc.v2.draft_indicator import _extremes, color_ranges, numbered_sweeps
from ez2rc.v2.draft_tap_sweeps import _sweep
from ez2rc.v2.endpoint_ranges import closed


def scene():
    lines, labels = [], []
    for k in range(38):
        first = 60*k + 100
        rows = []
        for j in range(19):
            y = 40+26*j
            rows.append(dict(frame_id=first+j, y_px=y, visible_range_px=[y-.5, y+.5]))
        lines.append(dict(id=str(k), observations=rows))
        labels.append(dict(marker_id=str(k), beat=[3*k, 1]))
    barlines = dict(bpm='120', tracks=lines, hypotheses=[dict(assignments=labels)])
    times = {f: f*25. for f in range(100, 2380)}
    colors = {f: [51-2*(f % 20), 200-8*(f % 20), 170-6*(f % 20)] for f in times}
    first = 60*11+120
    tracks = {k: {first+delay+j: 40+26*j for j in range(18)} for k, delay in [('a', 0), ('b', 5)]}
    return barlines, colors, times, tracks


class IndicatorTest(unittest.TestCase):
    def setUp(self):
        self.bars, self.colors, self.times, self.tracks = scene()

    def measure(self):
        return color_ranges(self.tracks, numbered_sweeps(self.bars), self.colors, self.times, 500, (519, 521), 1)

    def test_independent_sweeps_keep_both_scale_extremes_and_disjoint_halves(self):
        result, proof = self.measure()
        self.assertEqual(proof['reference_lines'], ['11', '12'])
        self.assertEqual(proof['calibration_lines'], 38)
        for key, beat in [('a', F(34)), ('b', F(137, 4))]:
            for bounds in [result[key]['range'], *result[key]['halves']]:
                self.assertLess(read_ratio(bounds['lower']), beat)
                self.assertGreater(read_ratio(bounds['upper']), beat)

    def test_overlapping_or_recovered_lines_cannot_calibrate_the_target(self):
        self.bars['hypotheses'][0]['assignments'][4]['basis'] = 'indicator_pulse'
        for row in self.bars['tracks'][11]['observations']:
            row['frame_id'] += 10
        _, proof = self.measure()
        self.assertEqual(proof['calibration_lines'], 36)
        self.assertEqual(proof['reference_lines'], ['10', '12'])

    def test_unusable_clocks_calibration_or_evidence(self):
        for problem in ('few', 'flat', 'missing', 'stalled', 'burst', 'phase', 'short', 'gap', 'color'):
            with self.subTest(problem=problem):
                self.bars, self.colors, self.times, self.tracks = scene()
                if problem == 'few':
                    del self.bars['tracks'][30:]
                elif problem == 'flat':
                    self.colors = dict.fromkeys(self.colors, [17, 40, 66])
                elif problem == 'missing':
                    del self.colors[780]
                elif problem == 'stalled':
                    self.times[784] = self.times[783]
                elif problem == 'burst':
                    self.colors[792] = self.colors[780]
                elif problem == 'color':
                    for f in range(780, 803):
                        self.colors[f][0] += 4
                        self.colors[f][2] -= 4
                elif problem == 'phase':
                    self.bars['hypotheses'][0]['assignments'][15]['beat'] = [46, 1]
                elif problem == 'short':
                    self.tracks['a'] = dict(list(self.tracks['a'].items())[:15])
                else:
                    del self.tracks['a'][783]
                self.assertIsNone(self.measure())

    def test_subtrack_envelope_matches_exhaustive_search(self):
        rng = np.random.default_rng(3)
        ids = np.repeat([0, 2, 3], [49, 33, 21])
        values, widths = rng.normal(size=(len(ids), 2)), rng.uniform(size=len(ids))
        for size in (8, 16):
            lo, hi = _extremes(values, widths, ids, size)
            expected = [np.mean(values[a:b] + sign*widths[a:b, None], axis=0)
                        for sign in (-1, 1) for a in range(len(ids))
                        for b in range(a+size, len(ids)+1) if ids[a] == ids[b-1]]
            np.testing.assert_allclose(lo, np.min(expected, axis=0))
            np.testing.assert_allclose(hi, np.max(expected, axis=0))


class PlacementTest(unittest.TestCase):
    def run_case(self, *, choice=True, bad=None, height=9):
        bars, colors, times, tracks = scene()
        frames = np.array(list(times))
        fields = np.zeros((len(times), 2, 550), np.uint8)
        requests, notes, alternatives, positions = {}, [], {}, []
        cap = [140, 170, 201, 203, 202, 203, 220, 188, 134][:height]
        for lane, (key, track) in enumerate(tracks.items()):
            b = F(34) + F(lane, 4)
            alternatives[key] = [ratio(b), ratio(b+F(1, 32))]
            start = None if choice else ratio(b)
            point = dict(offset_px=[height-1, 1], beat_range=None, reasons=['no_observed_path_to_numbered_barline'])
            notes.append(dict(id=key, lane=lane, type='tap', status='unresolved', start_beat=start,
                              issues=['start_unavailable'] if choice else ['pixel_ambiguous'],
                              evidence=dict(start=point, pixel_status='resolved' if choice else 'ambiguous')))
            for f, y in track.items():
                top = y-height+1
                fields[f-frames[0], lane, top:y+1] = cap
                requests[f, lane, top] = key
                positions.append([(0, top)]*3)
        if bad == 'prior':
            notes[0]['start_beat'] = [35, 1]
        if bad == 'mixed':
            alternatives['a'].reverse()
        if bad == 'swapped':
            for pair in alternatives.values():
                pair.reverse()
        if bad in ('dimming', 'both'):
            # A local change along the ramp mimics a later optical position.
            for f in range(780, 803):
                colors[f] = [a-b for a, b in zip(colors[f], (1.25, 5, 3.75))]
        if bad == 'clock':
            for f in range(780, 803):
                times[f] += 12
        if bad == 'both':
            for f in range(780, 803):
                times[f] += 500/32
        if bad == 'quantized':
            for f in times:
                times[f] += .3 if f % 2 else -.3
        if bad == 'short':
            for key in list(requests)[:4]:
                del requests[key]
                del positions[0]
        flags = np.full((len(requests), 3), 4)
        if bad == 'effect':
            flags[7, 0] = 6
        chunk = dict(frame_id=frames, timestamp_ms=np.array(list(times.values())), projection=fields,
                     beat_bgr=np.array(list(colors.values())), candidate_index=list(requests),
                     positions=np.array(positions), scores=np.ones((len(requests), 3)), flags=flags)
        if bad == 'legacy':
            del chunk['beat_bgr']
        profile = dict(effect_top=550, lanes=[dict(roi=[0, 0, 12, 550])]*2)
        manifest = {'metadata': {'profile': profile}, 'key': {'parameters': {'algorithm': {'brightness_threshold': 60}}}}
        obs = SimpleNamespace(manifest=manifest, chunks=lambda: iter([chunk]))
        motion = dict(min_similarity=.8, displacement_slack_px=1, max_speed_px_per_ms=2)
        still_open = confirm_color_taps(notes, alternatives if choice else None, {} if choice else requests,
                                        requests if choice else {}, obs, [{'tap': (height, 12)}]*2, bars,
                                        [[519, 1], [521, 1]], 1, motion)
        return notes, still_open

    def test_shallow_templates_keep_both_choices_without_an_isolated_cap(self):
        for height in (1, 2, 3, 5):
            with self.subTest(height=height):
                notes, choices = self.run_case(height=height)
                self.assertEqual(set(choices), {'a', 'b'})
                self.assertTrue(all(n['start_beat'] is None and n['issues'] for n in notes))
                self.assertFalse(any('tap_phase' in n['evidence'] for n in notes))

    def test_atomic_choice_records_discarded_translation(self):
        notes, remaining = self.run_case()
        self.assertIsNone(remaining)
        self.assertEqual([n['start_beat'] for n in notes], [[34, 1], [137, 4]])
        for note in notes:
            self.assertEqual(note['issues'], [])
            self.assertEqual(note['evidence']['tap_phase']['prior_placements'][0], note['start_beat'])

    def test_translation_must_also_fit_the_capture_clock(self):
        for reason in ('dimming', 'clock', 'both'):
            with self.subTest(reason=reason):
                notes, choices = self.run_case(bad=reason)
                self.assertIsNotNone(choices)
                self.assertEqual(set(choices), {'a', 'b'})
                self.assertTrue(all(n['start_beat'] is None and n['issues'] for n in notes))
                self.assertFalse(any('tap_phase' in n['evidence'] for n in notes))

    def test_small_variations_in_frame_spacing_preserve_the_supported_choice(self):
        notes, choices = self.run_case(bad='quantized')
        self.assertIsNone(choices)
        self.assertEqual([n['start_beat'] for n in notes], [[34, 1], [137, 4]])

    def test_either_choice_can_satisfy_both_checks(self):
        notes, choices = self.run_case(bad='swapped')
        self.assertIsNone(choices)
        for note in notes:
            check = note['evidence']['tap_phase']
            self.assertEqual(check['prior_placements'][1], note['start_beat'])
            self.assertGreater(check['capture_clock']['window_count'], 0)
            low, high = map(read_ratio, check['capture_clock']['scale_px_per_beat'])
            self.assertLessEqual(low, 520)
            self.assertGreaterEqual(high, 520)

    def test_no_partial_selection_from_mixed_or_incomplete_evidence(self):
        for reason in ('mixed', 'short', 'legacy', 'effect'):
            with self.subTest(reason=reason):
                notes, still_open = self.run_case(bad=reason)
                self.assertEqual(set(still_open), {'a', 'b'})
                self.assertTrue(all(n['start_beat'] is None and n['issues'] for n in notes))

    def test_prior_assignments_can_veto_but_never_supply_a_beat(self):
        self.assertTrue(all(not n['issues'] for n in self.run_case(choice=False)[0]))
        notes, _ = self.run_case(choice=False, bad='prior')
        self.assertEqual(notes[0]['start_beat'], [35, 1])
        self.assertTrue(all(n['issues'] == ['pixel_ambiguous'] for n in notes))


class JointStartTest(unittest.TestCase):
    def joint(self, *, tie=False, contact=9, same_lane=False, conflict=None, duplicate=False):
        tracks = {'a': {j: 44+8*j for j in range(17)},
                  'b': {j: 44+8*j-(0 if duplicate else 50) for j in range(17-contact, 34-contact)}}
        a, b = F(5), F(41, 8) if not duplicate else F(5)
        d = F(1, 64)
        domains = {'a': {'range': closed(a, a+d), 'halves': [closed(a, a+d)]*2},
                   'b': {'range': closed(b, b+d if tie else b), 'halves': [closed(b, b+d)]*2}}
        if conflict == 'half':
            domains['a']['halves'][1] = closed(a+d, a+d)
        lines = dict(hypotheses=[dict(assignments=[])], tracks=[])
        if conflict == 'short':
            lines['hypotheses'][0]['assignments'].append(dict(marker_id='m', beat=[5, 1]))
            lines['tracks'].append(dict(id='m', observations=[dict(frame_id=0, visible_range_px=[50., 51.])]))
        return joint_starts(tracks, domains, {'a': 0, 'b': 0 if same_lane else 1}, [{'tap': (7, 10)}]*2,
                            (F(398), F(402)), F(1), lines)

    def test_spacing_removes_incompatible_tick_without_using_assigned_labels(self):
        beats, evidence = self.joint(same_lane=True)
        self.assertEqual(beats, {'a': 5, 'b': F(41, 8)})
        self.assertEqual(evidence['links'][0]['distance_px'], [-50, -50])

    def test_tie_short_overlap_duplicate_and_conflicting_sightings_are_withheld(self):
        for options in (dict(tie=True), dict(contact=7), dict(same_lane=True, duplicate=True),
                        dict(conflict='short'), dict(conflict='half')):
            with self.subTest(**options):
                self.assertIsNone(self.joint(**options))


class TapCapTest(unittest.TestCase):
    def observe(self, problem=None):
        track = {f: {11+6*f} for f in range(19)}
        isolated = set(track)-{5}
        shape = np.array([-.5, .5, .5, -.5])
        patches = {j: shape for j in (4, 5, 6)}
        other = {j: {25+6*j} for j in patches}
        line = {j: [10+6*j, 11+6*j] for j in patches}
        if problem == 'different':
            patches[5] = -shape
        elif problem == 'absent':
            del patches[5]
        elif problem == 'two':
            track[5].add(42)
        elif problem == 'hole':
            del track[5]
        elif problem == 'peer':
            other[5] = {31}
        elif problem == 'line':
            line[6] = [76, 78]
        elif problem == 'longer':
            isolated.remove(6)
        return _sweep(track, isolated, patches, {'line': line}, {'peer': other},
                      {f: f for f in track}, dict(min_similarity=.8, max_speed_px_per_ms=7,
                                                 displacement_slack_px=1), 1)

    def test_internal_texture_and_independent_motion_must_both_agree(self):
        track, proof = self.observe()
        self.assertEqual((track[5], proof['frame_id']), (41, 5))
        for problem in ('different', 'absent', 'two', 'hole', 'peer', 'line', 'longer'):
            with self.subTest(problem=problem):
                self.assertIsNone(self.observe(problem))


if __name__ == '__main__':
    unittest.main()
