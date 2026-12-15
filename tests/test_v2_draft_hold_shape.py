import unittest
from types import SimpleNamespace

import numpy as np

from ez2rc.v2.draft_hold_shape import confirm_holds, hold_request


class HoldShapeTests(unittest.TestCase):
    def trace(self, *, split=False, hidden=None, rival=False, timing=False,
              limited=(), occluded=(), lost=(), jump=False):
        frames = np.arange(40)
        image = np.zeros((40, 1, 120))
        indices, positions, flags, requests = [], [], [], {}
        for f in frames:
            bottom = 11+4*int(f)
            top = bottom-52
            image[f, 0, max(0, top):bottom+1] = 220
            # A one-row gap passes the scan row between sampled frames.
            if split and 0 <= bottom-26 < 120:
                image[f, 0, bottom-26] = 0
            if f in lost:
                image[f, 0, :] = 0
            for kind, edge, y in ((1, bottom, bottom-7), (2, top, top)):
                if not 0 < y < 112:
                    continue
                key = (int(f), 0, y)
                indices.append(key)
                requests[(*key, kind)] = ('limited_head' if f in limited else 'start') if kind == 1 else 'end'
                positions.append([(0, y)]*3)
                flags.append([2 if hidden == kind or f in occluded else 4]*3)
        chunk = dict(frame_id=frames, timestamp_ms=frames, projection=image, candidate_index=indices,
                     scores=np.ones((len(indices), 3)), flags=np.array(flags), positions=np.array(positions))
        if jump:
            chunk['timestamp_ms'] = frames.astype(float)
            chunk['timestamp_ms'][12] = 11.1
        obs = SimpleNamespace(manifest={'metadata': {'profile': {'effect_top': 120, 'lanes': [{'roi': [0,0,10,120]}]}},
                                        'key': {'parameters': {'algorithm': {'brightness_threshold': 80}}}},
                              chunks=lambda: iter([chunk]))
        note = dict(id='hold', lane=0, issues=['pixel_ambiguous'], status='unresolved', start_beat=[0,1],
                    end_beat=[1,1], evidence={'start': {'candidate_ticks': [0]},
                                             'end': {'beat_range': {'lower': [9,10]}}})
        if timing:
            note.update(start_beat=None)
            note['issues'].append('start_grid_ambiguous')
        confirm_holds([note], {'hold': (requests, not rival)}, obs, [{'head': [8,10], 'tail': [8,10]}], 1,
                      {'max_speed_px_per_ms': 6, 'displacement_slack_px': 1})
        return note

    def test_connected_body_with_two_visible_ends(self):
        note = self.trace()
        self.assertEqual(note['issues'], [])
        self.assertEqual(note['evidence']['hold_shape']['body_frames'], [13,25])

    def test_separate_notes_and_missing_terminal_edges_stay_open(self):
        for options in (dict(split=True), dict(hidden=1), dict(hidden=2)):
            with self.subTest(options=options):
                self.assertEqual(self.trace(**options)['issues'], ['pixel_ambiguous'])

    def test_shape_does_not_override_a_rival_or_missing_start(self):
        for options in (dict(timing=True), dict(rival=True)):
            with self.subTest(options=options):
                note = self.trace(**options)
                self.assertIn('hold_shape', note['evidence'])
                self.assertEqual(note['status'], 'unresolved')

    def test_search_limit_does_not_supply_an_unrestricted_head(self):
        candidate = dict(type='longnote', selected=True, id='hold', start='h', end='t')
        event = dict(status='ambiguous', candidate_ids=['hold'], review_causes=['motion_alternatives'])
        head = dict(observation_ids=['f2:l0:y3', 'f3:l0:y4'], search_boundary_observation_ids=['f3:l0:y4'])
        tail = dict(observation_ids=['f7:l0:y4'], search_boundary_observation_ids=[])
        edges, single = hold_request(candidate, event, {'h': head, 't': tail})
        self.assertTrue(single)
        self.assertEqual(edges[3, 0, 4, 1], 'limited_head')
        head['search_boundary_observation_ids'] = head['observation_ids']
        self.assertIsNone(hold_request(candidate, event, {'h': head, 't': tail}))

    def test_three_sweeps_confirm_measured_head_between_unrestricted_matches(self):
        note = self.trace(limited=(7, 12, 16))
        self.assertEqual(note['issues'], [])
        proof = note['evidence']['hold_shape']
        self.assertEqual(proof['limited_head_frames'], [7, 12, 16])
        self.assertEqual([s['screen_row'] for s in proof['sweeps']], [40, 60, 80])

    def test_limited_match_needs_both_neighbors_and_every_body_sweep(self):
        for extra in (dict(occluded=[12]), dict(lost=[12]), dict(lost=[9]), dict(split=True),
                      dict(jump=True), dict(rival=True), dict(limited=[12, 13])):
            with self.subTest(extra=extra):
                note = self.trace(**(dict(limited=[12]) | extra))
                self.assertEqual(note['issues'], ['pixel_ambiguous'])
