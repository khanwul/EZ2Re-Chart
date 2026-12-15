import unittest
from types import SimpleNamespace

import numpy as np

from ez2rc.v2.draft_hold_rivals import reject_interior_rivals, rival_requests


class HoldRivalTests(unittest.TestCase):
    def simulate(self, *, hidden=4, limited=False, strong=False, gap=None, texture=None,
                 drift=False, branch=False, missing=False, time_jump=False, repeat=False,
                 motion=False, shared=True, short=False, timing=False, changed_head=False):
        frames = np.arange(15)
        bottoms = 64 + 5*frames
        image = np.zeros((len(frames), 3, 160))
        for f, y in enumerate(bottoms):
            image[f, 0, :y+1] = 200
            image[f, 1, y-19:y-11] = 210
            image[f, 2, y+4:y+12] = 220
            if f == gap:
                image[f, 0, y-48] = 0
        image[3, 0, 31] = 225
        if drift:
            image[6, 1] = np.roll(image[6, 1], 4)
        if branch:
            image[4, 2, 12:20] = 190
        edge = np.abs(np.diff(image, axis=2, prepend=0))
        if texture is not None:
            # Changes of opposite sign in different columns cancel in the row mean.
            edge[texture, 0, bottoms[texture]-48] = 22
        times = frames.astype(float)
        if time_jump:
            times[6] = 5.05
        flags = np.array([[4, 4, 4], [4, hidden, 4], [4, 4 if repeat else 5, 4]])
        scores = np.full((3, 3), .55)
        if strong:
            scores[1, 1] = .9
        offset = 9
        positions = np.array([[(2, offset+y)]*3 for y in (31, 24, 1)])
        indices = [(3, 0, 31), (3, 0, 24), (0, 0, 0)]
        chunk = dict(frame_id=frames[:11] if short else frames, timestamp_ms=times, projection=image,
                     candidate_index=indices, positions=positions, flags=flags, scores=scores, edge=edge)
        profile = dict(effect_top=160+offset, lanes=[{'roi': [0, offset, 20, 160+offset]}]*3)
        settings = dict(brightness_threshold=60, edge_threshold=14, search_radius_px=3)
        obs = SimpleNamespace(manifest={'metadata': {'profile': profile},
                                        'key': {'parameters': {'algorithm': settings}}}, chunks=lambda: iter([chunk]))
        note = dict(id='hold', type='longnote', status='unresolved', issues=['pixel_ambiguous'],
                    start_beat=[0, 1], end_beat=[3, 1], evidence={
                        'start': {'candidate_ticks': [0]}, 'end': {'beat_range': {'lower': [29, 10]}},
                        'hold_shape': {'head_frames': list(range(8)), 'head_bottom_rows': bottoms[:8].tolist()}})
        if missing:
            del note['evidence']['hold_shape']
        if timing:
            note['end_beat'] = None
        if changed_head:
            note['evidence']['hold_shape']['head_bottom_rows'][3] += 1
        candidates = [dict(id=cid, start=start, end=end, competitive=True, type='longnote')
                      for cid, start, end in [('hold', 'h', 't'), ('early', 'h', 't2'),
                                              ('late', 'h2', 't' if shared else 't2')]]
        event = dict(status='ambiguous', candidate_ids=[c['id'] for c in candidates],
                     selected_candidate_ids=['hold'], review_causes=['motion_alternatives'] if motion else
                     ['search_window_boundary', 'selection_alternative'])
        endpoints = {'h': {'observation_ids': ['f14:l0:y1']},
                     't2': {'observation_ids': ['f3:l0:y31'], 'search_boundary_observation_ids': []},
                     'h2': {'observation_ids': ['f3:l0:y24', 'f0:l0:y0'],
                            'search_boundary_observation_ids': ['f3:l0:y24'] if limited else []}}
        groups = rival_requests(dict(candidates=candidates, events=[event]), endpoints)
        rivals = [{'id': 'early'}, {'id': 'late'}]
        reject_interior_rivals([note], rivals, groups, obs, [dict(tap=(8, 20), head=(8, 20), tail=(8, 20))]*3,
                               1, dict(max_speed_px_per_ms=6, displacement_slack_px=1))
        return note, rivals

    def test_one_off_interior_response_and_clipped_echo(self):
        note, rivals = self.simulate()
        self.assertEqual((note['status'], note['issues'], rivals), ('draft', [], []))
        proofs = note['evidence']['rejected_hold_candidates']
        self.assertEqual([p['candidate']['id'] for p in proofs], ['early', 'late'])
        self.assertEqual([p['template_top'] for p in proofs], [31, 24])
        self.assertEqual(proofs[0]['trace'][-1]['frame_id'], 14)
        self.assertEqual(set(proofs[0]['other_bottoms']), {'1', '2'})

    def test_uncertain_or_independently_supported_endpoint_keeps_every_option(self):
        for kwargs in (dict(hidden=5), dict(hidden=6), dict(limited=True), dict(strong=True), dict(repeat=True),
                       dict(motion=True), dict(shared=False), dict(missing=True), dict(timing=True)):
            with self.subTest(**kwargs):
                note, rivals = self.simulate(**kwargs)
                self.assertEqual(len(rivals), 2)
                self.assertEqual(note['issues'], ['pixel_ambiguous'])
                self.assertNotIn('rejected_hold_candidates', note['evidence'])

    def test_moving_boundary_split_anchor_drift_and_short_exposure(self):
        for kwargs in (dict(gap=4), dict(texture=2), dict(texture=11), dict(texture=14), dict(drift=True),
                       dict(branch=True), dict(short=True), dict(time_jump=True), dict(changed_head=True)):
            with self.subTest(**kwargs):
                note, rivals = self.simulate(**kwargs)
                self.assertEqual(len(rivals), 2)
                self.assertEqual(note['status'], 'unresolved')


if __name__ == '__main__':
    unittest.main()
