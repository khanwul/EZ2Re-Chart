from collections import defaultdict
from fractions import Fraction as F
import unittest

from ez2rc.v2.draft_tap_paths import chain_position


def sweep(start, offset):
    return {f: 2*f + offset for f in range(start, start+16)}


def lines(start, offset):
    return {f: {'line': (2*f + offset, 2*f + offset)} for f in range(start, start+8)}


class TapPathTests(unittest.TestCase):
    def fit(self, tracks, markers, *, scale=(F(400), F(401)), error=F(1, 4), same_lane=False):
        lanes = {key: (0 if same_lane else i) for i, key in enumerate(tracks)}
        visible = defaultdict(set)
        for key, rows in tracks.items():
            for f in rows:
                visible[f].add(key)
        labels = {'line': F(0), 'other': F(1)}
        return chain_position('tap', tracks, visible, lanes, [{'tap': [8, 20]}]*len(tracks),
                              markers, labels, scale, error)

    def test_two_intermediate_edges_only_need_pixel_coordinates(self):
        tracks = {'tap': sweep(0, 10), 'first': sweep(8, 35), 'second': sweep(16, 85)}
        beat, proof = self.fit(tracks, lines(24, 110), same_lane=True)
        self.assertEqual(beat, F(1, 4))
        route, = proof['paths']
        self.assertEqual(route['tap_ids'], ['tap', 'first', 'second'])
        self.assertEqual(route['frame_ranges'], [[8, 15], [16, 23], [24, 31]])
        self.assertFalse(proof['grid_check'])
        tracks['first'] = sweep(8, 11)
        self.assertIsNone(self.fit(tracks, lines(24, 110), same_lane=True))

    def test_overlapping_paths_report_shared_scenes_in_stable_order(self):
        tracks = {'tap': sweep(8, 10), 'peer': sweep(0, 35), 'another': sweep(0, 75)}
        beat, proof = self.fit(tracks, lines(0, 110))
        self.assertEqual(beat, F(1, 4))
        self.assertEqual(proof['shared_frames'], list(range(16)))
        self.assertEqual((beat, proof), self.fit(dict(reversed(tracks.items())), lines(0, 110)))

    def test_short_support_cannot_establish_a_path_or_hide_a_conflict(self):
        tracks = {'tap': sweep(0, 10), 'first': sweep(8, 35), 'second': sweep(16, 85)}
        markers = lines(24, 110)
        self.assertIsNone(self.fit(tracks, markers | {2: {'other': (0, 1)}}))
        self.assertIsNone(self.fit(tracks, lines(25, 110)))
        tracks['first'] = sweep(9, 35)
        self.assertIsNone(self.fit(tracks, markers))

    def test_grid_compatibility_is_computed_from_scratch(self):
        tracks = {'tap': sweep(0, 10), 'other_tap': sweep(8, 16)}
        options = dict(scale=(F(192), F(192)), error=F(1))
        beat, proof = self.fit(tracks, lines(16, 22), **options)
        self.assertEqual(beat, F(1, 16))
        self.assertTrue(proof['grid_check'])
        self.assertIsNone(self.fit(tracks, lines(16, 22), error=F(2), scale=options['scale']))

    def test_opposite_routes_must_share_a_coordinate_system(self):
        tracks = {'left': sweep(0, 45), 'tap': sweep(8, 10), 'right': sweep(16, 75)}
        first = lines(0, 110)
        last = {f: {'other': (2*f + 12, 2*f + 12)} for f in range(24, 32)}
        self.assertIsNotNone(self.fit(tracks, first))
        self.assertIsNone(self.fit(tracks, first | last))
