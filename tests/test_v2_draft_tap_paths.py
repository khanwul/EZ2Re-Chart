from collections import defaultdict
from fractions import Fraction as F
import unittest

from ez2rc.v2.difference_constraints import DifferenceGraph
from ez2rc.v2.draft_neighbor_taps import _unique_start, chain_position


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

    def test_converging_routes_do_not_hide_a_conflict_by_name(self):
        first, second = sweep(8, 35), sweep(8, 60)
        tracks = {'tap': sweep(0, 10), 'left': first, 'right': second, 'shared': sweep(16, 85)}
        markers = lines(24, 110)
        for swap in (False, True):
            with self.subTest(swap=swap):
                conflicting = {f: y+int(f >= 16) * 4 for f, y in second.items()}
                a, b = (conflicting, first) if swap else (first, conflicting)
                self.assertIsNone(self.fit(dict(tracks, left=a, right=b), markers))

    def test_chains_of_diamonds_cover_every_link_without_expanding_all_routes(self):
        tracks = {'tap': sweep(0, 10)}
        expected = set()
        for j in range(6):
            start = j*16
            prior = 'tap' if j == 0 else f'join{j-1}'
            name = f'join{j}'
            for arm, offset in [('a', 35), ('b', 60)]:
                key = f'{arm}{j}'
                tracks[key] = sweep(start+8, offset)
                expected.update([(prior, key), (key, name)])
            tracks[name] = sweep(start+16, 85)
        beat, proof = self.fit(tracks, lines(104, 110))
        self.assertEqual(beat, F(1, 4))
        paths = proof['paths']
        self.assertLessEqual(len(paths), 1 + 6)
        self.assertEqual({(a, b) for p in paths for a, b in zip(p['tap_ids'], p['tap_ids'][1:])}, expected)
        self.assertEqual(proof['shared_frames'], list(range(8, 112)))
        self.assertEqual((beat, proof), self.fit(dict(reversed(tracks.items())), lines(104, 110)))

    def test_forced_ticks_propagate_without_choosing_an_ambiguous_neighbor(self):
        # At one pixel per tick, the target can be at 3 or 4. Only 3
        # admits a grid point for c. It forces a to 15, then b to 27.
        def solve(high, last):
            graph = DifferenceGraph()
            for u, v, lo, hi in [('line', 'tap', 30, 40), ('tap', 'a', 117, 123),
                                 ('a', 'b', 119, high), ('line', 'c', 388, last),
                                 ('tap', 'c', 354, 364)]:
                graph.bound(u, v, F(lo, 10), F(hi, 10), 'edge interval')
            return _unique_start(graph, {'line': F(0)}, 'tap', ['tap', 'a', 'b', 'c'], (F(192), F(192)))

        beat, _, pinned = solve(129, 399)
        self.assertEqual(beat, F(3, 192))
        self.assertEqual({k: v*192 for k, v in pinned.items()}, {'tap': 3, 'a': 15, 'b': 27, 'c': 39})
        self.assertIsNone(solve(130, 399))  # b may be 27 or 28
        self.assertIsNone(solve(129, 400))  # both target positions work
        self.assertIsNone(solve(119, 399))   # b cannot occupy a tick

    def test_opposite_routes_must_share_a_coordinate_system(self):
        tracks = {'left': sweep(0, 45), 'tap': sweep(8, 10), 'right': sweep(16, 75)}
        first = lines(0, 110)
        last = {f: {'other': (2*f + 12, 2*f + 12)} for f in range(24, 32)}
        self.assertIsNotNone(self.fit(tracks, first))
        self.assertIsNone(self.fit(tracks, first | last))
