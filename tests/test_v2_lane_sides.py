"""Preserve the two outermost columns before reducing a lane to a row mean."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ez2rc.v2.config import AlgorithmConfig, load_algorithm, load_profile, load_song
from ez2rc.v2.observation import COLOR_VERSION, collect, observe_frame, open_observations
from ez2rc.v2.storage import CacheError, CacheWriter
from v2_fixtures import fixture, top_edge_scene


class LaneSideTests(unittest.TestCase):
    def test_aligned_columns_use_the_lane_channel_and_exclusive_right_limit(self):
        frame, profile = top_edge_scene(top=5, offset=(2, 3))
        profile.lanes[0] = replace(profile.lanes[0], channel='max_bg')
        image = frame.bgr
        image[8:78, 14] = [47, 61, 205]
        image[8:78, 25] = [87, 13, 99]
        image[13, 25] = [12, 131, 195]
        image[:, 26] = 237
        observed = observe_frame(frame, profile, AlgorithmConfig(), (2, 3))
        expected = np.tile(np.array([61, 87], np.uint8), (1, 70, 1))
        expected[0, 5, 1] = 131
        image.fill(0)
        np.testing.assert_array_equal(observed['lane_sides'], expected)
        self.assertEqual(observed['lane_sides'].dtype, np.uint8)

    def test_color_only_cache_remains_usable_and_has_its_own_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = load_song(fixture(root)[0])
            _, current, _ = collect(song, load_profile(song.profile), load_algorithm(song.algorithm), root/'cache')
            previous = dict(current.manifest['key'], algorithm_version=COLOR_VERSION)
            with CacheWriter(root/'cache', previous) as writer:
                for chunk in current.chunks():
                    sides = chunk.pop('lane_sides')
                    self.assertEqual(sides.shape, chunk['projection'].shape+(2,))
                    writer.append(**chunk)
                legacy = writer.commit(current.manifest['metadata'], validate=open_observations)
            self.assertNotEqual(legacy.id, current.id)
            for old, new in zip(open_observations(legacy.path).chunks(), current.chunks(), strict=True):
                self.assertEqual(set(new)-set(old), {'lane_sides'})
                for key in old:
                    np.testing.assert_array_equal(old[key], new[key])

    def test_invalid_side_data_is_rejected_even_with_valid_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = load_song(fixture(root)[0])
            _, current, _ = collect(song, load_profile(song.profile), load_algorithm(song.algorithm), root/'cache')
            for case in ('missing', 'type', 'width', 'height', 'legacy'):
                with self.subTest(case=case):
                    key = dict(current.manifest['key'])
                    if case == 'legacy':
                        key['algorithm_version'] = COLOR_VERSION
                    with CacheWriter(root/case, key) as writer:
                        for chunk in current.chunks():
                            sides = chunk['lane_sides']
                            if case == 'missing':
                                del chunk['lane_sides']
                            elif case == 'type':
                                chunk['lane_sides'] = sides.astype(np.int16)
                            elif case == 'width':
                                chunk['lane_sides'] = sides[..., :1]
                            elif case == 'height':
                                chunk['lane_sides'] = sides[:, :, :-1, :]
                            writer.append(**chunk)
                        with self.assertRaisesRegex(CacheError, 'lane side'):
                            writer.commit(current.manifest['metadata'], validate=open_observations)
