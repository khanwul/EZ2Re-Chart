from pathlib import Path
import tempfile
import unittest

import numpy as np

from ez2rc.v2.config import AlgorithmConfig, load_algorithm, load_profile, load_song
from ez2rc.v2.observation import GREEN_ONLY_VERSION, collect, observe_frame, open_observations
from ez2rc.v2.storage import CacheError, CacheWriter
from v2_fixtures import fixture, top_edge_scene


class BeatColorTest(unittest.TestCase):
    def test_means_use_only_the_aligned_indicator_window(self):
        frame, profile = top_edge_scene(offset=(2, 3))
        frame.bgr[98:103, 2:7] = (20, 81, 17)
        frame.bgr[98, 2] = (22, 63, 48)
        result = observe_frame(frame, profile, AlgorithmConfig(), (2, 3))
        np.testing.assert_allclose(result['beat_bgr'], [20+2/25, 81-18/25, 17+31/25])
        self.assertAlmostEqual(result['beat_brightness'], 81-18/25)

    def test_new_and_legacy_measurements_have_separate_cache_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = load_song(fixture(root)[0])
            _, obs, _ = collect(song, load_profile(song.profile), load_algorithm(song.algorithm), root/'cache')
            key = dict(obs.manifest['key'], algorithm_version=GREEN_ONLY_VERSION)
            with CacheWriter(root/'cache', key) as writer:
                for chunk in obs.chunks():
                    del chunk['lane_sides']
                    np.testing.assert_array_equal(chunk.pop('beat_bgr')[:, 1], chunk['beat_brightness'])
                    writer.append(**chunk)
                old = writer.commit(obs.manifest['metadata'], validate=open_observations)
            self.assertNotEqual(old.id, obs.id)
            self.assertNotIn('beat_bgr', next(open_observations(old.path).chunks()))

    def test_reject_inconsistent_color_in_a_checksummed_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = load_song(fixture(root)[0])
            _, obs, _ = collect(song, load_profile(song.profile), load_algorithm(song.algorithm), root/'cache')
            for invalid in ('missing', 'shape', 'range', 'green', 'nan', 'legacy'):
                with self.subTest(invalid=invalid):
                    key = dict(obs.manifest['key'])
                    if invalid == 'legacy':
                        key['algorithm_version'] = GREEN_ONLY_VERSION
                    with CacheWriter(root/invalid, key) as writer:
                        for chunk in obs.chunks():
                            color = chunk['beat_bgr']
                            if invalid == 'missing':
                                del chunk['beat_bgr']
                            elif invalid == 'shape':
                                chunk['beat_bgr'] = color[:, :2]
                            elif invalid == 'range':
                                color[0, 0] = 256
                            elif invalid == 'green':
                                color[0, 1] = (color[0, 1]+1) % 255
                            elif invalid == 'nan':
                                color[0, 2] = np.nan
                            writer.append(**chunk)
                        with self.assertRaisesRegex(CacheError, 'beat color'):
                            writer.commit(obs.manifest['metadata'], validate=open_observations)


if __name__ == '__main__':
    unittest.main()
