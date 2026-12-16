"""Explicit localization declarations through procedural video and cache paths."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import av
import cv2
import numpy as np

from ez2rc.v2.config import ConfigError, DecodeConfig, PositionCalibration, load_algorithm, load_profile, load_song
from ez2rc.v2.decode import infer, lanes, open_decode
from ez2rc.v2.fusion import open_fusion
from ez2rc.v2.observation import cache_keys, collect, open_observations
from ez2rc.v2.runner import execute
from ez2rc.v2.storage import Cache, CacheError, digest, write_json
from v2_fixtures import moving_taps
from v2_fixtures import fixture


def declaration(error=.75, *, status='verified', version='procedural-position-v1'):
    value = f'\n[position_calibration]\nstatus = "{status}"\nversion = "{version}"\nscope = "profile_endpoints"\n'
    return value + (f'error_px = {error}\n' if error is not None else '')


def load(run, name):
    return json.loads((run / name).read_bytes())


def manifest(run, stage):
    return load(run, f'artifacts/{stage}/manifest.json')


def rehash_manifest(path, value):
    value['manifest_sha256'] = digest({k: v for k, v in value.items() if k != 'manifest_sha256'})
    write_json(path, value)


class PositionConfigTest(unittest.TestCase):
    def test_optional_verified_unverified_and_zero_preserve_exact_declarations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); path = root / 'profile.toml'; base = path.read_text()
            self.assertIsNone(load_profile(path).position_calibration)
            self.assertNotIn('position_calibration', load_profile(path).snapshot)
            for value, expected in ((declaration(), PositionCalibration('verified', 'procedural-position-v1', 'profile_endpoints', .75)),
                                    (declaration(0), PositionCalibration('verified', 'procedural-position-v1', 'profile_endpoints', 0)),
                                    (declaration(None, status='unverified'), PositionCalibration('unverified', 'procedural-position-v1', 'profile_endpoints'))):
                path.write_text(base + value); profile = load_profile(path)
                self.assertEqual(profile.position_calibration, expected)
                self.assertEqual(profile.snapshot['position_calibration'], expected.snapshot())

    def test_invalid_status_scope_version_and_error_fail_before_analysis(self):
        bad = [declaration(-1), declaration('true'), declaration('nan'), declaration('inf'), declaration('"0.5"'),
               declaration(None), declaration(0, status='unverified'), declaration(status='unknown'),
               declaration(version=''), declaration(version='   '), declaration().replace('profile_endpoints', 'one_lane'),
               declaration().replace('scope = "profile_endpoints"', ''), declaration() + 'offset_px = 1\n',
               declaration().replace('version = "procedural-position-v1"', '')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); path = root / 'profile.toml'; base = path.read_text()
            for value in bad:
                path.write_text(base + value)
                with self.subTest(value=value), self.assertRaises(ConfigError): load_profile(path)
        for error in (True, -1, float('inf'), float('nan')):
            with self.assertRaises(ConfigError): PositionCalibration('verified', 'test', 'profile_endpoints', error)

    def test_radius_status_and_version_change_observation_identity_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); path, _ = fixture(root); song = load_song(path); algorithm = load_algorithm(song.algorithm)
            profile_path = root / 'profile.toml'; base = profile_path.read_text(); keys = []
            for value in ('', declaration(), declaration(1.5), declaration(version='next-version'), declaration(None, status='unverified')):
                profile_path.write_text(base + value)
                keys.append(cache_keys(song, load_profile(profile_path), algorithm, 'procedural-video'))
            self.assertEqual(len({digest(k[0]) for k in keys}), 1)
            self.assertEqual(len({digest(k[1]) for k in keys}), len(keys))


class PositionCacheTest(unittest.TestCase):
    def test_rehashed_observation_metadata_cannot_override_the_key_declaration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); song_path, _ = fixture(root); path = root / 'profile.toml'
            path.write_text(path.read_text() + declaration(0))
            song = load_song(song_path)
            _, obs, _ = collect(song, load_profile(path), load_algorithm(song.algorithm), root / 'cache')
            self.assertEqual(open_observations(obs.path).manifest['metadata']['position_error_px'], 0)
            original = deepcopy(obs.manifest)
            for mode in ('radius', 'boolean_zero', 'version', 'scope', 'profile', 'undeclared'):
                destination = root / mode; shutil.copytree(obs.path, destination); changed = deepcopy(original)
                meta = changed['metadata']
                if mode == 'radius': meta['position_error_px'] = 9
                if mode == 'boolean_zero': meta['position_error_px'] = False
                if mode == 'version': meta['position_calibration']['version'] = 'other'
                if mode == 'scope': meta['position_calibration']['scope'] = 'one_lane'
                if mode == 'profile': meta['profile']['position_calibration']['error_px'] = 9
                if mode == 'undeclared': del meta['position_calibration']
                rehash_manifest(destination / 'manifest.json', changed)
                with self.subTest(mode=mode), self.assertRaises(CacheError): open_observations(destination)

    def test_missing_and_unverified_declarations_keep_unknown_radius(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); path, _ = fixture(root); song = load_song(path); profile_path = root / 'profile.toml'; base = profile_path.read_text()
            for value in ('', declaration(None, status='unverified')):
                profile_path.write_text(base + value)
                _, obs, _ = collect(song, load_profile(profile_path), load_algorithm(song.algorithm), root / 'cache')
                self.assertIsNone(obs.manifest['metadata']['position_error_px'])
                self.assertEqual(obs.manifest['metadata']['position_error_reason'], 'not independently calibrated')
                self.assertEqual(open_observations(obs.path).id, obs.id)
