from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from ez2rc.v2.config import ConfigError, load_song
from ez2rc.v2.contracts import Metadata, decimal_bpm, ratio, read_ratio
from v2_fixtures import fixture


class ContractsTest(unittest.TestCase):
    def test_exact_tempo_and_beats(self):
        self.assertEqual(decimal_bpm("191.910"), Fraction(19191, 100))
        self.assertEqual(read_ratio(ratio(Fraction(-1, 48))), Fraction(-1, 48))
        for value in ([1, 0], [0, 2], [True, 1], [1, -2]):
            with self.assertRaises(ValueError):
                read_ratio(value)
        for value in ("0", "-1", "NaN", "inf", 120):
            with self.assertRaises(ValueError):
                decimal_bpm(value)
        with self.assertRaises(ValueError):
            Metadata("game", "mode", 0, "title", "difficulty")

    def test_removed_timing_declarations_are_not_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = fixture(Path(tmp))
            original = path.read_text()
            for key in ("beat_zero_ms", "measure_beats", "spatial_calibration"):
                path.write_text(original.replace("[timing]", f"[timing]\n{key} = 1"))
                with self.assertRaises(ConfigError):
                    load_song(path)
