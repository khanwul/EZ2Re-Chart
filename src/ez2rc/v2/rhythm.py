"""Finite, configurable musical-grid hypotheses over exact beat domains.

Enumerating a unique grid candidate does not validate its input uncertainty or
resolve a competing physical interpretation. Keep those decisions separate.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

from .contracts import ratio, read_ratio

DEFAULT_SUBDIVISIONS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


@dataclass(frozen=True)
class RhythmGrid:
    subdivisions: tuple[int, ...] = DEFAULT_SUBDIVISIONS

    def __post_init__(self):
        if (not isinstance(self.subdivisions, (tuple, list)) or not self.subdivisions
                or any(type(v) is not int or v < 1 for v in self.subdivisions)
                or len(set(self.subdivisions)) != len(self.subdivisions)):
            raise ValueError('rhythm subdivisions must be distinct positive integers')
        object.__setattr__(self, 'subdivisions', tuple(sorted(self.subdivisions)))

    def snapshot(self):
        return {'subdivisions': list(self.subdivisions)}

    @property
    def ticks_per_beat(self):
        return lcm(*self.subdivisions)


DRAFT_GRID = RhythmGrid()


def grid_candidate_ticks(domain, grid):
    """Map each admissible integer tick to the subdivisions that support it."""
    if domain is None:
        return None
    lower, upper = read_ratio(domain['lower']), read_ratio(domain['upper'])
    if (lower > upper or type(domain['lower_inclusive']) is not bool
            or type(domain['upper_inclusive']) is not bool):
        raise ValueError('invalid rhythm beat domain')
    ticks = {}
    resolution = grid.ticks_per_beat
    for subdivision in grid.subdivisions:
        a, b = lower * subdivision, upper * subdivision
        first, last = -(-a.numerator // a.denominator), b.numerator // b.denominator
        if not domain['lower_inclusive'] and a.denominator == 1:
            first += 1
        if not domain['upper_inclusive'] and b.denominator == 1:
            last -= 1
        step = resolution // subdivision
        for index in range(first, last + 1):
            ticks.setdefault(index * step, []).append(subdivision)
    return ticks


def grid_candidates(domain, grid):
    ticks = grid_candidate_ticks(domain, grid)
    if ticks is None:
        return None
    resolution = grid.ticks_per_beat
    return [{'beat': ratio(Fraction(tick, resolution)), 'subdivisions': divisions}
            for tick, divisions in sorted(ticks.items())]
