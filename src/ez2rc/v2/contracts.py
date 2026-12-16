"""Shared numeric conventions and draft metadata."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math

SCHEMA_VERSION = 1
STAGES = ("capture", "observation", "motion", "fusion", "decode", "timing", "export")


def finite_number(value) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def decimal_bpm(value: str) -> Fraction:
    if not isinstance(value, str):
        raise ValueError("bpm must be a positive decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal bpm") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("bpm must be positive and finite")
    return Fraction(number)


def ratio(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def read_ratio(value: list[int]) -> Fraction:
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int for v in value) or value[1] <= 0
            or math.gcd(*value) != 1):
        raise ValueError("beat must be a reduced integer pair with positive denominator")
    return Fraction(*value)


def exact_ms(value) -> Fraction:
    """Interpret numeric milliseconds as decimal, retaining rational inputs."""
    if isinstance(value, Fraction):
        return value
    if not finite_number(value):
        raise ValueError('invalid exact millisecond value')
    return Fraction(str(value))


def closed(lower, upper):
    return {'lower': ratio(lower), 'upper': ratio(upper),
            'lower_inclusive': True, 'upper_inclusive': True}


@dataclass(frozen=True)
class Metadata:
    game: str
    mode: str
    lane_count: int
    title: str
    difficulty: str

    def __post_init__(self):
        if (type(self.lane_count) is not int or self.lane_count < 1
                or not all(isinstance(v, str) and v.strip()
                           for v in (self.game, self.mode, self.title, self.difficulty))):
            raise ValueError("invalid chart metadata")
