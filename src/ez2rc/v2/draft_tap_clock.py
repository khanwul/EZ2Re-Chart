"""Veto inconsistent tap translations using the capture clock and moving edges."""

from fractions import Fraction
from itertools import combinations

from .contracts import exact_ms, ratio, read_ratio
from .spatial_constraints import essential_constraints, intersect_scale


def _windows(key, frames, edges, times, period):
    """Bound mean position in every contiguous span of at least eight frames."""
    totals = [(Fraction(0), Fraction(0), Fraction(0))]
    for frame, (low, high) in zip(frames, edges, strict=True):
        t, a, b = totals[-1]
        totals.append((t + exact_ms(times[frame])/period, a-low, b-high))
    # Any span of 16 or more splits into valid shorter spans. The longer
    # mean is a convex combination of the shorter means at every scale.
    for length in range(8, min(16, len(totals))):
        for (t, a, b), (u, c, d) in zip(totals, totals[length:]):
            yield key, (u-t)/length, (d-b)/length, (c-a)/length


def _common_scale(rows, beats, scale):
    # Each window gives phase = mean(time/period) - beat - mean(y)/scale.
    # All phase intervals must intersect at the same positive scale.
    bounds = essential_constraints([(k, t-beats[k], low, high) for k, t, low, high in rows])
    for (_, t, lo, hi), (_, u, a, b) in combinations(bounds, 2):
        scale = intersect_scale(scale, a-hi, b-lo, t-u)
        if not scale:
            return None
    return scale


def _midpoint(line, times):
    frames = range(line.first, line.last+1)
    return Fraction(line.first+line.last, 2), sum(exact_ms(times[f]) for f in frames)/len(frames)


def _tap_windows(tracks, error, times, period):
    for key, track in tracks.items():
        frames = sorted(track)
        edges = ((track[f]-error, track[f]+error) for f in frames)
        yield from _windows(key, frames, edges, times, period)


def check_translation(tracks, placements, selected, references, times, bpm, scale, error, spatial_scale):
    """Veto a unique color result if it depends on local capture jitter."""
    if (not tracks or len(references) != 2 or any(len(line.edges) < 8 for line in references)
            or any(len(t) < 8 or not references[0].last < min(t) <= max(t) < references[1].first
                   for t in tracks.values())):
        return None
    period = 60000/Fraction(bpm)
    rows, labels = [], {}
    for line in references:
        labels[line.name] = exact_ms(line.beat)
        edges = ((exact_ms(float(a)), exact_ms(float(b))) for a, b in line.edges)
        rows.extend(_windows(line.name, range(line.first, line.last+1), edges, times, period))

    # Keep the observed times in every solution. Also test the same tap
    # windows without short-term deviations from the cadence measured
    # between the two reference sweeps. This check can only withhold taps.
    (a, start), (b, stop) = (_midpoint(line, times) for line in references)
    cadence = (stop-start)/(b-a)
    steady = {f: start + (f-a)*cadence for track in tracks.values() for f in track}
    actual = list(_tap_windows(tracks, error, times, period))
    smoothed = list(_tap_windows(tracks, error, steady, period))
    choice = None
    for index in (0, 1):
        beats = {k: read_ratio(placements[k][index]) for k in tracks}
        if beats == selected:
            # The winner must have the same scale and phase in both checks.
            possible = _common_scale(rows + actual + smoothed, labels | beats, spatial_scale)
            if not possible or choice is not None:
                return None
            choice = {'scale_px_per_beat': list(map(ratio, possible)), 'window_count': len(rows)+len(actual),
                      'cadence_ms_per_frame': ratio(cadence)}
        elif any(_common_scale(rows + test, labels | beats, scale) for test in (actual, smoothed)):
            # Allow the alternative the entire measured scale in either check.
            return None
    return choice
