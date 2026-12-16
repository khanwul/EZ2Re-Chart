"""Bracket disconnected measure lines at resets of the visible beat indicator."""
from fractions import Fraction
from itertools import combinations
from math import ceil, floor, isfinite

from .contracts import exact_ms, ratio
from .spatial_constraints import intersect_scale


def pulse_resets(first, last, times, lights, period):
    """Count complete falls and sharp rises. Reject gaps and cycle aliases."""
    frames = range(first, last + 1)
    if any(f not in times or f not in lights or not isfinite(lights[f]) for f in frames):
        return []
    low, high = min(lights[f] for f in frames), max(lights[f] for f in frames)
    amplitude = high - low
    if amplitude < 8:
        return []
    resets = []
    for f in range(first + 1, last + 1):
        if times[f] <= times[f-1]:
            return []
        if lights[f] - lights[f-1] > amplitude / 2:
            if lights[f-1] > low + amplitude/4 or lights[f] < high - amplitude/4:
                return []
            resets.append(f)
    for a, b in zip(resets, resets[1:]):
        # The elapsed interval must identify one cycle even at its extremes.
        if not period/2 < times[b-1] - times[a] <= times[b] - times[a-1] < 3*period/2:
            return []
        if any(lights[f] - lights[f-1] > amplitude/8 for f in range(a+1, b)):
            return []
    return resets


def _sweep(rows, center, resets):
    if (len(rows) < 8 or any(row.get('association_conflict') for row in rows)
            or not rows[0]['visible_range_px'][1] < center < rows[-1]['visible_range_px'][0]
            or any(b['frame_id'] != a['frame_id'] + 1 or b['y_px'] <= a['y_px']
                   for a, b in zip(rows, rows[1:]))):
        return None
    by_frame = {r['frame_id']: r['visible_range_px'] for r in rows}
    found = [(k, f) for k, f in enumerate(resets) if f-1 in by_frame and f in by_frame]
    if len(found) != 1:
        return None
    (k, f), = found
    return k, f, exact_ms(float(by_frame[f-1][0])), exact_ms(float(by_frame[f][1]))


def pulse_bracket(tracks, beats, period, center, times, lights, scale):
    """Fit the two numbered sweeps and the intervening line to one pulse phase.

    At reset k, height = offset + scale * (k - line_beat). Pairwise
    intersection of the three offset intervals at the same scale is
    necessary and sufficient for a common offset. Use the entire visible
    line width on both sides of each reset.
    """
    if any(not rows for rows in tracks) or any(
            a[-1]['frame_id'] >= b[0]['frame_id'] for a, b in zip(tracks, tracks[1:])):
        return None
    resets = pulse_resets(tracks[0][0]['frame_id'], tracks[-1][-1]['frame_id'], times, lights, period)
    bands = [_sweep(rows, center, resets) for rows in tracks]
    if None in bands:
        return None
    # The three observed resets must admit the same capture-clock phase.
    if max(times[f-1] - k*period for k, f, _, _ in bands) > min(times[f] - k*period for k, f, _, _ in bands):
        return None
    left, right = beats
    k, _, lo, hi = bands[1]
    values = [left + k - bands[0][0] - (y-z)/s for y in (lo, hi) for z in bands[0][2:] for s in scale]
    solution = None
    for tick in range(ceil(4*max(left, min(values))), floor(4*min(right, max(values))) + 1):
        beat = Fraction(tick, 4)
        if not left < beat < right:
            continue
        fit = scale
        for ((i, _, a, b), x), ((j, _, c, d), y) in combinations(zip(bands, (left, beat, right)), 2):
            fit = intersect_scale(fit, c-b, d-a, (j-i) - (y-x))
            if fit is None:
                break
        if fit:
            if solution:
                return None
            solution = beat, {'reset_frames': resets, 'scale_px_per_beat': list(map(ratio, fit)),
                              'crossings': [{'frame_id': f, 'cycle': k, 'height_px': [ratio(a), ratio(b)]}
                                            for k, f, a, b in bands]}
    return solution
