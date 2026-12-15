"""Conditional tap ranges from observed colors of the falling beat light."""
from typing import NamedTuple

import numpy as np

from .barline_grid import _unbranched_rows, independent_assignments
from .barline_pulse import _resets
from .contracts import exact_ms, read_ratio
from .endpoint_ranges import closed


class _Line(NamedTuple):
    name: str
    beat: float
    first: int
    last: int
    edges: np.ndarray


def numbered_sweeps(barlines):
    if len(barlines['hypotheses']) != 1:
        return []
    labels = {a['marker_id']: float(read_ratio(a['beat']))
              for a in independent_assignments(barlines['hypotheses'][0])}
    lines = []
    for track in barlines['tracks']:
        name = track['id']
        if name not in labels:
            continue
        rows = _unbranched_rows(track)
        if len(rows) < 16 or any(b['frame_id'] != a['frame_id'] + 1 or b['y_px'] <= a['y_px']
                                 for a, b in zip(rows, rows[1:])):
            continue
        lines.append(_Line(name, labels[name], rows[0]['frame_id'], rows[-1]['frame_id'],
                           np.array([r['visible_range_px'] for r in rows], float)))
    lines.sort(key=lambda line: line.first)
    if any(a.last >= b.first or a.beat >= b.beat for a, b in zip(lines, lines[1:])):
        return []
    return lines


def _extremes(values, widths, ids, size):
    """Extrema over all contiguous subtracks at least size frames long.

    Any longer window of length >= 2*size splits into two admissible
    windows. Its mean cannot extend the extrema of the two parts.
    """
    totals = np.cumsum(np.vstack((np.zeros((1, 3)), np.column_stack((values, widths)))), axis=0)
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    for n in range(size, min(len(ids)+1, 2*size)):
        same = ids[n-1:] == ids[:len(ids)-n+1]
        if not same.any():
            continue
        mean = (totals[n:]-totals[:-n])[same]/n
        lower = np.minimum(lower, np.min(mean[:, :2]-mean[:, 2:], axis=0))
        upper = np.maximum(upper, np.max(mean[:, :2]+mean[:, 2:], axis=0))
    return lower, upper


def _consistent_color(samples, rows, ids, start, stop):
    """Reject both transient interference and a change of indicator color."""
    reference = samples[rows]
    centered = samples-reference.mean(axis=0)
    green = centered[:, 1]
    other = centered[:, ::2]
    energy = green[rows]@green[rows]
    if not energy:
        return False
    slope = green[rows]@other[rows]/energy
    residual = other-green[:, None]*slope
    known, target = residual[rows], residual[start:stop]
    # Use the whole connected span once, even if many lanes share a frame.
    lo, hi = _extremes(known, np.zeros(len(rows)), ids, 16)
    return (np.all(target >= known.min(axis=0)-1e-9) and np.all(target <= known.max(axis=0)+1e-9)
            and np.all(target.mean(axis=0) >= lo-1e-9) and np.all(target.mean(axis=0) <= hi+1e-9))


def _calibrate(colors, cycles, scale, lines, first, stop):
    """Fit on alternate lines and bound error on the other lines, both ways."""
    rows = np.concatenate([np.arange(line.first, line.last+1) for line in lines])
    ids = np.repeat(np.arange(len(lines)), [len(line.edges) for line in lines])
    if not _consistent_color(colors, rows, ids, first, stop):
        return None
    edges = np.concatenate([line.edges for line in lines])
    width = (edges[:, 1]-edges[:, 0])/2
    beats = np.array([line.beat for line in lines])[ids]
    # At each scale, fit the remaining screen phase after counting full
    # pulses. Both training and prediction are affine in that scale.
    observed = edges.mean(axis=1)[:, None] + (beats-cycles[rows])[:, None]*scale
    models = []
    for side in (0, 1):
        train = ids % 2 == side
        x, y = colors[rows[train]], observed[train]
        center, level = x.mean(axis=0), y.mean(axis=0)
        x = x-center
        # Half a color level of regularization keeps correlated channels stable.
        weights = np.linalg.solve(x.T@x + len(x)*np.eye(3)/4, x.T@(y-level))
        residual = (colors[rows[~train]]-center)@weights + level - observed[~train]
        limits = {n: _extremes(residual, width[~train], ids[~train], n) for n in (8, 16)}
        if np.max(np.abs(limits[16])/scale) >= 1/32:
            return None
        prediction = (colors[first:stop]-center)@weights + level
        models.append((prediction, limits))
    return models


def color_ranges(tracks, lines, colors, times, period, scale, error):
    """Estimate starts without any tap labels, including those of neighbors."""
    if not tracks or any(len(t) < 16 or max(t)-min(t)+1 != len(t) for t in tracks.values()):
        return None
    first = min(min(t) for t in tracks.values())
    last = max(max(t) for t in tracks.values())
    before = [line for line in lines if line.last < first]
    after = [line for line in lines if line.first > last]
    if not before or not after or len(before)+len(after) < 32:
        return None
    origin, stop = lines[0].first, lines[-1].last+1
    if not all(f in colors for f in range(origin, stop)):
        return None
    samples = np.asarray([colors[f] for f in range(origin, stop)], float)
    if not np.all((samples >= 0) & (samples <= 255)):
        return None
    green = samples[:, 1]
    height = np.ptp(np.percentile(green, [5, 95]))
    if height < 8:
        return None
    rise = np.diff(green, prepend=green[0]) > height/2
    a, b = before[-1].first, after[0].last
    lights = {f: float(green[f-origin]) for f in range(a, b+1)}
    resets = _resets(a, b, times, lights, period)
    if not resets or resets != [f for f in range(a+1, b+1) if rise[f-origin]]:
        return None
    # Index the arrays by original frame number relative to the first line.
    training = [line._replace(first=line.first-origin, last=line.last-origin) for line in before+after]
    scales = np.array(scale, float)
    cycles = np.cumsum(rise)
    models = _calibrate(samples, cycles, scales, training, first-origin, last-origin+1)
    if models is None:
        return None

    def bounds(track, fs, size):
        frames = np.array(fs)
        mean_cycle = cycles[frames-origin].mean()
        mean_y = np.mean([track[f] for f in fs])
        result = []
        for prediction, limits in models:
            center = prediction[frames-first].mean(axis=0) - mean_y
            low, high = limits[size]
            result.append(mean_cycle + (center-high-float(error))/scales)
            result.append(mean_cycle + (center-low+float(error))/scales)
        return closed(exact_ms(float(np.min(result))), exact_ms(float(np.max(result))))

    measurements = {}
    for key, track in tracks.items():
        frames = sorted(track)
        half = len(frames)//2
        measurements[key] = {'range': bounds(track, frames, 16),
                             'halves': [bounds(track, frames[:half], 8), bounds(track, frames[half:], 8)]}
    evidence = {'reference_lines': [before[-1].name, after[0].name], 'reset_frames': resets,
                'calibration_lines': len(training),
                'residual_bounds_px': [{str(n): [lo.tolist(), hi.tolist()] for n, (lo, hi) in limits.items()}
                                       for _, limits in models]}
    return measurements, evidence
