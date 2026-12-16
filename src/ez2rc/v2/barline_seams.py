"""Look for narrow, co-moving peaks between adjacent bright hold bodies."""

from math import ceil, floor

import numpy as np

from .contracts import exact_ms, ratio


def adjacent_lanes(lanes):
    """Both columns must border the same seam, with matching vertical limits."""
    boxes = [lane['roi'] for lane in lanes]
    return all(a[2] == b[0] and a[1::2] == b[1::2] and a[2]-a[0] > 2 and b[2]-b[0] > 2
               for a, b in zip(boxes, boxes[1:]))


def reference_peaks(field, sides, y, params):
    """Calibrate a covered column only where its neighbor exposes the line."""
    lo, hi = floor(y), ceil(y)
    if lo < 3 or hi+3 >= field.shape[1]:
        return
    edge = params['edge_threshold']
    for lane, values in enumerate(field):
        body = values[lo-3:hi+4]
        if body.min() <= params['barline_max_brightness'] or np.ptp(body) >= edge:
            continue
        for side in (0, 1):
            peer = lane+2*side-1
            if not 0 <= peer < len(field):
                continue
            other = field[peer]
            base = max(other[lo-3], other[hi+3])
            if base >= params['brightness_threshold'] or other[lo:hi+1].max()-base < edge:
                continue
            column = sides[lane, :, side]
            peak = float(column[lo:hi+1].max())
            if body.min()-peak >= edge:
                yield 2*lane+side-1, peak - float(max(column[lo-3], column[hi+3]))


def _calibrate(samples, size, excluded):
    # Include weak responses in the median. The reference track itself
    # must expose at least eight consecutive positions in this column.
    levels = [dict() for _ in range(size)]
    for (i, name), values in samples.items():
        if name in excluded:
            continue
        frames = sorted(values)
        if any(b-a == 7 for a, b in zip(frames, frames[7:])):
            levels[i][name] = float(np.median(list(values.values())))
    if any(len(rows) < 2 or min(rows.values()) <= 1 for rows in levels):
        return None
    low = np.array([min(row.values()) for row in levels])
    high = np.array([max(row.values()) for row in levels])
    # Unit quantization of two intensities allows one level of contrast
    # error. A constant flash must not explain the whole reference.
    if low.max()-high.min() <= 2:
        return None
    return low, high, levels


def seam_peaks(field, sides, params):
    """Return every common peak in a smooth, fully covered region."""
    if field.shape[1] < 7 or not np.any(field.min(axis=0) > params['barline_max_brightness']):
        return []
    # Flatten to the right edge of one lane, then the left of the next.
    pixels = sides.transpose(1, 0, 2).reshape(field.shape[1], -1)[:, 1:-1].astype(float)
    middle = pixels[3:-3]
    contrast = middle - np.maximum(pixels[:-6], pixels[6:])
    narrow = middle - (pixels[1:-5]+pixels[5:-1])/2
    candidates = np.flatnonzero(np.all((contrast > 1) & (narrow > 1), axis=1))+3
    peaks = []
    for y in candidates:
        body = field[:, y-3:y+4]
        if body.min() <= params['barline_max_brightness'] or np.ptp(body, axis=1).max() >= params['edge_threshold']:
            continue
        # A bright row spanning lane interiors is a different signal.
        if np.max(abs(field[:, y]-(field[:, y-3]+field[:, y+3])/2)) > 1:
            continue
        if np.min(np.repeat(field[:, y], 2)[1:-1] - pixels[y]) < params['edge_threshold']:
            continue
        peaks.append((int(y), contrast[y-3]))
    return peaks


def seam_sweep(samples, references, anchors, top, center, times, speed):
    if len(samples) < 16:
        return None
    first = samples[0][1][0][1]
    calibration = _calibrate(references, len(first), anchors)
    if not calibration:
        return None
    low, high, levels = calibration
    rows, halves = [], [[], []]
    for frame, peaks in samples:
        if len(peaks) > 2 or peaks[-1][0]-peaks[0][0] > 1:
            return None
        start, end = top+peaks[0][0], top+peaks[-1][0]
        y = (start+end)/2
        if rows:
            prev = rows[-1]
            if frame != prev['frame_id']+1 or not 0 < y-prev['y_px'] <= speed*float(times[frame]-times[frame-1]):
                return None
        contrast = np.max([c for _, c in peaks], axis=0)
        band = [start-.5, end+.5]
        if band[1] < center:
            halves[0].append(contrast)
        elif band[0] > center:
            halves[1].append(contrast)
        rows.append(dict(frame_id=frame, y_px=y, visible_range_px=band, contrast=contrast.tolist()))
    counts = list(map(len, halves))
    if min(counts) < 8:
        return None
    # Both halves must support a single attenuation of the calibrated
    # pattern across all columns, allowing unit contrast quantization.
    lower, upper = 0., 1.
    for half in halves:
        median = np.median(half, axis=0)
        if np.ptp(median) <= 2:
            return None
        lower = max(lower, float(np.max((median-1)/(high+1))))
        upper = min(upper, float(np.min((median+1)/(low-1))))
    if lower > upper:
        return None
    return rows, dict(reference_peaks=levels, attenuation=[lower, upper], strong_frames=counts)


def capture_phase(tracks, beats, period, times, scale):
    """Veto speed changes inconsistent with a common frame sampling phase."""
    intervals = []
    # At each scale, every row must fall in its own capture interval
    # after subtracting the line beat and vertical travel. Feasibility
    # at both extrema also covers intermediate scales by convexity.
    for s in scale:
        bounds = []
        for track, beat in zip(tracks, beats, strict=True):
            for row in track:
                f = row['frame_id']
                if f-1 not in times:
                    return None
                lo, hi = (exact_ms(float(y)) for y in row['visible_range_px'])
                bounds.append(((times[f-1]/period-beat)*s-hi, (times[f]/period-beat)*s-lo))
        lo, hi = max(a for a, _ in bounds), min(b for _, b in bounds)
        if lo > hi:
            return None
        intervals.append([ratio(lo), ratio(hi)])
    return intervals
