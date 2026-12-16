"""Detect measure lines in exposed strips and at the seams between holds."""
from collections import defaultdict

import numpy as np

from .barline_pulse import pulse_bracket
from .barline_seams import adjacent_lanes, capture_phase, reference_peaks, seam_peaks, seam_sweep
from .barline_spacing import measured_steps, spatial_crossings
from .contracts import ratio, read_ratio


def _exposed_profile(field, y, background, edge):
    # A bright peak with clear margins on both sides. Exclude mixed lanes
    # even when their minimum signal would qualify as an ordinary line.
    if y < 6 or y + 6 >= field.shape[1]:
        return None
    below = field[:, y+3:y+7]
    if max(field[:, y-6:y-2].max(), below.max()) >= background:
        return None
    contrast = field[:, y] - below.mean(axis=1)
    return contrast if contrast.min() >= edge else None


def _strip(field, parameters):
    """Find a separate, one-row shoulder between a bright chord and dark field."""
    edge = parameters['edge_threshold']
    bright = parameters['barline_max_brightness']
    dark = parameters['brightness_threshold']
    low, high = field.min(axis=0), field.max(axis=0)
    rows = np.flatnonzero((low[:-4] > bright) & (low[1:-3] > bright)
                          & (low[2:-2] > dark) & (high[3:-1] <= bright)
                          & (high[4:] < dark)) + 3
    matches = []
    for y in rows:
        contrast = field[:, y] - field[:, y+1]
        if contrast.min() > 0 and (field[:, y-1] - field[:, y]).min() >= edge:
            matches.append((int(y), contrast))
    return matches


def _signature(profiles, edge):
    # Give each independently numbered line one vote. A featureless
    # cross-section cannot distinguish the line from ordinary edge blur.
    medians = {k: np.median(v, axis=0) for k, v in profiles.items() if len(v) >= 8}
    if len(medians) < 2:
        return None
    reference = np.median(list(medians.values()), axis=0)
    if np.ptp(reference) <= 2*edge or any(np.max(abs(v-reference)) > edge for v in medians.values()):
        return None
    return reference, sorted(medians)


def _sweep(samples, reference, edge, top, center, times, speed):
    if len(samples) < 16:
        return None
    previous = None
    rows, counts = [], [0, 0]
    for frame, matches in samples:
        if len(matches) != 1:
            return None
        (y, contrast), = matches
        y += top
        if previous is not None:
            f, h = previous
            if frame != f+1 or not 0 < y-h <= speed * float(times[frame]-times[f]):
                return None
        previous = frame, y
        # A different opacity is allowed in each frame. All lanes must
        # admit a common multiplier within one edge threshold.
        if np.max((contrast-edge)/reference) > np.min((contrast+edge)/reference):
            return None
        # One pixel may be hidden at the bottom of the chord. Use the
        # entire two-row band, including during the indicator reset.
        band = [y-1.5, y+.5]
        if contrast.min() >= edge and np.ptp(contrast) > 2*edge:
            if band[1] < center:
                counts[0] += 1
            elif band[0] > center:
                counts[1] += 1
        rows.append(dict(frame_id=frame, y_px=float(y), visible_range_px=band,
                         contrast=contrast.tolist()))
    if min(counts) < 8:
        return None
    return rows, counts


def _sample(observations, tracks, labels, spans, top, bottom, params):
    exposed, samples = defaultdict(list), defaultdict(list)
    references, seams = defaultdict(dict), defaultdict(list)
    adjacent = adjacent_lanes(observations.manifest['metadata']['profile']['lanes'])
    anchors, targets = defaultdict(list), {}
    for key in labels:
        for row in tracks[key]:
            if not row.get('association_conflict'):
                anchors[row['frame_id']].append((key, row['y_px']-top))
    for a, b in spans:
        for f in range(tracks[a][-1]['frame_id']+1, tracks[b][0]['frame_id']):
            targets[f] = a, b
    for chunk in observations.chunks():
        for index, frame in enumerate(chunk['frame_id']):
            f = int(frame)
            if f in anchors or f in targets:
                field = chunk['projection'][index, :, :bottom-top].astype(float)
                sides = chunk['lane_sides'][index, :, :bottom-top] if adjacent and 'lane_sides' in chunk else None
                for key, y in anchors.get(f, ()):
                    if sides is not None:
                        for column, contrast in reference_peaks(field, sides, y, params):
                            references[column, key][f] = contrast
                    data = _exposed_profile(field, int(y), params['brightness_threshold'], params['edge_threshold'])
                    if data is not None:
                        exposed[key].append(data)
                if f in targets:
                    matches = _strip(field, params)
                    if matches:
                        samples[targets[f]].append((f, matches))
                    if sides is not None:
                        peaks = seam_peaks(field, sides, params)
                        if peaks:
                            seams[targets[f]].append((f, peaks))
    return exposed, samples, references, seams


def _detections(profiles, strips, references, seams, edge, top, center, times, speed):
    signature = _signature(profiles, edge)
    if signature:
        reference, sources = signature
        for pair, points in strips.items():
            result = _sweep(points, reference, edge, top, center, times, speed)
            if result:
                rows, counts = result
                yield pair, 'exposed_strip', rows, dict(reference_lines=sources, reference_contrast=reference.tolist(),
                                                        strong_frames=counts)
    for pair, samples in seams.items():
        result = seam_sweep(samples, references, pair, top, center, times, speed)
        if result:
            rows, evidence = result
            yield pair, 'covered_seams', rows, evidence


def _compatible(group, times, period, scale):
    # Two different kinds of crossing may share the same independent
    # brackets. Their resets and the order of the sweeps must agree.
    if len(group) < 2:
        return True
    order = sorted(group, key=lambda item: item[0])
    for (a, rows, _), (b, other, _) in zip(order, order[1:]):
        if a >= b or rows[-1]['frame_id'] >= other[0]['frame_id']:
            return False
    low, high = [], []
    for beat, _, pulse in group:
        crossing = pulse['crossings'][1]
        f, k = crossing['frame_id'], crossing['cycle']
        low.append(times[f-1]-k*period)
        high.append(times[f]-k*period)
    if max(low) > min(high):
        return False
    for s in scale:
        bounds = []
        for beat, _, pulse in group:
            crossing = pulse['crossings'][1]
            lo, hi = map(read_ratio, crossing['height_px'])
            shift = (crossing['cycle']-beat)*s
            bounds.append((lo-shift, hi-shift))
        if max(a for a, _ in bounds) > min(b for _, b in bounds):
            return False
    return True


def covered_crossings(observations, movement, clock, tracks, markers, independent, assignments,
                      gaps, period, times, lights, pulse_scales):
    """Search only empty spans bounded by two independently numbered crossings."""
    profile = observations.manifest['metadata']['profile']
    params = observations.manifest['key']['parameters']['algorithm']
    if (not lights or len(profile['lanes']) < 3 or params['barline_max_thickness'] < 2
            or params['edge_threshold'] <= 0):
        return []
    top, bottom = profile['lanes'][0]['roi'][1], int(profile['effect_top'])
    center, edge = (top+bottom)/2, params['edge_threshold']
    labels = {v['marker_id']: v['beat'] for v in independent}
    ids = [m['id'] for m in sorted(markers, key=lambda m: m['timestamp_interval_ms'])]
    spans = [(a, b) for a, b in zip(ids, ids[1:]) if a in labels and b in labels and [labels[a], labels[b]] in gaps]
    if not spans:
        return []
    by_id = {t['id']: t['observations'] for t in tracks}
    speed = movement.manifest['key']['parameters']['max_speed_px_per_ms']
    samples = _sample(observations, by_id, labels, spans, top, bottom, params)
    detections = list(_detections(*samples, edge, top, center, times, speed))
    if not detections:
        return []
    scroll = dict(zip(map(int, clock['frame_id']), map(float, clock['scroll_px'])))
    steps = measured_steps(movement)
    _, base = spatial_crossings(tracks, independent, [], steps, scroll)
    if base['status'] != 'conditional':
        return []
    scale = tuple(map(read_ratio, base['scale_px_per_beat']))
    additions, proposed, fits = [], [], []
    groups = defaultdict(list)
    for (a, b), kind, rows, evidence in detections:
        anchors = read_ratio(labels[a]), read_ratio(labels[b])
        sweeps = [by_id[a], rows, by_id[b]]
        placement = pulse_bracket(sweeps, anchors, period, center, times, lights, scale)
        if not placement:
            continue
        beat, pulse = placement
        if kind == 'covered_seams':
            phase = capture_phase(sweeps, (anchors[0], beat, anchors[1]), period, times, scale)
            if not phase:
                continue
            evidence.update(frame_phase_px=phase, scale_px_per_beat=list(map(ratio, scale)))
        groups[a, b].append((beat, rows, pulse))
        identity = f'barline:{len(tracks) + len(additions)}'
        for row in rows:
            f = row['frame_id']
            row.update(timestamp_ms=float(times[f]), q_px=scroll[f]+profile['judge_y']-row['y_px'])
        evidence.update(anchors=[a, b], indicator_pulse=pulse, beat=ratio(beat))
        additions.append(dict(id=identity, observations=rows, association_conflict=False,
                              reasons=[], **{kind: evidence}))
        proposed.append(dict(marker_id=identity, beat=ratio(beat)))
        fits.append(tuple(map(read_ratio, pulse['scale_px_per_beat'])))
    if not additions:
        return []
    # Existing assignments can only veto a proposal, never help derive one.
    _, joint = spatial_crossings(tracks + additions, assignments + proposed, [], steps, scroll)
    if joint['status'] != 'conditional':
        return []
    # A disconnected line may constrain scale at its indicator reset even
    # when it supplies no bound through the motion graph.
    fits.extend(tuple(map(read_ratio, interval)) for interval in pulse_scales)
    fits.append(tuple(map(read_ratio, joint['scale_px_per_beat'])))
    common = max(lo for lo, _ in fits), min(hi for _, hi in fits)
    if common[0] > common[1] or any(not _compatible(g, times, period, common) for g in groups.values()):
        return []
    return additions
