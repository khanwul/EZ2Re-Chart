"""Confirm a connected set of tap starts from independent screen measurements."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from .barline_grid import unbranched_rows, independent_assignments
from .contracts import exact_ms, ratio, read_ratio
from .draft_indicator import color_ranges, numbered_sweeps, read_sweeps
from .draft_placements import joint_assignments
from .rhythm import DRAFT_GRID, grid_candidate_ticks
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


def _groups(tracks):
    # The tracks are contiguous. Removing seven frames at the end of each
    # makes overlap equivalent to sharing at least eight original frames.
    group, last = {}, None
    for key in sorted(tracks, key=lambda k: (min(tracks[k]), k)):
        rows = tracks[key]
        if group and min(rows) > last:
            yield group
            group, last = {}, None
        group[key] = rows
        last = max(last, max(rows)-7) if last is not None else max(rows)-7
    if group:
        yield group


def joint_starts(tracks, measurements, lanes, shapes, scale, error, barlines):
    """Require a unique fit before checking shorter contacts and half sweeps."""
    if len(tracks) < 2:
        return None
    edges, short, support, shared = defaultdict(dict), [], [], Counter()
    for left, right in combinations(tracks, 2):
        frames = sorted(tracks[left].keys() & tracks[right].keys())
        if not frames:
            continue
        deltas = [tracks[right][f]-tracks[left][f] for f in frames]
        if lanes[left] == lanes[right] and min(map(abs, deltas)) < shapes[lanes[left]]['tap'][0]:
            return None
        low, high = max(deltas)-2*error, min(deltas)+2*error
        if len(frames) < 8:
            short.append((left, right, low, high))
            continue
        edges[left][right] = low, high
        edges[right][left] = -high, -low
        support.append({'tap_ids': [left, right], 'frames': [frames[0], frames[-1]],
                        'distance_px': [min(deltas), max(deltas)]})
        shared.update(frames)
    resolution = DRAFT_GRID.ticks_per_beat
    domains = {key: [Fraction(t, resolution) for t in grid_candidate_ticks(measurements[key]['range'], DRAFT_GRID)]
               for key in tracks}
    fit = joint_assignments({key: dict.fromkeys(beats, scale) for key, beats in domains.items()},
                            edges, scale, 1)
    if not fit:
        return None
    beats, scale = fit[0]
    for left, right, low, high in short:
        scale = intersect_scale(scale, low, high, beats[left]-beats[right])
        if not scale:
            return None
    for key, beat in beats.items():
        if any(not read_ratio(r['lower']) <= beat <= read_ratio(r['upper']) for r in measurements[key]['halves']):
            return None
    labels = {a['marker_id']: read_ratio(a['beat']) for a in independent_assignments(barlines['hypotheses'][0])}
    for line in barlines['tracks']:
        if line['id'] not in labels:
            continue
        for r in unbranched_rows(line):
            for key, track in tracks.items():
                if r['frame_id'] not in track:
                    continue
                y = track[r['frame_id']]
                a, b = (exact_ms(float(v)) for v in r['visible_range_px'])
                scale = intersect_scale(scale, a-y-error, b-y+error, beats[key]-labels[line['id']])
                if not scale:
                    return None
    return beats, {'links': support, 'shared_frames': sorted(f for f, count in shared.items() if count > 1),
                   'scale_px_per_beat': list(map(ratio, scale))}


def confirm_color_taps(notes, placements, targets, neighbors, observations, shapes, barlines, scale, error, motion):
    """Clear motion-only checks or settle an entire translated choice atomically."""
    if not scale or not barlines.get('bpm') or len(barlines['hypotheses']) != 1:
        return placements
    pending = set(targets.values())
    choices = set(placements or ())
    wanted = {}
    for n in notes:
        key = n['id']
        if n['type'] != 'tap' or not n['issues'] or not n['evidence'].get('start'):
            continue
        if read_ratio(n['evidence']['start']['offset_px']) != shapes[n['lane']]['tap'][0]-1:
            continue
        if key in pending and n['issues'] == ['pixel_ambiguous'] and n['start_beat'] is not None:
            wanted[key] = n
        if (key in choices and n['start_beat'] is None and n['evidence']['pixel_status'] == 'resolved'
                and set(n['issues']) <= {'start_unavailable', 'start_grid_ambiguous', 'start_grid_no_candidate'}):
            wanted[key] = n
    if len(wanted) < 2:
        return placements
    lines = numbered_sweeps(barlines)
    if len(lines) < 32:
        return placements
    scale, error = tuple(map(read_ratio, scale)), exact_ms(error)
    samples = read_sweeps(set(wanted), targets, neighbors, observations, shapes, barlines, motion, float(error))
    if not samples:
        return placements
    tracks, repairs, colors, times = samples
    lanes = {key: note['lane'] for key, note in wanted.items()}
    period = 60000/float(barlines['bpm'])
    for group in _groups(tracks):
        keys = group.keys()
        if len(keys) < 2 or (keys & choices and keys != choices):
            continue
        result = color_ranges(group, lines, colors, times, period, scale, error)
        if not result:
            continue
        measurements, calibration = result
        fit = joint_starts(group, measurements, lanes, shapes, scale, error, barlines)
        if not fit:
            continue
        beats, evidence = fit
        translated = keys == choices
        if translated:
            references = [line for line in lines if line.name in calibration['reference_lines']]
            spatial_scale = tuple(map(read_ratio, evidence['scale_px_per_beat']))
            clock = check_translation(group, placements, beats, references, times,
                                      barlines['bpm'], scale, error, spatial_scale)
            if not clock:
                continue
            evidence['capture_clock'] = clock
        elif any(read_ratio(wanted[k]['start_beat']) != beats[k] for k in keys):
            continue
        for key in keys:
            note = wanted[key]
            point = note['evidence']['start']
            proof = dict(calibration, **evidence, **measurements[key], frames=[min(group[key]), max(group[key])],
                         bottom_rows=list(group[key].values()))
            if key in repairs:
                proof['cap_check'] = repairs[key]
            if translated:
                proof.update(prior_placements=placements[key], prior_range=point['beat_range'],
                             prior_reasons=point['reasons'])
                domain = measurements[key]['range']
                point.update(beat_range=domain, reasons=['indicator_color_and_tap_spacing'],
                             estimate=ratio((read_ratio(domain['lower'])+read_ratio(domain['upper']))/2),
                             candidate_ticks=[int(beats[key]*DRAFT_GRID.ticks_per_beat)])
                note['start_beat'] = ratio(beats[key])
            note['evidence']['tap_phase'] = proof
            note.update(status='draft', issues=[])
        if translated:
            placements = None
    return placements
