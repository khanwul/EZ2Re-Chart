"""Confirm a connected set of tap starts from independent screen measurements."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from .barline_grid import _unbranched_rows, independent_assignments
from .contracts import exact_ms, ratio, read_ratio
from .draft_indicator import color_ranges, numbered_sweeps
from .draft_tap_clock import check_translation
from .draft_tap_sweeps import read_sweeps
from .rhythm import DRAFT_GRID, grid_candidate_ticks
from .spatial_constraints import intersect_scale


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


def _fit(domains, edges, scale):
    """Enumerate grid assignments with one common scale. Stop at the first tie."""
    frontier = {min(domains, key=lambda k: (len(domains[k]), k))}
    order, seen = [], set()
    while frontier:
        key = min(frontier, key=lambda k: (len(domains[k]), k))
        order.append(key)
        seen.add(key)
        frontier.remove(key)
        frontier.update(edges[key].keys()-seen)
    if len(order) != len(domains):
        return None
    stack = [({}, scale)]
    solution = None
    while stack:
        beats, bounds = stack.pop()
        if len(beats) == len(order):
            if solution:
                return None
            solution = beats, bounds
            continue
        key = order[len(beats)]
        for value in domains[key]:
            interval = bounds
            for other in edges[key].keys() & beats.keys():
                interval = intersect_scale(interval, *edges[key][other], value-beats[other])
                if not interval:
                    break
            if interval:
                stack.append((beats | {key: value}, interval))
    return solution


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
    fit = _fit(domains, edges, scale)
    if not fit:
        return None
    beats, scale = fit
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
        for r in _unbranched_rows(line):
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
