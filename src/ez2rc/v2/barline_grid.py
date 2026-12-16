"""First-visible-barline numbering from stored row signals at a fixed tempo.

Capture phase helps count cycles; it never supplies exact note beats or the
timestamp of beat zero. Moving-line identity and missing observations remain
visible hypotheses rather than being resolved by reference chart labels.
"""
from fractions import Fraction
import math

import numpy as np

from .barline_occlusion import covered_crossings
from .barline_spacing import measured_steps, recover_disconnected_crossings, spatial_crossings
from .contracts import decimal_bpm, exact_ms, ratio, read_ratio
from .motion import STATUS, timeline

VERSION = 'observed-barline-beats-8'


def thin_rows(projection, top, bottom, parameters):
    signal = np.min(projection.astype(float), axis=0)[:bottom-top]
    width = parameters['barline_max_thickness']
    radius = width+1
    if len(signal) <= radius:
        return []
    baseline = np.maximum(np.r_[np.repeat(signal[0],radius),signal[:-radius]],
                          np.r_[signal[radius:],np.repeat(signal[-1],radius)])
    possible = ((signal >= parameters['barline_min_brightness'])
                & (signal <= parameters['barline_max_brightness'])
                & (signal-baseline >= parameters['edge_threshold']))
    cuts = np.flatnonzero(np.diff(np.r_[False,possible,False].astype(int)))
    rows = []
    for start, stop in zip(cuts[::2],cuts[1::2]):
        if stop-start > width or start == 0 or stop == len(signal):
            continue
        peak = start+int(np.argmax(signal[start:stop]))
        rows.append({'y_px': float(top+peak), 'visible_range_px': [top+start-.5,top+stop-.5]})
    return rows


def _unbranched_rows(track):
    # A branch ends the track. Its uncontested interior can still contain an
    # entire crossing, without assigning either side of the disputed link.
    return [row for row in track['observations'] if not row.get('association_conflict')]


def record_times(times, chunk, meta):
    """Keep exact PTS at closed beat boundaries, including nonzero origins."""
    origin = meta['first_pts']
    if origin is not None:
        origin *= Fraction(*meta['first_time_base'])
    for frame, pts, base, fallback, ms in zip(
            *(chunk[k] for k in ('frame_id', 'pts', 'time_base', 'fps_fallback', 'timestamp_ms'))):
        times[int(frame)] = (exact_ms(float(ms)) if fallback else
                             (int(pts) * Fraction(*map(int, base)) - origin) * 1000)


def _crossing_band(rows, center, times_by_frame):
    """Interpolate the two edges of the observed line across the reference row."""
    times = []
    for edge in (0, 1):
        crossings = []
        for a, b in zip(rows, rows[1:]):
            y0, y1 = a['visible_range_px'][edge], b['visible_range_px'][edge]
            if b['frame_id'] == a['frame_id']+1 and y0 <= center < y1:
                fraction = Fraction(float(center - y0)) / Fraction(float(y1 - y0))
                t0, t1 = (times_by_frame[r['frame_id']] for r in (a, b))
                crossings.append(t0 + fraction * (t1 - t0))
        if len(crossings) != 1:
            return None
        times.extend(crossings)
    return sorted(times)


def _marker_interval(marker, field):
    if field + '_exact' in marker:
        return map(read_ratio, marker[field + '_exact'])
    return map(exact_ms, marker[field])


def _marker(identity, rows, a, b, center, times):
    marker = {'id': identity, 'timestamp_interval_ms': [a['timestamp_ms'], b['timestamp_ms']]}
    if times is not None:
        marker['timestamp_interval_ms_exact'] = [ratio(times[r['frame_id']]) for r in (a, b)]
        band = _crossing_band(rows, center, times)
        marker['crossing_band_ms'] = [float(v) for v in band] if band else None
        if band:
            marker['crossing_band_ms_exact'] = [ratio(v) for v in band]
    return marker


def observed_barline_beats(markers, beat_ms):
    """Place each crossing relative to the first, without accumulating rounding errors."""
    markers = sorted(markers, key=lambda m: m['timestamp_interval_ms'])
    if len(markers) < 2:
        return [], [], [], ['insufficient_recurring_barlines']
    first = markers[0]
    positions = {first['id']: Fraction(0)}
    previous = Fraction(0)
    for marker in markers[1:]:
        beat = None
        for field in ('timestamp_interval_ms', 'crossing_band_ms'):
            if not first.get(field) or not marker.get(field):
                continue
            a, b = _marker_interval(marker, field)
            start, stop = _marker_interval(first, field)
            low = math.ceil(4 * (a - stop) / beat_ms)
            high = math.floor(4 * (b - start) / beat_ms)
            if low == high and Fraction(low, 4) > previous:
                beat = Fraction(low, 4)
                break
        if beat is not None:
            positions[marker['id']] = previous = beat
    return _measure_layout(markers, positions)


def _measure_layout(markers, positions):
    placed = [m for m in markers if m['id'] in positions]
    unplaced = [m['id'] for m in markers if m['id'] not in positions]
    if len(placed) < 2:
        return [], [], unplaced, ['barline_beat_spacing_ambiguous']
    beats = [positions[m['id']] for m in placed]
    indices = [i for i, m in enumerate(markers) if m['id'] in positions]
    gaps = [[ratio(beats[i]), ratio(beats[i+1])] for i, (a, b) in enumerate(zip(indices, indices[1:]))
            if b > a + 1]
    lengths = [b-a for a,b in zip(beats, beats[1:])]
    for i, length in enumerate(lengths):
        neighbors = lengths[max(0, i-1):i] + lengths[i+1:i+2]
        if neighbors and all(length >= 2*n and length % n == 0 for n in neighbors):
            span = [ratio(beats[i]), ratio(beats[i+1])]
            if span not in gaps:
                gaps.append(span)
    first_gap = min((read_ratio(a) for a, _ in gaps), default=None)
    rows = [{'marker_id': m['id'], 'beat': ratio(b),
             'measure_index': i if first_gap is None or b <= first_gap else None}
            for i, (m, b) in enumerate(zip(placed, beats))]
    return [{'first_marker_id': placed[0]['id'], 'assignments': rows, 'missing_measure_indices': [],
             'duplicate_cycle': False, 'conflicting_marker_ids': [],
             'numbering_basis': 'observed_crossings'}], gaps, unplaced, []


def infer_barline_grid(observations, movement, bpm):
    result = {'format': 'ez2rc.barline-grid', 'schema_version': 1, 'algorithm_version': VERSION,
              'observation_cache_id': observations.id, 'motion_cache_id': movement.id,
              'bpm': bpm, 'barline_beats': [], 'uncertain_measure_spans': [],
              'coordinate': 'first_barline_zero', 'tracks': []}
    period = 60000 / decimal_bpm(bpm)
    if movement.manifest['key']['parents'] != [observations.id]:
        raise ValueError('barline inference parent lineage mismatch')
    profile = observations.manifest['metadata']['profile']
    parameters = observations.manifest['key']['parameters']['algorithm']
    motion_parameters = movement.manifest['key']['parameters']
    clock = timeline(movement)
    frame_ids = clock['frame_id']
    times_by_frame = {}
    top, bottom = profile['lanes'][0]['roi'][1],int(profile['effect_top'])
    center, width = (top+bottom)/2,parameters['barline_max_thickness']
    previous, previous_frame, first_detection = [],None,None
    lights = {}
    offset = 0
    supported = (STATUS['observed'], STATUS['repeated'])
    for chunk in observations.chunks():
        stop = offset + len(chunk['frame_id'])
        if 'pts' in chunk:
            record_times(times_by_frame, chunk, observations.manifest['metadata']['capture'])
        else:
            times_by_frame.update((int(f), exact_ms(float(t))) for f, t in zip(chunk['frame_id'], chunk['timestamp_ms']))
        green = chunk['beat_bgr'][:, 1] if 'beat_bgr' in chunk else chunk.get('beat_brightness')
        if green is not None:
            lights.update(zip(map(int, chunk['frame_id']), map(float, green)))
        if not np.array_equal(chunk['frame_id'], frame_ids[offset:stop]):
            raise ValueError('barline frame coverage differs from motion')
        if not np.array_equal(chunk['timestamp_ms'], clock['timestamp_ms'][offset:stop]):
            raise ValueError('barline observation and motion timelines differ')
        for j,frame in enumerate(chunk['frame_id']):
            frame = int(frame)
            i = offset + j
            timestamp, scroll = float(clock['timestamp_ms'][i]),float(clock['scroll_px'][i])
            rows = thin_rows(chunk['projection'][j],top,bottom,parameters)
            if rows and first_detection is None:
                first_detection = frame
            for row in rows:
                row.update(frame_id=frame,timestamp_ms=timestamp,q_px=scroll+profile['judge_y']-row['y_px'])
            predecessors = [[] for _ in rows]
            successors = [0] * len(previous)
            if previous_frame is not None and frame == previous_frame+1:
                reliable_motion = clock['status'][i] in supported and clock['status'][i-1] in supported
                for a,track in enumerate(previous):
                    old = track['observations'][-1]
                    dt = timestamp-old['timestamp_ms']
                    for b,row in enumerate(rows):
                        if reliable_motion:
                            matches = abs(row['q_px']-old['q_px']) <= 2*motion_parameters['match_tolerance_px']
                        else:
                            matches = 0 <= row['y_px']-old['y_px'] <= motion_parameters['max_speed_px_per_ms']*dt
                        if matches:
                            predecessors[b].append(a)
                            successors[a] += 1
            current = []
            for row, matches in zip(rows, predecessors):
                if len(matches) == 1 and successors[matches[0]] == 1:
                    track = previous[matches[0]]
                else:
                    track = {'id':f'barline:{len(result["tracks"])}','observations':[],'association_conflict':bool(matches)}
                    result['tracks'].append(track)
                    for a in matches:
                        row['association_conflict'] = True
                        previous[a]['association_conflict'] = True
                        previous[a]['observations'][-1]['association_conflict'] = True
                track['observations'].append(row)
                current.append(track)
            previous,previous_frame = current,frame
        offset = stop
    if offset != len(frame_ids):
        raise ValueError('barline frame coverage differs from motion')
    markers = []
    for track in result['tracks']:
        rows = _unbranched_rows(track)
        if not rows:
            track['reasons'] = ['association_conflict', 'crossing_not_unique_or_unobserved']
            continue
        below = [i for i,r in enumerate(rows) if r['visible_range_px'][1] < center]
        above = [i for i,r in enumerate(rows) if r['visible_range_px'][0] > center]
        crossing = [(rows[max(below)],rows[min(above)])] if below and above and max(below)<min(above) else []
        moving = max(r['y_px'] for r in rows)-min(r['y_px'] for r in rows)>width
        track['reasons'] = ([] if moving else ['no_supported_motion'])
        if len(crossing)!=1: track['reasons'].append('crossing_not_unique_or_unobserved')
        if not crossing and track['association_conflict']: track['reasons'].append('association_conflict')
        if not track['reasons']:
            a,b = crossing[0]
            markers.append(_marker(track['id'], rows, a, b, center, times_by_frame))
    hypotheses, gaps, unplaced, reasons = observed_barline_beats(markers, period)
    if unplaced and hypotheses:
        assignments = hypotheses[0]['assignments']
        recovered, result['line_spacing'] = spatial_crossings(
            result['tracks'], assignments, unplaced, measured_steps(movement),
            dict(zip(map(int, frame_ids), map(float, clock['scroll_px']))))
        clock_beats = recover_disconnected_crossings(markers, result['tracks'], assignments,
                                                    result['line_spacing'], times_by_frame, period, center, lights)
        positions = {a['marker_id']: read_ratio(a['beat']) for a in assignments} | recovered | clock_beats
        ordered = sorted(markers, key=lambda m: m['timestamp_interval_ms'])
        beats = [positions[m['id']] for m in ordered if m['id'] in positions]
        if all(b > a for a, b in zip(beats, beats[1:])):
            hypotheses, gaps, unplaced, reasons = _measure_layout(ordered, positions)
            for row in hypotheses[0]['assignments']:
                if row['marker_id'] in recovered:
                    row['basis'] = 'measured_line_spacing'
                elif row['marker_id'] in clock_beats:
                    support = result['line_spacing']['crossings'][row['marker_id']]
                    row['basis'] = 'indicator_pulse' if 'indicator_pulse' in support else 'local_crossing_clock'
        else:
            result['line_spacing']['status'] = 'crossing_order_conflict'
    if hypotheses and gaps:
        assignments = hypotheses[0]['assignments']
        crossings = result.get('line_spacing', {}).get('crossings', {})
        pulse_scales = [crossings[r['marker_id']]['indicator_pulse']['scale_px_per_beat']
                        for r in assignments if r.get('basis') == 'indicator_pulse']
        additions = covered_crossings(observations, movement, clock, result['tracks'], markers,
                                      independent_assignments(hypotheses[0]), assignments,
                                      gaps, period, times_by_frame, lights, pulse_scales)
        if additions:
            positions = {a['marker_id']: read_ratio(a['beat']) for a in assignments}
            basis = {a['marker_id']: a['basis'] for a in assignments if 'basis' in a}
            for track in additions:
                rows = track['observations']
                a = next(r for r in reversed(rows) if r['visible_range_px'][1] < center)
                b = next(r for r in rows if r['visible_range_px'][0] > center)
                markers.append(_marker(track['id'], rows, a, b, center, times_by_frame))
                kind = 'covered_seams' if 'covered_seams' in track else 'exposed_strip'
                positions[track['id']] = read_ratio(track[kind]['beat'])
                basis[track['id']] = kind
            result['tracks'].extend(additions)
            markers.sort(key=lambda m: m['timestamp_interval_ms'])
            hypotheses, gaps, unplaced, reasons = _measure_layout(markers, positions)
            for row in hypotheses[0]['assignments']:
                if row['marker_id'] in basis:
                    row['basis'] = basis[row['marker_id']]
    result['uncertain_measure_spans'] = gaps
    result['unplaced_marker_ids'] = unplaced
    if hypotheses:
        result['barline_beats'] = [r['beat'] for r in hypotheses[0]['assignments']]
    tracks = {t['id']:t for t in result['tracks']}
    continuous_from_zero = bool(len(frame_ids) and frame_ids[0] == 0 and np.all(np.diff(frame_ids) == 1))
    for hypothesis in hypotheses:
        first = _unbranched_rows(tracks[hypothesis['first_marker_id']])[0]
        index = int(np.searchsorted(frame_ids, first['frame_id']))
        dt = float(clock['timestamp_ms'][index]-clock['timestamp_ms'][index-1]) if index else 0.
        leading = (continuous_from_zero and index>0 and first['frame_id']==first_detection
                   and first['y_px']-top <= motion_parameters['max_speed_px_per_ms']*dt+width)
        hypothesis['leading_coverage'] = leading
        hypothesis['reasons'] = ([] if leading else ['first_line_leading_coverage_unestablished'])
        if hypothesis['conflicting_marker_ids']: hypothesis['reasons'].append('conflicting_marker_cycles')
        if hypothesis['duplicate_cycle']: hypothesis['reasons'].append('multiple_lines_in_one_cycle')
    result.update(hypotheses=hypotheses,crossing_markers=markers,screen_reference_y=center,
                  first_detection_frame_id=first_detection,
                  status='supported' if len(hypotheses)==1 and not hypotheses[0]['reasons'] else 'ambiguous' if hypotheses else 'unavailable',
                  reasons=reasons,
                  semantics='Observed crossings relative to the first barline, in quarter-note beats.')
    return result


def independent_assignments(hypothesis):
    # Recovered draft boundaries must never feed back as independent anchors.
    recovered = ('measured_line_spacing', 'local_crossing_clock', 'indicator_pulse', 'exposed_strip', 'covered_seams')
    return [r for r in hypothesis['assignments'] if r.get('basis') not in recovered]



def numbered_rows(result):
    """Uncontested observations of independent lines in one supported numbering."""
    if result['status'] != 'supported' or len(result['hypotheses']) != 1:
        return {}
    tracks = {t['id']: t for t in result['tracks']}
    return {row['marker_id']: (read_ratio(row['beat']), _unbranched_rows(tracks[row['marker_id']]))
            for row in independent_assignments(result['hypotheses'][0])}
