"""Trace a hold's two terminal edges and the visible body that joins them."""
from collections import defaultdict
from itertools import groupby

import numpy as np

from .config import MotionConfig
from .contracts import read_ratio
from .observation import runs


def rival_requests(lane, endpoints):
    """Limit the test to complete holds that share exactly one end."""
    groups = {}
    allowed = {'coordinate_alternatives', 'site_alternatives', 'selection_alternative', 'search_window_boundary'}
    candidates = {c['id']: c for c in lane['candidates'] if c['competitive']}
    for event in lane['events']:
        if (event['status'] != 'ambiguous' or len(event['candidate_ids']) < 2
                or len(event['selected_candidate_ids']) != 1 or set(event['review_causes']) - allowed):
            continue
        main = candidates[event['selected_candidate_ids'][0]]
        others = {}
        for cid in event['candidate_ids']:
            c = candidates[cid]
            if c['type'] != 'longnote' or not c['start'] or not c['end']:
                break
            if cid == main['id']:
                continue
            if (c['start'] == main['start']) == (c['end'] == main['end']):
                break
            head = c['start'] != main['start']
            endpoint = endpoints[c['start' if head else 'end']]
            limited = set(endpoint['search_boundary_observation_ids'])
            others[cid] = {}
            for oid in endpoint['observation_ids']:
                frame, column, seed = (int(s[1:]) for s in oid.split(':'))
                others[cid][frame, column, seed, 1 if head else 2] = oid in limited
        else:
            if others:
                frames = [int(oid.split(':')[0][1:]) for oid in endpoints[main['start']]['observation_ids']]
                if frames:
                    groups[main['id']] = others, max(frames)
    return groups


def _bottoms(field, height, threshold):
    return [int(b)-1 for a, b in runs(field >= threshold)
            if b-a >= max(4, height) and b+3 <= len(field)
            and np.min(field[b-4:b-1]) >= max(128, threshold) and np.max(field[b:b+3]) < threshold]


def _contradiction(proof, response, images, shapes, algorithm, motion, error, last_head):
    """The entire moving search region must remain inside bright, edgeless body.

    Use the measured head as a displacement reference, corroborated by the
    same two or more other lanes throughout. Neither fused coordinates nor
    an extrapolation beyond the visible head are sufficient.
    """
    (frame, lane, seed, kind), top = response
    heads = dict(zip(proof['head_frames'], proof['head_bottom_rows']))
    if frame not in heads or frame-1 not in heads:
        return None
    threshold = algorithm['brightness_threshold']
    limit = algorithm['edge_threshold']
    height = shapes[lane]['head' if kind == 1 else 'tail'][0]
    # Include the full search and the errors of both head positions and the response.
    pad = algorithm['search_radius_px'] + int(np.ceil(3*error)) + 1
    displacement = top - heads[frame]
    anchors, trace = {}, []
    previous = None
    required = max(frame+8, max(heads))
    for f in range(frame-1, max(required, last_head)+1):
        if f not in images:
            return None
        time, fields, edges = images[f]
        field = fields[lane]
        if not len(field) or field[0] < threshold:
            return None
        bottom = next(runs(field >= threshold))[1] - 1
        bottom = int(bottom)
        if f > required and bottom+4 > len(field):
            break
        if (bottom not in _bottoms(field, shapes[lane]['head'][0], threshold)
                or heads.get(f, bottom) != bottom):
            return None
        if previous is not None:
            t, y = previous
            bound = motion['max_speed_px_per_ms']*(time-t) + motion['displacement_slack_px']
            if time <= t or not 0 < bottom-y <= bound:
                return None
        previous = time, bottom
        lo = bottom + displacement - pad
        hi = bottom + displacement + height + pad
        if lo <= 0 or hi > bottom - shapes[lane]['head'][0] or np.min(field[:hi]) < max(128, threshold):
            return None
        peak = float(np.max(edges[lane][lo:hi]))
        contrast = float(np.min(field[bottom-3:bottom])) - float(np.max(field[bottom+1:bottom+4]))
        if f == frame:
            if not limit <= peak < contrast:
                return None
        elif peak >= limit or np.ptp(field[lo:hi]) >= limit:
            return None
        # Keep checking for contradictions until the measured head leaves
        # the field, even after other lanes have scrolled out of view.
        trace.append({'frame_id': f, 'head_bottom': bottom, 'range_px': [lo, hi], 'peak_edge': peak})
        if f > required:
            continue
        for other, strip in enumerate(fields):
            if other == lane:
                continue
            rows = _bottoms(strip, min(shapes[other][k][0] for k in ('head', 'tap')), threshold)
            if f == frame-1:
                if len(rows) == 1:
                    anchors[other] = [rows[0]]
            elif other in anchors:
                track = anchors[other]
                if (len(rows) != 1 or rows[0] <= track[-1]
                        or abs(rows[0]-track[0] - (bottom-trace[0]['head_bottom'])) > 2*error):
                    del anchors[other]
                else:
                    track.append(rows[0])
        if len(anchors) < 2:
            return None
    return {'frame_id': frame, 'seed': seed, 'kind': 'head' if kind == 1 else 'tail',
            'template_top': top, 'trace': trace, 'other_bottoms': {str(k): v for k, v in anchors.items()}}


def reject_interior_rivals(notes, alternatives, groups, observations, shapes, error, motion):
    """Keep the whole choice open if even one competing boundary is unaccounted for."""
    rivals = {a['id']: a for a in alternatives}
    targets = {n['id']: n for n in notes if n['id'] in groups and n['issues'] == ['pixel_ambiguous']
               and groups[n['id']][0].keys() <= rivals.keys() and 'hold_shape' in n['evidence'] and timed_hold(n)}
    if not targets:
        return
    profile = observations.manifest['metadata']['profile']
    algorithm = observations.manifest['key']['parameters']['algorithm']
    offsets = [lane['roi'][1] for lane in profile['lanes']]
    wanted, frames = set(), set()
    for cid, note in targets.items():
        others, last_head = groups[cid]
        for keys in others.values():
            wanted.update(keys)
        head = note['evidence']['hold_shape']['head_frames']
        frames.update(range(min(head), max(max(head)+8, last_head)+1))
    samples, images = {}, {}
    for chunk in observations.chunks():
        for j, f in enumerate(chunk['frame_id']):
            if f in frames:
                fields = [chunk['projection'][j, l, :int(profile['effect_top'])-y].copy()
                          for l, y in enumerate(offsets)]
                images[int(f)] = float(chunk['timestamp_ms'][j]), fields, chunk['edge'][j].copy()
        for j, (f, lane, seed) in enumerate(chunk['candidate_index']):
            for kind in (1, 2):
                key = (f, lane, seed, kind)
                if key in wanted:
                    samples[key] = (int(chunk['flags'][j, kind]), float(chunk['scores'][j, kind]),
                                    int(chunk['positions'][j, kind, 1])-offsets[lane])
    rejected = set()
    for cid, note in targets.items():
        proofs = []
        others, last_head = groups[cid]
        for rid, keys in others.items():
            if not keys.keys() <= samples.keys() or any(samples[k][1] >= motion.get("min_similarity", MotionConfig.min_similarity) for k in keys):
                break
            usable = [k for k in keys if not samples[k][0] & 3]
            if len(usable) != 1 or keys[usable[0]]:
                break
            key = usable[0]
            proof = _contradiction(note['evidence']['hold_shape'], (key, samples[key][2]), images,
                                   shapes, algorithm, motion, error, last_head)
            if proof is None:
                break
            proofs.append(dict(proof, candidate=rivals[rid], score=samples[key][1], roi_top=offsets[key[1]]))
        else:
            note['evidence']['rejected_hold_candidates'] = proofs
            note.update(issues=[], status='draft')
            rejected.update(others)
    alternatives[:] = [a for a in alternatives if a['id'] not in rejected]


def hold_request(candidate, event, endpoints):
    if (candidate['type'] != 'longnote' or not candidate['selected'] or event['status'] != 'ambiguous'
            or not candidate['start'] or not candidate['end']):
        return None
    edges = {}
    for kind, side in ((1, 'start'), (2, 'end')):
        endpoint = endpoints[candidate[side]]
        for oid in set(endpoint['observation_ids']) - set(endpoint['search_boundary_observation_ids']):
            frame, lane, seed = (int(v[1:]) for v in oid.split(':'))
            edges[frame, lane, seed, kind] = side
    if len(set(edges.values())) != 2:
        return None
    single = (event['candidate_ids'] == [candidate['id']] and 'motion_alternatives' in event['review_causes']
              and not set(event['review_causes']) - {'motion_alternatives', 'search_window_boundary'})
    if single:
        for oid in endpoints[candidate['start']]['search_boundary_observation_ids']:
            frame, lane, seed = (int(v[1:]) for v in oid.split(':'))
            edges[frame, lane, seed, 1] = 'limited_head'
    return edges, single


def _crossing(samples, center):
    crossings = []
    for _, group in groupby(enumerate(sorted(samples)), key=lambda pair: pair[1]-pair[0]):
        frames = [f for _, f in group]
        if len(frames) < 8 or any(len(samples[f]) != 1 for f in frames):
            continue
        ys = [next(iter(samples[f])) for f in frames]
        if any(a >= b for a, b in zip(ys, ys[1:])):
            continue
        for i, (a, b) in enumerate(zip(ys, ys[1:])):
            if a < center <= b:
                crossings.append((frames[i], frames[i+1], frames))
    return crossings[0] if len(crossings) == 1 else None


def joined_body(head, tail, spans, center, speed, slack):
    """Adjacent bright components must overlap at every allowed translation."""
    first, last = _crossing(head, center), _crossing(tail, center)
    if not first or not last or first[1] > last[0]:
        return None
    start, stop = first[1], last[0]
    previous = None
    for frame in range(start, stop + 1):
        if frame not in spans:
            return None
        low, high, time = spans[frame]
        if frame == start and high != next(iter(head[frame])):
            return None
        if frame == stop and low != next(iter(tail[frame])):
            return None
        if previous:
            a, b, t = previous
            if time <= t or low > b or a + speed * (time-t) + slack > high:
                return None
        previous = spans[frame]
    return {'head_frames': first[2], 'tail_frames': last[2], 'body_frames': [start, stop],
            'screen_row': center}


def _joined_sweeps(head, limited, tail, spans, times, speed, slack):
    """Check an isolated search limit with the actual end of the bright body.

    Never synthesize a missing edge. A search-limited match can only identify
    an exposed boundary between two unrestricted observations of that head.
    """
    if len(head) < 8 or any(len(ys) != 1 for ys in head.values()):
        return None
    gaps = sorted(set(range(min(head), max(head)+1)) - head.keys())
    if not gaps or any(f-1 not in head or f+1 not in head or len(limited.get(f, ())) != 1 for f in gaps):
        return None
    full = head | {f: limited[f] for f in gaps}
    for f in range(min(full), max(full)):
        delta = next(iter(full[f+1])) - next(iter(full[f]))
        elapsed = times[f+1] - times[f]
        if elapsed <= 0 or not 0 < delta <= speed*elapsed + slack:
            return None
    proofs = []
    common = {}
    for y, rows in spans.items():
        proof = joined_body(full, tail, rows, y, speed, slack)
        if not proof or proofs and proof['tail_frames'] != proofs[0]['tail_frames']:
            return None
        first, last = proof['body_frames']
        for f in range(first, last+1):
            if common.setdefault(f, rows[f]) != rows[f]:
                return None
        proofs.append(proof)
    if len(proofs) != 3 or max(p['body_frames'][0] for p in proofs) > min(p['body_frames'][1] for p in proofs):
        return None
    return dict(proofs[1], limited_head_frames=gaps,
                sweeps=[{'screen_row': p['screen_row'], 'body_frames': p['body_frames']} for p in proofs])


def timed_hold(note):
    start, end = note['evidence']['start'], note['evidence']['end']
    return (note['start_beat'] is not None and note['end_beat'] is not None
            and len(start.get('candidate_ticks', ())) == 1 and end.get('beat_range')
            and read_ratio(end['beat_range']['lower']) > read_ratio(note['start_beat']))


def confirm_holds(notes, requests, observations, shapes, error, motion):
    targets = {n['id']: n for n in notes if 'pixel_ambiguous' in n['issues'] and n['id'] in requests}
    if not targets:
        return
    profile = observations.manifest['metadata']['profile']
    threshold = observations.manifest['key']['parameters']['algorithm']['brightness_threshold']
    wanted, spans, edges = defaultdict(list), defaultdict(dict), defaultdict(lambda: defaultdict(set))
    windows, times = defaultdict(set), {}
    heights = {}
    for cid, note in targets.items():
        lane = note['lane']
        top = profile['lanes'][lane]['roi'][1]
        extent = int(profile['effect_top']) - top
        heights[lane] = (top + extent//3, top + extent//2, top + 2*extent//3)
        keys, _ = requests[cid]
        for key, side in keys.items():
            wanted[key].append((cid, side))
        frames = [k[0] for k in keys]
        for frame in range(min(frames), max(frames) + 1):
            windows[frame].add(note['lane'])
    for chunk in observations.chunks():
        fields = {}
        for j, frame in enumerate(chunk['frame_id']):
            for lane in windows.get(frame, ()):
                top = profile['lanes'][lane]['roi'][1]
                times[int(frame)] = float(chunk['timestamp_ms'][j])
                field = chunk['projection'][j, lane, :int(profile['effect_top'])-top]
                bands = [(int(a)+top, int(b)-1+top) for a,b in runs(field >= threshold)]
                fields[frame, lane] = field, bands
                for a, b in bands:
                    for y in heights[lane]:
                        if a <= y <= b:
                            spans[lane, y][int(frame)] = a, b, times[int(frame)]
        if not fields:
            continue
        for j, (frame, lane, seed) in enumerate(chunk['candidate_index']):
            if (frame, lane) not in fields:
                continue
            field, bands = fields[frame, lane]
            top = profile['lanes'][lane]['roi'][1]
            for kind, name in ((1, 'head'), (2, 'tail')):
                items = wanted.get((frame, lane, seed, kind))
                if not items or chunk['flags'][j, kind] & 3 or chunk['scores'][j, kind] < motion.get("min_similarity", MotionConfig.min_similarity):
                    continue
                height = shapes[lane][name][0]
                y = int(chunk['positions'][j, kind, 1]) + (height-1 if kind == 1 else 0)
                for a, b in bands:
                    edge = b if kind == 1 else a
                    if b-a < height or abs(edge-y) > error:
                        continue
                    pos = edge-top
                    if pos < 4 or pos + 4 >= len(field):
                        continue
                    inside, outside = ((field[pos-3:pos], field[pos+1:pos+4]) if kind == 1 else
                                       (field[pos+1:pos+4], field[pos-3:pos]))
                    if np.min(inside) >= max(128, threshold) and np.max(outside) < threshold:
                        for cid, side in items:
                            edges[cid, side][int(frame)].add(edge)
    for cid, note in targets.items():
        lane = note['lane']
        center = heights[lane][1]
        speed, slack = motion['max_speed_px_per_ms'], motion['displacement_slack_px']
        head, tail = edges[cid, 'start'], edges[cid, 'end']
        proof = joined_body(head, tail, spans[lane, center], center, speed, slack)
        if not proof and requests[cid][1] and edges[cid, 'limited_head']:
            proof = _joined_sweeps(head, edges[cid, 'limited_head'], tail,
                                   {y: spans[lane, y] for y in heights[lane]}, times, speed, slack)
        if not proof:
            continue
        note['evidence']['hold_shape'] = proof
        if not requests[cid][1]:
            proof['head_bottom_rows'] = [next(iter(head[f])) - profile['lanes'][lane]['roi'][1]
                                         for f in proof['head_frames']]
            continue
        if not timed_hold(note):
            continue
        note['issues'].remove('pixel_ambiguous')
        if not note['issues']:
            note['status'] = 'draft'
