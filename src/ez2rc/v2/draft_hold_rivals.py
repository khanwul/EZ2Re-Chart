"""Check whether an alternative end actually travels with a visible hold."""
import numpy as np

from .draft_hold_shape import timed_hold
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
            if not keys.keys() <= samples.keys() or any(samples[k][1] >= .7 for k in keys):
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
