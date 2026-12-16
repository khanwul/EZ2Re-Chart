"""Collect uninterrupted exposed tap bars for independent phase checks."""
from collections import defaultdict

import numpy as np

from .barline_grid import _unbranched_rows, independent_assignments
from .draft_shape import isolated_bar
from .draft_tap_anchors import _tap_profile


def _repair(frame, track, patches, markers, peers, error, similarity):
    """Require an observed cap, a moving peer and an independently numbered line."""
    frames = (frame-1, frame, frame+1)
    if not all(f in patches for f in frames):
        return None
    before, current, after = (patches[f] for f in frames)
    if min(before@current, current@after, before@after) < similarity:
        return None
    lines = []
    for name, rows in markers.items():
        if not all(f in rows for f in frames):
            continue
        lo = max(rows[f][0]-track[f]-error for f in frames)
        hi = min(rows[f][1]-track[f]+error for f in frames)
        if lo > hi:
            return None
        lines.append(name)
    if not lines:
        return None
    for name, rows in peers.items():
        if all(f in rows and len(rows[f]) == 1 for f in frames):
            ys = [next(iter(rows[f])) for f in frames]
            delta = [y-track[f] for f, y in zip(frames, ys)]
            if ys[0] < ys[1] < ys[2] and max(delta)-min(delta) <= 4*error:
                return {'frame_id': frame, 'peer_id': name, 'peer_rows': ys, 'marker_ids': lines,
                        'similarities': [float(before@current), float(current@after)]}
    return None


def _sweep(points, isolated, patches, markers, peers, times, motion, error):
    if len(isolated) < 16 or any(len(rows) != 1 for rows in points.values()):
        return None
    frames = sorted(points)
    if frames[-1]-frames[0]+1 != len(frames):
        return None
    track = {f: next(iter(points[f])) for f in frames}
    for f, g in zip(frames, frames[1:]):
        dt = times[g]-times[f]
        if dt <= 0 or not 0 < track[g]-track[f] <= motion['max_speed_px_per_ms']*dt + motion['displacement_slack_px']:
            return None
    weak = track.keys()-isolated
    if not weak:
        return track, None
    if len(weak) == 1 and frames[0] in isolated and frames[-1] in isolated:
        proof = _repair(next(iter(weak)), track, patches, markers, peers, error, motion['min_similarity'])
        if proof:
            return track, proof
    return None


def read_sweeps(wanted, targets, neighbors, observations, shapes, barlines, motion, error):
    """Keep every strong interior match. A second position invalidates a sweep."""
    requests = neighbors | targets
    frames = {f for (f, _, _), key in requests.items() if key in wanted}
    if not frames:
        return None
    profile = observations.manifest['metadata']['profile']
    threshold = observations.manifest['key']['parameters']['algorithm']['brightness_threshold']
    colors, times = {}, {}
    points, clean = defaultdict(lambda: defaultdict(set)), defaultdict(set)
    patches, lanes = defaultdict(dict), {}
    for chunk in observations.chunks():
        if 'beat_bgr' not in chunk:
            return None
        local = {int(f): j for j, f in enumerate(chunk['frame_id'])}
        colors.update(zip(local, chunk['beat_bgr']))
        times.update(zip(local, map(float, chunk['timestamp_ms'])))
        if frames.isdisjoint(local):
            continue
        for j, (f, lane, seed) in enumerate(chunk['candidate_index']):
            key = requests.get((f, lane, seed))
            if (f not in frames or key is None or chunk['flags'][j, 0] & 3 or chunk['scores'][j, 0] < .7):
                continue
            offset = profile['lanes'][lane]['roi'][1]
            field = chunk['projection'][local[f], lane, :int(profile['effect_top'])-offset]
            y = int(chunk['positions'][j, 0, 1])-offset
            height = shapes[lane]['tap'][0]
            if y < 4 or y+height+4 > len(field):
                continue
            full = isolated_bar(field, y, height, threshold)
            if not full and key not in wanted:
                continue
            f = int(f)
            lanes[key] = int(lane)
            points[key][f].add(offset+y+height-1)
            if full:
                clean[key].add(f)
            if key in wanted and height > 2:
                patch = _tap_profile(field, y, height, threshold)
                if (patch is not None and field[y-2] < threshold and field[y+height+1] < threshold
                        and np.min(field[y+1:y+height-1]) >= max(threshold, 128)):
                    patches[key][f] = patch
    ids = {a['marker_id'] for a in independent_assignments(barlines['hypotheses'][0])}
    markers = {t['id']: {r['frame_id']: r['visible_range_px'] for r in _unbranched_rows(t)}
               for t in barlines['tracks'] if t['id'] in ids}
    fixed = set(neighbors.values())-wanted
    tracks, repairs = {}, {}
    for name in sorted(wanted & points.keys()):
        peers = {k: rows for k, rows in points.items() if k in fixed and lanes[k] != lanes[name]}
        result = _sweep(points[name], clean[name], patches[name], markers, peers, times, motion, error)
        if result:
            tracks[name], repair = result
            if repair:
                repairs[name] = repair
    return tracks, repairs, colors, times
