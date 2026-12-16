"""Check an isolated tap against numbered lines through co-visible tap edges."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import groupby

from .barline_grid import unbranched_rows, independent_assignments
from .config import MotionConfig
from .contracts import closed, exact_ms, ratio, read_ratio
from .difference_constraints import ConstraintConflict, DifferenceGraph
from .draft_shape import isolated_bar
from .rhythm import DRAFT_GRID, grid_candidate_ticks
from .spatial_constraints import ConstantSpacingMap


def _cover_links(routes, alternatives):
    """Keep every shortest link, with at most one extra path per merge edge."""
    pending = deque(routes)
    while pending:
        path, marker, frames = pending.popleft()
        yield path, marker, frames
        for index, key in enumerate(path):
            # Each prefix was reached at the same depth. One continuation
            # suffices to include all its measurements in the joint graph.
            for prefix in alternatives.pop(key, ()):
                pending.append((prefix + path[index:], marker, frames))


def _routes(target, tracks, visible, markers, earlier):
    """Find the shortest paths extending the observed sweep in one direction."""
    frontier = {target: [target]}
    reached = {target}
    alternatives = defaultdict(list)
    while frontier:
        routes, following = [], {}
        for key, path in frontier.items():
            rows = tracks[key]
            seen = defaultdict(list)
            for f in rows:
                for mark in markers.get(f, ()):
                    seen[mark].append(f)
            for mark, frames in sorted(seen.items()):
                for _, group in groupby(enumerate(frames), key=lambda p: p[1]-p[0]):
                    run = [f for _, f in group]
                    if len(path) > 1 and len(run) >= 8:
                        routes.append((path, mark, run))
            # Tracks are continuous, so an extending track overlaps at least
            # eight frames iff it is visible at both ends of this window.
            a, b = (min(rows), min(rows)+7) if earlier else (max(rows)-7, max(rows))
            for other in sorted((visible[a] & visible[b]) - reached):
                if (earlier and min(tracks[other]) < a) or (not earlier and max(tracks[other]) > b):
                    if other in following:
                        alternatives[other].append(path)
                    else:
                        following[other] = path + [other]
        if routes:
            return list(_cover_links(routes, alternatives))
        reached.update(following)
        frontier = following
    return []


def _positions(model, node):
    bounds = model.project(node)
    if bounds is None:
        return []
    ticks = grid_candidate_ticks(closed(*bounds), DRAFT_GRID)
    values = (Fraction(t, DRAFT_GRID.ticks_per_beat) for t in ticks)
    return [v for v in values if model.scales_for_beat(node, v)]


def _unique_start(graph, anchors, target, nodes, scale):
    model = ConstantSpacingMap(graph, anchors, [target], scale_bounds=scale)
    choices = _positions(model, target)
    if len(choices) == 1:
        beat, = choices
        return beat, model.scales_for_beat(target, beat), {target: beat}
    # Recompute all neighbor domains for each possible target beat.
    # A uniquely forced tick can narrow further domains at the same scale.
    fits = []
    for beat in choices:
        labels = {target: beat}
        while True:
            remaining = [key for key in nodes if key not in labels]
            trial = ConstantSpacingMap(graph, anchors | labels, remaining, scale_bounds=scale)
            if trial.status != 'conditional':
                break
            if not remaining:
                fits.append((beat, trial.scale, labels))
                break
            domains = {key: _positions(trial, key) for key in remaining}
            if not all(domains.values()):
                break
            forced = {key: v[0] for key, v in domains.items() if len(v) == 1}
            if not forced:
                # This target has not been ruled out. Do not guess a branch.
                return None
            labels.update(forced)
    return fits[0] if len(fits) == 1 else None


def chain_position(target, tracks, visible, lanes, shapes, markers, labels, scale, error):
    """Use only line labels, measured tracks and the admissible start grid."""
    routes = _routes(target, tracks, visible, markers, True) + _routes(target, tracks, visible, markers, False)
    if not routes:
        return None
    nodes = sorted({key for path, _, _ in routes for key in path})
    proof, support, uses = [], set(), Counter()
    for path, mark, run in routes:
        spans = [sorted(tracks[a].keys() & tracks[b].keys()) for a, b in zip(path, path[1:])] + [run]
        proof.append({'tap_ids': path, 'marker_id': mark, 'frame_ranges': [[fs[0], fs[-1]] for fs in spans]})
        support.update((f, mark) for f in run)
        uses.update({f for fs in spans for f in fs})
    graph = DifferenceGraph()
    anchors, additional = {}, {}
    occupied = defaultdict(list)
    try:
        for key in nodes:
            lane = lanes[key]
            height = shapes[lane]['tap'][0]
            for f, y in tracks[key].items():
                if any(abs(other-y) < height for other in occupied[f, lane]):
                    return None
                occupied[f, lane].append(y)
            bind_tap(graph, key, tracks[key], error)
        for f in sorted({f for f, _ in occupied}):
            for mark, (low, high) in markers.get(f, {}).items():
                if (f, mark) in support:
                    graph.bound(str(f), mark, -high, -low, 'numbered line')
                    anchors[mark] = labels[mark]
                else:
                    additional[f, mark] = low, high
        fit = _unique_start(graph, anchors, target, nodes, scale)
        if not fit:
            return None
        beat, interval, pinned = fit
        # Short sightings can contradict a path, but cannot resolve a tie.
        if additional:
            for (f, mark), (low, high) in additional.items():
                graph.bound(str(f), mark, -high, -low, 'additional line observation')
                anchors[mark] = labels[mark]
            check = ConstantSpacingMap(graph, anchors | pinned, (), scale_bounds=interval)
            if check.status != 'conditional':
                return None
            interval = check.scale
    except ConstraintConflict:
        return None
    return beat, {'paths': proof, 'shared_frames': sorted(f for f, n in uses.items() if n > 1),
                  'grid_check': len(pinned) > 1, 'scale_px_per_beat': list(map(ratio, interval))}


def _segments(rows):
    """Keep a bridge on the same continuously observed, moving tap."""
    segment = {}
    for frame, ys in sorted(rows.items()):
        if len(ys) != 1:
            if segment:
                yield segment
            segment = {}
            continue
        y, = ys
        if segment and (frame-1 not in segment or y <= segment[frame-1]):
            yield segment
            segment = {}
        segment[frame] = y
    if segment:
        yield segment


def _longest(frames):
    return max(([f for _, f in group] for _, group in
                groupby(enumerate(sorted(frames)), key=lambda item: item[1]-item[0])), key=len, default=[])


def bind_tap(graph, name, rows, error):
    for frame, y in rows.items():
        graph.bound(str(frame), name, -y-error, -y+error, 'tap bottom')


def neighbor_position(target, neighbors, markers, labels, scale, error):
    """Test one target without assigning a musical position to any neighbor."""
    graph = DifferenceGraph()
    anchors = {}
    bridges = []

    try:
        bind_tap(graph, 'target', target, error)
        frames = set(target)
        for cid, segments in neighbors.items():
            for segment in segments:
                shared = target.keys() & segment.keys()
                if not shared:
                    continue
                by_marker = defaultdict(list)
                for f in segment:
                    for marker in markers.get(f, {}):
                        by_marker[marker].append(f)
                bind_tap(graph, f'neighbor:{cid}:{min(segment)}', segment, error)
                frames.update(segment)
                common = _longest(shared)
                for marker, seen in by_marker.items():
                    support = _longest(seen)
                    if len(common) >= 8 and len(support) >= 8:
                        bridges.append({'neighbor_id': cid, 'marker_id': marker,
                                        'shared_frames': common, 'numbered_frames': support})
        if not bridges:
            return None
        for f in frames:
            for marker, (low, high) in markers.get(f, {}).items():
                node = 'marker:' + marker
                graph.bound(str(f), node, -high, -low, 'numbered line')
                anchors[node] = labels[marker]
        model = ConstantSpacingMap(graph, anchors, ['target'], scale_bounds=scale)
    except ConstraintConflict:
        return None
    bounds = model.project('target')
    feasible = _positions(model, 'target')
    if len(feasible) == 1:
        beat, = feasible
        return beat, {'bridges': bridges, 'beat_range': list(map(ratio, bounds)),
                      'scale_px_per_beat': list(map(ratio, model.scales_for_beat('target', beat)))}
    return None


def confirm_neighbors(notes, targets, neighbors, observations, shapes, barlines, scale, error, min_similarity=MotionConfig.min_similarity):
    remaining = {n['id']: n for n in notes if n['issues'] == ['pixel_ambiguous']
                 and n['type'] == 'tap' and n['start_beat'] is not None}
    wanted = neighbors | targets
    targets = {k: cid for k, cid in targets.items() if cid in remaining}
    if not targets or not scale or len(barlines['hypotheses']) != 1:
        return
    target_frames = {f for f, _, _ in targets}
    near = {cid for (f, _, _), cid in neighbors.items() if f in target_frames}
    frames = {f for f, _, _ in wanted}
    profile = observations.manifest['metadata']['profile']
    threshold = observations.manifest['key']['parameters']['algorithm']['brightness_threshold']
    points = defaultdict(lambda: defaultdict(set))
    for chunk in observations.chunks():
        local = {int(f): j for j, f in enumerate(chunk['frame_id']) if f in frames}
        if not local:
            continue
        for j, (f, lane, seed) in enumerate(chunk['candidate_index']):
            cid = wanted.get((f, lane, seed))
            if cid is None or chunk['flags'][j, 0] & 3 or chunk['scores'][j, 0] < min_similarity:
                continue
            height = shapes[lane]['tap'][0]
            y = int(chunk['positions'][j, 0, 1])
            if isolated_bar(chunk['projection'][local[f], lane], y-profile['lanes'][lane]['roi'][1], height, threshold):
                points[cid][int(f)].add(y+height-1)
    markers = defaultdict(dict)
    labels = {a['marker_id']: read_ratio(a['beat']) for a in independent_assignments(barlines['hypotheses'][0])}
    for track in barlines['tracks']:
        if track['id'] in labels:
            for row in unbranched_rows(track):
                if row['frame_id'] in frames:
                    markers[row['frame_id']][track['id']] = tuple(map(float, row['visible_range_px']))
    lanes = {cid: lane for (_, lane, _), cid in wanted.items()}
    segments = {cid: list(_segments(rows)) for cid, rows in points.items()}
    # The same single-candidate shape can be useful even when its motion
    # interpretation is pending. Its assigned start is never an anchor.
    tracks = {cid: runs[0] for cid, runs in segments.items()
              if len(runs) == 1 and len(runs[0]) == len(points[cid]) >= 8}
    visible = defaultdict(set)
    for cid, rows in tracks.items():
        for frame in rows:
            visible[frame].add(cid)
    nearby = {cid: segments[cid] for cid in sorted(near) if cid in segments}
    scale, error = tuple(map(read_ratio, scale)), exact_ms(error)
    for cid in sorted(set(targets.values())):
        note = remaining[cid]
        if read_ratio(note['evidence']['start']['offset_px']) != shapes[note['lane']]['tap'][0]-1:
            continue
        if cid not in tracks:
            continue
        target = tracks[cid]
        # Two IDs on the same lane must denote distinct visible bars. A
        # second template response on the target cannot corroborate it.
        lane = note['lane']
        height = shapes[lane]['tap'][0]
        other_tracks = {other: [s for s in runs if lanes[other] != lane or
                                all(abs(s[f]-target[f]) >= height for f in s.keys() & target.keys())]
                        for other, runs in nearby.items() if other != cid}
        result = neighbor_position(target, other_tracks, markers, labels, scale, error)
        if result is None:
            result = chain_position(cid, tracks, visible, lanes, shapes, markers, labels, scale, error)
        if result and result[0] == read_ratio(note['start_beat']):
            note['evidence']['tap_paths' if 'paths' in result[1] else 'neighbor_tap'] = result[1]
            note.update(status='draft', issues=[])
