"""Check moving tap edges against numbered lines through overlapping tracks."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import groupby

from .contracts import ratio
from .difference_constraints import ConstraintConflict, DifferenceGraph
from .endpoint_ranges import closed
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
                graph.bound(str(f), key, -y-error, -y+error, 'tap bottom')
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
