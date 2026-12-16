"""Shared frame/landmark geometry reconstructed from stored observations."""
from collections import Counter

from .contracts import exact_ms
from .observation import KINDS, template_shapes
from .difference_constraints import DifferenceGraph
from .motion import STATUS, timeline
from .spatial_constraints import ConstantSpacingMap

VERSION = 'observed-spatial-constraints-6'
LOCALIZATION_SCOPE = 'selected_endpoint_kind'


def search_censored(seed, y, roi, height, radius):
    """A maximum on the finite search edge has no two-sided location bound.

    This is distinct from viewport clipping: a completely visible patch can
    still have its actual maximum outside the searched rows.
    """
    available = roi[3] - roi[1] - height
    lower = max(0, min(seed - radius, available))
    upper = min(available, seed + radius)
    return y <= roi[1] + lower or y >= roi[1] + upper


class _Union:
    def __init__(self):
        self.parents = {}

    def find(self, value):
        self.parents.setdefault(value, value)
        root = value
        while self.parents[root] != root:
            root = self.parents[root]
        while self.parents[value] != value:
            value, self.parents[value] = self.parents[value], root
        return root

    def join(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parents[max(left, right)] = min(left, right)


def _raw(frame, lane, kind, seed):
    return f'f{frame}:l{lane}:k{kind}:y{seed}'


def observed_geometry(observations, movement, endpoints, anchors, anchor_observations, error_px):
    """Condition on retained links and selected physical endpoint hypotheses.

    A raw template response receives a location bound only under a selected
    endpoint hypothesis of the same kind. Correlation alone does not identify
    the physical feature to which a template's position error applies. Other
    responses remain in the observations and decode alternatives.

    Shared frames and object identities are variables, not independent error
    terms. No forecast displacement is inserted across a missing link. The
    selected identities and the declared error bound remain assumptions;
    restricting their scope does not verify either one.
    """
    error = exact_ms(error_px)
    if error < 0:
        raise ValueError('localization bound must be nonnegative')
    clock = timeline(movement)
    states = dict(zip(map(int, clock['frame_id']), map(int, clock['status'])))
    parents = dict(zip(map(int, clock['frame_id']), map(int, clock['reference_frame'])))
    scroll = {int(f): exact_ms(float(q)) for f, q in zip(clock['frame_id'], clock['scroll_px'])}
    profile = observations.manifest['metadata']['profile']
    parameters = observations.manifest['key']['parameters']
    shapes = template_shapes(parameters)
    if shapes is None:
        raise ValueError('observed geometry requires stored template shapes to bound search localization')
    radius = parameters['algorithm']['search_radius_px']
    judge = exact_ms(profile['judge_y'])
    threshold = movement.manifest['key']['parameters']['min_similarity']
    union, linked_pairs = _Union(), 0
    for chunk in movement.chunks():
        for row in chunk['links']:
            frame, parent, lane, kind, previous_seed, seed = map(int, row[:6])
            if states[frame] == STATUS['observed'] and parents[frame] == parent:
                union.join(_raw(parent,lane,kind,previous_seed), _raw(frame,lane,kind,seed))
                linked_pairs += 1
    members = {}
    for eid, endpoint in endpoints.items():
        kind = KINDS.index(endpoint['kind'])
        values = []
        for identity in endpoint['observation_ids']:
            frame, lane, seed = [int(v[1:]) for v in identity.split(':')]
            key = _raw(frame,lane,kind,seed)
            union.find(key); values.append(key)
        members[eid] = values
    needed, positions, excluded = set(union.parents), {}, Counter()
    selected_raw = {key for values in members.values() for key in values}
    for chunk in observations.chunks():
        for index, (frame,lane,seed) in enumerate(chunk['candidate_index']):
            for kind in range(len(KINDS)):
                key = _raw(int(frame),int(lane),kind,int(seed))
                if key not in needed:
                    continue
                if key not in selected_raw:
                    excluded['outside_selected_endpoint_kind'] += 1
                    continue
                flag, score = int(chunk['flags'][index,kind]), float(chunk['scores'][index,kind])
                if flag & 3 or score < threshold:
                    excluded['clipped_effect_or_low_score'] += 1
                    continue
                y = exact_ms(float(chunk['positions'][index,kind,1]))
                if search_censored(int(seed), y, profile['lanes'][int(lane)]['roi'],
                                   shapes[int(lane)][KINDS[kind]][0], radius):
                    excluded['finite_search_boundary'] += 1
                    continue
                positions[key] = int(frame), y
    endpoint_roots = {}
    for eid, values in members.items():
        usable = [v for v in values if v in positions]
        if not usable:
            continue
        for value in usable[1:]:
            union.join(usable[0], value)
        endpoint_roots[eid] = usable[0]
    graph, nominal = DifferenceGraph(), {}
    for key, (frame,y) in positions.items():
        at, point = 'frame:'+str(frame), 'landmark:'+union.find(key)
        graph.bound(at, point, judge - y - error, judge - y + error, key)
        nominal[at] = scroll[frame]
        nominal.setdefault(point,scroll[frame]+judge-y)
    for i, frame in enumerate(clock['frame_id']):
        if int(clock['status'][i]) == STATUS['repeated'] and clock['repeat_confirmed'][i]:
            graph.bound('frame:'+str(int(clock['repeat_group'][i])), 'frame:'+str(int(frame)),
                        0, 0, 'confirmed-repeat:'+str(int(frame)))
    numbered = {}
    for identity, beat in anchors.items():
        node = 'anchor:'+identity
        numbered[node] = beat
        for i, row in enumerate(anchor_observations[identity]):
            frame, y = row['frame_id'], exact_ms(row['y_px'])
            if frame not in scroll:
                raise ValueError('spatial anchor refers to an unobserved frame')
            graph.bound('frame:'+str(frame),node,judge-y-error,judge-y+error,
                        f'anchor:{identity}:observation:{i}')
            nominal.setdefault(node,scroll[frame]+judge-y)
    destinations = {eid:'landmark:'+union.find(value) for eid,value in endpoint_roots.items()}
    graph.prepare(nominal)
    model = ConstantSpacingMap(graph,numbered,set(destinations.values()))
    diagnostics = {'version': VERSION, 'observation_cache_id': observations.id, 'motion_cache_id': movement.id,
                   'status': model.status,
                   'nodes': len(graph.edges), 'edges': sum(map(len,graph.edges.values())),
                   'raw_observations': len(positions), 'linked_pairs': linked_pairs,
                   'localization_scope': LOCALIZATION_SCOPE,
                   'excluded_observations': dict(excluded),
                   'unbound_endpoint_ids': sorted(set(endpoints)-destinations.keys()),
                   'assumptions': ['retained_landmark_associations', 'selected_endpoint_identity',
                                   'declared_raw_localization_bound', 'numbered_barline_identity',
                                   'constant_positive_spatial_scale'],
                   'verified': False}
    return model, destinations, diagnostics
