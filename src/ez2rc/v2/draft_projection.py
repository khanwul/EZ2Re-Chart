"""Project screen measurements into editable note starts and observed hold ends."""
from collections import defaultdict
from fractions import Fraction

from .barline_grid import numbered_rows
from .contracts import closed, exact_ms, ratio, read_ratio
from .decode import KINDS, lanes
from .draft_color_taps import confirm_color_taps
from .draft_hold_shape import confirm_holds, hold_request, reject_interior_rivals, rival_requests
from .draft_neighbor_taps import confirm_neighbors
from .draft_phase import recover_positions
from .draft_shape import confirm_taps, tap_requests
from .motion import STATUS, timeline
from .observation import template_shapes
from .observed_geometry import observed_geometry
from .draft_tap_anchors import extend_draft_tap_anchors
from .draft_start_grid import refine_draft_starts
from .rhythm import DRAFT_GRID, grid_candidate_ticks
from .window import HOLD_REASON

VERSION = 'screen-coordinate-draft-21'


def apply_start_grid(note):
    """Retain the optical estimate and adopt a start only when one grid tick fits."""
    point = note['evidence']['start']
    if not point or point['beat_range'] is None:
        return
    ticks = sorted(grid_candidate_ticks(point['beat_range'], DRAFT_GRID))
    if 'shared_candidate_ticks' in point:
        ticks = [tick for tick in ticks if tick in point['shared_candidate_ticks']]
    resolution = DRAFT_GRID.ticks_per_beat
    if note['end_beat'] is not None:
        end_tick = read_ratio(note['end_beat']) * resolution
        ticks = [tick for tick in ticks if tick < end_tick]
    point['candidate_ticks'] = ticks
    if len(ticks) == 1:
        note['start_beat'] = ratio(Fraction(ticks[0], resolution))
    else:
        note['start_beat'] = None
        note['status'] = 'unresolved'
        note['issues'].append('start_grid_ambiguous' if ticks else 'start_grid_no_candidate')


def draft_timing_issues(draft):
    projection = draft['projection']
    issues = []
    if 'barline_beat_spacing_ambiguous' in projection['origin_issues']:
        issues.append('The recording does not establish unique beat positions for the measure lines.')
    elif projection['origin_issues']:
        issues.append('The first barline or measure numbering could not be established.')
    if (projection.get('shared_start_grid') or {}).get('status') == 'conflict':
        issues.append('The start grid conflicts with the shared screen coordinates.')
    if projection['geometry_issues']:
        issues.append('Template geometry is unavailable for placing notes.')
    for left, right in projection.get('uncertain_measure_spans', []):
        issues.append(f'Check for missing measure lines between beats {read_ratio(left)} and {read_ratio(right)}.')
    if projection.get('unplaced_marker_ids'):
        issues.append(f"Measure lines without a unique beat position: {len(projection['unplaced_marker_ids'])}.")
    notes = draft['notes']
    if not notes:
        issues.append('No notes were detected in the requested interval.')
    missing = sum(n['start_beat'] is None or (n['type'] == 'longnote' and n['end_beat'] is None)
                  for n in notes)
    if missing:
        issues.append(f'Notes with missing beat positions: {missing}.')
    return issues


def draft_endpoint_offset(profile, kind, template_height=None):
    """Pixel offset from the matched top row to the draft's timing landmark."""
    overrides = profile.get('draft_offsets_px', {})
    if kind in overrides:
        return overrides[kind]
    calibration = profile['calibration'][kind]
    if calibration['status'] == 'verified':
        return calibration['offset_px']
    if kind in ('tap', 'head') and template_height is not None:
        return template_height - 1
    return 0


def _review_witnesses(witnesses, coordinate_ids):
    """Lead with a usable detection that contributed to the endpoint coordinate."""
    ordered = sorted(witnesses, key=lambda w: (not w['usable'],
                                                w['observation_id'] not in coordinate_ids,
                                                w['frame_id']))
    if not ordered:
        return []
    return [ordered[i] for i in sorted({0, len(ordered) // 2, len(ordered) - 1})]


def _project_starts(observations, movement, lines, endpoints, candidates, data, shapes, error):
    anchors = {key: beat for key, (beat, _) in lines.items()}
    rows = {key: samples for key, (_, samples) in lines.items()}
    model, nodes, geometry = observed_geometry(observations, movement, endpoints, anchors, rows, error)
    if model.status == 'conditional':
        model, geometry['draft_tap_anchors'] = extend_draft_tap_anchors(
            model, nodes, endpoints, observations, shapes,
            movement.manifest['key']['parameters']['min_similarity'], exact_ms(error))
    geometry.update(status=model.status, scale_bounds_px_per_beat=list(map(ratio, model.scale)) if model.scale else None)
    points = []
    for candidate in candidates:
        if not candidate['selected']:
            continue
        for side in ('start', 'end'):
            eid = candidate[side]
            if eid is None:
                continue
            result = candidate[side + '_projection'] = {}
            if endpoints[eid]['q_px'] is None:
                result['reasons'] = ['missing_or_unlocalized_endpoint']
                continue
            node = nodes.get(eid)
            offset = read_ratio(data[eid]['offset_px'])
            domain = model.project(node, (offset, offset))
            if domain:
                labels = [r[1] for r in model.constraints[node]]
                inside = min(labels) <= domain[0] <= domain[1] <= max(labels)
                result.update(beat_range=closed(*domain),
                              reasons=[] if inside else ['constant_spatial_scale_extension'])
            else:
                result['reasons'] = ['constant_spatial_scale_conflict' if model.status == 'conflict' else
                                     'constant_spatial_scale_unavailable' if model.status != 'conditional' else
                                     'no_observed_path_to_numbered_barline']
            points.append(dict(id=eid, candidate_id=candidate['id'], node=node, side=side,
                               pixel_status=candidate['pixel_status'], offset=offset, result=result))
    if model.status == 'conditional':
        geometry['draft_start_grid'] = refine_draft_starts(model, points)
    return geometry


def project_draft(observations, movement, decoded, barlines, *, analysis_scope=None):
    if (movement.manifest['key']['parents'] != [observations.id]
            or decoded.manifest['key']['parents'][:2] != [observations.id, movement.id]
            or barlines['observation_cache_id'] != observations.id
            or barlines['motion_cache_id'] != movement.id):
        raise ValueError('draft projection parent mismatch')
    scoped = {r['event_id']: r for r in analysis_scope['events']} if analysis_scope is not None else {}
    if analysis_scope is not None and any(analysis_scope[k] != cache.id for k, cache in (
            ('observation_cache_id', observations), ('motion_cache_id', movement), ('decode_cache_id', decoded))):
        raise ValueError('draft analysis scope parent mismatch')
    profile = observations.manifest['metadata']['profile']
    shapes = template_shapes(observations.manifest['key']['parameters'])
    clock = timeline(movement)
    times = dict(zip(map(int, clock['frame_id']), map(float, clock['timestamp_ms'])))
    # This is a declared draft assumption, not a verified localization bound.
    error = profile.get('draft_localization_error_px', 1)
    selected_endpoints = {}
    requests, candidates, endpoint_data = defaultdict(list), [], {}
    coordinate_ids = {}
    shape_requests, hold_requests, neighbor_requests = {}, {}, {}
    rivals = {}
    for lane in lanes(decoded):
        eps = {e['id']: e for e in lane['endpoints']}
        rivals.update(rival_requests(lane, eps))
        events = {cid: e for e in lane['events'] for cid in e['candidate_ids']}
        for candidate in lane['candidates']:
            if not candidate['competitive']:
                continue
            event = events[candidate['id']]
            hold = hold_request(candidate, event, eps)
            if hold:
                hold_requests[candidate['id']] = hold
            if candidate['start']:
                if (candidate['selected'] and candidate['type'] == 'tap' and event['status'] == 'resolved'
                        and event['candidate_ids'] == [candidate['id']]):
                    endpoint = eps[candidate['start']]
                    for oid in set(endpoint['observation_ids']) - set(endpoint['search_boundary_observation_ids']):
                        neighbor_requests[tuple(int(v[1:]) for v in oid.split(':'))] = candidate['id']
                for oid in tap_requests(candidate, event, eps[candidate['start']]):
                    shape_requests[tuple(int(v[1:]) for v in oid.split(':'))] = candidate['id']
            candidates.append({**candidate, 'lane': lane['lane'], 'event_id': event['id'],
                               'pixel_status': event['status'], 'pixel_reason': event['reason']})
            for eid in (candidate['start'], candidate['end']):
                if eid is None:
                    continue
                endpoint = eps[eid]
                kind = endpoint['kind']
                height = shapes[lane['lane']][kind][0] if shapes is not None else None
                offset = draft_endpoint_offset(profile, kind, height)
                if candidate['selected']:
                    selected_endpoints[eid] = endpoint
                if eid not in endpoint_data:
                    coordinate_ids[eid] = {r['observation_id'] for r in endpoint.get('coordinate_observations', ())
                                           if endpoint['q_px'] is not None}
                    endpoint_data[eid] = {'offset_px': ratio(exact_ms(offset)), 'witnesses': []}
                    for oid in endpoint['observation_ids']:
                        frame, lane_id, seed = [int(v[1:]) for v in oid.split(':')]
                        requests[(frame, lane_id, seed, KINDS.index(kind))].append(eid)
    lines = numbered_rows(barlines)
    geometry = (_project_starts(observations, movement, lines, selected_endpoints, candidates, endpoint_data, shapes, error)
                if lines and shapes else {})
    origin_issues = list(barlines['reasons'])
    if not lines:
        origin_issues.append('barline_origin_unavailable_or_ambiguous')
    geometry_issues = ['template_geometry_unavailable'] if shapes is None else []
    for chunk in observations.chunks():
        for i, (frame, lane, seed) in enumerate(chunk['candidate_index']):
            frame, lane, seed = int(frame), int(lane), int(seed)
            for kind in range(len(KINDS)):
                for eid in requests.get((frame, lane, seed, kind), ()):
                    endpoint_data[eid]['witnesses'].append({
                        'frame_id': frame, 'timestamp_ms': times[frame],
                        'y_px': float(chunk['positions'][i, kind, 1]),
                        **({'box_px': [int(chunk['positions'][i, kind, 0]), int(chunk['positions'][i, kind, 1]),
                                       *reversed(shapes[lane][KINDS[kind]])]} if shapes is not None else {}),
                        'observation_id': f'f{frame}:l{lane}:y{seed}',
                        'usable': not bool(int(chunk['flags'][i, kind]) & 3)})
    for eid, data in endpoint_data.items():
        data['witness_count'] = len(data['witnesses'])
        data['witnesses'] = _review_witnesses(data['witnesses'], coordinate_ids[eid])
    notes, alternatives = [], []
    for candidate in candidates:
        scope = scoped[candidate['event_id']] if analysis_scope is not None else None
        if scope is not None and not scope['included']:
            continue
        evidence = {'event_id': candidate['event_id'], 'pixel_status': candidate['pixel_status'],
                    'pixel_reason': candidate['pixel_reason']}
        values, reasons = {}, [*origin_issues, *geometry_issues]
        if scope is not None:
            evidence.update(analysis_scope=scope['scope'], hold_resolution=scope['hold_resolution'])
            if scope['hold_resolution']:
                reasons.append(HOLD_REASON)
        for side in ('start', 'end'):
            raw = endpoint_data.get(candidate[side])
            point = candidate.get(side + '_projection', {})
            domain = point.get('beat_range')
            values[side] = ratio((read_ratio(domain['lower'])+read_ratio(domain['upper']))/2) if domain else None
            evidence[side] = ({**raw, **point, 'beat_range': domain, 'estimate': values[side],
                               'reasons': point.get('reasons', ['no_selected_coordinate_solution'])} if raw else None)
        if candidate['pixel_status'] != 'resolved':
            reasons.append('pixel_' + candidate['pixel_status'])
        if values['start'] is None:
            reasons.append('start_unavailable')
        if candidate['type'] == 'longnote':
            if values['end'] is None:
                reasons.append('end_unavailable')
            elif values['start'] is not None and read_ratio(values['end']) <= read_ratio(values['start']):
                values['end'] = None
                reasons.append('nonpositive_measured_duration')
        row = {'id': candidate['id'], 'lane': candidate['lane'], 'type': candidate['type'],
               'start_beat': values['start'], 'end_beat': values['end'],
               'status': 'unresolved' if reasons else 'draft', 'issues': sorted(set(reasons)),
               'evidence': evidence, 'origin': 'automatic'}
        apply_start_grid(row)
        (notes if candidate['selected'] else alternatives).append(row)
    gaps, current = [], None
    for fid, ms, state in zip(clock['frame_id'], clock['timestamp_ms'], clock['status']):
        if state not in (STATUS['origin'], STATUS['observed'], STATUS['repeated']):
            if current is None:
                current = {'first_frame': int(fid), 'start_ms': float(ms)}
                gaps.append(current)
            current.update(last_frame=int(fid), end_ms=float(ms))
        else:
            current = None
    scale = geometry.get('scale_bounds_px_per_beat')
    placements = None
    start_grid = geometry.get('draft_start_grid') or {}
    if (not origin_issues and not geometry_issues and geometry.get('status') == 'conditional'
            and start_grid.get('status') != 'conflict'):
        motion = movement.manifest['key']['parameters']
        similarity = motion['min_similarity']
        placements = recover_positions(notes, candidates, observations, requests, shapes, barlines, scale, error,
                                       min_similarity=similarity, placement_scale=tuple(map(read_ratio, start_grid.get('scale_px_per_beat', ()))))
        confirm_taps(notes, shape_requests, observations, shapes, barlines, scale, error, similarity)
        confirm_holds(notes, hold_requests, observations, shapes, error, motion)
        reject_interior_rivals(notes, alternatives, rivals, observations, shapes, error,
                               motion)
        confirm_neighbors(notes, shape_requests, neighbor_requests, observations, shapes, barlines, scale, error, similarity)
        placements = confirm_color_taps(notes, placements, shape_requests, neighbor_requests, observations, shapes,
                                        barlines, scale, error, motion)
    return {'algorithm_version': VERSION, 'notes': notes, 'alternatives': alternatives,
            **({'tap_placements': placements} if placements else {}),
            'default_start_reference': 'template_bottom',
            'start_ticks_per_beat': DRAFT_GRID.ticks_per_beat,
            'measure_beats': None,
            **({'barline_beats': barlines['barline_beats'] if lines else [],
                'unplaced_marker_ids': barlines['unplaced_marker_ids'],
                'uncertain_measure_spans': barlines['uncertain_measure_spans']} if 'barline_beats' in barlines else {}),
            'coordinate': 'first_numbered_barline_zero', 'origin_issues': sorted(set(origin_issues)),
            'scale_px_per_beat': scale, 'scale_basis': 'shared_observation_geometry',
            'geometry_status': geometry.get('status', 'unavailable'),
            'draft_tap_anchors': geometry.get('draft_tap_anchors', []),
            'shared_start_grid': geometry.get('draft_start_grid'),
            'geometry_issues': geometry_issues,
            'localization_assumption_px': error, 'unprocessed_motion': gaps, 'tail_beat_extension': [0, 1],
            'limitations': ['All automatic values need video review; missing notes may be undetected.',
                           'Screen landmarks are not verified musical timing.',
                           'Automatic starts require one remaining grid candidate compatible with measured coordinates. '
                           'Hold ends use the midpoint of their own range.',
                           'The localization allowance is a draft assumption, not a certified error bound.']}
