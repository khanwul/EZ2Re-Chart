"""Pixel interval inference. No video time, BPM, or chart-reference input.

Endpoint sites retain all three interpretations of every observation. Their
coordinate footprints are exclusive resources in an ordered interval DAG.
Skip edges mean noise; forward/backward costs retain *every* near-optimal edge,
without a beam or a duration cutoff. Storage tiles are only ingestion batches.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import asdict
import heapq
import math
from pathlib import Path

import numpy as np

from .config import DecodeConfig, EvidenceConfig
from .motion import STATUS, timeline
from .observation import template_shapes
from .storage import Cache, CacheError, CacheWriter, digest, stage_key

VERSION = "lane-interval-dp-11"
KINDS = ("tap", "head", "tail")


def cache_key(observations, motion, evidence, config):
    return stage_key("decode", VERSION, {"evidence": asdict(evidence), "decode": asdict(config)}, (observations.id, motion.id))


def ordered_dp(size, candidates, margin):
    """Exact shortest paths in a DAG with zero-cost noise edges.

    Candidate [lo, hi] consumes inclusive resource tokens. Adjacent, disjoint
    resources may touch at the same q. Marginals are whole-lane costs, not
    probabilities. Replacement costs use edges crossing the selected edge's
    first cut, so they also include the all-noise alternative.
    """
    outgoing = [[] for _ in range(size)]
    for i, c in enumerate(candidates):
        if not 0 <= c['lo'] <= c['hi'] < size or not np.isfinite(c['cost']):
            raise ValueError("invalid interval edge")
        outgoing[c['lo']].append(i)
    forward = np.zeros(size + 1)
    previous = [None] * (size + 1)
    forward[1:] = np.inf
    for u in range(size):
        if forward[u] <= forward[u + 1]:
            forward[u + 1], previous[u + 1] = forward[u], (u, None)
        for i in outgoing[u]:
            c = candidates[i]; v = c['hi'] + 1
            value = forward[u] + c['cost']
            if value < forward[v]:
                forward[v], previous[v] = value, (u, i)
    backward = np.zeros(size + 1)
    for u in range(size - 1, -1, -1):
        backward[u] = min([backward[u + 1], *[
            candidates[i]['cost'] + backward[candidates[i]['hi'] + 1] for i in outgoing[u]]])
    selected, cursor = set(), size
    while cursor:
        cursor, edge = previous[cursor]
        if edge is not None:
            selected.add(edge)
    best = float(forward[-1])
    heap = []
    for u in range(size):
        for i in outgoing[u]:
            c = candidates[i]
            path_cost = float(forward[u] + c['cost'] + backward[c['hi'] + 1])
            excess_cost = max(0., path_cost - best)
            chosen = i in selected
            competitive = excess_cost <= margin + 1e-10
            c.update(path_cost=path_cost, excess_cost=excess_cost, selected=chosen,
                     competitive=competitive, exclusion_cost=None)
            heapq.heappush(heap, (path_cost, i, c['hi']))
        for i in outgoing[u]:
            if i not in selected:
                continue
            held = []
            while heap and (heap[0][2] < u or heap[0][1] == i):
                entry = heapq.heappop(heap)
                if entry[1] == i:
                    held.append(entry)
            alternative = float(forward[u] + backward[u + 1])
            if heap:
                alternative = min(alternative, heap[0][0])
            candidates[i]['exclusion_cost'] = alternative
            for entry in held:
                heapq.heappush(heap, entry)
    return best


class BodyRunScale:
    """Share a bounded brightness reward across fragments of a continuous run."""
    def __init__(self, runs):
        self.runs = np.asarray(runs, dtype=float).reshape(-1, 2)
        self.lengths = self.runs[:, 1] - self.runs[:, 0]

    def scale(self, start, end, minimum):
        if start >= end:
            return minimum
        first = int(np.searchsorted(self.runs[:, 1], start, side='right'))
        stop = int(np.searchsorted(self.runs[:, 0], end, side='left'))
        return max(minimum, float(self.lengths[first:stop].max()) if first < stop else 0.)


class BodyEvidence:
    """Sparse cells interpreted as piecewise constant, with prefix integrals.

    Positive weight and dark brightness is absence. Occluded/clipped/effect
    contributions and holes are unavailable, with a separate, smaller cost.
    No duration is rewarded without bound: support reward is a fraction.
    Brightness and observation support remain separate: a bright cell with
    little usable weight is neither sustained evidence nor observed darkness.
    """
    def __init__(self, cells, grid, config, clock=None, endpoint_footprints=None):
        self.grid, self.config = grid, config
        self.q = cells['index'].astype(float) * grid
        self.errors = cells['error_px'] if 'error_px' in cells else np.zeros(len(self.q))
        self.frame_min = cells['frame_min'] if 'frame_min' in cells else np.full(len(self.q), -1)
        self.frame_max = cells['frame_max'] if 'frame_max' in cells else np.full(len(self.q), -1)
        self.ambiguous_frames = (clock['frame_id'][clock['status'] == STATUS['ambiguous']]
                                 if clock is not None else np.array([], np.int64))
        w = cells['weight_sum']
        mean = np.divide(cells['score_sum'], w, out=np.zeros_like(w), where=w > 0)
        visible = cells['usable_weight']
        trust = np.divide(visible, w, out=np.zeros_like(w), where=w > 0)
        bright = np.clip((mean - config.body_dark) / (config.body_bright - config.body_dark), 0, 1) * trust
        dark = np.clip((config.body_bright - mean) / (config.body_bright - config.body_dark), 0, 1) * trust
        # Accumulation has already capped repeated frames and duplicate seeds. Use
        # its usable weight on the same support scale as typed endpoints, not
        # raw frame count. Keep the raw bright integral and run boundaries.
        supported = bright * np.minimum(1., visible / config.support_weight)
        self.values = np.column_stack((bright, dark, trust, supported))
        self.prefix = np.vstack((np.zeros(4), np.cumsum(self.values * grid, axis=0)))
        self.endpoint_footprints = union_ranges(endpoint_footprints) if endpoint_footprints is not None else None
        # Integrate only the supported brightness shared with endpoint patches.
        # Darkness, coverage and raw run boundaries retain their original meaning.
        segments = []
        for a, b in self.endpoint_footprints or ():
            first = int(np.searchsorted(self.q, a - grid, side='right'))
            last = int(np.searchsorted(self.q, b, side='left'))
            segments.extend((max(a, q), min(b, q + grid), supported[i])
                            for i in range(first, last) if (q := self.q[i]) + grid > a and q < b)
        self.overlap = np.array(segments, dtype=float).reshape(-1, 3)
        self.overlap_prefix = np.r_[0., np.cumsum((self.overlap[:, 1] - self.overlap[:, 0]) * self.overlap[:, 2])]
        # Contiguous support may pass through unobservable cells, but observed
        # darkness ends a missing-endpoint hypothesis. No tile edge is consulted.
        strong = bright > .5
        self.runs = []
        start = last = None
        for i, q in enumerate(self.q):
            if dark[i] > .5:
                if start is not None:
                    self.runs.append((start, last + grid))
                start = last = None
            elif strong[i]:
                if start is None:
                    start = q
                last = q
        if start is not None:
            self.runs.append((start, last + grid))
        self.reward_scale = BodyRunScale(self.runs)

    def integral(self, x):
        j = int(np.searchsorted(self.q, x, side='right'))
        value = self.prefix[j].copy()
        if j and x < self.q[j - 1] + self.grid:
            value -= self.values[j - 1] * (self.q[j - 1] + self.grid - x)
        return value

    def summary(self, start, end):
        length = max(0., end - start)
        bright, dark, covered, supported = self.integral(end) - self.integral(start)
        bright = max(0., float(bright))
        supported = float(np.clip(supported, 0., bright))
        unavailable = max(0., length - covered)
        left = int(np.searchsorted(self.q, start - self.grid, side='right'))
        right = int(np.searchsorted(self.q, end, side='left'))
        frame_min = self.frame_min[left:right]
        first = int(frame_min[frame_min >= 0].min()) if np.any(frame_min >= 0) else None
        last = int(self.frame_max[left:right].max()) if right > left else None
        uncertain = (first is not None and bool(np.any(
            (self.ambiguous_frames >= first) & (self.ambiguous_frames <= last))))
        scale = max(length, self.grid, self.config.body_support_px)
        support, supported_fraction = bright / scale, supported / scale
        result = {'range_px': [float(start), float(end)], 'bright_px': bright,
                'supported_bright_px': supported, 'supported_fraction': supported_fraction,
                'absent_px': max(0., float(dark)), 'unavailable_px': unavailable,
                'support_fraction': support, 'support_scale_px': scale,
                'reward_scale_px': self.reward_scale.scale(start, end, scale),
                'fusion_error_px': float(self.errors[left:right].max()) if right > left else None,
                'frame_bounds': [first, last], 'motion_ambiguous': uncertain,
                'evidence_ref': {'kind': 'body', 'bin_start': int(np.floor(start / self.grid)),
                                 'bin_end_exclusive': int(np.ceil(end / self.grid))}}
        if self.endpoint_footprints is not None:
            def integral(x):
                j = int(np.searchsorted(self.overlap[:, 0], x, side='right'))
                total = self.overlap_prefix[j]
                if j and x < self.overlap[j - 1, 1]:
                    total -= self.overlap[j - 1, 2] * (self.overlap[j - 1, 1] - x)
                return total
            result['endpoint_overlap_supported_px'] = float(np.clip(integral(end) - integral(start), 0., supported))
        return result

    def extent(self, q, direction, radius):
        # Disjoint runs are ordered by both start and end.
        if direction < 0:
            i = bisect_left(self.runs, q, key=lambda r: r[1] + radius)
            if i < len(self.runs) and self.runs[i][0] - radius <= q:
                return float(self.runs[i][0])
        else:
            i = bisect_right(self.runs, q, key=lambda r: r[0] - radius) - 1
            if i >= 0 and q <= self.runs[i][1] + radius:
                return float(self.runs[i][1])
        return q


def _clusters(q, radius):
    """Bounded diameter prevents transitive merging across a dense passage."""
    order = np.argsort(q, kind='stable')
    ordered = q[order]
    at = 0
    while at < len(order):
        end = int(np.searchsorted(ordered, ordered[at] + 2 * radius, side='right'))
        yield order[at:end]
        at = end


def _associated_clusters(anchor, primary, scores, frames, usable, config, interior=None):
    """Anchor sites on usable peaks before attaching weak observations.

    Weak rows cannot set the cut between two strong observations. A site's
    diameter is still bounded, and distinct strong same-kind peaks observed in
    one frame cannot merge. Exact same-frame maxima from duplicate seeds can.
    This is a spatial association heuristic, not a calibrated tracking model.
    """
    strength = scores[np.arange(len(scores)), primary]
    strong = usable & (strength >= config.association_similarity)
    order = sorted(np.flatnonzero(strong), key=lambda i: (-strength[i], int(i)))
    spatial = np.argsort(anchor, kind='stable')
    coordinates = anchor[spatial]
    assigned = np.zeros(len(anchor), bool)
    diameter = 2 * config.endpoint_radius_px
    groups = []
    for seed in order:
        if assigned[seed]:
            continue
        lo = np.searchsorted(coordinates, anchor[seed] - diameter, side='left')
        hi = np.searchsorted(coordinates, anchor[seed] + diameter, side='right')
        nearby = [i for i in spatial[lo:hi] if strong[i] and not assigned[i]]
        nearby.sort(key=lambda i: (abs(anchor[i] - anchor[seed]), -strength[i], int(i)))
        rows, peaks = [], {}
        lower = upper = anchor[seed]
        for i in nearby:
            a, b = min(lower, anchor[i]), max(upper, anchor[i])
            key = (int(frames[i]), int(primary[i]))
            if b - a > diameter or key in peaks and abs(peaks[key] - anchor[i]) > 1e-7:
                continue
            rows.append(int(i)); peaks[key] = anchor[i]; assigned[i] = True
            lower, upper = a, b
        groups.append({'rows': rows, 'peaks': peaks, 'center': float(np.median(list(peaks.values()))),
                       'lower': lower, 'upper': upper})
    groups.sort(key=lambda g: g['center'])
    centers = np.array([g['center'] for g in groups])
    # Fixed strong centers prevent weak attachment from moving an anchor.
    for i in sorted(np.flatnonzero(~strong), key=lambda i: (-strength[i], int(i))):
        lo = np.searchsorted(centers, anchor[i] - diameter, side='left')
        hi = np.searchsorted(centers, anchor[i] + diameter, side='right')
        choices = [j for j in range(lo, hi) if
                   max(groups[j]['upper'], anchor[i]) - min(groups[j]['lower'], anchor[i]) <= diameter]
        # A censored search response can be associated using a same-frame
        # interior maximum even when accumulated motion spreads the group's
        # other frames. Such a response does not widen its anchor support.
        witnessed = []
        if interior is not None and not interior[i, primary[i]]:
            key = (int(frames[i]), int(primary[i]))
            witnessed = [j for j in range(lo, hi) if key in groups[j]['peaks']
                         and abs(groups[j]['peaks'][key]-anchor[i]) <= diameter]
        if len(witnessed) == 1:
            g = groups[witnessed[0]]
            g['rows'].append(int(i)); assigned[i] = True
            continue
        if choices:
            j = min(choices, key=lambda j: (abs(centers[j] - anchor[i]), j))
            g = groups[j]
            g['rows'].append(int(i)); assigned[i] = True
            g['lower'], g['upper'] = min(g['lower'], anchor[i]), max(g['upper'], anchor[i])
    result = [(np.array(g['rows']), g['center'], 'supported_peak') for g in groups]
    remaining = np.flatnonzero(~assigned)
    for cluster in _clusters(anchor[remaining], config.endpoint_radius_px):
        rows = remaining[cluster]
        result.append((rows, float(np.median(anchor[rows])), 'weak_only'))
    return sorted(result, key=lambda item: (item[1], int(item[0].min())))


def endpoint_foreground(chunk, lane, heights, top, threshold):
    """Amplitude evidence at each matched patch, independent of correlation.

    Normalized correlation is invariant to amplitude and can match nearly
    black compression texture. Retained row projections supply a separate
    bounded support factor, using the observation's existing brightness scale.
    Average over the matched height: one bright scanline does not establish
    foreground support for an entire template patch. No row or kind hypothesis
    is discarded.
    """
    indices = np.flatnonzero(chunk['candidate_index'][:, 1] == lane)
    result = np.ones((len(indices), 3))
    if threshold <= 0:
        return result
    frames = {int(f): i for i, f in enumerate(chunk['frame_id'])}
    for row, index in enumerate(indices):
        projection = chunk['projection'][frames[int(chunk['candidate_index'][index, 0])], lane]
        for kind, height in enumerate(heights):
            y = int(chunk['positions'][index, kind, 1])-top
            patch = projection[max(0, y):min(len(projection), y+height)]
            result[row, kind] = min(1., max(0., float(patch.mean()))/threshold) if len(patch) else 0.
    return result


def _kind_modes(rows, kind, ledger, scores, flags, frames, interior, config):
    """Apply the same peak association to each retained kind interpretation.

    A weak attachment must not move a mode boundary and split the strong
    localizations it was attached to. Distinct co-observed interior maxima
    still form separate modes, including for a non-winning kind.
    """
    usable = (((flags[rows, kind] & 11) == 0)
              & (ledger['endpoint_weight'][rows, kind] > 0) & interior[rows, kind])
    groups = _associated_clusters(ledger['endpoint_q'][rows, kind], np.full(len(rows), kind),
                                  scores[rows], frames[rows], usable, config, interior[rows])
    for indices, _, _ in groups:
        yield rows[indices]


def endpoint_sites(lane, ledger, scores, flags, clock, meta, config):
    if not len(scores):
        return [], []
    # Use the best raw template only to associate observations, never to delete
    # their other kind interpretations. Weak and zero-weight rows remain here.
    primary = scores[:, :3].argmax(axis=1)
    anchor = ledger['endpoint_q'][np.arange(len(scores)), primary]
    sites, endpoints = [], []
    frames = ledger['endpoint_index'][:, 0]
    clock_index = np.searchsorted(clock['frame_id'], frames)
    at = np.arange(len(scores))
    interior = ledger.get('endpoint_peak_interior', np.ones((len(scores), 3), bool))
    foreground = ledger.get('endpoint_foreground', np.ones((len(scores), 3)))
    association_usable = (((flags[at, primary] & 11) == 0) & (ledger['endpoint_weight'][at, primary] > 0)
                          & interior[at, primary])
    support_scores = scores[:, :3] * foreground
    for cluster, center, association in _associated_clusters(anchor, primary, support_scores, frames, association_usable, config, interior):
        # A tail and a distinct co-observed onset may touch. Tap/head are
        # competing onsets and stay exclusive, as do same-kind duplicate seeds.
        # Across frames, a changing winning kind alone does not split a site.
        coexist = any(2 in kinds and bool(kinds & {0, 1}) for kinds in (
            set(primary[cluster][frames[cluster] == f]) for f in np.unique(frames[cluster])))
        partitions = ([cluster[primary[cluster] != 2], cluster[primary[cluster] == 2]] if coexist else [cluster])
        for rows in partitions:
            if not len(rows):
                continue
            site_id = f'l{lane}:s{len(sites)}'
            strong_rows = rows[association_usable[rows] & (support_scores[rows, primary[rows]] >= config.association_similarity)]
            support_rows = strong_rows if len(strong_rows) else rows
            site = {'id': site_id, 'anchor_px': center, 'association': association,
                    'anchor_range_px': [float(anchor[support_rows].min()), float(anchor[support_rows].max())],
                    'observed_anchor_range_px': [float(anchor[rows].min()), float(anchor[rows].max())],
                    'primary_kind': KINDS[int(np.argmax(np.bincount(primary[rows], minlength=3)))],
                    'endpoint_ids': []}
            for kind in range(3):
                for indices in _kind_modes(rows, kind, ledger, support_scores, flags, frames, interior, config):
                    # One best contribution per displayed group, regardless of
                    # duplicate seeds or repeated observation frames.
                    order = sorted(indices, key=lambda i: (int(ledger['endpoint_group'][i]),
                                   -float(ledger['endpoint_weight'][i, kind]), -float(scores[i, kind]), int(i)))
                    representatives = []
                    seen = set()
                    for i in order:
                        group = int(ledger['endpoint_group'][i])
                        if group not in seen:
                            representatives.append(i); seen.add(group)
                    reps = np.array(representatives)
                    weights = np.minimum(ledger['endpoint_weight'][reps, kind], meta.get('repeat_group_cap', 1.))
                    total = float(weights.sum())
                    score = float(np.dot(weights, scores[reps, kind]) / total) if total else float(scores[reps, kind].max())
                    supported_score = (float(np.clip(np.dot(weights, scores[reps, kind] * foreground[reps, kind]) / total, 0., 1.))
                                       if total else 0.)
                    usable = ((flags[indices, kind] & 11) == 0) & (ledger['endpoint_weight'][indices, kind] > 0)
                    localized = indices[usable]
                    # A finite search-window maximum can point toward a peak
                    # outside that window. Keep its observed coordinate and
                    # support, but require an interior witness before claiming
                    # that this endpoint has a usable localization.
                    has_localization = bool(np.any(usable & interior[indices, kind]))
                    coords = ledger['endpoint_q'][localized if len(localized) else indices, kind]
                    location_reps, location_groups = [], set()
                    for i in order:
                        group = int(ledger['endpoint_group'][i])
                        if (flags[i, kind] & 11) == 0 and ledger['endpoint_weight'][i, kind] > 0 and group not in location_groups:
                            location_reps.append(i); location_groups.add(group)
                    if not location_reps:
                        location_reps = representatives
                    ordered_locations = sorted(location_reps, key=lambda i: (ledger['endpoint_q'][i, kind], int(i)))
                    middle = len(ordered_locations) // 2
                    coordinate_rows = (ordered_locations[middle:middle+1] if len(ordered_locations) % 2 else
                                       ordered_locations[middle-1:middle+1])
                    q = float(np.median(ledger['endpoint_q'][location_reps, kind]))
                    refs = [f'f{int(frames[i])}:l{lane}:y{int(ledger["endpoint_index"][i, 2])}' for i in indices]
                    shared = float(clock['error_px'][clock_index[indices]].max())
                    error = float(ledger['endpoint_error_px'][indices, kind].max())
                    ep = {'id': f'{site_id}:{KINDS[kind]}:{len(site["endpoint_ids"])}', 'site_id': site_id,
                          'kind': KINDS[kind], 'q_px': q if has_localization else None,
                          'observed_q_px': q, 'observed_range_px': [float(coords.min()), float(coords.max())],
                          'score': score, 'weight': total, 'group_count': len(seen),
                          'foreground_supported_score': supported_score,
                          'utility': supported_score * min(1., total / config.support_weight),
                          'shared_motion_error_px': shared, 'fusion_error_px': error,
                          'localization_error_px': meta.get('observation_position_error_px'),
                          'calibration_error_px': meta['endpoint_timing_error_px'][kind],
                          'motion_ambiguous': bool(np.any(clock['status'][clock_index[indices]] == STATUS['ambiguous'])),
                          'motion_frame_ids': sorted(set(int(frames[i]) for i in indices)),
                          'coordinate_observations': [
                              {'observation_id': f'f{int(frames[i])}:l{lane}:y{int(ledger["endpoint_index"][i, 2])}',
                               'frame_id': int(frames[i]), 'q_px': float(ledger['endpoint_q'][i, kind]),
                               'weight': [1, len(coordinate_rows)]} for i in coordinate_rows],
                          'observation_ids': refs,
                          'search_boundary_observation_ids': [ref for ref, i in zip(refs, indices)
                                                              if not interior[i, kind]],
                          'reason': None if has_localization else 'no unclipped, interior endpoint localization'}
                    endpoints.append(ep); site['endpoint_ids'].append(ep['id'])
            sites.append(site)
    return sites, endpoints


def union_ranges(intervals):
    """Union without double counting touching or overlapping pixel intervals."""
    merged = []
    for a, b in sorted(intervals):
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([float(a), float(b)])
    return merged


def endpoint_footprints(endpoints, ledger, flags, heights, offsets):
    """The template area shared by all usable observations of an endpoint.

    q runs opposite to screen y. Restore the detection reference offset before
    projecting the downward template rectangle. Unknown or incompatible
    geometry gives no mask; it does not manufacture observed absence.
    """
    lookup = {f'f{int(f)}:l{int(l)}:y{int(y)}': i
              for i, (f, l, y) in enumerate(ledger['endpoint_index'])}
    for endpoint in endpoints:
        k = KINDS.index(endpoint['kind'])
        rows = [lookup[ref] for ref in endpoint['observation_ids']]
        usable = [i for i in rows if flags[i, k] & 11 == 0 and ledger['endpoint_weight'][i, k] > 0]
        endpoint['template_footprint_px'] = None
        if usable and heights[k] is not None:
            tops = ledger['endpoint_q'][usable, k] + offsets[k]
            lower, upper = float(tops.max() - heights[k]), float(tops.min())
            if lower < upper:
                endpoint['template_footprint_px'] = [lower, upper]


def shared_body_footprints(sites, endpoints, config):
    """Candidate-independent overlap, common to supported site interpretations."""
    by_id = {e['id']: e for e in endpoints}
    ranges = []
    for site in sites:
        eligible = [by_id[e] for e in site['endpoint_ids'] if by_id[e]['q_px'] is not None
                    and by_id[e]['score'] >= config.association_similarity
                    and by_id[e]['weight'] >= config.support_weight]
        if not eligible or any(e.get('template_footprint_px') is None for e in eligible):
            continue
        lower = max(e['template_footprint_px'][0] for e in eligible)
        upper = min(e['template_footprint_px'][1] for e in eligible)
        if lower < upper:
            ranges.append([lower, upper])
    return union_ranges(ranges)


def interval_cost(endpoints, missing, body, config):
    """Auditable additive costs; neither similarities nor costs are probabilities."""
    reward = config.body_reward if endpoints else config.body_only_reward
    terms = {'note': config.note_cost,
            'endpoint_support': -config.endpoint_reward * sum(e['utility'] for e in endpoints),
            'additional_endpoint': config.additional_endpoint_cost * max(0, len(endpoints) - 1),
            'missing_endpoint': config.missing_endpoint_cost * missing,
            'body_absence': config.absence_cost_per_px * body['absent_px'] if body else 0.,
            'body_unavailable': config.unavailable_cost_per_px * body['unavailable_px'] if body else 0.}
    if body is not None:
        independent = body['supported_bright_px'] - body.get('endpoint_overlap_supported_px', 0.)
        terms['body_support'] = -reward * independent / body['reward_scale_px']
    return terms


def interval_candidates(lane, sites, endpoints, body, config):
    by_id = {e['id']: e for e in endpoints}
    by_site = {s['id']: s for s in sites}
    tokens = []
    for s in sites:
        es = [by_id[e] for e in s['endpoint_ids']]
        # Full alternative footprint is conservative: competing interpretations
        # cannot reuse a physical endpoint even when their template tops differ.
        lower = min(e['observed_range_px'][0] for e in es)
        upper = max(e['observed_range_px'][1] for e in es)
        phase = {'tail': 0, 'tap': 1, 'head': 2}[s['primary_kind']]
        s['tokens'] = [(lower, phase, s['id'], 0), (upper, phase, s['id'], 1)]
        tokens.extend(s['tokens'])
    # Missing ends reserve body extents too, instead of inventing endpoints.
    for e in endpoints:
        e['extent_px'] = body.extent(e['observed_q_px'], -1 if e['kind'] == 'tail' else 1,
                                    config.endpoint_radius_px * 2)
        if e['kind'] != 'tap':
            tokens.append((e['extent_px'], 1, e['id'], 0))
    for i, (a, b) in enumerate(body.runs):
        tokens.extend([(float(a), -1, f'body{i}', 0), (float(b), 3, f'body{i}', 1)])
    tokens = sorted(set(tokens)); positions = {v: i for i, v in enumerate(tokens)}
    for s in sites:
        s['lo'], s['hi'] = [positions[v] for v in s.pop('tokens')]
    candidates = []
    token_coordinates = np.array([t[0] for t in tokens])

    def add(kind, start, end, bounds=None, *, summary=None):
        es = [e for e in (start, end) if e is not None]
        if kind == 'longnote' and start and end:
            if start['site_id'] == end['site_id'] or end['observed_q_px'] <= start['observed_q_px']:
                return
        q0 = start['observed_q_px'] if start else bounds[0]
        q1 = end['observed_q_px'] if end else bounds[1] if bounds else q0
        if kind == 'longnote' and summary is None:
            summary = body.summary(q0, q1)
        missing = (int(start is None or start['q_px'] is None)
                   + (int(end is None or end['q_px'] is None) if kind == 'longnote' else 0))
        terms = interval_cost(es, missing, summary, config)
        footprint = [x for e in es for x in (by_site[e['site_id']]['lo'], by_site[e['site_id']]['hi'])]
        if bounds:
            footprint.extend((int(np.searchsorted(token_coordinates, q0, side='left')),
                              int(np.searchsorted(token_coordinates, q1, side='right')) - 1))
        c = {'id': f'l{lane}:c{len(candidates)}', 'lane': lane, 'type': kind,
             'start': start['id'] if start else None, 'end': end['id'] if end else None,
             'start_px': start['q_px'] if start else None, 'end_px': end['q_px'] if end else None,
             'lo': min(footprint), 'hi': max(footprint), 'cost': math.fsum(terms.values()),
             'cost_terms': terms,
             'missing_endpoints': missing, 'body': summary,
             'endpoint_site_ids': [e['site_id'] for e in es]}
        for name, endpoint, at_edge in (
                ('start', start, bool(len(body.q) and q0 <= body.q[0])),
                ('end', end, bool(len(body.q) and q1 >= body.q[-1] + body.grid))):
            c[f'missing_{name}_reason'] = (
                None if name == 'end' and kind == 'tap' or endpoint and endpoint['q_px'] is not None
                else 'clipped_or_unusable_observation' if endpoint
                else 'coverage_boundary' if at_edge else 'missing_endpoint')
        candidates.append(c)

    heads = [e for e in endpoints if e['kind'] == 'head']
    tails = sorted([e for e in endpoints if e['kind'] == 'tail'], key=lambda e: e['observed_q_px'])
    for e in endpoints:
        if e['kind'] == 'tap':
            add('tap', e, None)
        elif e['kind'] == 'head':
            add('longnote', e, None, (e['observed_q_px'], max(e['observed_q_px'], e['extent_px'])))
        else:
            add('longnote', None, e, (min(e['extent_px'], e['observed_q_px']), e['observed_q_px']))
    omitted = 0
    # Nonnegative integrated penalties give a safe lower bound independent of
    # future endpoint quality. Once above the bound, no later pair can lie in
    # the ambiguity band. All original endpoints remain available for re-decode.
    budget = (2 * config.endpoint_reward + config.body_reward + config.ambiguity_cost
              - config.note_cost - config.additional_endpoint_cost)
    tail_q = np.array([e['observed_q_px'] for e in tails])
    for head in heads:
        first = int(np.searchsorted(tail_q, head['observed_q_px'], side='right'))
        for j in range(first, len(tails)):
            tail = tails[j]
            summary = body.summary(head['observed_q_px'], tail['observed_q_px'])
            penalty = (config.absence_cost_per_px * summary['absent_px']
                       + config.unavailable_cost_per_px * summary['unavailable_px'])
            if penalty > budget + 1e-10:
                omitted += len(tails) - j
                break
            add('longnote', head, tail, summary=summary)
    for a, b in body.runs:
        if b - a >= body.grid:
            add('longnote', None, None, (a, b))
    return tokens, candidates, omitted


def review_events(lane, candidates, endpoints, config, best):
    by_id = {e['id']: e for e in endpoints}
    active = sorted((c for c in candidates if c['competitive']), key=lambda c: (c['lo'], c['hi'], c['id']))
    components = []
    for c in active:
        if not components or c['lo'] > components[-1][0]:
            components.append([c['hi'], [c]])
        else:
            components[-1][0] = max(components[-1][0], c['hi'])
            components[-1][1].append(c)
    events = []
    for _, group in components:
        selected = [c for c in group if c['selected']]
        alternatives = [c for c in group if not c['selected']]
        alt_cost = min([c['path_cost'] for c in alternatives] +
                       [c['exclusion_cost'] for c in selected], default=best)
        missing = any(c['missing_endpoints'] for c in selected)
        motion_ambiguous = any(by_id[e]['motion_ambiguous'] for c in group for e in (c['start'], c['end']) if e)
        motion_ambiguous |= any(c['body'] and c['body']['motion_ambiguous'] for c in group)
        ambiguous = bool(alternatives or alt_cost - best <= config.ambiguity_cost + 1e-10 or motion_ambiguous)
        status = 'incomplete' if missing else 'ambiguous' if ambiguous else 'resolved'
        # These are inspectable properties of competing hypotheses, not labels
        # claiming that a physical note is missing or that an occlusion occurred.
        causes = set()
        if len({c['type'] for c in group}) > 1:
            causes.add('kind_conflict')
        for name in ('start', 'end'):
            for kind in KINDS:
                eps = {c[name]: by_id[c[name]] for c in group if c[name] and by_id[c[name]]['kind'] == kind}
                if len({e['observed_q_px'] for e in eps.values()}) > 1:
                    causes.add('coordinate_alternatives')
                if len({e['site_id'] for e in eps.values()}) > 1:
                    causes.add('site_alternatives')
            causes.update(c[f'missing_{name}_reason'] for c in group if c[f'missing_{name}_reason'])
        if any(c['body'] and c['body']['bright_px'] < config.body_support_px for c in group):
            causes.add('limited_body_support')
        if any(c['body'] and c['body']['bright_px'] - c['body']['supported_bright_px'] > 1e-9 for c in group):
            causes.add('limited_body_observation_support')
        if any(c['start'] is None and c['end'] is None for c in group):
            causes.add('body_only_hypothesis')
        if not selected or any(c['exclusion_cost'] - best <= config.ambiguity_cost + 1e-10 for c in selected):
            causes.add('selection_alternative')
        if motion_ambiguous:
            causes.add('motion_alternatives')
        if any(by_id[e].get('search_boundary_observation_ids') for c in group for e in (c['start'], c['end']) if e):
            causes.add('search_window_boundary')
        events.append({'id': f'l{lane}:e{len(events)}', 'lane': lane, 'status': status,
                       'selected_candidate_ids': [c['id'] for c in selected],
                       'candidate_ids': [c['id'] for c in group],
                       'selected_cost': best, 'alternative_cost': float(alt_cost),
                       'cost_scope': 'whole lane, including noise',
                       'review_causes': sorted(causes),
                       'has_alternatives': ambiguous, 'motion_ambiguous': bool(motion_ambiguous),
                       'reason': ('missing or clipped endpoint' if missing else
                                  'near-cost interpretations, noise, or motion alternatives' if ambiguous else
                                  'pixel interval selected; timing is separate')})
    return events


def summarize_lane(lane, sites, endpoints, body, config, *, progress=None):
    report = progress or (lambda message: None)
    report(f"decode / lane {lane + 1}: building interval candidates")
    tokens, candidates, omitted = interval_candidates(lane, sites, endpoints, body, config)
    report(f"decode / lane {lane + 1}: selecting among {len(candidates)} candidates")
    best = ordered_dp(len(tokens), candidates, config.ambiguity_cost)
    report(f"decode / lane {lane + 1}: resolving review events")
    events = review_events(lane, candidates, endpoints, config, best)
    return {'format': 'ez2rc.decode-lane', 'schema_version': 1, 'lane': lane,
            'body_support_runs_px': [[float(a), float(b)] for a, b in body.runs],
            **({'shared_body_footprints_px': body.endpoint_footprints} if body.endpoint_footprints is not None else {}),
            'sites': sites, 'endpoints': endpoints, 'candidates': candidates, 'events': events,
            'best_cost': best, 'token_count': len(tokens), 'noise_dominated_pair_count': omitted,
            'boundary': {'finalized': True, 'open_candidate_ids': [c['id'] for c in candidates if c['missing_endpoints']],
                         'policy': 'all coordinate tiles retained until lane inference; no storage-edge endpoints'}}


def visibility(flags, config):
    """A judgment effect takes precedence over clipping at the viewport edge."""
    weights = np.where(flags & 4, config.unknown_weight, 1.)
    return np.where(flags & 2, config.effect_weight, np.where(flags & 1, config.clipped_weight, weights))


class BodyCells:
    """Interpolate neighboring rows before capping each repeated display group."""

    def __init__(self, profile, config):
        self.config = config
        _, top, _, bottom = profile['lanes'][0]['roi']
        rows = np.arange(top, bottom)
        self.local = profile['judge_y'] - rows
        flags = np.full(len(rows), 4, np.uint8)
        flags[[0, -1]] |= 1
        flags[rows >= profile['effect_top']] |= 2
        self.weights = visibility(flags, config)
        self.usable = (flags & 3) == 0
        self.lanes = len(profile['lanes'])
        self.blocks = {}
        self.pending = []
        self.group = None

    def add(self, image, frame, group, scroll, error, scale):
        if group != self.group:
            self.flush()
            self.group = group
        if scale == 0:
            return
        q = (scroll + self.local) / self.config.grid_px
        lower = np.floor(q).astype(np.int64)
        frac = q - lower
        row = np.tile(np.arange(len(q)), 2)
        w = np.tile(self.weights * scale, 2) * np.r_[1-frac, frac]
        keep = np.flatnonzero(w > 0)
        if not len(keep):
            return
        bins = np.r_[lower, lower+1]
        order = keep[np.argsort(bins[keep], kind='stable')]
        bins, w, row = bins[order], w[order], row[order]
        starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
        mass = np.add.reduceat(w, starts)
        visible = np.add.reduceat(w * self.usable[row], starts)
        scores = np.add.reduceat(image[:, row].astype(float) / 255. * w, starts, axis=1) / mass
        self.pending.append((bins[starts], mass, visible, scores, frame, error))

    def flush(self):
        if not self.pending:
            return
        # A group may span chunks and move fractionally. For each bin and lane
        # keep the most visible sample, breaking equal weights by brightness.
        bins, mass, visible, scores, frames, errors = zip(*self.pending)
        at, mass, visible = map(np.concatenate, (bins, mass, visible))
        scores = np.concatenate(scores, axis=1)
        sizes = list(map(len, bins))
        frames, errors = np.repeat(frames, sizes), np.repeat(errors, sizes)
        if len(bins) > 1:
            order = np.lexsort((-scores, -np.broadcast_to(mass, scores.shape), np.broadcast_to(at, scores.shape)))
            first = np.r_[True, np.diff(at[order[0]]) != 0]
            pick = order[:, first]
            scores = np.take_along_axis(scores, pick, axis=1)
            at = at[pick[0]]
            mass, visible, frames, errors = (v[pick] for v in (mass, visible, frames, errors))
        self.pending.clear()
        weight = np.minimum(mass, self.config.repeat_group_cap)
        values = np.stack(np.broadcast_arrays(weight, weight*scores, visible*(weight/mass),
                                              errors+self.config.grid_px, frames, frames))
        # Allocate only reached ranges. Large gaps do not imply dark cells.
        ids, slots = np.divmod(at, 4096)
        for block in np.unique(ids):
            mask = ids == block
            cells = self.blocks.get(block)
            if cells is None:
                cells = self.blocks[block] = np.zeros((6, self.lanes, 4096))
                cells[4] = np.inf
            pos, value = slots[mask], values[:, :, mask]
            cells[:3, :, pos] += value[:3]
            cells[3, :, pos] = np.maximum(cells[3, :, pos], value[3].T)
            cells[4, :, pos] = np.minimum(cells[4, :, pos], value[4].T)
            cells[5, :, pos] = value[5].T

    def lane(self, lane):
        self.flush()
        names = ('weight_sum', 'score_sum', 'usable_weight', 'error_px', 'frame_min', 'frame_max')
        parts = []
        for block, cells in sorted(self.blocks.items()):
            loc = np.flatnonzero(cells[0, lane] > 0)
            parts.append(np.vstack((block*4096 + loc, cells[:, lane, :][:, loc])))
        data = np.hstack(parts) if parts else np.empty((7, 0))
        return dict(zip(('index', *names), data))


def lane_inputs(observations, clock, config):
    """Distribute all endpoints and body evidence in one observation scan."""
    profile = observations.manifest['metadata']['profile']
    params = observations.manifest['key']['parameters']
    shapes = template_shapes(params)
    algorithm = params.get('algorithm', {})
    radius = algorithm.get('search_radius_px')
    calibrations = [profile['calibration'][k] for k in KINDS]
    offsets = np.array([c.get('offset_px', 0.) if c['status'] == 'verified' else 0. for c in calibrations])
    errors = np.array([c.get('error_px', 0.) if c['status'] == 'verified' else 0. for c in calibrations])
    weak = np.isin(clock['status'], [STATUS[s] for s in ('single_lane', 'ambiguous', 'extrapolated')])
    scales = np.where(clock['status'] == STATUS['unresolved'], 0., np.where(weak, config.inferred_motion_weight, 1.))
    body = BodyCells(profile, config)
    records = [[] for _ in profile['lanes']]
    start = 0
    for chunk in observations.chunks(columns=('frame_id', 'timestamp_ms', 'projection', 'repeat_candidate_group',
                                              'candidate_index', 'scores', 'flags', 'positions')):
        stop = start + len(chunk['frame_id'])
        if any(not np.array_equal(clock[k][start:stop], chunk[k]) for k in ('frame_id', 'timestamp_ms')):
            raise ValueError('decode frame timeline differs from motion')
        groups = np.where(clock['repeat_confirmed'][start:stop], clock['repeat_group'][start:stop],
                          chunk['repeat_candidate_group'])
        for i, image in enumerate(chunk['projection']):
            j = start + i
            body.add(image, clock['frame_id'][j], groups[i], clock['scroll_px'][j], clock['error_px'][j], scales[j])
        for lane, dest in enumerate(records):
            mask = chunk['candidate_index'][:, 1] == lane
            index, y = chunk['candidate_index'][mask], chunk['positions'][mask, :, 1]
            flags = chunk['flags'][mask]
            local = np.searchsorted(chunk['frame_id'], index[:, 0])
            at = start + local
            rows = dict(endpoint_index=index, scores=chunk['scores'][mask], flags=flags,
                        endpoint_q=clock['scroll_px'][at, None] + profile['judge_y'] - y - offsets,
                        endpoint_weight=visibility(flags, config) * scales[at, None],
                        endpoint_error_px=clock['error_px'][at, None] + errors, endpoint_group=groups[local])
            top = profile['lanes'][lane]['roi'][1]
            if radius is not None:
                rows['endpoint_peak_interior'] = np.abs(y - (index[:, 2:3] + top)) < radius
            if shapes is not None and 'brightness_threshold' in algorithm:
                heights = [shapes[lane][k][0] for k in KINDS]
                rows['endpoint_foreground'] = endpoint_foreground(chunk, lane, heights, top, algorithm['brightness_threshold'])
            dest.append(rows)
        start = stop
    if start != len(clock['frame_id']):
        raise ValueError('decode motion frame count differs')
    for lane, parts in enumerate(records):
        ledger = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        parts.clear()
        yield lane, ledger, body.lane(lane), offsets


def decode_lane(lane, ledger, cells, offsets, shapes, clock, meta, config, progress):
    sites, endpoints = endpoint_sites(lane, ledger, ledger['scores'], ledger['flags'], clock, meta, config)
    footprints = None
    if shapes is not None:
        heights = [shapes[lane][kind][0] for kind in KINDS]
        endpoint_footprints(endpoints, ledger, ledger['flags'], heights, offsets)
        footprints = shared_body_footprints(sites, endpoints, config)
    body = BodyEvidence(cells, meta['grid_px'], config, clock, footprints)
    result = summarize_lane(lane, sites, endpoints, body, config, progress=progress)
    competitive = [c for c in result['candidates'] if c['competitive']]
    needed = {c[k] for c in competitive for k in ('start', 'end')}
    return {'lane': lane, 'events': result['events'], 'candidates': competitive,
            'endpoints': [e for e in endpoints if e['id'] in needed]}


def infer(observations: Cache, motion: Cache, evidence: EvidenceConfig, config: DecodeConfig, root: Path, *, progress=None):
    from .progress import WorkProgress
    if motion.manifest['key']['parents'] != [observations.id]:
        raise ValueError('decode parent lineage mismatch')
    key = cache_key(observations, motion, evidence, config)
    try:
        return open_decode(root / 'decode' / digest(key), key), True
    except CacheError:
        pass
    clock = timeline(motion)
    info = observations.manifest['metadata']
    profile = info['profile']
    shapes = template_shapes(observations.manifest['key']['parameters'])
    meta = dict(grid_px=evidence.grid_px, repeat_group_cap=evidence.repeat_group_cap,
                lane_count=len(profile['lanes']), observation_position_error_px=info.get('position_error_px'),
                endpoint_timing_error_px=[profile['calibration'][k].get('error_px') for k in KINDS])
    counts = dict.fromkeys(('resolved', 'ambiguous', 'incomplete'), 0)
    with CacheWriter(root, key) as writer:
        work = WorkProgress(progress, 'decode / lanes', meta['lane_count'], 'lanes')
        for lane, ledger, cells, offsets in lane_inputs(observations, clock, evidence):
            if progress:
                progress(f"decode / lane {lane + 1}: associating endpoints")
            result = decode_lane(lane, ledger, cells, offsets, shapes, clock, meta, config, progress)
            for event in result['events']:
                counts[event['status']] += 1
            writer.append_lane(result)
            work.update(lane + 1)
        return writer.commit({'observation_cache_id': observations.id, 'motion_cache_id': motion.id,
                              'lane_count': meta['lane_count'], 'event_status_counts': counts,
                              'body_overlap_policy': ('shared_supported_template_footprints' if shapes is not None
                                                      else 'unavailable_template_geometry')}, validate=open_decode), False


def lanes(cache):
    return cache.chunks()


def open_decode(path, expected_key=None):
    def check(manifest, index, data):
        if data['lane'] != index:
            raise CacheError('invalid decode lane')
        endpoints = {e['id'] for e in data['endpoints']}
        candidates = {c['id'] for c in data['candidates']}
        if any(c[k] is not None and c[k] not in endpoints for c in data['candidates'] for k in ('start', 'end')):
            raise CacheError('invalid decode endpoint')
        if candidates != {cid for event in data['events'] for cid in event['candidate_ids']}:
            raise CacheError('invalid decode candidates')
    cache = Cache(path, expected_key, validate_chunk=check)
    key, meta = cache.manifest['key'], cache.manifest['metadata']
    if (key['stage'] != 'decode' or key['algorithm_version'] != VERSION
            or key['parents'] != [meta.get('observation_cache_id'), meta.get('motion_cache_id')]
            or meta.get('lane_count') != len(cache.manifest['chunks'])):
        raise CacheError('unsupported decode cache or lineage')
    return cache


def output_events(cache, scope=None):
    events = [event for lane in lanes(cache) for event in lane['events']]
    if scope is None:
        return events
    bounds = {row['event_id']: row for row in scope['events']}
    return [dict(event, analysis_scope=bounds[event['id']]['scope'],
                 hold_resolution=bounds[event['id']]['hold_resolution'])
            for event in events if bounds[event['id']]['included']]
