"""Unpaired, score-preserving visual observations with bounded chunk memory."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import av
import cv2
import numpy as np

from .capture import VideoReader, VERSION as CAPTURE_VERSION, decoder_parameters, validate_timeline
from .config import AlgorithmConfig, Profile, SongConfig, read_position_calibration
from .storage import Cache, CacheError, CacheWriter, canonical, digest, file_hash, stage_key

VERSION = "visual-observations-5"
COLOR_VERSION = "visual-observations-4"
GREEN_ONLY_VERSION = "visual-observations-3"
KINDS = ("tap", "head", "tail")


def position_error_metadata(profile):
    result = {'position_error_px': None, 'position_error_reason': 'not independently calibrated'}
    if 'position_calibration' in profile:
        declaration = read_position_calibration(profile['position_calibration'])
        result['position_calibration'] = declaration.snapshot()
        if declaration.status == 'verified':
            result.update(position_error_px=declaration.error_px,
                          position_error_reason='caller-declared profile endpoint localization bound')
    return result


def channel(bgr, name):
    if name == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if name == "max_bg":
        return np.maximum(bgr[:, :, 0], bgr[:, :, 1])
    return bgr[:, :, {"blue": 0, "green": 1, "red": 2}[name]]


def runs(mask):
    edges = np.diff(np.pad(mask.astype(np.int8), (1, 1)))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def crop(image, roi, offset=(0, 0)):
    x1, y1, x2, y2 = roi
    dx, dy = offset
    if x1 + dx < 0 or y1 + dy < 0 or x2 + dx > image.shape[1] or y2 + dy > image.shape[0]:
        raise ValueError("aligned ROI falls outside the recording")
    return image[y1 + dy:y2 + dy, x1 + dx:x2 + dx]


def alignment_offset(image, profile: Profile):
    if (image.shape[1], image.shape[0]) != profile.resolution:
        raise ValueError("video resolution does not match recording profile")
    left, top, right, bottom = profile.alignment_band
    limit = profile.alignment_max_shift
    x1, y1 = max(0, left - limit), max(0, top - limit)
    x2, y2 = min(image.shape[1], right + limit), min(image.shape[0], bottom + limit)
    blue, green, red = [c.astype(np.int16) for c in cv2.split(image[y1:y2, x1:x2])]
    mask = (blue > 100) & (blue > green + 20) & (blue > red + 40)

    def locate(values, fraction, length, expected):
        candidates = [(int(a), int(b)) for a, b in runs(values >= fraction)
                      if abs((b - a) - length) <= 2]
        if not candidates:
            raise ValueError("calibrated judgment band not found or size mismatch")
        return min(candidates, key=lambda r: (abs(r[0] - expected), r[0]))

    row = locate(mask.sum(axis=1), .8 * (right - left), bottom - top, top - y1)
    col = locate(mask[row[0]:row[1]].sum(axis=0), .8 * (row[1] - row[0]), right - left, left - x1)
    dx, dy = x1 + col[0] - left, y1 + row[0] - top
    # The band is antialiased by up to two pixels, as in the geometric probe.
    dx, dy = (0 if abs(dx) <= 2 else dx), (0 if abs(dy) <= 2 else dy)
    if abs(dx) > limit or abs(dy) > limit:
        raise ValueError("panel translation exceeds profile limit")
    for roi in [profile.beat_roi, *[r for lane in profile.lanes for r in (lane.roi, lane.match_roi)]]:
        crop(image, roi, (dx, dy))
    return dx, dy


def probe_alignment(song: SongConfig, profile: Profile, algo: AlgorithmConfig):
    # Probe from the original origin even when processing a later subrange.
    reader = VideoReader(song.video, end_ms=algo.alignment_probe_ms,
                         timestamp_policy=algo.timestamp_policy)
    error = None
    iterator = iter(reader)
    try:
        for frame in iterator:
            if (frame.bgr.shape[1], frame.bgr.shape[0]) != profile.resolution:
                raise ValueError("video resolution does not match recording profile")
            try:
                return alignment_offset(frame.bgr, profile)
            except ValueError as exc:
                error = exc
    finally:
        iterator.close()
    raise ValueError(f"recording alignment failed: {error}")


def candidate_seeds(projection, edge, height, algo):
    """Union of brightness boundaries and edge peaks; no winning-type gate."""
    seeds = set()
    for start, end in runs(projection >= algo.brightness_threshold):
        seeds.add(int(start))
        seeds.add(max(0, int(end) - height))
    peaks = ((edge >= algo.edge_threshold)
             & (edge >= np.r_[0, edge[:-1]]) & (edge > np.r_[edge[1:], 0]))
    for y in np.flatnonzero(peaks):
        seeds.add(int(y))
        seeds.add(max(0, int(y) - height + 1))
    # Merge overlapping seed neighborhoods deterministically. All four score
    # channels and full brightness/edge profiles remain available in the cache.
    merged = []
    for seed in sorted(seeds):
        if not merged or seed - merged[-1] > max(1, algo.search_radius_px):
            merged.append(seed)
    return merged


def observe_frame(frame, profile, algo, offset):
    projections, edges, indices, scores, positions, flags, barlines = [], [], [], [], [], [], []
    sides = []
    signature = hashlib.sha256()
    dx, dy = offset
    for lane_id, lane in enumerate(profile.lanes):
        image = crop(frame.bgr, lane.roi, offset)
        signature.update(image.tobytes())
        pixels = channel(image, lane.channel)
        sides.append(pixels[:, [0, -1]])
        gray = pixels.astype(np.float32)
        projection = gray.mean(axis=1)
        edge = np.r_[np.zeros(1, np.float32), np.abs(np.diff(gray, axis=0)).mean(axis=1)]
        # A top-censored brightness run can match an endpoint template well
        # inside the search window. Brightness must continue from the viewport
        # top through the whole matched patch and its following row. Edges
        # above that patch can belong to a different, partially visible end;
        # they do not localize this response on the body below it. An edge at
        # the matched top, inside the patch, or in its following row still
        # prevents clipping. Use the existing seed thresholds throughout.
        dark = np.flatnonzero(projection < algo.brightness_threshold)
        top_bright_end = int(dark[0]) if len(dark) else len(projection)
        projections.append(projection)
        edges.append(edge)
        matching = np.ascontiguousarray(crop(frame.bgr, lane.match_roi, offset))
        th = min(t.shape[0] for t in lane.templates.values())
        for seed in candidate_seeds(projection, edge, th, algo):
            candidate_scores, xy, candidate_flags = [], [], []
            for kind in KINDS:
                template = lane.templates[kind]
                h, w = template.shape[:2]
                lo = max(0, min(seed - algo.search_radius_px, matching.shape[0] - h))
                hi = min(matching.shape[0] - h, seed + algo.search_radius_px)
                score_map = cv2.matchTemplate(matching[lo:hi + h], template, cv2.TM_CCOEFF_NORMED)
                _, score, _, location = cv2.minMaxLoc(score_map)
                x, y = lane.match_roi[0] + location[0], lane.roi[1] + lo + location[1]
                candidate_scores.append(score)
                xy.append((x, y))
                local_y = y - lane.roi[1]
                top_continuation = (seed < algo.search_radius_px
                                    and local_y + h < top_bright_end
                                    and np.all(edge[local_y:local_y + h + 1] < algo.edge_threshold))
                # bit 0: clipped search/template; bit 1: judgment-effect zone;
                # bit 2: visibility/occlusion unknown (not assumed unobscured).
                candidate_flags.append(int(y <= lane.roi[1] or y + h >= lane.roi[3]
                                           or top_continuation)
                                       | (2 if y + h >= profile.effect_top else 0) | 4)
            body = float(projection[seed:min(len(projection), seed + th)].mean()) / 255.0
            indices.append((frame.stamp.frame_id, lane_id, seed))
            scores.append((*candidate_scores, body))
            positions.append(xy)
            flags.append(candidate_flags)
    projections = np.asarray(projections)
    common = np.median(projections, axis=0)
    possible = ((common >= algo.barline_min_brightness) & (common <= algo.barline_max_brightness)
                & ((projections >= algo.barline_min_brightness).sum(axis=0) >= max(1, profile.lane_count - 1)))
    for start, end in runs(possible):
        if end - start <= algo.barline_max_thickness:
            barlines.append((frame.stamp.frame_id, profile.lanes[0].roi[1] + (start + end - 1) / 2,
                             float(common[start:end].mean())))
    beat = crop(frame.bgr, profile.beat_roi, offset).mean(axis=(0, 1))
    return {
        "projection": projections.astype(np.float16),
        "lane_sides": np.stack(sides),
        "edge": np.asarray(edges, dtype=np.float16),
        "candidate_index": np.asarray(indices, dtype=np.int64).reshape(-1, 3),
        "scores": np.asarray(scores, dtype=np.float32).reshape(-1, 4),
        "positions": np.asarray(positions, dtype=np.float32).reshape(-1, 3, 2),
        "flags": np.asarray(flags, dtype=np.uint8).reshape(-1, 3),
        "barlines": np.asarray(barlines, dtype=np.float64).reshape(-1, 3),
        "beat_brightness": float(beat[1]),
        "beat_bgr": beat.astype(np.float32),
        "signature": signature.digest(),
    }


def cache_keys(song, profile, algo, video_hash):
    from .window import song_window, has_context
    window = song_window(song)
    scope = {'analysis_window': window} if has_context(window) else {}
    capture = stage_key("capture", CAPTURE_VERSION, {
        "video_sha256": video_hash, "start_ms": song.start_ms, "end_ms": song.end_ms,
        "timestamp_policy": algo.timestamp_policy, **decoder_parameters(), **scope})
    observation = stage_key("observation", VERSION, {
        "profile": profile.snapshot, "asset_sha256": profile.asset_hashes,
        "profile_sha256": profile.source_sha256,
        "template_shapes": [{kind: list(lane.templates[kind].shape[:2]) for kind in KINDS}
                            for lane in profile.lanes],
        "cadence_policy": "preserve-pts-report-irregular-1",
        "algorithm": algo.observation_parameters(), "opencv_version": cv2.__version__,
        "numpy_version": np.__version__, **scope,
    }, (digest(capture),))
    return capture, observation


def collect(song: SongConfig, profile: Profile, algo: AlgorithmConfig, root: Path, *, progress=None):
    from .window import song_window, has_context, in_interval
    from .setup import check_video
    report = progress or (lambda message: None)
    report("Observation: checking video and cache")
    check_video(song.video, profile.resolution, profile.snapshot.get('expected_fps'))
    window = song_window(song)
    video_hash = file_hash(song.video)
    capture_key, observation_key = cache_keys(song, profile, algo, video_hash)
    capture_path = root / "capture" / digest(capture_key)
    observation_path = root / "observation" / digest(observation_key)
    try:
        capture_cache = Cache(capture_path, capture_key)
        observations = open_observations(observation_path)
        if observations.manifest["key"] != observation_key:
            raise CacheError("observation key mismatch")
        return capture_cache, observations, True
    except CacheError:
        pass
    report("Observation: aligning video")
    offset = probe_alignment(song, profile, algo)
    reader = VideoReader(song.video, **window['observation'],
                         timestamp_policy=algo.timestamp_policy)
    # Duration is only a display estimate; decoding and validation retain PTS.
    end_ms = window['observation']['end_ms']
    if progress is not None:
        with av.open(str(song.video)) as container:
            stream = container.streams.video[0]
            if stream.duration is not None and stream.time_base is not None:
                duration_ms = float(stream.duration * stream.time_base * 1000)
                if duration_ms > 0:
                    end_ms = min(end_ms, duration_ms) if end_ms is not None else duration_ms
    from .progress import frame_progress
    start_ms = window['observation']['start_ms']
    buffer = []
    previous_signature, repeat_group, previous_ms = None, None, None
    count = candidate_count = repeated = requested_count = 0
    cadence = {"irregular_interval_count": 0, "max_interval_ms": 0.0,
               "first_irregular_frame": None, "expected_fps": profile.snapshot.get("expected_fps")}
    last_report = time.monotonic()
    report(frame_progress(0, start_ms, start_ms, end_ms))
    with CacheWriter(root, capture_key) as capture_writer, CacheWriter(root, observation_key) as writer:
        def flush():
            stamps = [stamp for stamp, _, _ in buffer]
            timeline = {
                "frame_id": np.array([s.frame_id for s in stamps], np.int64),
                "pts": np.array([s.pts if s.pts is not None else 0 for s in stamps], np.int64),
                "pts_valid": np.array([s.pts is not None for s in stamps], np.bool_),
                "time_base": np.array([[s.time_base.numerator, s.time_base.denominator] for s in stamps], np.int64),
                "timestamp_ms": np.array([s.timestamp_ms for s in stamps], np.float64),
                "duration_ms": np.array([s.duration_ms if s.duration_ms is not None else -1 for s in stamps], np.float64),
                "fps_fallback": np.array([s.source == "fps_fallback" for s in stamps], np.bool_),
            }
            capture_writer.append(**timeline)
            arrays = {k: np.concatenate([o[k] for _, o, _ in buffer]) for k in (
                "candidate_index", "scores", "positions", "flags", "barlines")}
            arrays.update({k: np.stack([o[k] for _, o, _ in buffer]) for k in ("projection", "edge", "beat_bgr", "lane_sides")})
            arrays.update(timeline)
            arrays["beat_brightness"] = np.array([o["beat_brightness"] for _, o, _ in buffer], np.float32)
            arrays["repeat_candidate_group"] = np.array([g for _, _, g in buffer], np.int64)
            writer.append(**arrays)
            buffer.clear()

        for frame in reader:
            if (frame.bgr.shape[1], frame.bgr.shape[0]) != profile.resolution:
                raise ValueError("video resolution changed during decode")
            fps = profile.snapshot.get('expected_fps')
            if fps is not None and previous_ms is not None:
                interval = frame.stamp.timestamp_ms - previous_ms
                if interval <= 0:
                    raise ValueError(f'video timestamps must increase at frame {frame.stamp.frame_id}')
                cadence['max_interval_ms'] = max(cadence['max_interval_ms'], interval)
                if abs(interval - 1000 / fps) > 1:
                    cadence['irregular_interval_count'] += 1
                    if cadence['first_irregular_frame'] is None:
                        cadence['first_irregular_frame'] = frame.stamp.frame_id
                        report('Warning: irregular video frame interval; preserving original timestamps. '
                               'Missing visual evidence may require review.')
            previous_ms = frame.stamp.timestamp_ms
            observation = observe_frame(frame, profile, algo, offset)
            if observation["signature"] != previous_signature:
                repeat_group = frame.stamp.frame_id
            else:
                repeated += 1
            previous_signature = observation["signature"]
            count += 1
            now = time.monotonic()
            if now - last_report >= 2:
                report(frame_progress(count, frame.stamp.timestamp_ms, start_ms, end_ms))
                last_report = now
            requested_count += int(in_interval(frame.stamp.timestamp_ms, window['requested']))
            candidate_count += len(observation["scores"])
            buffer.append((frame.stamp, observation, repeat_group))
            if len(buffer) >= algo.chunk_frames:
                flush()
        if buffer:
            flush()
        if not requested_count:
            raise ValueError('no frames in the requested analysis interval')
        report(frame_progress(count, previous_ms, start_ms, end_ms, complete=True))
        report(f"Observation: {count} frames processed; verifying and saving cache")
        # Detect external input mutation before publishing derived evidence.
        if file_hash(song.video) != video_hash:
            raise ValueError("video changed during analysis")
        scope_metadata = ({'analysis_window': window, 'requested_frame_count': requested_count,
                           'auxiliary_frame_count': count - requested_count} if has_context(window) else {})
        capture_cache = capture_writer.commit({**reader.metadata, **scope_metadata})
        metadata = {
            "video_sha256": video_hash, "capture": reader.metadata,
            "capture_cache_id": capture_cache.id, "alignment_offset_px": list(offset),
            "profile": profile.snapshot, "profile_path": str(song.profile),
            "profile_sha256": profile.source_sha256, "asset_sha256": profile.asset_hashes,
            "frame_count": count, "candidate_count": candidate_count,
            "frame_cadence": cadence,
            "exact_repeated_images": repeated,
            "repeat_policy": "provisional exact lane-image equality; motion confirmation pending",
            "score_columns": ["tap_similarity", "head_similarity", "tail_similarity", "body_brightness_fraction"],
            "position_kinds": list(KINDS), "position_unit": "aligned pixels, template top-left",
            **position_error_metadata(profile.snapshot),
            "candidate_id": "f{frame_id}:l{lane}:y{seed_row}",
            "flag_bits": {"clipped": 1, "judgment_effect": 2, "occlusion_unknown": 4},
            "clipping_policy": "template touches viewport edge, or top-truncated seed search "
                               "matches an edgeless bright continuation through the following row",
            "barline_columns": ["frame_id", "aligned_y_px", "brightness"],
            "duration_missing_sentinel": -1, "time_unit": "ms since original first frame PTS",
            **scope_metadata,
        }
        observations = writer.commit(metadata, validate=open_observations)
    return capture_cache, observations, False


def template_shapes(parameters):
    """Optional geometry in observation identity; legacy caches stay usable.

    Shapes come from the same decoded assets used for matching. Keeping them
    in the cache key allows reconstruction without reopening template images.
    """
    shapes = parameters.get('template_shapes')
    if shapes is None:
        return None
    lanes = parameters['profile']['lanes']
    if not isinstance(shapes, list) or len(shapes) != len(lanes):
        raise CacheError('invalid template geometry lane count')
    for shape, lane in zip(shapes, lanes):
        if not isinstance(shape, dict) or set(shape) != set(KINDS):
            raise CacheError('invalid template geometry kinds')
        left, top, right, bottom = lane['match_roi']
        for size in shape.values():
            if (not isinstance(size, list) or len(size) != 2
                    or any(type(v) is not int or v <= 0 for v in size)
                    or size[0] > bottom - top or size[1] > right - left):
                raise CacheError('invalid template geometry dimensions')
    return shapes


def _validate_observation_metadata(key, metadata):
    from .window import validate_window
    if key["stage"] != "observation" or key["algorithm_version"] not in (VERSION, COLOR_VERSION, GREEN_ONLY_VERSION):
        raise CacheError("unsupported observation algorithm version")
    window = key['parameters'].get('analysis_window')
    if window != metadata.get('analysis_window'):
        raise CacheError('observation window differs from cache key')
    if window is not None:
        validate_window(window)
    if metadata['profile'] != key['parameters']['profile']:
        raise CacheError('observation profile differs from cache key')
    if ('profile_sha256' in key['parameters']
            and metadata['profile_sha256'] != key['parameters']['profile_sha256']):
        raise CacheError('observation profile hash differs from cache key')
    template_shapes(key['parameters'])
    expected = position_error_metadata(metadata['profile'])
    fields = ('position_calibration', 'position_error_px', 'position_error_reason')
    if canonical({k: metadata.get(k) for k in fields}) != canonical({k: expected.get(k) for k in fields}):
        raise CacheError('observation position calibration differs from declared profile')


def _open_observations(path: Path) -> Cache:
    from .window import in_interval
    previous_id, previous_ms = -1, -1.0
    count = requested_count = candidates_count = 0

    def check_chunk(manifest, index, chunk):
        nonlocal previous_id, previous_ms, count, requested_count, candidates_count
        metadata = manifest["metadata"]
        if index == 0:
            _validate_observation_metadata(manifest["key"], metadata)
        window = metadata.get('analysis_window')
        lanes = metadata["profile"]["lanes"]
        lane_count = len(lanes)
        roi = lanes[0]["roi"]
        height = roi[3] - roi[1]
        ids, timestamps = chunk["frame_id"], chunk["timestamp_ms"]
        n = len(ids)
        if window is not None:
            if not in_interval(timestamps, window['observation']).all():
                raise CacheError('frames outside declared observation window')
            requested_count += int(in_interval(timestamps, window['requested']).sum())
        if (n == 0 or ids.ndim != 1 or timestamps.shape != (n,)
                or ids[0] < 0 or previous_id >= 0 and ids[0] != previous_id + 1
                or timestamps[0] < previous_ms
                or np.any(np.diff(ids) != 1) or np.any(np.diff(timestamps) < 0)
                or not np.isfinite(timestamps).all()):
            raise CacheError("invalid observation frame timeline")
        try:
            validate_timeline(chunk, metadata["capture"])
        except (ValueError, KeyError, TypeError) as exc:
            raise CacheError(f"invalid observation timeline: {exc}") from exc
        candidates = chunk["candidate_index"]
        m = len(candidates)
        if (candidates.shape != (m, 3) or chunk["scores"].shape != (m, 4)
                or chunk["positions"].shape != (m, 3, 2) or chunk["flags"].shape != (m, 3)
                or not np.isfinite(chunk["scores"]).all() or not np.isfinite(chunk["positions"]).all()
                or candidates.dtype.kind not in "iu" or np.any(~np.isin(candidates[:, 0], ids))
                or np.any(candidates[:, 1] < 0) or np.any(candidates[:, 1] >= lane_count)
                or np.any(candidates[:, 2] < 0) or np.any(candidates[:, 2] >= height)
                or len(np.unique(candidates, axis=0)) != m):
            raise CacheError("invalid observation candidates")
        if (chunk["projection"].shape != (n, lane_count, height)
                or chunk["edge"].shape != (n, lane_count, height)
                or chunk["beat_brightness"].shape != (n,)
                or chunk["repeat_candidate_group"].shape != (n,)
                or np.any(chunk["repeat_candidate_group"] > ids)
                or np.any(chunk["repeat_candidate_group"] < 0)
                or any(not np.isfinite(chunk[name]).all() for name in ("projection", "edge", "beat_brightness", "barlines"))):
            raise CacheError("invalid observation signals")
        if manifest["key"]["algorithm_version"] == GREEN_ONLY_VERSION:
            if "beat_bgr" in chunk:
                raise CacheError("unexpected beat color in legacy observations")
        else:
            color = chunk.get("beat_bgr")
            if (color is None or color.shape != (n, 3) or color.dtype != np.float32
                    or not np.all((0 <= color) & (color <= 255))
                    or not np.array_equal(color[:, 1], chunk["beat_brightness"])):
                raise CacheError("invalid beat color measurements")
        if manifest["key"]["algorithm_version"] == VERSION:
            sides = chunk.get("lane_sides")
            if sides is None or sides.shape != (n, lane_count, height, 2) or sides.dtype != np.uint8:
                raise CacheError("invalid lane side measurements")
        elif "lane_sides" in chunk:
            raise CacheError("unexpected lane sides in legacy observations")
        previous_id, previous_ms = int(ids[-1]), float(timestamps[-1])
        count += n
        candidates_count += m

    cache = Cache(path, validate_chunk=check_chunk)
    metadata = cache.manifest["metadata"]
    if count != metadata["frame_count"] or candidates_count != metadata["candidate_count"]:
        raise CacheError("observation frame count mismatch")
    if metadata.get('analysis_window') is not None and (
            not requested_count or requested_count != metadata.get('requested_frame_count')
            or count - requested_count != metadata.get('auxiliary_frame_count')):
        raise CacheError('observation window frame count mismatch')
    return cache


def open_observations(path: Path) -> Cache:
    try:
        return _open_observations(path)
    except (KeyError, TypeError, ValueError, OSError, IndexError) as exc:
        raise CacheError(f"invalid observations {path}: {exc}") from exc
