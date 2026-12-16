"""Run lifecycle for the video draft."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from . import __version__
from .capture import VERSION as CAPTURE_VERSION, decoder_parameters
from .config import load_algorithm, load_profile, load_song, profile_source
from .contracts import Metadata, STAGES
from .observation import collect, open_observations
from .motion import estimate
from .decode import infer, output_events
from .storage import Cache, digest, file_hash, safe_component, write_json
from .barline_grid import infer_barline_grid
from .window import song_window, has_context, analysis_scope
from .draft import create_draft, save_draft
from .draft_projection import draft_timing_issues, project_draft

EXIT_COMPLETE, EXIT_PARTIAL, EXIT_FAILED = 0, 2, 1


def code_identity():
    root = Path(__file__).parent
    sources = {p.name: file_hash(p) for p in sorted(root.glob("*.py"))}
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=False).stdout.strip() or None
    except OSError:
        commit = None
    return {"package_version": __version__, "git_commit": commit, "source_sha256": digest(sources)}


def attach_cache(cache: Cache, destination: Path):
    destination.mkdir(parents=True)
    shutil.copyfile(cache.path / "manifest.json", destination / "manifest.json")
    for chunk in cache.manifest["chunks"]:
        source, target = cache.path / chunk["file"], destination / chunk["file"]
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)


class DraftInputs:
    """Share one read of each run's selected arrays across the draft checks."""

    def __init__(self, cache, columns=None):
        self.id, self.manifest = cache.id, cache.manifest
        self.parts = tuple(cache.chunks(columns=columns))

    def chunks(self):
        return iter(self.parts)


def execute(config_path: Path, *, output_root: Path = Path("out"),
            cache_root: Path | None = None, observation_cache: Path | None = None, progress=None) -> tuple[int, Path]:
    report = progress or (lambda message: None)
    report("Preparing project")
    song = load_song(config_path)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:12]
    root = output_root / safe_component(song.title) / safe_component(song.difficulty) / run_id
    root = root / ".ez2rc"
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    run = {"format": "ez2rc.run", "schema_version": 3, "run_id": run_id, "status": "running",
           "command": "reconstruct" if observation_cache is not None else "extract",
           "code": code_identity(), "settings": song.snapshot(), "algorithm": None,
           "input": {}, "stages": {s: {"status": "pending"} for s in STAGES},
           "cost": {}, "failure": None}
    write_json(root / "run.json", run)
    active = "preflight"
    try:
        algorithm = load_algorithm(song.algorithm)
        run["algorithm"] = asdict(algorithm)
        active = "observation"
        run["stages"]["observation"]["status"] = "running"
        write_json(root / "run.json", run)
        if observation_cache is None:
            active = "preflight"
            profile = load_profile(song.profile)
            run["input"]["asset_sha256"] = profile.asset_hashes
            active = "observation"
            observations, reused = collect(song, profile, algorithm, cache_root or output_root / ".cache", progress=report)
        else:
            report("Loading observation cache")
            observations = open_observations(observation_cache)
            meta = observations.manifest["metadata"]
            params = observations.manifest["key"]["parameters"]
            if params["algorithm"] != algorithm.observation_parameters():
                raise ValueError("observation settings changed; run extract to regenerate observations")
            # Reconstruct needs no video or image assets. If a profile file is
            # present, do not silently accept geometry edits against old evidence.
            if profile_source(song.profile).is_file() and file_hash(profile_source(song.profile)) != meta["profile_sha256"]:
                raise ValueError("recording profile changed; run extract again")
            if song.video.is_file() and file_hash(song.video) != meta["video_sha256"]:
                raise ValueError("video content changed; run extract again")
            for lane_id, lane in enumerate(meta["profile"]["lanes"]):
                for kind, filename in lane["templates"].items():
                    asset = (song.profile.parent / filename).resolve()
                    if asset.is_file() and file_hash(asset) != meta["asset_sha256"][f"lane{lane_id}.{kind}"]:
                        raise ValueError("template content changed; run extract again")
            window = song_window(song)
            declared_window = window if has_context(window) else None
            expected = {'start_ms': song.start_ms, 'end_ms': song.end_ms,
                        'timestamp_policy': algorithm.timestamp_policy, 'video_sha256': meta['video_sha256']}
            if parent := meta.get('capture_cache_id'):
                # Recover the original interval identity from the recorded decoder.
                # Legacy observations already contain every frame's PTS.
                original = meta['capture']
                legacy = {**decoder_parameters(), 'version': original['decoder_version'],
                          'libraries': original['libraries'], **expected}
                if declared_window is not None:
                    legacy['analysis_window'] = declared_window
                key = {'stage': 'capture', 'algorithm_version': CAPTURE_VERSION,
                       'parameters': legacy, 'parents': []}
                if observations.manifest['key']['parents'] != [parent] or digest(key) != parent:
                    raise ValueError('legacy observation interval differs from the configuration')
            elif any(params.get(k) != v for k, v in expected.items()):
                raise ValueError("analysis interval differs from the configuration")
            if params.get('analysis_window') != declared_window:
                raise ValueError("analysis interval differs from the configuration")
            reused = True
        report("Observation complete" + (" (cache reused)" if reused else ""))
        meta = observations.manifest["metadata"]
        if meta.get("frame_cadence", {}).get("irregular_interval_count", 0):
            run["warnings"] = [{"code": "irregular_frame_intervals", **meta["frame_cadence"],
                                "message": "Original timestamps preserved; review missing visual evidence."}]
        run["input"] = {"video_sha256": meta["video_sha256"], "asset_sha256": meta["asset_sha256"],
                        "capture": meta["capture"], "profile": meta["profile"],
                        "profile_sha256": meta["profile_sha256"]}
        if has_context(song_window(song)):
            run['input']['analysis_window'] = song_window(song)
        run["cost"]["observation_seconds"] = time.monotonic() - started
        run["stages"]["observation"] = {"status": "complete", "cache_id": observations.id, "reused": reused,
                                        "algorithm_version": observations.manifest["key"]["algorithm_version"]}
        attach_cache(observations, root / "artifacts/observations")
        motion = None
        for active in ("motion", "decode"):
            report(f"{active}: processing")
            run["stages"][active]["status"] = "running"
            write_json(root / "run.json", run)
            stage_started = time.monotonic()
            if active == "motion":
                cache, reused = estimate(observations, algorithm.motion, cache_root or output_root / ".cache", progress=progress)
                motion = cache
            else:
                cache, reused = infer(observations, motion, algorithm.evidence, algorithm.decode, cache_root or output_root / ".cache", progress=progress)
                decoded = cache
            run["cost"][f"{active}_seconds"] = time.monotonic() - stage_started
            run["stages"][active] = {"status": "complete", "cache_id": cache.id, "reused": reused,
                                      "algorithm_version": cache.manifest["key"]["algorithm_version"],
                                      "parents": cache.manifest["key"]["parents"],
                                      "artifact_ref": f"artifacts/{active}/manifest.json"}
            attach_cache(cache, root / "artifacts" / active)
            report(f"{active}: complete" + (" (cache reused)" if reused else ""))
        active = "timing"
        report("timing: processing")
        # Only the timing pass needs the full song in memory. Exclude the
        # repeat ledger and legacy arrays that no longer feed the draft.
        fields = observations.manifest['chunks'][0]['arrays']
        columns = [name for name in fields if name not in
                   ('duration_ms', 'pts_valid', 'repeat_candidate_group', 'barlines')]
        observations = DraftInputs(observations, columns)
        motion = DraftInputs(motion)
        decoded = DraftInputs(decoded)
        scope_ref, scope = None, None
        if has_context(song_window(song)):
            scope = analysis_scope(observations, motion, decoded, song_window(song))
            scope_ref = 'artifacts/analysis-scope.json'
            write_json(root / scope_ref, scope)
            run['analysis_scope_ref'] = scope_ref
        report("timing: inferring barline grid")
        barlines = infer_barline_grid(observations, motion, song.bpm)
        barline_ref = 'artifacts/barline-grid.json'
        write_json(root / barline_ref, barlines)
        profile = meta["profile"]
        metadata = Metadata(profile["game"], profile["mode"], len(profile["lanes"]), song.title, song.difficulty)
        report("timing: projecting editable draft")
        draft_projection = project_draft(observations, motion, decoded, barlines, analysis_scope=scope)
        active = "export"
        write_json(root / "artifacts/events.json", {
            "format": "ez2rc.events", "schema_version": 3,
            "observation_ref": "artifacts/observations/manifest.json",
            "motion_ref": "artifacts/motion/manifest.json", "decode_ref": "artifacts/decode/manifest.json",
            "analysis_scope_ref": scope_ref, "events": output_events(decoded, scope)})
        draft = create_draft(draft_projection, asdict(metadata), song.bpm,
                            {'video': str(song.video), 'video_sha256': meta['video_sha256'],
                             'alignment_offset_px': meta.get('alignment_offset_px'),
                             'lane_rois': [lane['roi'] for lane in meta['profile']['lanes']],
                             'timestamp_policy': meta['capture'].get('timestamp_policy', 'strict'),
                             'run_id': run_id, 'code': run['code'],
                             'observation_cache_id': observations.id, 'motion_cache_id': motion.id,
                             'decode_cache_id': decoded.id,
                             'analysis_window': song_window(song)})
        report("export: saving draft")
        save_draft(root / 'draft.json', draft)
        report("export: writing review")
        from .picture import IMAGE_NAME, write_picture
        count = write_picture(root.parent / IMAGE_NAME, draft)
        run['picture'] = {'path': '../' + IMAGE_NAME, 'pending_choices': count}
        if count and observation_cache is None:
            from .photos import photo_folder, write_photos
            folder = photo_folder(draft)
            try:
                photos, missing = write_photos(root.parent / folder, draft, progress=report)
                run['picture'].update(photos=photos, folder=folder, missing_items=missing)
            except (OSError, ValueError) as exc:
                run['picture']['photo_error'] = str(exc)
        issues = draft_timing_issues(draft)
        run['draft'] = {'path': 'draft.json', 'notes': len(draft['notes']), 'timing_issues': issues,
                        'unresolved': sum(n['status'] == 'unresolved' for n in draft['notes'])}
        run['stages']['timing'] = {'status': 'pending' if issues else 'complete',
                                   'barline_grid_ref': barline_ref, 'barline_grid_status': barlines['status']}
        run['status'] = 'partial' if issues or count else 'complete'
        run["stages"]["export"] = {"status": "complete"}
        result = EXIT_COMPLETE if run["status"] == "complete" else EXIT_PARTIAL
    except (OSError, ValueError, RuntimeError) as exc:
        run["status"] = "failed"
        run["failure"] = {"stage": active, "type": type(exc).__name__, "message": str(exc)}
        from .difference_constraints import ConstraintConflict
        if isinstance(exc,ConstraintConflict):
            from .contracts import ratio
            conflict_ref='artifacts/coordinate-conflict.json'
            write_json(root/conflict_ref,{'format':'ez2rc.coordinate-conflict','schema_version':1,
                'edges':[{**edge,'upper':ratio(edge['upper'])} for edge in exc.edges]})
            run['failure']['evidence_ref']=conflict_ref
        if active in run["stages"]:
            run["stages"][active] = {"status": "failed"}
        for stage in run["stages"].values():
            if stage["status"] == "running":
                stage["status"] = "interrupted"
        result = EXIT_FAILED
    run["cost"]["elapsed_seconds"] = time.monotonic() - started
    write_json(root / "run.json", run)
    return result, root
