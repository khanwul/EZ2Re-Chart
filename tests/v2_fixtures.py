"""Procedural lossless VFR frames; no external media needed."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np

from ez2rc.v2.capture import Frame, Stamp
from ez2rc.v2.config import Lane


def top_edge_scene(*, endpoint=False, top=0, offset=(0, 0), body_end=45, frame_id=0):
    """A horizontal body texture with a weak interior correlation maximum.

    The endpoint has visible vertical edges. Its attenuated texture in the
    body gives the same template a strong interior maximum without those edges.
    Neither image nor template comes from game media.
    """
    base = np.tile(np.array([40, 70, 100, 140, 200, 220, 220, 200, 140, 100, 70, 40],
                            float)[None, :, None], (12, 1, 3))
    detail = np.array([-20, 20, -16, 17, -22, 23, -18, 16, -13, 22, -23, 18])[:, None, None]
    template = (base + detail).astype(np.uint8)
    body = np.tile(base[0], (body_end, 1, 1))
    body[4:16] = base + detail * (.15 if not endpoint else 1.)
    image = np.zeros((110, 60, 3), np.uint8)
    dx, dy = offset
    image[top + dy:top + dy + body_end, 12 + dx:24 + dx] = body
    lane = Lane((12, top, 24, top + 70), (12, top, 24, top + 70), 'gray',
                {kind: template.copy() for kind in ('tap', 'head', 'tail')})
    profile = SimpleNamespace(lanes=[lane], effect_top=top + 65,
                              beat_roi=(0, 95, 5, 100), lane_count=1)
    stamp = Stamp(frame_id, 1000 + frame_id * 17, Fraction(1, 1000), frame_id * 17.,
                  'container_pts', None)
    return Frame(stamp, image), profile


def fixture(root: Path, *, translated=(0, 0), weak=False):
    template = np.random.default_rng(42).integers(80, 240, (7, 16, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "note.png"), template)
    profile = '''schema_version = 1
id = "synthetic"
game = "synthetic"
mode = "2k"
resolution = [96, 96]
judge_y = 72.0
effect_top = 65.0
beat_roi = [5, 80, 10, 85]
[alignment]
band = [20, 70, 61, 76]
max_shift_px = 8
'''
    for kind in ("tap", "head", "tail"):
        profile += f'''[calibration.{kind}]
detection_reference = "template_top"
status = "unverified"
version = "test"
'''
    for left in (20, 40):
        profile += f'''[[lanes]]
roi = [{left}, 0, {left + 20}, 70]
match_roi = [{left - 2}, 0, {left + 22}, 70]
channel = "gray"
[lanes.templates]
tap = "note.png"
head = "note.png"
tail = "note.png"
'''
    (root / "profile.toml").write_text(profile)
    (root / "algo.toml").write_text("schema_version = 1\nchunk_frames = 2\n")
    song = root / "song.toml"
    song.write_text('''schema_version = 1
[input]
video = "video.mkv"
profile = "profile.toml"
[metadata]
title = "Synthetic"
difficulty = "SHD"
[timing]
mode = "fixed"
bpm = "191.910"
[algorithm]
config = "algo.toml"
''')
    pts = [1000, 1017, 1033, 1083, 1100, 1133]
    dx, dy = translated
    with av.open(str(root / "video.mkv"), "w") as container:
        stream = container.add_stream("ffv1", rate=60)
        stream.width = stream.height = 96
        stream.pix_fmt = "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i, timestamp in enumerate(pts):
            image = np.zeros((96, 96, 3), np.uint8)
            image[70 + dy:76 + dy, 20 + dx:61 + dx] = (220, 120, 20)
            y = [10, 18, 26, 26, 42, 55][i] + dy
            patch = (template * 0.22).astype(np.uint8) if weak else template
            image[y:y + 7, 22 + dx:38 + dx] = patch
            image[80 + dy:85 + dy, 5 + dx:10 + dx, 1] = 100 if i % 2 else 10
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return song, pts


def moving_taps(root):
    """Distinct procedural templates and two independently moving lanes."""
    song, _ = fixture(root)
    rng = np.random.default_rng(19)
    for kind in ('head', 'tail'):
        cv2.imwrite(str(root / f'{kind}.png'), rng.integers(50, 240, (7, 16, 3), dtype=np.uint8))
    profile = (root / 'profile.toml').read_text().replace('status = "unverified"',
        'status = "verified"\noffset_px = 0.0\nerror_px = 0.0')
    profile = profile.replace('head = "note.png"', 'head = "head.png"').replace('tail = "note.png"', 'tail = "tail.png"')
    (root / 'profile.toml').write_text(profile)
    template = cv2.imread(str(root / 'note.png'))
    (root / 'video.mkv').unlink()
    with av.open(str(root / 'video.mkv'), 'w') as container:
        stream = container.add_stream('ffv1', rate=50)
        stream.width = stream.height = 96
        stream.pix_fmt = 'bgr0'
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(42):
            image = np.zeros((96, 96, 3), np.uint8)
            image[70:76, 20:61] = (220, 120, 20)
            for x, shift in ((22, 0), (42, 13)):
                for gap in (0, 42, 93, 157):
                    y = 10 + 3 * i - shift - gap
                    if 0 <= y and y + 7 <= 70:
                        image[y:y + 7, x:x + 16] = template
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts, frame.time_base = 1000 + i * 20, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return song


def marked_video(root, *, longnotes=False, translated=(0, 0), bar_entries=(6,26,46,66,86,106)):
    song=moving_taps(root)
    text=song.read_text().replace('bpm = "191.910"','bpm = "150"')
    song.write_text(text)
    template=cv2.imread(str(root/'note.png'))
    heads=cv2.imread(str(root/'head.png'))
    tails=cv2.imread(str(root/'tail.png'))
    (root/'video.mkv').unlink()
    with av.open(str(root/'video.mkv'),'w') as container:
        stream=container.add_stream('ffv1',rate=50)
        stream.width=stream.height=96;stream.pix_fmt='bgr0'
        stream.time_base=stream.codec_context.time_base=Fraction(1,1000)
        for frame_id in range(126):
            image=np.zeros((96,96,3),np.uint8);image[70:76,20:61]=(220,120,20)
            for entry in bar_entries:
                y=3*(frame_id-entry)
                if 0<=y<65:image[y,20:60]=70
            for lane,q in ((0,120),(1,135),(0,180),(1,255),(0,300),(1,375)):
                y=3*frame_id+72-q
                duration={180:60,255:90}.get(q) if longnotes else None
                left,right=22+lane*20,38+lane*20
                if duration is None:
                    if 0<=y and y+7<=65:image[y:y+7,left:right]=template
                else:
                    tail=y-duration
                    lower,upper=max(0,tail+7),min(65,y)
                    if lower<upper:image[lower:upper,left:right]=100
                    for top,patch in ((y,heads),(tail,tails)):
                        if 0<=top and top+7<=65:image[top:top+7,left:right]=patch
            if translated != (0, 0):
                dx, dy = translated
                image = cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (96, 96))
            frame=av.VideoFrame.from_ndarray(image,format='bgr24')
            frame.pts,frame.time_base=frame_id*20,Fraction(1,1000)
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    return song
