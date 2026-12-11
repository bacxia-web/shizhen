"""Supplement scene and sound proposals with on-device facial change windows."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from time import monotonic

import numpy as np

from video_io import iter_frames_at
from vision import PortraitVision, resize_rgb_bilinear


MODEL = Path(__file__).with_name('models') / 'face_landmarker.task'
# A sparse sample of the dense mesh covering brows, lids, irises, lips, and cheeks.
REGIONS = [33, 133, 159, 145, 160, 144, 263, 362, 386, 374, 385, 380,
           70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
           61, 291, 13, 14, 0, 17, 78, 308, 82, 312,
           50, 101, 205, 123, 280, 330, 425, 352, 468, 473]


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0., min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2))
    ih = max(0., min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    intersection = iw * ih
    return intersection / max(.000001, aw * ah + bw * bh - intersection)


class FaceReader:
    """Read local facial geometry on the original time line; no model means no proposals."""
    def __init__(self, video=False):
        self.video = video
        self.backend = 'unavailable'
        self.error = None
        self._model = self._detector = None
        self._last_detection = -10_000_000
        self._tracked_boxes = []

    def __enter__(self):
        try:
            import mediapipe as mp
            if not MODEL.is_file():
                raise FileNotFoundError(MODEL.name)
            self._mp = mp
            # Use independent images: distinct faces and overlapping crops share one PTS.
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=4,
                min_face_detection_confidence=.24, min_face_presence_confidence=.32,
                output_face_blendshapes=True)
            self._model = mp.tasks.vision.FaceLandmarker.create_from_options(options)
            self.backend = 'MediaPipe Face Landmarker'
            try:
                self._detector = PortraitVision(intra_threads=2)
            except (OSError, RuntimeError, ValueError):
                pass
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.error = str(exc).splitlines()[0][:180]
        return self

    def __exit__(self, *args):
        if self._model is not None:
            self._model.close()
            self._model = None

    def _mesh(self, rgb, x0, y0, width, height):
        mp = self._mp
        result = self._model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=np.ascontiguousarray(rgb)))
        output = []
        ch, cw = rgb.shape[:2]
        for face, blend in zip(result.face_landmarks, result.face_blendshapes):
            xyz = np.array([(v.x, v.y, v.z) for v in face], dtype=np.float32)
            xyz *= (cw, ch, cw)
            xyz += (x0, y0, 0)
            eye_center = (xyz[33] + xyz[263]) * .5
            across = xyz[263] - xyz[33]
            eye_width = max(1., float(np.linalg.norm(across)))
            across /= eye_width
            down = xyz[2] - xyz[10]
            down -= np.dot(down, across) * across
            down /= max(1., float(np.linalg.norm(down)))
            aligned = (xyz[REGIONS] - eye_center) @ np.stack((across, down), axis=1) / eye_width
            xyz /= (width, height, width)
            lo, hi = np.clip(xyz[:, :2].min(axis=0), 0, 1), np.clip(xyz[:, :2].max(axis=0), 0, 1)
            size = hi - lo
            if np.min(size) <= 0:
                continue
            coefficients = np.array([b.score for b in blend], dtype=np.float32)
            # The task emits accepted observations rather than a calibrated face probability.
            output.append(dict(box=tuple(float(v) for v in (*((lo + hi) / 2), *size)),
                               shape=aligned, landmarks=xyz, blend=coefficients, confidence=1.0))
        return output

    def read(self, rgb, pts_us, boxes=None):
        if self._model is None:
            return []
        h, w = rgb.shape[:2]
        try:
            refresh = (not self.video or pts_us - self._last_detection >= 375_000
                       or pts_us <= self._last_detection)
            if boxes is None and self._detector is not None and refresh:
                scale = min(1., 640 / max(w, h))
                probe = resize_rgb_bilinear(rgb, max(1, round(w * scale)), max(1, round(h * scale)))
                ph, pw = probe.shape[:2]
                detected = self._detector.detect_faces(probe)
                boxes = [((f.x + f.width / 2) / pw, (f.y + f.height / 2) / ph,
                          f.width / pw, f.height / ph) for f in detected]
            if boxes is None:
                boxes = self._tracked_boxes if self.video else []
            if refresh:
                self._last_detection = pts_us
            faces = []
            for cx, cy, bw, bh in sorted(boxes, key=lambda b: -b[2] * b[3])[:4]:
                for margin in (1.55, 1.25, 1.85):
                    half = max(bw * w, bh * h) * margin / 2
                    l, r = max(0, round(cx * w - half)), min(w, round(cx * w + half))
                    t, b = max(0, round(cy * h - half)), min(h, round(cy * h + half))
                    if r - l < 16 or b - t < 16:
                        continue
                    found = self._mesh(rgb[t:b, l:r], l, t, w, h)
                    matching = [f for f in found if _overlap((cx, cy, bw, bh), f['box']) >= .12]
                    if matching:
                        face = max(matching, key=lambda f: _overlap((cx, cy, bw, bh), f['box']))
                        if not any(_overlap(face['box'], f['box']) > .40 for f in faces):
                            faces.append(face)
                        break
            if not faces and (refresh or not self.video):
                faces = self._mesh(rgb, 0, 0, w, h)
            if self.video:
                # Retain an unmatched face briefly to allow one noisy mesh detection to recover.
                self._tracked_boxes = [f['box'] for f in faces] or list(boxes)
            return faces
        except (RuntimeError, ValueError, OSError) as exc:
            self.error = str(exc).splitlines()[0][:180]
            return []


@dataclass
class Track:
    id: int
    box: tuple
    times: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    camera: list = field(default_factory=list)
    shapes: list = field(default_factory=list)
    blends: list = field(default_factory=list)

    def observe(self, t, face, camera=(0., 0.)):
        self.box = face['box']
        self.times.append(t)
        self.boxes.append(face['box'])
        self.camera.append(camera)
        self.shapes.append(face['shape'])
        self.blends.append(face['blend'])


def _track_windows(track, end):
    if len(track.times) < 4:
        return []
    times = np.asarray(track.times)
    shapes, blends = np.stack(track.shapes), np.stack(track.blends)
    # Compare against this person's recent state, independently for every shot.
    # A short median suppresses isolated landmark noise without requiring a named emotion.
    nearby = np.searchsorted(times, times - .48)
    prev = np.maximum(0, np.arange(len(times)) - 1)
    feature = .5 * (blends + blends[prev])
    geometry = .5 * (shapes + shapes[prev])
    b_delta = np.abs(feature - feature[nearby])
    g_delta = np.linalg.norm(geometry - geometry[nearby], axis=2)
    # Use a few strongly changing features; averaging all 52 dilutes a single brow/eye change.
    b_motion = np.sort(b_delta, axis=1)[:, -5:].mean(axis=1)
    g_motion = np.sort(g_delta, axis=1)[:, -8:].mean(axis=1)
    # Large rotations can make an aligned mesh jitter. Bound its contribution.
    # A low-activity period just before a subtle change is a better reference than
    # the whole track, which might begin with laughing, rapid turning or occlusion.
    change = .65 * b_motion + .35 * np.minimum(1., g_motion / .20)
    baseline = np.empty(len(times))
    for i, t in enumerate(times):
        start, stop = np.searchsorted(times, (t - 2., t - .35))
        history = change[start:stop]
        baseline[i] = np.quantile(history, .35) if len(history) >= 3 else .15
    prominence = np.maximum(0., change - baseline)
    boxes = np.asarray(track.boxes)
    camera = np.asarray(track.camera) if len(track.camera) == len(times) else np.zeros((len(times), 2))
    positions = boxes[:, :2] - camera
    shift = np.linalg.norm((positions - positions[nearby]) / np.maximum(.06, boxes[:, 2:]), axis=1)
    # A turn or lean and a facial change co-occurring in the same person are
    # stronger than either alone. Subtract common camera translation first.
    corroborated = np.minimum(1., shift) * np.minimum(1., change / .25)
    merit = .43 * change + .37 * prominence + .35 * corroborated
    good = (times - times[0] >= .30) & (change >= .1) & ((prominence > .055) | (corroborated > .32))
    group = f'人物轨迹 {track.id}'
    windows = []
    for i in np.argsort(-merit):
        if not good[i]:
            continue
        center = float(times[i])
        if any(abs(center - x['center']) < 1.4 for x in windows):
            continue
        left = max(0., float(times[0]) - .3, center - 1.0)
        right = min(end, float(times[-1]) + .3, center + .65)
        windows.append(dict(kind='expression_change', start=left, end=right, center=center,
                            strength=round(float(.97 * merit[i] / (.28 + merit[i])), 4),
                            reason=f'{group}，前后眼眉、嘴形或面部轮廓发生变化，回看变化前后',
                            track_id=track.id, box=track.boxes[i]))
    # Long steady intervals deserve representation even if none of their changes crosses a gate.
    quiet = (change <= min(.18, max(.045, np.quantile(change, .30)))) & (shift < .22)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    for start, stop in zip(edges[::2], edges[1::2]):
        if times[stop - 1] - times[start] < 1.0:
            continue
        middle = (start + stop - 1) // 2
        center = float(times[middle])
        windows.append(dict(kind='expression_still', start=max(0.,center-.4), end=min(end,center+.4),
                            center=center, strength=round(min(.82, .48 + (times[stop-1]-times[start]) * .035), 4),
                            reason=f'{group}，可见神态持续稳定，保留安静取景',
                            track_id=track.id, box=track.boxes[middle]))
    return windows


def _select_windows(windows, duration):
    # Bound native-rate work while preserving geographical spread along the time line.
    budget = max(2, min(100, math.ceil(duration / 16)))
    result = []
    def take(items, limit):
        pool = list(items)
        while pool and len(result) < limit:
            def priority(w):
                gap = min((abs(v['center']-w['center']) for v in result), default=duration)
                return w['strength'] + .08 * min(1., gap / max(3., duration / budget))
            peak = max(pool, key=priority)
            result.append(peak)
            pool = [w for w in pool if w['end'] < peak['start'] or w['start'] > peak['end']]
    changes = [w for w in windows if w['kind'] == 'expression_change']
    still = [w for w in windows if w['kind'] == 'expression_still']
    reserve = max(1, budget // 5) if still else 0
    take(changes, budget - reserve)
    def available(items):
        return [w for w in items if all(w['end'] < q['start'] or w['start'] > q['end'] for q in result)]
    take(available(still), budget)
    take(available(changes), budget)
    for w in result:
        # Two simultaneous reactions use one source-frame window. Keep both
        # faces and their time-local boxes so a secondary person's reaction survives.
        related = sorted((v for v in windows if w['start'] <= v['center'] <= w['end']),
                         key=lambda v: -v['strength'])
        people = {w['track_id']: dict(track_id=w['track_id'], box=w['box'], center=w['center'])}
        for v in related:
            people.setdefault(v['track_id'], dict(track_id=v['track_id'], box=v['box'], center=v['center']))
        w['people'] = list(people.values())
    return sorted(result, key=lambda w: w['center'])


def scan_expressions(meta, progress=None, on_frame=None):
    started = monotonic()
    end = max(0., meta.end_us / 1_000_000)
    step = max(125_000, meta.frame_us)
    audit = dict(backend='unavailable', requested_hz=round(1_000_000 / step, 3), frames=0,
                 face_frames=0, tracks=0, proposed=0, windows=0, reviewed_seconds=0., elapsed=0.)
    with FaceReader(video=True) as reader:
        audit['backend'] = reader.backend
        if reader.backend == 'unavailable':
            audit['reason'] = reader.error
            return [], audit
        tracks, active = [], []
        previous_grid = None
        previous_motion_image = None
        camera = np.zeros(2)
        import cv2  # Installed alongside the active MediaPipe Tasks backend.
        hann = cv2.createHanningWindow((80, 48), cv2.CV_32F)
        previous_t = None
        for _, pts_us, rgb in iter_frames_at(meta, range(0, meta.end_us + 1, step), 640):
            if pts_us == previous_t:
                continue
            previous_t = pts_us
            t = pts_us / 1_000_000
            grid = resize_rgb_bilinear(rgb, 12, 12).astype(np.float32) / 255
            motion_image = resize_rgb_bilinear(rgb, 80, 48).mean(axis=2, dtype=np.float32)
            if previous_grid is not None and float(np.abs(grid-previous_grid).mean()) > .18:
                active = []
                reader._tracked_boxes = []
                reader._last_detection = -10_000_000
                camera.fill(0)
            elif previous_motion_image is not None:
                shift, agreement = cv2.phaseCorrelate(previous_motion_image, motion_image, hann)
                translation = np.asarray(shift) / (80, 48)
                if agreement >= .30 and np.max(np.abs(translation)) < .20:
                    camera += translation
            previous_grid, previous_motion_image = grid, motion_image
            faces = reader.read(rgb, pts_us)
            audit['frames'] += 1
            audit['face_frames'] += bool(faces)
            if on_frame:
                on_frame(pts_us, rgb)
            active = [a for a in active if t - a.times[-1] <= .43]
            pairs = sorted(((_overlap(f['box'], a.box), i, a.id) for i, f in enumerate(faces)
                            for a in active), reverse=True)
            by_id = {a.id: a for a in active}
            assigned, used = set(), set()
            for overlap, index, track_id in pairs:
                if overlap < .18:
                    break
                if index not in assigned and track_id not in used:
                    by_id[track_id].observe(t, faces[index], tuple(camera))
                    assigned.add(index)
                    used.add(track_id)
            for i, face in enumerate(faces):
                if i not in assigned:
                    track = Track(len(tracks) + 1, face['box'])
                    track.observe(t, face, tuple(camera))
                    tracks.append(track)
                    active.append(track)
            if progress and (audit['frames'] == 1 or audit['frames'] % 24 == 0):
                progress(min(99., t / max(.01, end) * 100), '正在扫描人物神态变化与稳定取景')
        raw = [w for track in tracks for w in _track_windows(track, end)]
        selected = _select_windows(raw, end)
        audit.update(tracks=len(tracks), proposed=len(raw), windows=len(selected),
                     reviewed_seconds=round(sum(w['end']-w['start'] for w in selected), 2),
                     elapsed=round(monotonic()-started, 3))
        admitted = {(w['track_id'], w['center']) for w in selected}
        audit['triggers'] = [dict(center=round(w['center'], 4), start=round(w['start'], 4),
                                  end=round(w['end'], 4), kind=w['kind'], track_id=w['track_id'],
                                  strength=w['strength'], selected=(w['track_id'], w['center']) in admitted)
                             for w in raw]
        if reader.error:
            audit['reason'] = reader.error
        return selected, audit
