"""Native-rate visual review of nominated windows. All keys are source display PTS."""
from __future__ import annotations

import math

import av
import numpy as np

from video_io import _frame_to_rgb, _video_reader
from vision import resize_rgb_bilinear, rgb_to_gray

SECOND = 1_000_000


def _decode_windows(meta, bounds):
    """Seek once per disjoint interval; never synthesize timestamps from nominal FPS."""
    merged = []
    for lo, hi in sorted(bounds):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    with _video_reader(meta) as (container, stream):
        tb = float(stream.time_base)
        start = stream.start_time or 0
        for lo, hi in merged:
            pos = start + int(lo / (SECOND * tb))
            try:
                container.seek(pos, stream=stream, backward=True, any_frame=False)
            except av.error.FFmpegError:
                container.seek(start, stream=stream, backward=True)
            previous = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                pts = round((frame.pts - start) * tb * SECOND)
                if pts > hi:
                    break
                if pts < lo or pts == previous:
                    continue
                previous = pts
                yield pts, _frame_to_rgb(frame, meta.rotation, 960)


def _mesh_regions(points, aspect):
    # Use a head-attached 3D coordinate system; a rigid head turn alone should
    # not look like an expression. MediaPipe depth uses the image width scale.
    coords = np.asarray(points, dtype=float).copy()
    coords[:, 1] /= aspect
    across = coords[263] - coords[33]
    eye_span = max(.001, np.linalg.norm(across))
    across /= eye_span
    down = coords[152] - coords[10]
    down -= across * np.dot(down, across)
    down /= max(.001, np.linalg.norm(down))
    forward = np.cross(across, down)
    mesh = (coords - .5 * (coords[33] + coords[263])) @ np.stack((across, down, forward)).T / eye_span
    cheek = []
    for upper, jaw, lip, center, malar in [(127, 172, 61, 205, 50), (356, 397, 291, 425, 280)]:
        normal = np.cross(mesh[jaw] - mesh[upper], mesh[lip] - mesh[upper])
        normal /= max(.001, np.linalg.norm(normal))
        # Relative cheek relief is an estimate from the monocular face mesh,
        # not a physical measurement or an emotion label.
        cheek.extend(np.abs((mesh[[center, malar]] - mesh[upper]) @ normal))
    eyes = mesh[[159, 145, 153, 386, 374, 380, 105, 107, 334, 336]]
    lips = mesh[[61, 291, 13, 14, 0, 17, 80, 310]]
    return eyes.flatten(), lips.flatten(), np.asarray(cheek)


def _measure(face, rgb):
    h, w = rgb.shape[:2]
    cx, cy, bw, bh = face['box']
    x0, x1 = max(0, int((cx - bw * .48) * w)), min(w, math.ceil((cx + bw * .48) * w))
    y0, y1 = max(0, int((cy - bh * .42) * h)), min(h, math.ceil((cy + bh * .40) * h))
    crop = rgb[y0:y1, x0:x1]
    if min(crop.shape[:2]) < 4:
        return None
    gray = rgb_to_gray(resize_rgb_bilinear(crop, 64, 64))
    detail = (np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()) / 2
    clarity = float(np.clip(np.log1p(detail) / np.log(16), 0, 1))
    exposure = float(np.mean((gray > 13) & (gray < 246)))
    blend = np.asarray(face['blend'], dtype=float)
    if blend.shape != (52,) or not np.isfinite(blend).all():
        return None
    eyes, lips, cheek = _mesh_regions(face['landmarks'], w / h)
    # Image-space eyelid gap relative to the width of each individual eye.
    xy = np.asarray(face['landmarks'])[:, :2] * (w, h)
    eye_width = np.linalg.norm(xy[[263, 33]] - xy[[362, 133]], axis=1)
    eye_gap = np.linalg.norm(xy[[386, 159]] - xy[[374, 145]], axis=1)
    eye_aperture = eye_gap / np.maximum(eye_width, 1.)
    # Regions contribute comparable energy despite differing numbers of landmarks.
    geometry = np.concatenate([2.2 * eyes / np.sqrt(eyes.size), 3 * lips / np.sqrt(lips.size),
                               4 * cheek / np.sqrt(cheek.size)])
    features = np.r_[blend[1:] / 2.5, geometry]
    if not np.isfinite(features).all():
        return None
    color_grid = resize_rgb_bilinear(crop, 6, 6).astype(np.float32) / 255
    return dict(box=tuple(float(k) for k in face['box']), features=features, color_grid=color_grid,
                cheeks=cheek, blend=blend, eye_aperture=eye_aperture, quality=.68 * clarity + .32 * exposure)


def _box_gap(a, b):
    dist = np.linalg.norm(np.subtract(a[:2], b[:2]) / np.maximum(a[2:], b[2:]))
    size = abs(math.log(max(a[2] * a[3], .0001) / max(b[2] * b[3], .0001)))
    return float(dist + .35 * size)


def _scene_cut(previous, current):
    if previous is None:
        return False
    delta = np.abs(current - previous)
    shift = float(delta.mean())
    changed_area = float((delta.mean(axis=2) > .14).mean())
    return shift > .23 or (shift > .14 and changed_area > .52)


def _tracks(rows, cuts=()):
    tracks = []
    last_cut = -1
    for t, faces in rows:
        if t in cuts:
            last_cut = t
        open_faces = set(range(len(faces)))
        open_tracks = {i for i, tr in enumerate(tracks) if tr[-1][0] >= last_cut and t - tr[-1][0] <= 260_000}
        pairs = sorted((_box_gap(tracks[i][-1][1]['box'], faces[j]['box']), i, j)
                       for i in open_tracks for j in open_faces)
        for cost, i, j in pairs:
            if cost < .88 and i in open_tracks and j in open_faces:
                # A cut on a fixed background can change the face in the same
                # position. Reject a large discontinuity in local appearance too.
                before = tracks[i][-1][1]['color_grid']
                if float(np.mean(np.abs(before - faces[j]['color_grid']))) > .23:
                    continue
                tracks[i].append((t, faces[j]))
                open_tracks.remove(i)
                open_faces.remove(j)
        tracks.extend([[(t, faces[j])] for j in sorted(open_faces)])
    return [tr for tr in tracks if len(tr) >= 3 and tr[-1][0] - tr[0][0] >= 100_000]


def _brief_blinks(t, aperture, blend, action_support):
    """Bracket a brief bilateral closure with real open frames of the same track."""
    blink = blend[:, 9:11]
    open_rows = np.flatnonzero((blink.max(axis=1) <= .32) & (aperture.min(axis=1) >= .12))
    events = []
    for before, after in zip(open_rows, open_rows[1:]):
        if after == before + 1 or t[after] - t[before] > 420_000:
            continue
        if np.max(np.diff(t[before:after + 1])) > 110_000:
            continue
        inner = np.arange(before + 1, after)
        # Use the smaller of the two flanking openings as this person's local
        # reference. A wink, a fixed squint, or an unsupported fit is insufficient.
        opening = np.minimum(aperture[before], aperture[after])
        relative_gap = aperture[inner] / opening
        deep = (blink[inner].min(axis=1) >= .50) & (relative_gap.max(axis=1) <= .55)
        if not np.any(deep):
            continue
        if np.any(blend[inner, 44:46].mean(axis=1) >= .45) or np.any(action_support[inner] >= .45):
            continue
        closing = (blink[inner].min(axis=1) >= .34) & (relative_gap.max(axis=1) <= .72)
        events.append((before, after, inner[closing]))
    return events


def _phase_ranges(t, smoothed, max_phases, cut_allowed=None):
    """Temporal segmentation by reduction in within-state expression variance."""
    pref = np.vstack([np.zeros(smoothed.shape[1]), np.cumsum(smoothed, axis=0)])
    groups = [(0, len(t))]
    while len(groups) < max_phases:
        candidates = []
        for left, right in groups:
            cuts = np.arange(left + 2, right - 1)
            cuts = cuts[(t[cuts] - t[left] >= 115_000) & (t[right - 1] - t[cuts] >= 115_000)]
            if cut_allowed is not None:
                cuts = cuts[cut_allowed[cuts]]
            if not cuts.size:
                continue
            lsize = cuts - left
            rsize = right - cuts
            delta = ((pref[cuts] - pref[left]) / lsize[:, None]
                     - (pref[right] - pref[cuts]) / rsize[:, None])
            distance = np.linalg.norm(delta, axis=1)
            gain = distance ** 2 * lsize * rsize / (lsize + rsize)
            k = int(np.argmax(gain))
            if distance[k] > .115:
                candidates.append((gain[k], left, right, int(cuts[k])))
        if not candidates:
            break
        _, left, right, pivot = max(candidates)
        groups.remove((left, right))
        groups += [(left, pivot), (pivot, right)]
    return sorted(groups)


def _formation(t, values, scale):
    """A newly formed configuration must persist in the following real frames.

    Contrast the preceding and following short plateaus. A strong isolated
    spike, or a frame which has not yet reached the new state, scores lower.
    """
    result = np.zeros(len(t))
    for i, pts in enumerate(t):
        left = values[(t >= pts - 350_000) & (t < pts - 100_000)]
        right = values[(t > pts) & (t <= pts + 160_000)]
        if len(left) < 2 or len(right) < 2:
            continue
        before = np.median(left, axis=0)
        shift = np.median(right, axis=0) - before
        magnitude = np.linalg.norm(shift)
        progress = np.dot(values[i] - before, shift) / (magnitude ** 2 + 1e-6)
        result[i] = min(1., magnitude / scale) * math.exp(-abs(progress - 1))
    return result


def _track_phases(track, window, track_no, count):
    t = np.array([row[0] for row in track])
    obs = [row[1] for row in track]
    f = np.stack([o['features'] for o in obs])
    quality = np.array([o['quality'] for o in obs])
    cheek = np.stack([o['cheeks'] for o in obs])
    blended = np.stack([o['blend'] for o in obs])
    families = [window.get('family', ''), *(e.get('family', '') for e in window.get('directives', []))]
    blow_cue = next((name for name in families if '吹' in name or 'blow' in name.lower()), None)
    blowing = bool(blow_cue)
    # Optional action evidence supplements the open-set visual representation.
    # Puckering and changing cheek relief support a blow; cheekPuff alone can
    # be zero on a visible profile even with a valid mesh.
    support = np.zeros(len(t))
    if blowing:
        baseline = t <= t[0] + min(500_000, (t[-1] - t[0]) / 4)
        relief_change = np.mean(np.abs(cheek - np.median(cheek[baseline], axis=0)), axis=1)
        lips = np.maximum(blended[:, 38], blended[:, 32])
        support = np.clip(.55 * np.minimum(1, relief_change / .085)
                          + .45 * np.minimum(1, np.sqrt(lips)), 0, 1)
    events = []
    intentional_closure = any(word in name.lower() for name in families
                              for word in ('闭眼', '闭目', '眨眼', '合眼', 'wink', 'eyes closed', 'blink'))
    if not intentional_closure and all('eye_aperture' in o for o in obs):
        events = _brief_blinks(t, np.stack([o['eye_aperture'] for o in obs]), blended, support)
    shape = f.copy()
    cut_allowed = np.ones(len(t), dtype=bool)
    alternatives = {}
    for before, after, closed_rows in events:
        # Interpolate solely for segmentation and formation. Every source PTS
        # keeps its actual measurements, score, and place in the comparison.
        inner = np.arange(before + 1, after)
        weight = (t[inner] - t[before]) / (t[after] - t[before])
        shape[inner] = f[before] + weight[:, None] * (f[after] - f[before])
        cut_allowed[before + 1:after + 1] = False
        for j in closed_rows:
            alternatives[j] = [int(t[before]), int(t[after])]
    smooth = np.stack([np.median(shape[np.abs(t - pts) <= 50_000], axis=0) for pts in t])
    reliability = np.exp(-np.linalg.norm(f - smooth, axis=1) / .22)
    formation = _formation(t, shape, .60)
    if blowing:
        # Evidence of the first fully formed mouth/cheek configuration has
        # independent value even if the same expression becomes stronger later.
        formation = (.20 * formation + .35 * _formation(t, blended[:, [38, 32, 6]], .30)
                     + .45 * _formation(t, cheek, .12))
    phases, frame_info = [], {}
    for index, (lo, hi) in enumerate(_phase_ranges(t, smooth, count, cut_allowed)):
        group = slice(lo, hi)
        center = np.median(smooth[group], axis=0)
        typical = np.exp(-np.linalg.norm(f[group] - center, axis=1) / .34)
        separated = np.linalg.norm(f[group] - np.median(smooth, axis=0), axis=1)
        distinct = np.clip(separated / .65, 0, 1)
        signal = .32 * typical + .25 * reliability[group] + .22 * quality[group] + .21 * distinct
        if blowing:
            signal = .68 * signal + .32 * support[group]
            signal = .65 * signal + .35 * formation[group] * support[group]
        else:
            # Both the characteristic held state and a clear onset may compete.
            signal = .86 * signal + .14 * formation[group]
        blink_mask = np.array([j in alternatives for j in range(lo, hi)])
        signal[blink_mask] *= .40
        best = int(np.argmax(np.where(blink_mask, -np.inf, signal))) + lo
        pid = f'{track_no}-{index}'
        for j in range(lo, hi):
            frame_info[int(t[j])] = dict(score=round(float(signal[j-lo]), 5), phase=pid,
                                         box=list(obs[j]['box']), visual_support=round(float(support[j]), 4),
                                         formation=round(float(formation[j]), 4), local_quality=round(float(quality[j]), 4))
            if j in alternatives:
                frame_info[int(t[j])]['blink_alternatives'] = alternatives[j]
        reasons = '前后连续帧的眼眉、唇形与脸颊轮廓相近，保留这一种神态'
        if blowing and support[best] > .3:
            reasons += '；唇形及脸颊轮廓相对本段起点发生变化'
        if formation[best] > .48:
            reasons += '，后续数帧也维持了这个变化'
        if blink_mask.any():
            reasons += '。本段可见双眼短暂闭合后重新睁开，已将眨眼帧与前后的睁眼帧一起比较'
        phases.append(dict(id=pid, pts_us=int(t[best]), center=t[best]/SECOND,
                           start=t[lo]/SECOND, end=t[hi-1]/SECOND, reason=reasons,
                           score=round(float(signal[best-lo]), 5), box=list(obs[best]['box']),
                           expression_signature=np.round(center, 4).tolist(), track_no=track_no, cue_family=blow_cue))
    return phases, frame_info


def analyze_windows(meta, windows, on_frame=None):
    """Return real source PTS, per-track visual phases, and same-condition rankings.

    All native display frames in overlapping windows are decoded once. A failed
    detection never excludes a frame from the caller's independent photo path.
    """
    if not windows:
        return []
    outputs = [dict(sample_pts_us=[], frames={}, phases=[], status='未取得连续可辨神态') for _ in windows]
    bounds = [(max(0, round(w['start']*SECOND)), min(meta.duration_us, round(w['end']*SECOND)))
              for w in windows]
    from expression_scan import FaceReader
    rows, cuts = [], set()
    previous_scene = None
    previous_pts = None
    confirmed = []
    with FaceReader(video=False) as reader:
        if reader.backend == 'unavailable':
            for row in outputs:
                row['status'] = reader.error or '本机神态模型不可用'
            return outputs
        for pts, rgb in _decode_windows(meta, bounds):
            scene = resize_rgb_bilinear(rgb, 24, 18).astype(np.float32) / 255
            if previous_pts is not None and (pts - previous_pts > 260_000 or _scene_cut(previous_scene, scene)):
                cuts.add(pts)
                confirmed.clear()
            previous_scene, previous_pts = scene, pts
            if on_frame:
                on_frame(pts, rgb)
            # A box confirmed on a nearby native frame can bridge a brief
            # detector miss in this shot. A scout box by itself cannot turn a
            # different subject after a cut into an expression candidate.
            faces = reader.read(rgb, pts)
            confirmed = [(t, b) for t, b in confirmed if pts - t <= 160_000 and
                         all(_box_gap(b, f['box']) > .55 for f in faces)]
            missing = [box for _, box in confirmed if all(_box_gap(box, f['box']) > .85 for f in faces)]
            confirmed.extend((pts, f['box']) for f in faces)
            if missing:
                for face in reader.read(rgb, pts, boxes=missing):
                    if all(_box_gap(face['box'], other['box']) > .55 for other in faces):
                        faces.append(face)
            measured = [_measure(face, rgb) for face in faces]
            rows.append((pts, [f for f in measured if f is not None]))
    for w, (lo, hi), result in zip(windows, bounds, outputs):
        selected = [(t, fs) for t, fs in rows if lo <= t <= hi]
        result['sample_pts_us'] = [t for t, _ in selected]
        result['source_cut_pts_us'] = sorted(t for t in cuts if lo <= t <= hi)
        tracks = _tracks(selected, cuts)
        if not tracks:
            continue
        targets = [who['box'] for who in w.get('people', []) if who.get('box')]
        if w.get('box'):
            targets.append(w['box'])
        def relevance(track):
            area = np.median([f['box'][2] * f['box'][3] for _, f in track])
            if targets:
                proximity = min(_box_gap(f['box'], target) for _, f in track for target in targets)
                if proximity > 1.15:
                    return 0.
                area /= (1 + proximity * 4) ** 2
            return len(track) * math.sqrt(area)
        tracks.sort(key=relevance, reverse=True)
        for track_no, track in enumerate(tracks[:2]):
            if relevance(track) <= 0 or (track_no and relevance(track) < .65 * relevance(tracks[0])):
                continue
            phases, frames = _track_phases(track, w, track_no, 4 if not track_no else 2)
            for p in phases:
                # In a reaction shot more than one person may have a different
                # expression at the same PTS. Keep the correct scores per phase.
                p['frames'] = {t: row for t, row in frames.items() if row['phase'] == p['id']}
                result['phases'].append(p)
            for t, row in frames.items():
                if t not in result['frames'] or result['frames'][t]['score'] < row['score']:
                    result['frames'][t] = row
        if result['phases']:
            result['status'] = '已比较连续脸部关键点与表情系数'
            result['phases'].sort(key=lambda p: p['start'])
    return outputs
