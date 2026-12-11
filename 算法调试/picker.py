"""Local, coarse-to-fine everyday photo selection. All timestamps are presentation times."""
from __future__ import annotations

import base64
import json
import logging
import math
import re
import subprocess
import sys
import tempfile
from copy import deepcopy
from heapq import merge
from collections import OrderedDict
from time import monotonic
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from video_io import iter_frames_at, probe_video, save_jpeg
from vision import PortraitVision, clamp01, resize_rgb_bilinear, rgb_to_gray

POLICY = "日常选片 v3.1"
SECOND = 1_000_000
DEFAULTS = dict(coarse_step=4, dense_step=0.5, fine_step=0.1,
                expression_weight=0.55, diversity=0.6, audio_weight=0.45)


@dataclass
class Observation:
    t: int
    scene: np.ndarray
    face: bool = False
    expression: float = 0
    quality: float = 0
    sharpness: float = 0
    smile: float = 0
    yaw: float = 0
    pose: np.ndarray | None = None
    detail: np.ndarray | None = None
    group: bool = False
    # Display-normalized face center and size, plus nearby clothing color.
    box: tuple = ()
    color: tuple = ()
    exposure: float = 0
    contrast: float = 0
    composition: float = 0
    face_weight: float = 0
    descriptor: np.ndarray | None = None
    aesthetic: float | None = None
    framing: float | None = None
    utility: bool = False
    labels: tuple = ()


@lru_cache(maxsize=1)
def _vision():
    try:
        return PortraitVision(intra_threads=3)
    except (OSError, RuntimeError, ValueError) as exc:
        logging.warning('人物表情辅助模型不可用，继续按完整画面比较：%s', exc)
        return None


def observe(t, rgb):
    h, w = rgb.shape[:2]
    scene = resize_rgb_bilinear(rgb, 16, 16).astype(np.float32) / 255
    # Compare every photo on the same scale, including animation and still life.
    scale = min(1., 256 / max(w, h))
    preview = resize_rgb_bilinear(rgb, max(4, round(w * scale)), max(4, round(h * scale)))
    gray = rgb_to_gray(preview)
    rows, cols = gray.shape
    middle = gray[rows // 6:rows - rows // 6, cols // 6:cols - cols // 6]
    def edge_strength(area):
        return float((np.abs(np.diff(area, axis=0)).mean() + np.abs(np.diff(area, axis=1)).mean()) / 2)
    center_edge = edge_strength(middle)
    sharp = clamp01(np.log1p(center_edge) / np.log(12))
    exposure = 1 - float(np.mean((middle < 9) | (middle > 248)))
    contrast = clamp01(float(np.std(middle)) / 42)
    framing = clamp01(center_edge / max(1., 1.4 * edge_strength(gray)))
    quality = (.35 * sharp + .24 * exposure + .25 * contrast + .16 * framing) * (.40 + .60 * contrast)
    sample = Observation(t, scene, quality=quality, sharpness=sharp, exposure=exposure,
                         contrast=contrast, composition=framing)
    vision = _vision()
    faces = vision.detect_faces(rgb) if vision is not None else []
    if not faces:
        return sample

    def prominence(face):
        scale = math.sqrt(face.width * face.height / (w * h))
        center = 1 - abs(2 * (face.x + 0.5 * face.width) / w - 1)
        return 0.72 * scale + 0.14 * center + 0.14 * face.confidence

    face = max(faces, key=prominence)
    expr = vision.inspect_face(rgb, face)
    group = any(f is not face and f.confidence > 0.74 and f.width > 0.5 * face.width
                and 0 < f.x and f.x + f.width < w for f in faces)
    p = expr.probabilities
    turn = clamp01(1 - abs(abs(expr.yaw) - 0.34) / 0.44)
    posture = 0.75 * turn + 0.25 * clamp01(abs(expr.pitch) * 5 + abs(expr.roll))
    expression = clamp01(0.35 + 0.42 * p[3] + 0.13 * p[6] + 0.14 * posture
                         + 0.06 * p[4] - 0.13 * sum(p[:3]))
    pose = np.r_[p, expr.yaw, expr.pitch * 2, expr.roll, expr.mouth_width]
    cx, cy = face.x + face.width / 2, face.y + face.height / 2
    bx0, bx1 = max(0, int(cx - face.width / 2)), min(w, math.ceil(cx + face.width / 2))
    by0, by1 = min(h - 1, max(0, int(cy + face.height * .55))), min(h, max(1, math.ceil(cy + face.height * 1.15)))
    shirt = rgb[by0:by1, bx0:bx1]
    color = tuple(float(x) for x in np.median(shirt[::3, ::3], axis=(0, 1)) / 255) if shirt.size else ()
    sample.face, sample.expression, sample.smile = True, expression, float(p[3])
    sample.pose, sample.detail, sample.yaw = pose, expr.detail, float(expr.yaw)
    sample.group, sample.color = group, color
    sample.box = (cx / w, cy / h, face.width / w, face.height / h)
    # A small presenter inset should have little influence on the main picture.
    area_scale = math.sqrt(face.width * face.height / (w * h))
    centrality = clamp01(1 - 1.5 * max(abs(cx / w - .5), abs(cy / h - .5)))
    sample.face_weight = clamp01((area_scale - .075) / .12) * centrality
    return sample


def difference(a, b):
    layout = float(np.mean(np.abs(a.scene - b.scene)))
    visual = clamp01(3.5 * layout)
    weight = min(a.face_weight, b.face_weight)
    if weight == 0:
        return visual
    pose = float(np.mean(np.abs(a.pose[:7] - b.pose[:7])))
    return clamp01(visual + weight * (.33 * pose + .18 * abs(a.yaw - b.yaw)))


def review_photos(meta, observations, previews, cache):
    """Use the same thumbnail scale for content and aesthetics at every stage."""
    if sys.platform != 'darwin' or not observations:
        return
    times = sorted(observations.keys() - cache.keys())
    for offset in range(0, len(times), 120):
        batch = times[offset:offset + 120]
        with tempfile.TemporaryDirectory(prefix='shizhen-review-') as tmp:
            paths = {t: previews / f'{t}.jpg' for t in batch}
            missing = [t for t in batch if not paths[t].is_file()]
            for requested, pts, rgb in iter_frames_at(meta, missing, 360):
                if pts == requested:
                    paths[pts] = Path(tmp) / f'{pts}.jpg'
                    save_jpeg(rgb, paths[pts], 4)
            try:
                result = subprocess.run(['/usr/bin/swift', str(Path(__file__).with_name('photo_review.swift')),
                                         *(str(paths[t]) for t in batch)],
                                        capture_output=True, timeout=180, check=True)
                rows = json.loads(result.stdout)
                if len(rows) != len(batch):
                    return
                for t, row in zip(batch, rows):
                    descriptor = np.frombuffer(base64.b64decode(row['descriptor']), np.float32)
                    cache[t] = (row['aesthetic'], row.get('framing'), row['utility'], tuple(row['labels']), descriptor)
            except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
                logging.warning('本机 Vision 失败，采用完整画面指标：%s', str(getattr(exc, 'stderr', '') or type(exc).__name__)[:400])
                # Non-Mac and unavailable models retain the same all-photo policy.
                break
    for t, sample in observations.items():
        if t in cache:
            sample.aesthetic, sample.framing, sample.utility, sample.labels, sample.descriptor = cache[t]


def photo_value(s):
    if s.aesthetic is None:
        return s.quality
    value = .48 * s.quality + .52 * ((s.aesthetic + 1) / 2)
    if s.framing is not None:
        value = .83 * value + .17 * s.framing
    return clamp01(value - .14 * s.utility)


def diverse(samples, values, count, strength, min_gap, *, previews=None, actions=None):
    from album_content import MODEL_NAME, distinct_expression, encode_finalists, repeated_content
    # Keep an individual quality floor and stop when another photo adds too little.
    pool = [s for s in samples if s.quality >= .38 and values[s.t] >= .43]
    if not pool:
        return []
    # Facility-location coverage: a photo gains credit for representing content
    # that the album has yet to show. Near-identical shots share that credit.
    if all(s.descriptor is not None for s in pool):
        vectors = np.stack([s.descriptor for s in pool])
    else:
        vectors = np.stack([s.scene.ravel() / math.sqrt(s.scene.size) * 4 for s in pool])
    content = encode_finalists(pool, previews)
    actions = actions or {}
    phases = [actions.get(s.t, {}).get('expression_phase') for s in pool]
    documents = np.array([bool({'document', 'printed_page', 'screenshot'}.intersection(s.labels[:3]))
                          for s in pool])
    # One coverage vote per original content event. Additional samples of an
    # expression may replace its representative, but cannot multiply its votes.
    event_keys, event_anchors = [], {}
    for i, sample in enumerate(pool):
        action = actions.get(sample.t, {})
        event = action.get('parent_id')
        if event is None:
            window = phases[i].get('window_index') if phases[i] else None
            event = ('window', window) if window is not None else action.get('id', sample.t)
        event_keys.append(event)
        previous = event_anchors.get(event)
        if previous is None or (phases[previous] and
                                (not phases[i] or values[sample.t] > values[pool[previous].t])):
            event_anchors[event] = i
    events = np.array(sorted(event_anchors.values()), dtype=int)
    document_share = documents[events].mean()
    anchor_idx = events[np.linspace(0, len(events) - 1, min(160, len(events)), dtype=int)]
    anchors = vectors[anchor_idx]
    sq_dist = (np.sum(vectors ** 2, axis=1)[:, None] + np.sum(anchors ** 2, axis=1)
               - 2 * vectors @ anchors.T)
    similarity = np.exp(-np.maximum(0, sq_dist) / .58 ** 2)
    if content is not None:
        # The two local models supply complementary evidence of composition
        # and subject matter. They share the same event anchors and vote budget.
        cosine = content[:, 0] @ content[anchor_idx, 0].T
        subject_similarity = np.exp(-np.maximum(0., 1. - cosine) / .20)
        similarity = (similarity + subject_similarity) / 2
    weights = np.maximum(.01, similarity[anchor_idx].sum(axis=0)) ** -.6
    # Utility pages have less coverage value in a mixed photo album. A video
    # composed entirely of photographed documents retains its normal rankings.
    weights *= np.where(documents[anchor_idx], .25 + .75 * document_share, 1.)
    covered = np.zeros(len(anchors))
    repeat = np.zeros(len(pool))
    closest = np.full(len(pool), -1, dtype=int)
    selected = []
    novelty = np.ones(len(pool))
    scores = np.array([values[s.t] for s in pool])
    while len(selected) < count and np.any(np.isfinite(scores)):
        utility = scores.copy()
        if selected:
            gain = np.maximum(similarity - covered, 0) @ weights
            remaining = np.isfinite(scores)
            best_gain = max(.1, gain[remaining].max())
            coverage_weight, novelty_weight = .12 + .20 * strength, .08 + .10 * strength
            rank = ((1 - coverage_weight - novelty_weight) * utility
                    + coverage_weight * gain / best_gain + novelty_weight * novelty)
            rank[(novelty < .17) & (gain < .12)] = -np.inf
        else:
            rank = utility
        rank -= .18 * (1 - document_share) * documents
        if selected and content is not None:
            rank -= (.16 + .27 * strength) * repeat
            # All remaining alternatives may be repetitions; six is an upper limit.
            rank[(repeat > .90) & (gain < .30)] = -np.inf
        index = int(np.argmax(rank))
        if not np.isfinite(rank[index]):
            break
        covered = np.maximum(covered, similarity[index])
        sq_to_winner = np.sum((vectors - vectors[index]) ** 2, axis=1)
        changed = np.array([distinct_expression(phases[index], phase) for phase in phases], dtype=bool)
        visual_novelty = 1 - np.exp(-sq_to_winner / .58 ** 2)
        visual_novelty[changed] = np.maximum(.60, visual_novelty[changed])
        novelty = np.minimum(novelty, visual_novelty)
        best = pool[index]
        selected.append(best)
        if content is not None:
            new_repeat = repeated_content(content, index)
            new_repeat[changed] = np.minimum(.25, new_repeat[changed])
            new_repeat[index] = 0.
            closer = (new_repeat > repeat) & np.isfinite(scores)
            closer[index] = False
            closest[closer] = index
            repeat[closer] = new_repeat[closer]
        for j, other in enumerate(pool):
            if not np.isfinite(scores[j]):
                continue
            dt = abs(other.t - best.t)
            if changed[j]:
                # Similar backgrounds can convey visibly different expressions.
                # The frame still competes on merit and carries no reserved slot.
                continue
            if dt < min_gap or dt == 0:
                scores[j] = -np.inf
                continue
            dist = difference(best, other)
            if best.descriptor is not None and other.descriptor is not None:
                semantic = float(np.linalg.norm(best.descriptor - other.descriptor))
                dist = .82 * clamp01((semantic - .16) / 1.12) + .18 * dist
            # A held pose may last several seconds. During a brief gesture
            # even visibly different frames often describe the same instant.
            layout = float(np.mean(np.abs(best.scene - other.scene)))
            if (dist < 0.13 or (dt < 360_000 and layout < 0.16)
                    or (dt < 1_300_000 and layout < 0.10 and dist < 0.64)):
                scores[j] = -np.inf
                continue
    for i, sample in enumerate(pool):
        if sample.t in actions:
            neighbor = closest[i]
            actions[sample.t]['album_content'] = dict(
                method=MODEL_NAME if content is not None else '全图布局与可用视觉特征',
                coverage_event=event_keys[i], coverage_anchor=bool(i in anchor_idx),
                document=bool(documents[i]), repeat_score=round(float(repeat[i]), 3),
                similar_selected_pts_us=pool[neighbor].t if neighbor >= 0 else None)
    return selected


def photo_reasons(s):
    reasons = []
    if s.sharpness >= .55:
        reasons.append('主体区域纹理清楚')
    if s.exposure >= .85:
        reasons.append('亮暗细节保留')
    if s.contrast < .18:
        reasons.append('画面层次较少')
    if s.face_weight >= .45 and s.smile >= .35:
        reasons.append('人物有笑意')
    return reasons or ['已比较画面细节与明暗']


class StageFrames:
    """Stream every unique sampled PTS. Only integer timestamps survive a stage."""
    def __init__(self, meta, callback):
        self.meta = meta
        self.callback = callback
        self.imaged = set()

    def cached_rows(self, cached, decode_edge):
        # The archive is also input to Vision and album scoring. Reproduce
        # the cold stage's original decode size before making its thumbnail.
        times = {obs.t for obs in cached if obs.t not in self.imaged}
        pixels = iter_frames_at(self.meta, times, decode_edge)
        for obs in cached:
            rgb = None
            if obs.t in times:
                frame = next(pixels, None)
                if frame is None or frame[0] != obs.t or frame[1] != obs.t:
                    raise ValueError('读取阶段缩略图时，原片时间戳不一致。')
                rgb = frame[2]
            yield obs, rgb

    def collect(self, stage, cached, incoming, decode_edge):
        # Both sources are ordered by actual PTS. Sorting the cached features
        # alone avoids holding decoded image arrays for an entire stage.
        cached = sorted(cached, key=lambda obs: obs.t)
        rows = merge(self.cached_rows(cached, decode_edge), incoming, key=lambda row: row[0].t)
        previous = None
        batch = []
        last_flush = 0.
        for obs, rgb in rows:
            if obs.t == previous:
                continue
            previous = obs.t
            thumb = None
            if obs.t not in self.imaged:
                h, w = rgb.shape[:2]
                scale = min(1., 360 / max(h, w))
                thumb = resize_rgb_bilinear(rgb, max(1, round(w * scale)), max(1, round(h * scale)))
                self.imaged.add(obs.t)
            batch.append(dict(pts_us=obs.t, time=obs.t / SECOND, width=self.meta.width, height=self.meta.height,
                              face=obs.face, status='', photo_quality=round(obs.quality * 100, 1),
                              reasons=photo_reasons(obs), rgb=thumb))
            if len(batch) >= 6 or monotonic() - last_flush >= 0.8:
                self.callback(stage, batch)
                batch = []
                last_flush = monotonic()
        if batch or previous is None:
            self.callback(stage, batch)


class LivePreview:
    """Progressive candidate publisher backed by a bounded 512px thumbnail cache."""
    STAGE_LABELS = {
        'coarse': '全片粗采',
        'dense': '片段加密',
        'fine': '邻帧精挑',
        'reviewed': '原尺寸复核',
        'deep': '大模型复核',
        'final': '最终精选',
    }

    def __init__(self, meta, callback, total_stages=4):
        self.meta, self.callback = meta, callback
        self.total_stages = total_stages
        self.thumbs = OrderedDict()
        self.shown = ()
        self.stage_key = None
        self.next_update = 0.

    def remember(self, t, rgb):
        if t not in self.thumbs:
            h, w = rgb.shape[:2]
            if max(h, w) > 512:
                scale = 512 / max(h, w)
                rgb = resize_rgb_bilinear(rgb, max(1, round(w * scale)), max(1, round(h * scale)))
            self.thumbs[t] = rgb
        self.thumbs.move_to_end(t)
        while len(self.thumbs) > 48:
            oldest = next((k for k in self.thumbs if k not in self.shown), None)
            if oldest is None:
                break
            del self.thumbs[oldest]

    def update(self, stage_key, ordered, scores, *, force=True, final=False):
        selected = list(ordered[:6])
        pts = tuple(s.t for s in selected)
        if not final and not force and (not pts or (self.stage_key == stage_key and self.shown == pts)):
            self.next_update = monotonic() + (0.25 if len(self.shown) < 6 else 0.85)
            return
        if not final and force and not pts and self.shown:
            return
        if not final and self.stage_key == stage_key and self.shown == pts:
            return
        self.shown, self.stage_key = pts, stage_key
        self.next_update = monotonic() + (0.22 if len(pts) < 6 else 0.85)
        # Warm runs reuse cached features without decoded pixels; fetch only missing thumbnails.
        missing = [t for t in pts if t not in self.thumbs]
        for requested, actual, rgb in iter_frames_at(self.meta, missing, 512):
            if actual == requested:
                self.remember(actual, rgb)
        items = [dict(time=s.t / SECOND, score=round(scores[s.t] * 100, 1),
                      reasons=photo_reasons(s), rgb=self.thumbs[s.t],
                      width=self.meta.width, height=self.meta.height)
                 for s in selected if s.t in self.thumbs]
        if items or final:
            label = self.STAGE_LABELS.get(stage_key, stage_key)
            self.callback(stage_key, label, items, self.total_stages, final)


def shot_change(a, b):
    layout = float(np.mean(np.abs(a.scene - b.scene)))
    if a.descriptor is not None and b.descriptor is not None:
        content_shift = float(np.linalg.norm(a.descriptor - b.descriptor))
        if content_shift > .83 or (content_shift > .57 and layout > .11):
            return True
    if layout > .22:
        return True
    if min(a.face_weight, b.face_weight) < .3:
        return False
    x, y, w, h = a.box
    bx, by, bw, bh = b.box
    jump = max(abs(x - bx) / max(.10, w, bw), abs(y - by) / max(.15, h, bh))
    color = np.mean(np.abs(np.subtract(a.color, b.color))) if a.color and b.color else 0
    return (jump > 1.55 and (color > .12 or layout > .10)
            or color > .25 and (jump > .7 or layout > .14))


ACTION_WORDS = {
    '吹气': r'吹|blow', '亲吻': r'亲一|親一|kiss', '拥抱': r'抱一|hug',
    '举杯': r'干杯|乾杯|碰杯|[举舉]杯|cheers', '跳跃': r'起跳|jump',
    '切蛋糕': r'切蛋糕|cut the cake', '转头': r'[回转轉].?[头頭]|turn around',
}


def cue_family(event):
    """Compare the matched cue, never an uncertain transcript guessed from context."""
    word = re.search('「([^」]+)」', event['reason'])
    word = word.group(1).lower() if word else event['reason']
    for name, pattern in ACTION_WORDS.items():
        if re.search(pattern, word, re.I) and not event.get('uncertain'):
            return name
    if re.search(r'生日快[乐樂]|happy birthday', word, re.I):
        return '生日祝词'
    return word


def propose_actions(base, audio, end, coarse, settings):
    ordered = sorted(base.values(), key=lambda s: s.t)
    if not ordered:
        return []
    # Combine dialogue, sound, picture quality and between-sample movement.
    budget = min(32, max(5, math.ceil(end / (11 * SECOND))))
    radius = max(2_500_000, min(5_000_000, coarse * 3 // 4))
    peaks = audio.get('peaks', []) if settings['audio_weight'] > 0 else []
    pool = []
    labels = {'directive': '具体动作提示', 'speech_cue': '语音提示', 'speech_context': '对白互动补查', 'acoustic': '声音变化',
              'motion': '人物或画面变化', 'visual': '画面取景', 'coverage': '采样间隙补查'}

    def add(t, kind, strength, reason, family=''):
        pool.append(dict(t=max(0, min(end, t)), kind=kind, strength=float(strength), reason=reason, family=family))

    cues = [dict(e, family=cue_family(e)) for e in peaks if e.get('kind') == 'speech_cue']
    for e in peaks:
        kind = e.get('kind', 'acoustic')
        if kind != 'speech_cue' and kind in labels:
            add(round(e['time'] * SECOND), kind, e['score'], e['reason'])
    # Repetitions within a few seconds describe one opportunity. Group before
    # budgeting and preserve all original time-stamped cues as evidence.
    clusters = {}
    for e in sorted(cues, key=lambda e: e['time']):
        groups = clusters.setdefault(e['family'], [])
        if not groups or e['time'] - groups[-1][-1]['time'] > 4 or e['time'] - groups[-1][0]['time'] > 9:
            groups.append([])
        groups[-1].append(e)
    for family, groups in clusters.items():
        for group in groups:
            lead = max(group, key=lambda e: (e['score'], e['time']))
            kind = 'directive' if family in ACTION_WORDS else 'speech_cue'
            reason = lead['reason']
            if len(group) > 1:
                reason += f'，附近 {len(group)} 次同类提示'
            strength = min(1, lead['score'] + .025 * min(2, len(group) - 1))
            add(round(lead['time'] * SECOND), kind, strength, reason, family)
    for s in ordered:
        add(s.t, 'visual', photo_value(s), '粗采画面具备可辨细节，比较同镜头的清晰度与取景')
    for left, right in zip(ordered, ordered[1:]):
        change = difference(left, right)
        mid = (left.t + right.t) // 2
        add(mid, 'motion', change, f'{left.t / SECOND:.2f} 与 {right.t / SECOND:.2f} 秒画面或人物姿态有变化')
        add(mid, 'coverage', 0, '补查相邻粗采点之间的动作')
    chosen = []
    separation = max(2_000_000, radius * 3 // 2)

    def take(kind, slots):
        for _ in range(slots):
            available = [p for p in pool if p['kind'] in kind and
                         (not p['family'] or sum(c['family'] == p['family'] for c in chosen) <
                          (max(2, budget // 6) if p['kind'] == 'directive' else 1)) and
                         all(abs(p['t'] - c['t']) >= separation for c in chosen)]
            if not available:
                break
            def priority(p):
                gap = min((abs(p['t'] - c['t']) for c in chosen), default=end)
                bonus = min(1, gap / max(SECOND, 4 * radius))
                repeats = sum(c['family'] == p['family'] for c in chosen) if p['family'] else 0
                return p['strength'] + (.09 if p['kind'] != 'coverage' else 1) * bonus - .18 * repeats
            chosen.append(max(available, key=priority))

    scale = min(1, settings['audio_weight'] / .45)
    take({'directive'}, math.ceil(budget * .16 * scale))
    take({'speech_context'}, math.ceil(budget * .22 * scale))
    take({'speech_cue'}, max(0, math.ceil(budget * .16 * scale) -
                              sum(p['kind'] == 'directive' for p in chosen)))
    take({'acoustic'}, math.ceil(budget * .07 * scale))
    take({'motion'}, max(1, int(budget * .23)))
    take({'visual'}, max(1, budget - len(chosen) - max(1, budget // 7)))
    take({'coverage'}, budget - len(chosen))
    # The proposal budget controls dense exploration, never coarse coverage.
    # Open a visual window wherever an actual coarse photo would be omitted.
    for s in sorted(ordered, key=lambda obs: -photo_value(obs)):
        if all(abs(s.t - peak['t']) > radius for peak in chosen):
            chosen.append(dict(t=s.t, kind='visual', strength=photo_value(s), family='',
                               reason='该粗采画面尚未进入其他片段，补查前后取景'))
    chosen.sort(key=lambda p: p['t'])
    actions = []
    for i, peak in enumerate(chosen):
        t, kind = peak['t'], peak['kind']
        left = max(0, t - radius, (chosen[i - 1]['t'] + t) // 2 + 1 if i else 0)
        right = min(end, t + radius, (chosen[i + 1]['t'] + t) // 2 if i + 1 < len(chosen) else end)
        evidence = [peak['reason']]
        near_cues = [e for e in cues if left <= e['time'] * SECOND <= right]
        for e in near_cues:
            if e['reason'] != peak['reason']:
                evidence.append(f"{e['time']:.2f} 秒，{e['reason']}")
        neighbors = sorted(ordered, key=lambda s: abs(s.t - t))[:2]
        for s in sorted(neighbors, key=lambda s: s.t):
            evidence.append(f'{s.t / SECOND:.3f} 秒粗采，' + '、'.join(photo_reasons(s)))
        dialogue = [u for u in audio.get('transcript', []) if u.get('usable', True) and left / SECOND - 1 <= u['end']
                    and u['start'] <= right / SECOND + 1] if scale else []
        for u in dialogue:
            evidence.append(f"{u['start']:.2f}～{u['end']:.2f} 秒「{u['text']}」" +
                            ('（识别存疑）' if u.get('uncertain') else ''))
        label = f"语音提示 · {peak['family']}" if kind == 'directive' else labels[kind]
        actions.append(dict(id=f'act-{t}', label=label, start=left / SECOND, end=right / SECOND,
                            center=t / SECOND, kind=kind, strength=peak['strength'], reason=peak['reason'],
                            evidence=evidence, speech_cues=[e['reason'] for e in near_cues],
                            directives=[e for e in near_cues if e['family'] in ACTION_WORDS],
                            rounds=[], representative_pts_us=None))
    return actions


def within(action, samples):
    lo, hi = round(action['start'] * SECOND), round(action['end'] * SECOND)
    return sorted((s for s in samples.values() if lo <= s.t <= hi), key=lambda s: s.t)


def split_actions(actions, observations):
    """Assign a new identity on a visible cut; incumbent keeps its original ID."""
    result = []
    for action in actions:
        if action.get('expression_phase'):
            result.append(action)
            continue
        samples = within(action, observations)
        cuts = [(a.t + b.t) // 2 for a, b in zip(samples, samples[1:]) if shot_change(a, b)]
        if not cuts:
            result.append(action)
            continue
        edges = [round(action['start'] * SECOND), *cuts, round(action['end'] * SECOND) + 1]
        previous = action['representative_pts_us']
        anchor = previous if previous is not None else round(action['center'] * SECOND)
        for left, right in zip(edges, edges[1:]):
            child = dict(action, start=left / SECOND, end=(right - 1) / SECOND)
            child['center'] = min(child['end'], max(child['start'], child['center']))
            child['directives'] = [e for e in action['directives'] if left <= e['time'] * SECOND < right]
            if not left <= anchor < right:
                child.update(id=f"{action['id']}-cut-{left}", representative_pts_us=None, rounds=[],
                             reason=action['reason'] + '，细查时发现镜头或主角切换，另立动作')
            result.append(child)
    return result


def subject_motion(s, reference):
    if reference is None:
        return 0.
    delta = np.abs(s.scene - reference.scene).mean(axis=2)
    center = float(delta[3:13, 3:13].mean())
    border = (float(delta.sum()) - 100 * center) / (delta.size - 100)
    local_change = clamp01(5 * max(0, center - border))
    if min(s.face_weight, reference.face_weight) <= 0:
        return local_change
    rx, ry, rw, rh = reference.box
    x, y, w, h = s.box
    shift = math.hypot((x - rx) / max(.12, rw), (y - ry) / max(.15, rh))
    scale = abs(math.log(max(.01, w * h) / max(.01, rw * rh)))
    face_motion = clamp01(.62 * shift + .27 * scale + .25 * abs(reference.yaw - s.yaw))
    return max(local_change, face_motion * s.face_weight)


def action_scores(action, samples, reference, expression):
    """Local measurements shared by the incumbent and all challengers this round."""
    center = action['center'] * SECOND
    radius = max(1_000_000, (action['end'] - action['start']) * SECOND / 2)
    cues = ' '.join(action.get('speech_cues', []))
    speech = bool(cues) or action['kind'] in ('speech_context', 'speech_cue', 'directive')
    smile_cue = re.search(r'笑一|茄子|smile|cheese', cues, re.I)
    pursed_lips = re.search(r'吹|亲一|親一|blow|kiss', cues, re.I)
    # Relative position and face size measure movement toward/away from the
    # initial pose. A photograph alone cannot establish a semantic action.
    scores, metrics = {}, {}
    phase_data = action.get('expression_phase')
    for s in samples:
        if phase_data and s.t in phase_data['scores']:
            evidence = phase_data['scores'][s.t]
            share = .40 + .35 * expression
            parts = {'神态的清楚程度与区别': share * evidence, '整体取景与画质': (1 - share) * photo_value(s)}
            metrics[s.t] = parts
            scores[s.t] = sum(parts.values())
            continue
        phase = clamp01(1 - abs(s.t - center) / (1.6 * radius))
        parts = {'画面质量与取景': .85 * photo_value(s), '片段内的位置': .035 * phase}
        # Facial cues are local evidence only when a prominent subject performs
        # the relevant action. General visual quality applies to every frame.
        if speech:
            motion = subject_motion(s, reference)
            parts['主体变化与时机'] = .24 * motion * (.55 + .45 * phase)
            if action.get('directives'):
                parts['动作时机与画面呼应'] = .18 * motion * phase ** 4
        if s.face_weight > 0:
            if speech and pursed_lips:
                parts['收唇形态'] = s.face_weight * .12 * clamp01((.9 - s.pose[-1]) / .55) * clamp01(1.12 - abs(s.yaw))
            if smile_cue or not speech:
                parts['人物表情'] = s.face_weight * .07 * expression * s.expression
        metrics[s.t] = parts
        scores[s.t] = sum(parts.values())
    return scores, metrics


def compare_blink_neighbors(action, samples, scores):
    """Prefer a usable open neighbor only for a verified, transient blink of the subject."""
    if not action.get('blink_neighbors'):
        return {}
    at = {s.t: s for s in samples}
    phase = action.get('expression_phase')
    preferred = {}
    for event in action['blink_neighbors']:
        t = event['pts_us']
        if t not in at:
            continue
        x, y, w, h = event['box']
        def same_subject(s):
            if phase:
                return s.t in phase['scores']   # candidates belong to this continuous track
            if s.group or s.face_weight < .25 or not s.box:
                return False
            cx, cy, bw, bh = s.box
            return abs(cx - x) < .45 * w and abs(cy - y) < .45 * h and .4 < bw * bh / max(w * h, 1e-6) < 2.5
        if not same_subject(at[t]):
            continue
        options = [q for q in event['alternatives'] if q in at and same_subject(at[q])
                   and at[q].quality >= .38 and photo_value(at[q]) >= photo_value(at[t]) - .06]
        if options:
            best = max(options, key=scores.get)
            if t not in preferred or scores[best] > scores[preferred[t]]:
                preferred[t] = best
    for t, better in preferred.items():
        scores[t] = min(scores[t], scores[better] - .025)
    return preferred


def choose_round(action, stage, samples, reference, expression):
    previous = action['representative_pts_us']
    scores, metrics = action_scores(action, samples, reference, expression)
    base_scores = scores.copy()
    moment = None
    if stage in ('fine', 'reviewed') and action.get('moment_tracks') and scores and expression > 0:
        anchor = max(scores, key=scores.get)
        # A cut can separate a cue from its gesture. Multiple people may also
        # supply plausible evidence on the same frame. Keep independent state
        # candidates in both cases and refine the parent only for a unique
        # matching participant in the current shot.
        families = {cue['family'] for cue in action.get('directives', [])}
        tracks = [tr for tr in action['moment_tracks'] if tr.get('cue_family') in families
                  and anchor in tr['evidence'] and any(tr['evidence'].get(s.t, 0.) >= .35 for s in samples)]
        if len(tracks) == 1:
            track = tracks[0]
            evidence = track['evidence']
            same_track = [s for s in samples if s.t in evidence]
            comparison = {s.t: expression * evidence[s.t] + (1 - expression) * (
                .65 * photo_value(s) + .35 * track['local_quality'][s.t]) for s in same_track}
            for t, value in comparison.items():
                change = base_scores[anchor] + value - comparison[anchor] - base_scores[t]
                scores[t] = base_scores[t] + change
                metrics[t]['可见动作形成并维持、局部与整图画质'] = change
            moment = dict(anchor_pts_us=anchor, window_index=track['window_index'], track_no=track['track_no'],
                          compared=len(comparison))
    blink_pairs = compare_blink_neighbors(action, samples, scores)
    ordered = sorted(scores, key=lambda t: (-scores[t], t))
    challenger = next((t for t in ordered if t != previous), None)
    resolution = '原尺寸' if stage == 'reviewed' else '长边最多 512 像素'
    if previous is not None and not any(s.t == previous for s in samples):
        raise ValueError('本动作上一轮代表未能按实时时间戳读回，无法进行同条件比较。')
    if not ordered and previous is not None:
        winner, decision = previous, 'keep'
        reason = '本轮没有新的可评分画面，保留上一张'
    elif not ordered:
        winner, decision, reason = None, 'none', '本轮在该片段没有采到画面'
    elif previous is None:
        winner, decision = ordered[0], 'initial'
        reason = '本轮建立首个代表，依据画面质量与片段线索'
    elif previous not in scores:
        winner, decision, reason = ordered[0], 'replace', '同尺寸比较后选入可评分画面'
    elif challenger is None:
        winner, decision, reason = previous, 'keep', '本轮只有上一轮代表一张候选'
    else:
        delta = scores[challenger] - scores[previous]
        if delta <= .012:
            winner, decision = previous, 'keep'
            reason = f'挑战帧与上一张同轮重评，差值 {delta * 100:+.1f} 分，未超过 1.2 分换帧门槛'
        else:
            winner, decision = challenger, 'replace'
            gain = max(metrics[winner], key=lambda k: metrics[winner][k] - metrics[previous].get(k, 0))
            reason = f'同轮重评时，挑战帧在「{gain}」上改善最多，综合高 {delta * 100:.1f} 分'
    row = dict(stage=stage, previous_pts_us=previous, winner_pts_us=winner,
               challenger_pts_us=challenger, candidate_pts_us=[s.t for s in samples],
               decision=decision, reason=reason, resolution=resolution,
               candidate_scores={t: round(v * 100, 2) for t, v in scores.items()},
               start=action['start'], end=action['end'],
               previous_score=round(scores[previous] * 100, 2) if previous in scores else None,
               challenger_score=round(scores[challenger] * 100, 2) if challenger in scores else None)
    if moment:
        row['moment_comparison'] = moment
        row['photo_action_scores'] = {t: round(v * 100, 4) for t, v in base_scores.items()}
    if blink_pairs:
        row['blink_comparison'] = blink_pairs
        if previous in blink_pairs and winner != previous:
            row['reason'] = '上轮代表落在一次短暂眨眼中，本轮比较了同一人物前后的睁眼帧，换用综合表现更好的照片。'
    return row, scores


def compare_with_model(action, row, scores, meta, get_model, progress):
    from local_review import review_contact_sheet
    # Include the incumbent and strongest measured challenger, then spread
    # remaining cells across time so an unusual action phase can challenge.
    eligible = sorted(scores)
    if len(eligible) < 2:
        return
    previous = row['previous_pts_us']
    shortlist = list(dict.fromkeys(t for t in (previous, row['winner_pts_us'], row['challenger_pts_us'])
                                   if t is not None and t in row['candidate_pts_us']))
    while len(shortlist) < min(6, len(eligible)):
        remaining = (t for t in eligible if t not in shortlist)
        shortlist.append(max(remaining, key=lambda t: min(abs(t - q) for q in shortlist)))
    shortlist.sort()
    candidates = model_candidates(meta, shortlist, scores, {t: action for t in shortlist},
                                  show_face=bool(action.get('expression_phase')))
    context = '。'.join([action['reason'], *action['evidence']])
    if action.get('expression_phase'):
        context += '。每格左边为完整画面，右边为人物局部。先比较同一个人的神态、眼神和互动，表情近似时再比较取景。'
    audit = review_contact_sheet(candidates, context, progress, target_count=1,
                                 action_comparison=True, incumbent=previous, get_model=get_model,
                                 measured_winner=row['winner_pts_us'])
    row['model'] = {k: v for k, v in audit.items() if k != 'indices'}
    if audit['fallback']:
        return
    winner = candidates[audit['indices'][0]]['pts_us']
    if winner not in scores:
        row['model'].update(fallback=True, mode='fallback', summary='所返编号不在本轮可评分候选中，保留画面复核结果。')
        return
    blinks = row.get('blink_comparison', {})
    if winner in blinks or (previous in blinks and winner != previous and
                            not (audit.get('improved') and audit.get('reason'))):
        row['model'].update(fallback=True, mode='fallback', summary='同一动作有画质相近的睁眼帧，保留逐帧比较结果。')
        return
    if previous in scores and winner != previous and not (audit.get('improved') and audit.get('reason')):
        row['winner_pts_us'], row['decision'] = previous, 'keep'
        row['challenger_pts_us'], row['challenger_score'] = winner, round(scores[winner] * 100, 2)
        row['reason'] = '模型给出了其他格号，但没有确认其可见优势，沿用上一轮代表'
        return
    row['winner_pts_us'] = winner
    row['decision'] = 'initial' if previous is None else 'keep' if winner == previous else 'replace'
    if winner != previous:
        row['challenger_pts_us'] = winner
        row['challenger_score'] = round(scores[winner] * 100, 2)
    row['reason'] = audit.get('reason') or '本机视觉模型对照本动作的画面与对白后选中该编号'


def model_candidates(meta, times, values, action_for, *, show_face=False):
    pixels = {t: rgb for requested, t, rgb in iter_frames_at(meta, times, 1000) if requested == t}
    candidates = []
    for t in times:
        action = action_for[t]
        speech = next((line for line in action['evidence'] if ' 秒「' in line), '')
        hint = '。'.join(x for x in (action['reason'], speech) if x)
        rgb = pixels[t]
        if show_face:
            phase = action['expression_phase']
            box = phase.get('boxes', {}).get(t) or phase.get('box')
            if box:
                cx, cy, bw, bh = box
                h, w = rgb.shape[:2]
                side = max(8, round(1.65 * max(bw * w, bh * h)))
                x0, y0 = max(0, round(cx * w - side / 2)), max(0, round(cy * h - side / 2))
                crop = rgb[y0:min(h, round(cy * h + side / 2)), x0:min(w, round(cx * w + side / 2))]
                if crop.size:
                    rgb = np.hstack((rgb, resize_rgb_bilinear(crop, max(1, round(h * crop.shape[1] / crop.shape[0])), h)))
        candidates.append(dict(rgb=rgb, time=t / SECOND, pts_us=t, score=values.get(t, 0) * 100,
                               action_id=action['id'], hint=hint))
    return candidates


def cloud_shortlist(row):
    """Keep both decisions in the comparison and reserve room for another visible moment."""
    scores = row['candidate_scores']
    previous, local = row['previous_pts_us'], row['winner_pts_us']
    if previous not in scores or local not in scores or len(scores) < 2:
        return []
    selected = list(dict.fromkeys([previous, local]))
    challenger = row['challenger_pts_us']
    if challenger in scores and challenger not in selected:
        selected.append(challenger)
    # When one side of an observed brief blink is already in the comparison,
    # let the reviewer see the other side before spending the last slot.
    for blink, open_neighbor in row.get('blink_comparison', {}).items():
        if blink in selected or open_neighbor in selected:
            for t in (blink, open_neighbor):
                if t in scores and t not in selected and len(selected) < 4:
                    selected.append(t)
    while len(selected) < min(4, len(scores)):
        remaining = (t for t in scores if t not in selected)
        selected.append(max(remaining, key=lambda t: (min(abs(t - s) for s in selected), scores[t], -t)))
    return sorted(selected)


def cloud_review_groups(actions):
    """Share the limited budget between ordinary picture groups and expression tracks."""
    ranked = sorted(actions, key=lambda a: (bool(a['rounds'][-1].get('blink_comparison')),
                                            bool(a.get('directives')), a['strength']), reverse=True)
    general, expressions = [], []
    seen = set()
    for action in ranked:
        row = action['rounds'][-1]
        times = cloud_shortlist(row)
        if not times:
            continue
        phase = action.get('expression_phase') or {}
        identity = (tuple(times), row['previous_pts_us'], phase.get('window_index'), phase.get('track_no'))
        if identity in seen:
            continue
        seen.add(identity)
        (expressions if phase else general).append((action, times))
    return (general[:2] + expressions[:2] + general[2:] + expressions[2:])[:4], len(seen)


def cloud_candidate_images(meta, action, times, observations, directory):
    from cloud_review import encode_image
    directory.mkdir(parents=True, exist_ok=True)
    phase = action.get('expression_phase') or {}
    candidates = []
    for requested, pts, rgb in iter_frames_at(meta, times, None):
        if requested != pts:
            raise ValueError('原片时间戳不一致')
        h, w = rgb.shape[:2]
        observed = observations[pts]
        box = phase.get('boxes', {}).get(pts)
        if not box and observed.face_weight >= .25 and not observed.group:
            box = observed.box
        if box:
            cx, cy, bw, bh = box
            side = 1.65 * max(bw * w, bh * h)
        else:
            # Include a center detail for objects, scenery, or an ambiguous subject.
            cx, cy, side = .5, .5, .65 * min(w, h)
        side = min(w, h, max(1, round(side)))
        left = max(0, min(w - side, round(cx * w - side / 2)))
        top = max(0, min(h - side, round(cy * h - side / 2)))
        crop = rgb[top:top + side, left:left + side]
        full_jpeg, crop_jpeg = encode_image(rgb, 1024), encode_image(crop, 512)
        (directory / f'{pts}-full.jpg').write_bytes(full_jpeg)
        (directory / f'{pts}-crop.jpg').write_bytes(crop_jpeg)
        candidates.append(dict(pts_us=pts, full_jpeg=full_jpeg, crop_jpeg=crop_jpeg))
    if [c['pts_us'] for c in candidates] != times:
        raise ValueError('未能按原始时间戳读回所有候选')
    return candidates


def run_cloud_comparisons(meta, actions, observations, out_dir, compare, progress, on_actions):
    from cloud_review import CloudReviewError, MODEL
    groups, eligible = cloud_review_groups(actions)
    usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    summary = dict(model=MODEL, eligible_groups=eligible, groups=0, succeeded=0, failed=0, usage=usage)
    started = monotonic()
    for group_no, (action, times) in enumerate(groups, 1):
        progress(93, f'云端独立复核第 {group_no}/{len(groups)} 组候选照片')
        begin = monotonic()
        row = action['rounds'][-1]
        previous = row['previous_pts_us']
        audit = dict(model=MODEL, group_no=group_no, previous_pts_us=previous, local_pts_us=row['winner_pts_us'],
                     candidate_pts_us=times, candidates=[], status='error')
        try:
            directory = Path(out_dir) / '云端复核' / str(group_no)
            candidates = cloud_candidate_images(meta, action, times, observations, directory)
            audit['candidates'] = [dict(number=i, pts_us=c['pts_us'], has_crop=True)
                                   for i, c in enumerate(candidates, 1)]
            result = compare(candidates, previous)
            for key in ('decision', 'choice_pts_us', 'reason', 'usage'):
                audit[key] = result[key]
            for name in usage:
                usage[name] += result['usage'].get(name, 0)
            audit['status'] = 'ok'
            summary['succeeded'] += 1
        except CloudReviewError as exc:
            audit['reason'] = str(exc)
            if exc.abort_remaining and group_no < len(groups):
                summary['cutoff_reason'] = audit['reason']
        except Exception:
            # No client internals or credentials belong in history.
            audit['reason'] = '这组候选的云端复核未完成，已保留本地选片。'
        summary['failed'] += int(audit['status'] == 'error')
        summary['groups'] += 1
        audit['elapsed_seconds'] = round(monotonic() - begin, 3)
        row['cloud_review'] = audit
        if on_actions:
            on_actions(deepcopy(actions))
        if summary.get('cutoff_reason'):
            break
    summary['elapsed_seconds'] = round(monotonic() - started, 3)
    return summary


def run_picker(path: Path, out_dir: Path, params: dict, progress, audio, cache: dict, *,
               publish=None, on_stage_frames=None, on_actions=None, cloud_compare=None) -> dict:
    """Audio may be a completed dict or a callback awaited after scouting."""
    with ExitStack() as stack:
        model = {}
        def get_model():
            if not model:
                from local_review import _local_ollama
                try:
                    model['address'] = stack.enter_context(_local_ollama())
                except (OSError, RuntimeError, ValueError) as exc:
                    model['error'] = str(exc)
            if 'error' in model:
                raise RuntimeError(model['error'])
            return model['address']
        return select_actions(path, out_dir, params, progress, audio, cache, publish,
                              on_stage_frames, on_actions, get_model, cloud_compare)


def select_actions(path, out_dir, params, progress, audio, cache, publish, on_stage_frames,
                   on_actions, get_model, cloud_compare=None):
    settings = {**DEFAULTS, **params}
    meta = probe_video(path)
    end = meta.end_us
    coarse, dense, fine = (max(1, round(settings[key] * SECOND))
                           for key in ('coarse_step', 'dense_step', 'fine_step'))
    expression, diversity = settings['expression_weight'], settings['diversity']
    fingerprint = (str(meta.path), meta.file_size, meta.mtime_ns)
    if cache.get('picker_source') != fingerprint:
        cache.update(picker_source=fingerprint, observations={}, large_observations={})
    photo_cache = {}
    stats = {'cache_hits': 0}
    use_deep = settings.get('deep_review', False)
    live = LivePreview(meta, publish, total_stages=5 if use_deep else 4) if publish else None
    archive = StageFrames(meta, on_stage_frames) if on_stage_frames else None

    def sample_stage(stage, times, high_res, low, high, label):
        stamps = sorted(set(times))
        saved = cache['large_observations' if high_res else 'observations']
        observations = {saved[t].t: saved[t] for t in stamps if t in saved}
        missing = [t for t in stamps if t not in saved]
        decode_edge = None if high_res else 512
        stats['cache_hits'] += len(stamps) - len(missing)
        progress(low, label)

        def read_missing():
            it = iter_frames_at(meta, missing, decode_edge)
            for i, (requested, t, rgb) in enumerate(it):
                s = observations.get(t) or saved.get(t)
                if s is None:
                    s = observe(t, rgb)
                observations[t] = saved[requested] = saved[t] = s
                if i % 4 == 0:
                    progress(low + (high - low) * (i + 1) / len(missing), label)
                yield s, rgb

        if archive:
            archive.collect(stage, observations.values(), read_missing(), decode_edge)
        else:
            for _ in read_missing():
                pass
        limit = 400 if high_res else 4800
        if len(saved) > limit:
            for old in list(saved)[:len(saved) - limit]:
                del saved[old]
        progress(high, '正在检查本轮照片的取景与内容')
        review_photos(meta, observations, Path(out_dir) / '阶段照片', photo_cache)
        stats[stage] = len(observations)
        progress(high, label)
        return observations

    base = sample_stage('coarse', [*range(0, end + 1, coarse), end], False, 1, 9, '正在浏览全片')
    import expression_review
    windows, scout_info, stats['scout'] = expression_review.scout(meta, archive,
        lambda pct, label: progress(9 + min(100, max(0, pct)) * .23, label))
    if callable(audio):
        progress(32, '正在结合时间戳对白与画面提议动作')
        audio = audio()
    actions = propose_actions(base, audio or {}, end, coarse, settings)
    references = {}
    model_groups, phase_model_groups = set(), set()
    # Reserve local model time for concrete action directives and uncertain
    # conversational sequences, whose meaning a face classifier cannot verify.
    if use_deep:
        concrete = [a for a in actions if a['directives']]
        interactive = [a for a in actions if a['kind'] == 'speech_context' and a not in concrete]
        priority = (sorted(concrete, key=lambda a: -a['strength'])
                    + sorted(interactive, key=lambda a: -a['strength'])
                    + sorted(actions, key=lambda a: -a['strength']))
        for a in priority[:2]:
            model_groups.add(a['id'])

    def finish_round(stage, observations, low, high):
        stage_scores, reps = {}, []
        for i, action in enumerate(actions):
            samples = within(action, observations)
            if action.get('expression_phase'):
                samples = [s for s in samples if s.t in action['expression_phase']['scores']]
            if not action['rounds'] and stage == 'dense':
                initial, _ = choose_round(action, 'coarse', within(action, base), None, expression)
                action['rounds'].append(initial)
                action['representative_pts_us'] = initial['winner_pts_us']
            if stage == 'dense' or (stage != 'coarse' and action['id'] not in references):
                references[action['id']] = next(iter(samples), None)
            key = action['id']
            row, scores = choose_round(action, stage, samples, references.get(key), expression)
            phase_model = stage == 'reviewed' and key in phase_model_groups
            if (stage != 'coarse' and key in model_groups) or phase_model:
                compare_with_model(action, row, scores, meta, get_model,
                                   lambda _pct, label: progress(low + (high-low)*i/max(1,len(actions)), label))
            action['rounds'].append(row)
            action['representative_pts_us'] = row['winner_pts_us']
            t = row['winner_pts_us']
            if stage == 'reviewed':
                action['eligible_for_final'] = t in scores and observations[t].quality >= .38
                if t in scores:
                    action['native_score'] = scores[t]
                    moment = row.get('moment_comparison')
                    if moment:
                        # Keep the event's original merit when the expression
                        # comparison picked another rendition of the same event.
                        # The album still reviews that rendition's actual photo.
                        track = next(tr for tr in action['moment_tracks'] if tr['window_index'] == moment['window_index']
                                     and tr['track_no'] == moment['track_no'])
                        event_time = moment['anchor_pts_us'] if t in track['evidence'] else t
                        action['native_score'] = row['photo_action_scores'][event_time] / 100
                if not action['eligible_for_final']:
                    action['final_exclusion'] = '本片段没有达到单张留存标准的原尺寸画面。'
            if t in scores:
                stage_scores[t] = max(stage_scores.get(t, 0.), action.get('native_score', scores[t]))
                reps.append(observations[t])
        if on_actions:
            on_actions(deepcopy(actions))
        if live:
            live.update(stage, reps, stage_scores)
        progress(high, '已记录各动作本轮的取舍')
        return stage_scores

    finish_round('coarse', base, 32, 33)
    dense_times = set()
    for action in actions:
        lo, hi = round(action['start'] * SECOND), round(action['end'] * SECOND)
        dense_times.update(range(lo, hi + 1, dense))
        dense_times.update([lo, hi, round(action['center'] * SECOND)])
        dense_times.update(s.t for s in within(action, base))
    middle = sample_stage('dense', dense_times, False, 33, 48, '正在候选动作中加密取图')
    actions = split_actions(actions, middle)
    finish_round('dense', middle, 48, 50)
    progress(50, '正在逐帧回看人物反应与短动作')
    branches, expression_info, stats['expression'] = expression_review.review_expressions(
        meta, actions, windows, archive, lambda pct, label: progress(50 + pct * .17, label))
    expression_info['scan'] = scout_info
    expression_info['branch_count'] = len(branches)
    actions.extend(branches)
    if use_deep:
        prioritized = sorted(branches, key=lambda b: (bool(b['directives']), b['strength']), reverse=True)
        phase_model_groups.update(b['id'] for b in prioritized[:2])
    if on_actions:
        on_actions(deepcopy(actions))

    def neighbor_targets(step, radius, native=False):
        targets = set()
        for action in actions:
            t = action['representative_pts_us']
            for blink in action.get('blink_neighbors', []):
                if action['start'] <= blink['pts_us'] / SECOND <= action['end']:
                    targets.update(q for q in blink['alternatives'] if action['start'] <= q / SECOND <= action['end'])
            for track in action.get('moment_tracks', []):
                targets.update(k for k in track['evidence'] if action['start'] <= k / SECOND <= action['end'])
            if action.get('expression_phase'):
                scores = action['expression_phase']['scores']
                targets.add(t)
                if native:
                    # Re-read both the incumbent and the best competing states at source size.
                    previous = action['rounds'][-1]
                    best = sorted(previous['candidate_scores'], key=previous['candidate_scores'].get, reverse=True)
                    targets.update(best[:3])
                else:
                    best = sorted(scores, key=scores.get, reverse=True)
                    targets.update(best[:3])
                    ordered = sorted(scores)
                    targets.update(ordered[::max(1, len(ordered) // 3)])
                    targets.add(ordered[-1])
                continue
            if t is None:
                if native:
                    continue
                t = round(action['center'] * SECOND)
            lo = max(round(action['start'] * SECOND), t - radius)
            hi = min(round(action['end'] * SECOND), t + radius)
            targets.update(q for q in range(t - radius, t + radius + 1, step) if lo <= q <= hi)
            targets.update((lo, t, hi))
            if native:
                alt = action['rounds'][-1]['challenger_pts_us']
                if alt is not None and action['start'] <= alt / SECOND <= action['end']:
                    targets.add(alt)
        return targets

    close = sample_stage('fine', neighbor_targets(fine, max(450_000, dense)), False, 67, 77,
                         '正在动作代表前后比较邻帧')
    actions = split_actions(actions, close)
    finish_round('fine', close, 77, 79)
    large = sample_stage('reviewed', neighbor_targets(meta.frame_us, 2 * meta.frame_us, True),
                         True, 79, 89, '正在以原尺寸比较前代表与相邻原片帧')
    actions = split_actions(actions, large)
    local_scores = finish_round('reviewed', large, 89, 93)
    cloud_audit = None
    if cloud_compare is not None:
        cloud_audit = run_cloud_comparisons(meta, actions, large, out_dir, cloud_compare, progress, on_actions)
    action_for = {}
    for action in actions:
        if action.get('eligible_for_final'):
            t = action['representative_pts_us']
            if t not in action_for or action['native_score'] > action_for[t]['native_score']:
                action_for[t] = action
    # Cross-action selection happens only after each action has a final native-size representative.
    final_scores = {}
    for t, action in action_for.items():
        s = large[t]
        base_score = .52 * local_scores[t] + .46 * photo_value(s) + .02 * min(1., action['strength'])
        bonus = 0.
        # Corroborate a spoken directive with a change in the subject in the
        # same shot and near the utterance. Unrelated sound and held poses
        # cannot earn this bonus. Save the measurements with the action.
        directives = action['directives']
        if directives:
            nearest = min(directives, key=lambda e: abs(t / SECOND - e['time']))
            same = [e for e in directives if e['family'] == nearest['family']]
            dt = abs(t / SECOND - nearest['time'])
            motion = subject_motion(s, references.get(action['id']))
            # A localized gesture can be visually confirmed even when the
            # subject barely moves. Reuse the same capped event bonus for
            # either kind of evidence. Detecting a face supplies no bonus.
            moment = action['rounds'][-1].get('moment_comparison')
            visible = 0.
            if moment:
                visible = max((tr['evidence'].get(t, 0.) for tr in action['moment_tracks']
                               if tr['track_no'] == moment['track_no'] and tr['window_index'] == moment['window_index']
                               and tr.get('cue_family') == nearest['family']),
                              default=0.)
            support = max(clamp01((motion - .22) / .65), visible) * clamp01(1 - dt / 2.5)
            support *= clamp01((s.quality - .38) / .38) * nearest['score']
            weight = min(1, settings['audio_weight'] / .45)
            bonus = (.09 + .035 * min(2, len(same) - 1)) * math.sqrt(support) * weight
            action['cross_action_evidence'] = dict(cue=nearest['family'], cue_count=len(same),
                     cue_times=[e['time'] for e in same], nearest_seconds=round(dt, 3),
                     motion=round(motion, 3), visible_action=round(visible, 3),
                     support=round(support, 3), bonus=round(bonus * 100, 2))
        # A utility screenshot can be legible while adding little as a photo.
        screen_penalty = .10 if 'screenshot' in s.labels[:3] else 0.
        final_scores[t] = clamp01(base_score + bonus - screen_penalty)
    times = sorted(action_for)
    progress(93, '正在比较各片段代表的画面内容与照片质量')
    feature_method = ('本机 Vision 整体美感与内容相似度' if times and all(large[t].descriptor is not None for t in times)
                      else '全图布局、明暗和细节比较')
    for t in times:
        s = large[t]
        if s.aesthetic is not None:
            action_for[t]['photo_review'] = dict(aesthetic=s.aesthetic, framing=s.framing, utility=s.utility, labels=s.labels)
    winners = diverse([large[t] for t in times], final_scores, 12 if use_deep else 6, diversity,
                     100_000, previews=Path(out_dir) / '阶段照片', actions=action_for)
    content_methods = {a['album_content']['method'] for a in action_for.values() if 'album_content' in a}
    if content_methods:
        feature_method += '，' + '、'.join(sorted(content_methods))
    review_info = dict(mode='fast', summary=feature_method + '，先比较单张，再按新增内容取舍。',
                       sent=[], returned=[], returned_pts_us=[], raw='', fallback=False)
    if use_deep and len(winners) > 1:
        from local_review import review_contact_sheet
        candidates = model_candidates(meta, [s.t for s in winners], final_scores, action_for)
        context = '\n'.join(f"{i:02d}：{c['hint']}" for i, c in enumerate(candidates, 1))
        audit = review_contact_sheet(candidates, context,
                                     lambda pct, label: progress(93 + .04 * pct, label), get_model=get_model)
        review_info = {k: v for k, v in audit.items() if k != 'indices'}
        winners = [winners[i] for i in audit['indices']]
    elif use_deep:
        review_info['summary'] = '可用动作代表少于两张，直接采用原尺寸复核结果。'
    review_info['album_comparison'] = feature_method
    review_info['expression_review'] = expression_info
    if cloud_audit is not None:
        review_info['cloud_review'] = cloud_audit
    chosen_times = {s.t for s in winners}
    for t, action in action_for.items():
        action['album_score'] = round(final_scores[t] * 100, 2)
        if t not in chosen_times:
            action['final_exclusion'] = '已参与全片比较，单张表现与相对已选照片的内容差异未取得名额。'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranks = {s.t: i + 1 for i, s in enumerate(winners)}
    frames = []
    for i, (t, actual, rgb) in enumerate(iter_frames_at(meta, ranks, None)):
        if actual != t:
            raise ValueError('重新读取原片时，画面时间戳不一致。')
        rank = ranks[t]
        stem = f'frame-{rank:02d}-{t}'
        thumb, original = f'{stem}-thumb.jpg', f'{stem}.jpg'
        h, w = rgb.shape[:2]
        save_jpeg(rgb, out_dir / original, 2)
        shrink = min(1.0, 640 / max(h, w))
        save_jpeg(resize_rgb_bilinear(rgb, max(1, round(w * shrink)), max(1, round(h * shrink))),
                  out_dir / thumb, 4)
        reasons = photo_reasons(large[t])
        joint = action_for[t].get('cross_action_evidence', {})
        if joint.get('support', 0) >= .45:
            reasons.insert(0, f"画面中的动作与「{joint['cue']}」语音提示相呼应")
        frames.append(dict(rank=rank, action_id=action_for[t]['id'], pts_us=t, time=t / SECOND,
                           score=round(100 * final_scores[t], 1), reasons=reasons,
                           file=original, thumb=thumb, width=w, height=h))
        progress(97 + 2 * (i + 1) / len(winners), '正在导出原尺寸照片')
    frames.sort(key=lambda item: item['rank'])
    if not frames:
        note = '这次没有达到单张留存标准的画面。'
    elif len(frames) < 6:
        note = f'复核后找到 {len(frames)} 张可留照片，已合并近似画面。'
    else:
        note = ''
    if live:
        live.update('final', winners, final_scores, final=True)
    progress(100, '选片完成')
    segments = [{k:a[k] for k in ('id', 'start', 'end', 'center', 'reason')} for a in actions]
    return dict(selection_policy=POLICY, frames=frames, stats=stats, note=note, actions=actions, segments=segments, review=review_info)
