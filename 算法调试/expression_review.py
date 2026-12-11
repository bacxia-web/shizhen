"""Add optional expression candidates beside, never ahead of, the all-photo pipeline."""
import math
from time import monotonic

from vision import resize_rgb_bilinear

SECOND = 1_000_000


class ScanGallery:
    def __init__(self, archive, stage, meta):
        self.archive, self.stage, self.meta = archive, stage, meta
        self.pts = set()
        self.batch = []
        self.updated = monotonic()

    def frame(self, pts, rgb):
        pts = int(pts)
        if pts in self.pts:
            return
        self.pts.add(pts)
        if self.archive is None:
            return
        thumb = None
        if pts not in self.archive.imaged:
            height, width = rgb.shape[:2]
            scale = min(1., 360 / max(height, width))
            thumb = resize_rgb_bilinear(rgb, max(1, round(scale * width)), max(1, round(scale * height)))
            self.archive.imaged.add(pts)
        self.batch.append(dict(pts_us=pts, time=pts / SECOND, width=self.meta.width, height=self.meta.height,
                               status='低清扫描' if self.stage == 'scout' else '原帧率回看', reasons=[], rgb=thumb))
        if len(self.batch) >= 24 or monotonic() - self.updated > .8:
            self.flush()

    def flush(self):
        if self.batch:
            self.archive.callback(self.stage, self.batch)
            self.batch = []
            self.updated = monotonic()


def scout(meta, archive, progress):
    gallery = ScanGallery(archive, 'scout', meta)
    try:
        from expression_scan import scan_expressions
        windows, audit = scan_expressions(meta, progress=progress, on_frame=gallery.frame)
    except (ImportError, OSError) as exc:
        windows, audit = [], dict(available=False, reason=str(exc)[:200])
    finally:
        gallery.flush()
    return list(windows), dict(audit), len(gallery.pts)


def review_expressions(meta, actions, windows, archive, progress):
    # Spoken action cues can trigger a short visual inspection independently
    # of a landmark response. The cue alone cannot establish an expression.
    windows = [dict(w) for w in windows]
    spoken = [a for a in actions if a['kind'] == 'directive']
    for a in spoken:
        center = a['center']
        windows.append(dict(start=max(a['start'], center - 1.25), end=min(a['end'], center + 1.25),
                            center=center, kind='speech_action', reason=a['reason'],
                            strength=a['strength'], parent_id=a['id'], directives=a['directives']))
    gallery = ScanGallery(archive, 'expression', meta)
    def receive(pts, rgb):
        gallery.frame(pts, rgb)
        if progress and len(gallery.pts) % 16 == 1:
            progress(min(99., 100 * pts / max(1, meta.duration_us)), '正在逐帧回看人物反应与短动作')
    try:
        from expression_choice import analyze_windows
        results = analyze_windows(meta, windows, on_frame=receive) if windows else []
    except (ImportError, OSError) as exc:
        return [], dict(windows=[], error=str(exc)[:200]), len(gallery.pts)
    finally:
        gallery.flush()
    if len(results) != len(windows):
        raise ValueError('表情回看结果与提议的窗口数不一致')
    branches, audit, blinks = [], [], []
    for index, (w, result) in enumerate(zip(windows, results)):
        frames = result.get('frames', {})
        inspected = sorted(set(result.get('sample_pts_us', [])))
        summary = {k: w[k] for k in ('start', 'center', 'end', 'kind', 'reason')}
        summary.update(samples=len(inspected), scored=len(frames), phases=[], status=result.get('status', ''))
        if w.get('people'):
            summary['people'] = w['people']
        audit.append(summary)
        tracks = {}
        for phase in result.get('phases', []):
            t = int(phase['pts_us'])
            observations = phase['frames']
            if t not in observations:
                continue
            lo = min(t, round(phase['start'] * SECOND))
            hi = max(t, round(phase['end'] * SECOND))
            members = [k for k in inspected if lo <= k <= hi and k in observations]
            measured = {k: round(float(observations[k]['score']), 5) for k in members}
            if t not in measured:
                continue
            aid = f"state-{index}-{phase['id']}-{t}"
            parent = next((a for a in actions if a['id'] == w.get('parent_id')), None)
            if parent is None:
                parent = next((a for a in actions if a['start'] <= t / SECOND <= a['end']), None)
            reason = phase.get('reason') or w['reason']
            # Join successive states on one continuous person track. A spoken
            # cue must have matching visual evidence before it can refine the
            # ordinary action's representative in the same shot.
            if w.get('parent_id') and parent and any(observations[k].get('visual_support', 0) > 0 for k in members):
                track_no = phase['track_no']
                track = tracks.setdefault(track_no, dict(evidence={}, local_quality={}, window_index=index,
                                                         track_no=track_no, cue_family=phase.get('cue_family')))
                for k in members:
                    observed = observations[k]
                    track['evidence'][k] = round(math.sqrt(observed['visual_support'] * observed['formation']), 5)
                    track['local_quality'][k] = observed['local_quality']
            initial = dict(stage='expression', winner_pts_us=t, previous_pts_us=None, challenger_pts_us=None,
                           candidate_pts_us=members, candidate_scores={k: round(v * 100, 2) for k, v in measured.items()},
                           decision='initial', reason=reason, resolution='原片连续帧 · 面部局部比较',
                           start=lo / SECOND, end=hi / SECOND)
            local_blinks = [dict(pts_us=k, box=list(observations[k]['box']),
                                 alternatives=list(observations[k]['blink_alternatives']))
                            for k in members if observations[k].get('blink_alternatives')]
            blinks.extend(local_blinks)
            info = dict(window=summary.copy(), anchor_pts_us=t, scores=measured, window_index=index,
                        track_no=phase.get('track_no'), expression_signature=phase.get('expression_signature'))
            info['window'].pop('phases', None)
            info['boxes'] = {k: list(map(float, observations[k]['box'])) for k in measured
                             if observations[k].get('box') is not None}
            box = observations[t].get('box')
            if box is not None:
                info['box'] = list(map(float, box))
            label = '稳定神态' if w['kind'] == 'expression_still' else '神态候选'
            branches.append(dict(id=aid, label=label, start=lo / SECOND, end=hi / SECOND,
                                 center=t / SECOND, kind='expression', strength=float(w['strength']),
                                 reason=reason, evidence=[w['reason'], f'窗口逐帧回看 {len(inspected)} 张，本组 {len(members)} 张'],
                                 parent_id=parent['id'] if parent else None,
                                 speech_cues=parent['speech_cues'] if parent else [],
                                 directives=parent['directives'] if parent else [], expression_phase=info,
                                 rounds=[initial], representative_pts_us=t))
            if local_blinks:
                branches[-1]['blink_neighbors'] = local_blinks
            summary['phases'].append(aid)
        if tracks:
            parent = next(a for a in actions if a['id'] == w['parent_id'])
            parent.setdefault('moment_tracks', []).extend(tracks.values())
    for action in actions:
        relevant = [b for b in blinks if action['start'] <= b['pts_us'] / SECOND <= action['end']]
        if relevant:
            action['blink_neighbors'] = relevant
    return branches, dict(windows=audit), len(gallery.pts)
