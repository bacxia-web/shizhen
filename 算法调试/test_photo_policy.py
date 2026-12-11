import tempfile
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np

import picker
import local_review
import expression_review
import expression_choice


class PhotoPolicyTest(unittest.TestCase):
    def textured_still(self):
        y, x = np.indices((96, 144))
        return np.uint8(np.stack([(x % 21) * 10, (y % 17) * 15, (x + y) % 250], axis=2))

    def run_still(self, rgb):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'still.mp4'
            with av.open(str(path), 'w') as movie:
                stream = movie.add_stream('libx264', rate=4)
                stream.width, stream.height = rgb.shape[1], rgb.shape[0]
                for _ in range(25):
                    movie.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')))
                movie.mux(stream.encode())
            seen = {}
            def archive(stage, batch):
                seen.setdefault(stage, []).extend(row['pts_us'] for row in batch)
            with patch.object(picker, '_vision') as detector:
                detector.return_value.detect_faces.return_value = []
                return picker.run_picker(path, Path(tmp) / 'photos', {}, lambda *args: None, {}, {},
                                         on_stage_frames=archive), seen

    def test_identical_faceless_frames_get_scored_and_yield_one_photo(self):
        result, seen = self.run_still(self.textured_still())
        self.assertEqual(len(result['frames']), 1)
        self.assertTrue({'coarse', 'dense', 'fine', 'reviewed'}.issubset(seen))
        for action in result['actions']:
            for row in action['rounds']:
                self.assertEqual(set(row['candidate_pts_us']), set(row['candidate_scores']))
                if row['previous_pts_us'] is not None:
                    self.assertIn(row['previous_pts_us'], row['candidate_scores'])
        coarse_scored = {pts for a in result['actions'] for r in a['rounds']
                         if r['stage'] == 'coarse' for pts in r['candidate_scores']}
        self.assertEqual(coarse_scored, set(seen['coarse']))

    def test_empty_black_frames_do_not_fill_an_album(self):
        result, _ = self.run_still(np.zeros((96, 144, 3), dtype=np.uint8))
        self.assertEqual(result['frames'], [])

    def test_missing_expression_model_still_exports_the_photo(self):
        with patch('expression_scan.MODEL', Path('/does-not-exist/face_landmarker.task')):
            result, seen = self.run_still(self.textured_still())
        self.assertEqual(result['review']['expression_review']['scan']['backend'], 'unavailable')
        self.assertEqual(len(result['frames']), 1)
        self.assertIn('reviewed', seen)

    def test_two_people_at_one_time_retain_their_own_candidates_and_scores(self):
        pts = 1_000_000
        sample_times = [pts - 50_000, pts, pts + 50_000]
        window = dict(start=.9, end=1.1, center=1., reason='两人同时反应',
                      kind='expression_change', strength=.7)
        phases = []
        for i, (times, score) in enumerate([(sample_times[:2], .80), (sample_times[1:], .95)]):
            rows = {t: dict(score=score if t == pts else .50, box=(.25 + i * .5, .4, .1, .2))
                    for t in times}
            phases.append(dict(id=str(i), start=.9, end=1.1, pts_us=pts, frames=rows))
        output = dict(frames=phases[1]['frames'], sample_pts_us=sample_times, phases=phases)
        with patch('expression_choice.analyze_windows', return_value=[output]):
            branches, audit, _ = expression_review.review_expressions(None, [], [window], None, None)
        self.assertEqual(len({b['id'] for b in branches}), 2)
        self.assertEqual(audit['windows'][0]['samples'], 3)
        self.assertEqual([b['rounds'][0]['candidate_scores'][pts] for b in branches], [80., 95.])
        for b, phase in zip(branches, phases):
            self.assertEqual(set(b['rounds'][0]['candidate_pts_us']), set(phase['frames']))

    def test_optional_model_can_keep_fewer_than_six(self):
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        candidates = [dict(rgb=rgb, time=i, score=1) for i in range(4)]
        for ids in ([3], [], [1, 1], [[1]]):
            with self.subTest(ids=ids), patch.object(local_review, '_api') as api:
                api.return_value = {'message': {'content': json.dumps({'ids': ids})}}
                result = local_review.review_contact_sheet(candidates, '', lambda *args: None,
                                                          get_model=lambda: 'mock')
                expected = ids in ([3], [])
                self.assertEqual(result['fallback'], not expected)
                if expected:
                    self.assertEqual(result['indices'], [i - 1 for i in ids])

    def test_expression_can_change_a_moment_without_changing_other_photos_scores(self):
        track = dict(evidence={1: .40, 2: .8}, local_quality={1: .7, 2: .7}, track_no=0,
                     window_index=0, cue_family='吹气')
        action = dict(start=0, end=1, moment_tracks=[track], representative_pts_us=1, directives=[{'family':'吹气'}])
        samples = [SimpleNamespace(t=i) for i in (1, 2, 3)]
        def measured(*args):
            scores = {1: .8, 2: .78, 3: .79}
            return scores, {t: {'画质': s} for t, s in scores.items()}
        with patch.object(picker, 'action_scores', side_effect=measured), patch.object(picker, 'photo_value', return_value=.8):
            row, scores = picker.choose_round(action, 'reviewed', samples, None, .55)
            self.assertEqual(row['winner_pts_us'], 2)
            self.assertEqual(row['previous_pts_us'], 1)
            self.assertEqual(scores[3], .79)
            self.assertEqual(row['photo_action_scores'][2], 78.)
            row, _ = picker.choose_round(action, 'reviewed', samples, None, 0)
            self.assertEqual(row['winner_pts_us'], 1)
            for ambiguous in (dict(action, directives=[]),
                              dict(action, moment_tracks=[track, dict(track, track_no=1)])):
                row, _ = picker.choose_round(ambiguous, 'reviewed', samples, None, .55)
                self.assertEqual(row['winner_pts_us'], 1)
                self.assertNotIn('moment_comparison', row)


class BlinkSelectionTest(unittest.TestCase):
    def compare(self, closed_indices, *, smiling=False, cut=None, wink=False):
        rows = []
        for i in range(40):
            closed = i in closed_indices
            blend = np.zeros(52)
            blend[9:11] = (.8, .12 if wink else .78) if closed else (.12, .12)
            if smiling:
                blend[44:46] = .80
            aperture = (.02, .30 if wink else .02) if closed else (.32, .30)
            observation = dict(blend=blend, eye_aperture=np.array(aperture), features=blend[1:]/2.5,
                               quality=.8, cheeks=np.zeros(4), box=(.5, .5, .2, .3),
                               color_grid=np.zeros((6, 6, 3)))
            rows.append((i * 33_000, [observation]))
        cuts = {cut * 33_000} if cut is not None else set()
        phases, frames = [], {}
        for n, track in enumerate(expression_choice._tracks(rows, cuts)):
            groups, observations = expression_choice._track_phases(track, {}, n, 4)
            phases.extend(groups)
            frames.update(observations)
        return phases, frames

    def test_blink_competes_against_real_open_neighbors(self):
        closed = {i * 33_000 for i in range(15, 19)}
        phases, frames = self.compare(range(15, 19))
        self.assertEqual(len(frames), 40)
        self.assertTrue(closed.isdisjoint(p['pts_us'] for p in phases))
        for t in closed:
            alternatives = frames[t]['blink_alternatives']
            self.assertTrue(all(alt in frames and alt not in closed for alt in alternatives))
            self.assertTrue(any(alt < t for alt in alternatives))
            self.assertTrue(any(alt > t for alt in alternatives))
            self.assertTrue(all(frames[alt]['phase'] == frames[t]['phase'] for alt in alternatives))

    def test_other_eye_closures_remain_available(self):
        cases = [('closed smile', range(15, 19), {'smiling': True}),
                 ('held closure', range(8, 30), {}),
                 ('wink', range(15, 19), {'wink': True}),
                 ('cut during closure', range(15, 19), {'cut': 17})]
        for name, closed, options in cases:
            with self.subTest(name):
                _, frames = self.compare(closed, **options)
                self.assertEqual(len(frames), 40)
                self.assertFalse(any(f.get('blink_alternatives') for f in frames.values()))

    def test_ordinary_round_checks_subject_and_quality_before_replacing(self):
        before, closed, after = 900_000, 1_000_000, 1_100_000
        subject = (.5, .5, .2, .3)
        event = dict(pts_us=closed, box=subject, alternatives=[before, after])
        action = dict(start=0, center=1, end=2, kind='visual', representative_pts_us=closed,
                      blink_neighbors=[event])
        cases = [('subject', {}, {}), ('bystander blink', {'box': (.18, .25, .08, .1)}, {}),
                 ('no visible face', {'face': False, 'box': (), 'face_weight': 0}, {}),
                 ('group', {'group': True}, {}), ('tiny face', {'face_weight': .1}, {}),
                 ('other person in alternatives', {}, {'box': (.2, .35, .2, .3)}),
                 ('poor alternatives', {}, {'quality': .57})]
        for name, closed_changes, open_changes in cases:
            with self.subTest(name):
                samples = []
                for t, quality in [(before, .77), (closed, .80), (after, .79)]:
                    fields = dict(face=True, box=subject, face_weight=.9, quality=quality)
                    fields.update(closed_changes if t == closed else open_changes)
                    samples.append(picker.Observation(t=t, scene=np.zeros((16, 16, 3)), **fields))
                baseline, _ = picker.action_scores(action, samples, None, .55)
                row, scores = picker.choose_round(action, 'reviewed', samples, None, .55)
                self.assertEqual(set(row['candidate_scores']), {before, closed, after})
                self.assertEqual(row['previous_pts_us'], closed)
                if name == 'subject':
                    self.assertEqual(row['decision'], 'replace')
                    self.assertEqual(row['winner_pts_us'], after)
                    self.assertEqual(row['blink_comparison'], {closed: after})
                else:
                    self.assertEqual(row['winner_pts_us'], closed)
                    self.assertNotIn('blink_comparison', row)
                    self.assertEqual(scores, baseline)
