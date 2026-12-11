"""The independent review sees archived candidate pixels and never changes a local verdict."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cloud_review
import picker
from video_io import jpeg_bytes


class CloudPickerTest(unittest.TestCase):
    def test_cold_and_cached_review_use_the_same_photo_pixels(self):
        rng = np.random.default_rng(4)
        native = rng.integers(0, 256, (514, 918, 3), dtype=np.uint8)
        obs = picker.Observation(t=0, scene=np.zeros((16, 16, 3)))
        meta = SimpleNamespace(width=918, height=514)

        def decode(_meta, times, edge):
            rgb = native if edge is None else picker.resize_rgb_bilinear(native, edge, round(edge * 514 / 918))
            return ((t, t, rgb) for t in sorted(times))

        for stage, edge in [('coarse', 512), ('reviewed', None)]:
            with self.subTest(stage=stage), patch.object(picker, 'iter_frames_at', side_effect=decode):
                archived = []
                def save(_stage, rows):
                    archived.extend(jpeg_bytes(row['rgb'], 4) for row in rows)
                cold_pixels = next(decode(meta, [obs.t], edge))[2]
                picker.StageFrames(meta, save).collect(stage, [], [(obs, cold_pixels)], edge)
                picker.StageFrames(meta, save).collect(stage, [obs], [], edge)
                self.assertEqual(len(archived), 2)
                self.assertEqual(archived[0], archived[1])

    def make_action(self, n, expression=False):
        pts = [n * 100 + i for i in range(8)]
        row = dict(stage='reviewed', previous_pts_us=pts[1], winner_pts_us=pts[3],
                   challenger_pts_us=pts[3], candidate_scores=dict.fromkeys(pts, 77.))
        return dict(id=str(n), rounds=[row], strength=n, representative_pts_us=pts[3],
                    expression_phase=dict(track_no=1, window_index=n) if expression else {})

    def test_group_budget_and_incumbent(self):
        actions = [self.make_action(i, expression=i > 3) for i in range(8)]
        action_without_incumbent = self.make_action(9)
        action_without_incumbent['rounds'][-1]['previous_pts_us'] = None
        groups, eligible = picker.cloud_review_groups(actions + [action_without_incumbent, actions[0]])
        self.assertEqual(eligible, 8)
        self.assertEqual(len(groups), 4)
        self.assertEqual(sum(bool(a['expression_phase']) for a, _ in groups), 2)
        for action, pts in groups:
            row = action['rounds'][0]
            self.assertIn(row['winner_pts_us'], pts)
            self.assertIn(row['previous_pts_us'], pts)
            self.assertEqual(len(set(pts)), 4)
        ordinary_only = picker.cloud_review_groups(actions[:4])[0]
        self.assertEqual(len(ordinary_only), 4)

    def test_exact_archived_input_and_failure_isolation(self):
        actions = [self.make_action(1), self.make_action(2)]
        observations = {pts: SimpleNamespace(face_weight=0, group=False) for action in actions
                        for pts in action['rounds'][-1]['candidate_scores']}
        winners = [a['representative_pts_us'] for a in actions]
        rgb = np.full((19, 41, 3), 98, dtype=np.uint8)
        def decode(meta, times, size):
            self.assertIsNone(size)
            return ((pts, pts, rgb) for pts in times)
        with tempfile.TemporaryDirectory() as tmp, patch.object(picker, 'iter_frames_at', side_effect=decode):
            root = Path(tmp)
            calls = []
            def compare(candidates, previous):
                calls.append(previous)
                self.assertIn(previous, [c['pts_us'] for c in candidates])
                for c in candidates:
                    folder = root / '云端复核' / str(len(calls))
                    self.assertEqual(c['full_jpeg'], (folder / f"{c['pts_us']}-full.jpg").read_bytes())
                    self.assertEqual(c['crop_jpeg'], (folder / f"{c['pts_us']}-crop.jpg").read_bytes())
                if len(calls) > 1:
                    raise RuntimeError('secret string from unforeseen exception')
                return dict(decision='skip', choice_pts_us=None, reason='全部跳过',
                            usage=dict(prompt_tokens=50, completion_tokens=12, total_tokens=62))
            summary = picker.run_cloud_comparisons(None, actions, observations, root, compare, lambda *a: None, None)
            self.assertEqual((summary['groups'], summary['succeeded'], summary['failed']), (2, 1, 1))
            self.assertEqual(summary['usage']['total_tokens'], 62)
            self.assertEqual(winners, [a['rounds'][0]['winner_pts_us'] for a in actions])
            self.assertEqual(winners, [a['representative_pts_us'] for a in actions])
            self.assertNotIn('secret string', json.dumps(actions))
            def unavailable(*args):
                raise cloud_review.CloudReviewError('账号无权调用', abort_remaining=True)
            failed = picker.run_cloud_comparisons(None, actions, observations, root, unavailable, lambda *a: None, None)
            self.assertEqual((failed['groups'], failed['failed'], failed['cutoff_reason']), (1, 1, '账号无权调用'))


if __name__ == '__main__':
    unittest.main()
