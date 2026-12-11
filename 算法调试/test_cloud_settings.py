import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import server


class CloudSettingsTest(unittest.TestCase):
    config = '/api/cloud-review/config'
    check = '/api/cloud-review/test'
    key = 'test-session-key-value'

    def setUp(self):
        self.client = server.app.test_client()
        self.enterContext(patch.dict(os.environ, {'DASHSCOPE_API_KEY': ''}))
        self.enterContext(patch.object(server, 'session_cloud_key', ''))

    def test_settings_are_write_only_and_limited_to_this_process(self):
        response = self.client.post(self.config, json={'api_key': self.key})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['source'], 'session')
        self.assertNotIn(self.key, response.get_data(as_text=True))
        fetched = self.client.get(self.config)
        self.assertNotIn(self.key, fetched.get_data(as_text=True))
        self.assertTrue(fetched.cache_control.no_store)
        self.assertFalse(self.client.delete(self.config).json['configured'])
        os.environ['DASHSCOPE_API_KEY'] = 'test-environment'
        self.assertEqual(self.client.get(self.config).json['source'], 'environment')

    def test_key_and_connection_validation(self):
        self.assertEqual(self.client.post(self.check, json={}).status_code, 400)
        self.assertEqual(self.client.post(self.config, data={'api_key': self.key}).status_code, 400)
        self.client.post(self.config, json={'api_key': self.key})
        for path, method in [(self.config, 'delete'), (self.check, 'post')]:
            response = getattr(self.client, method)(path, json={}, headers={'Origin': 'https://example.org'})
            self.assertEqual(response.status_code, 403)
        with patch.object(server.cloud_review, 'test_connection', return_value={'ok': True}) as probe:
            self.assertTrue(self.client.post(self.check, json={}).json['ok'])
            probe.assert_called_once_with(self.key)
        error = server.cloud_review.CloudReviewError('密钥验证失败。')
        with patch.object(server.cloud_review, 'test_connection', side_effect=error):
            self.assertEqual(self.client.post(self.check, json={}).status_code, 502)

    def test_only_opted_in_jobs_receive_key_and_records_are_secret_free(self):
        source = {'public': {'id': 'sample-test', 'name': '测试样片'}}
        params = {'source_id': 'sample-test', 'params': {'cloud_review': True}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, 'RESULTS_DIR', Path(tmp)), \
                patch.object(server, 'get_source', return_value=source), \
                patch.object(server, 'jobs', {}), patch.object(server.worker, 'submit') as submit:
            self.assertEqual(self.client.post('/api/jobs', json=params).status_code, 400)
            submit.assert_not_called()
            self.client.post(self.config, json={'api_key': self.key})
            self.assertEqual(self.client.post('/api/jobs', json={'source_id': 'sample-test'}).status_code, 202)
            self.assertIsNone(submit.call_args.args[-1])
            self.assertEqual(self.client.post('/api/jobs', json=params).status_code, 202)
            self.assertEqual(submit.call_args.args[-1], self.key)
            statuses = list(Path(tmp).glob('*/运行状态.json'))
            self.assertEqual(len(statuses), 2)
            for status in statuses:
                self.assertNotIn(self.key, status.read_text())
                self.assertIsInstance(json.loads(status.read_text())['params']['cloud_review'], bool)
