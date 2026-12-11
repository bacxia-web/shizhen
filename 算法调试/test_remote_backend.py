import os
import unittest
from unittest.mock import patch

import server


class RemoteBackendTest(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()

    def test_cors_allows_mossbell_and_blocks_unknown_origin(self):
        allowed = {'Origin': 'https://mossbell.cn'}
        preflight = self.client.options('/api/jobs', headers=allowed)
        self.assertEqual(preflight.status_code, 204)
        self.assertEqual(preflight.headers.get('Access-Control-Allow-Origin'), 'https://mossbell.cn')
        self.assertIn('Authorization', preflight.headers.get('Access-Control-Allow-Headers', ''))
        self.assertIn('X-Frame-Time', preflight.headers.get('Access-Control-Expose-Headers', ''))

        health = self.client.get('/api/health', headers=allowed)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.headers.get('Access-Control-Allow-Origin'), 'https://mossbell.cn')

        blocked_preflight = self.client.options('/api/jobs', headers={'Origin': 'https://evil.example'})
        self.assertEqual(blocked_preflight.status_code, 403)
        blocked_post = self.client.post('/api/jobs', json={}, headers={'Origin': 'https://evil.example'})
        self.assertEqual(blocked_post.status_code, 403)

    def test_access_token_protects_api_routes(self):
        with patch.dict(os.environ, {'SHIZHEN_ACCESS_TOKEN': 'secret-passphrase-123'}):
            health_unauth = self.client.get('/api/health', headers={'Origin': 'https://mossbell.cn'})
            self.assertEqual(health_unauth.status_code, 200)
            self.assertTrue(health_unauth.json['auth_required'])
            self.assertFalse(health_unauth.json['authenticated'])

            denied = self.client.get('/api/samples', headers={'Origin': 'https://mossbell.cn'})
            self.assertEqual(denied.status_code, 401)
            self.assertEqual(denied.headers.get('Access-Control-Allow-Origin'), 'https://mossbell.cn')

            wrong = self.client.get('/api/samples', headers={'Authorization': 'Bearer wrong-token'})
            self.assertEqual(wrong.status_code, 401)

            by_bearer = self.client.get('/api/samples', headers={'Authorization': 'Bearer secret-passphrase-123'})
            self.assertEqual(by_bearer.status_code, 200)

            by_header = self.client.get('/api/samples', headers={'X-Shizhen-Token': 'secret-passphrase-123'})
            self.assertEqual(by_header.status_code, 200)

            by_query = self.client.get('/api/samples?token=secret-passphrase-123')
            self.assertEqual(by_query.status_code, 200)

            health_auth = self.client.get('/api/health', headers={'Authorization': 'Bearer secret-passphrase-123'})
            self.assertTrue(health_auth.json['authenticated'])

    def test_relative_static_assets_are_served_from_root(self):
        for asset in ('app.css', 'app.js', 'archive.js', 'runtime-config.js'):
            response = self.client.get('/' + asset)
            self.assertEqual(response.status_code, 200, asset)
            if asset == 'runtime-config.js':
                self.assertIn('sameOrigin: true', response.get_data(as_text=True))
            response.close()
        missing = self.client.get('/server.py')
        self.assertEqual(missing.status_code, 404)


if __name__ == '__main__':
    unittest.main()
