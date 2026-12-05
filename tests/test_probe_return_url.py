import importlib.util
import unittest


class ReturnURLTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('probe_fixture', 'scripts/aispace_environment_probe.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.name = 'trace-env-fixture'
        self.key = 'visual-intelligence/example-namespace/trace-base/environment-probes/' + self.name + '.tgz'
        self.base = 'https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/'

    def test_plain_and_percent_encoded_object_paths(self):
        from urllib.parse import quote
        for key in (self.key, quote(self.key, safe='')):
            self.module.validate_return_url(self.base + key + '?fixture=only', self.name)

    def test_different_object_host_and_path_escape_rejected(self):
        for url in (self.base + self.key + '.extra', self.base + self.key.replace(self.name, 'trace-env-other'),
                    self.base.replace('https:', 'http:') + self.key,
                    self.base.replace('trace-example-bucket.', 'other.') + self.key,
                    self.base + self.key.replace('environment-probes/', 'environment-probes/%2e%2e/'),
                    self.base + self.key + '#fragment'):
            with self.assertRaisesRegex(ValueError, 'destination'):
                self.module.validate_return_url(url, self.name)

    def test_official_sdk_signed_url_with_dummy_credentials(self):
        try:
            import oss2
        except ImportError:
            self.skipTest('optional infrastructure extra not installed')
        bucket = oss2.Bucket(oss2.Auth('fixture-id', 'fixture-secret'),
            'https://oss-cn-zhangjiakou.aliyuncs.com', 'trace-example-bucket')
        self.module.validate_return_url(bucket.sign_url('PUT', self.key, 60), self.name)

    def test_put_header_survives_standard_library_http_preprocessing(self):
        import urllib.request
        from trace_base.oss_transport import archive_put_request, ARCHIVE_CONTENT_TYPE
        handler = urllib.request.HTTPHandler()
        urllib.request.build_opener(handler)
        request = archive_put_request(self.base + self.key, b'fixture')
        prepared = handler.do_request_(request)
        self.assertEqual(prepared.get_method(), 'PUT')
        self.assertEqual(prepared.get_header('Content-type'), ARCHIVE_CONTENT_TYPE)
        self.assertEqual(prepared.get_header('Content-length'), '7')

    def test_uv_source_requires_exact_project_hash_object(self):
        from urllib.parse import quote
        sha = 'a' * 64
        key = 'visual-intelligence/example-namespace/trace-base/assets/uv/' + sha + '/uv-linux.whl'
        self.module.validate_uv_url(self.base + quote(key, safe='') + '?fixture=only', sha)
        for url in (self.base + key.replace(sha, 'b' * 64),
                    self.base + key.replace('trace-base/', 'other-project/'),
                    self.base.replace('https:', 'http:') + key):
            with self.assertRaisesRegex(ValueError, 'download source'):
                self.module.validate_uv_url(url, sha)
