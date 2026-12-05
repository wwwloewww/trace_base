import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('quota_auth', Path(__file__).resolve().parents[1] / 'scripts/import_quota_auth.py')
quota = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quota)


class QuotaAuthTests(unittest.TestCase):
    def test_exact_readonly_endpoint_and_cookie_header(self):
        result = quota.parse(f"curl '{quota.URL}' -H 'Cookie: session=dummy' -H 'accept: application/json'")
        self.assertEqual(result['Cookie'], 'session=dummy')
        self.assertEqual(result['accept'], 'application/json')

    def test_wrong_destination_and_method_rejected(self):
        for url in ['https://example.com', quota.URL.replace('userQuota.json', 'applyTeam.json'), quota.URL.replace('https:', 'http:')]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                quota.parse(f"curl '{url}' -b 'session=dummy'")
        with self.assertRaises(ValueError):
            quota.parse(f"curl '{quota.URL}' -X POST -b 'session=dummy'")

    def test_ambiguous_or_injected_headers_rejected(self):
        with self.assertRaises(ValueError):
            quota.parse(f"curl '{quota.URL}' -b 'a=b' -H 'Cookie: x=y'")
        with self.assertRaises(ValueError):
            quota.parse(f"curl '{quota.URL}' -H 'Cookie: a=b\nx=y'")
