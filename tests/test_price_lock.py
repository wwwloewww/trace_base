import json
from pathlib import Path
import tempfile
import unittest

from trace_base.cli import load_config
from trace_base.price_lock import load_prices


class PriceLockTests(unittest.TestCase):
    def test_explicit_unpriced_policy_never_reports_zero_cost(self):
        from trace_base.storage import Store
        from trace_base.providers import Bailian
        config = load_config('configs/pilot.toml')
        prices = load_prices('manifests/api_unpriced_authorization.json', config, ('executor_b',))
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / 'ledger.sqlite', config, mock=True)
            try:
                Bailian(config['api']['base_url'], 'fixture-key', config['api']['executor_b'],
                        prices['executor_b'], store, 'smoke')
                self.assertIsNone(store.usage()['charged_or_reserved']['cost_micros_cny'])
                self.assertEqual(store.usage()['monetary_accounting'],
                                 'unpriced_user_authorized_not_zero_cost')
            finally:
                store.db.close()

    def test_workspace_endpoint_and_all_role_tariffs_required(self):
        config = load_config('configs/pilot.toml')
        roles = ('executor_b', 'user_simulator', 'judge')
        lock = {'status': 'workspace_prices_verified', 'base_url': config['api']['base_url'],
                'checked_at': '2026-11-26', 'evidence': 'test fixture only',
                'models': {config['api'][r]: {'input_micros_per_token': 1,
                    'output_micros_per_token': 2, 'source': 'fixture', 'verified': True} for r in roles}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prices.json'
            path.write_text(json.dumps(lock))
            self.assertEqual(set(load_prices(path, config, roles)), set(roles))
            for change in ({'status': 'official_public_tariffs_verified_workspace_contract_unverified'},
                           {'base_url': 'https://other.example/v1'}, {'evidence': ''}, {'models': {}}):
                path.write_text(json.dumps({**lock, **change}))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_prices(path, config, roles)
