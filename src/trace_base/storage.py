"""Transactional stage checkpoints and conservative, persistent budget reservations."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DIMENSIONS = ('api_calls', 'input_tokens', 'output_tokens', 'cost_micros_cny', 'gpu_seconds')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Store:
    def __init__(self, path, config, mock):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS stages (name TEXT PRIMARY KEY, payload TEXT NOT NULL, sha TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS reservations (id TEXT PRIMARY KEY, phase TEXT NOT NULL, amount TEXT NOT NULL, status TEXT NOT NULL);
        ''')
        fingerprint = digest({'config': config, 'mock': mock, 'storage_protocol': 2})
        with self.transaction():
            row = self.db.execute('SELECT fingerprint FROM identity WHERE id=1').fetchone()
            if row and row[0] != fingerprint:
                raise ValueError('run identity mismatch: use a new run directory')
            self.db.execute('INSERT OR IGNORE INTO identity VALUES (1, ?)', (fingerprint,))
        self.limits = json.loads(json.dumps(config['budget']))
        overrides = self.db.execute("SELECT name FROM stages WHERE name='budget:phase_gpu_limits' "
                                    "OR name LIKE 'budget:phase_gpu_limits:%' ORDER BY rowid").fetchall()
        for (name,) in overrides:
            override = self.stage(name)
            for phase, seconds in override['limits'].items():
                if phase not in self.limits or type(seconds) is not int or not 0 < seconds <= self.limits['gpu_seconds']:
                    raise ValueError('invalid authorized phase GPU limit')
                self.limits[phase]['gpu_seconds'] = seconds

    @contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
        except BaseException:
            self.db.execute('ROLLBACK')
            raise
        else:
            self.db.execute('COMMIT')

    def stage(self, name):
        row = self.db.execute('SELECT payload,sha FROM stages WHERE name=?', (name,)).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        if digest(value) != row[1]:
            raise ValueError('checkpoint integrity mismatch')
        return value

    def save_stage(self, name, value, predecessor=None):
        with self.transaction():
            if predecessor and self.stage(predecessor) is None:
                raise ValueError('invalid state transition')
            existing = self.stage(name)
            if existing is not None and existing != value:
                raise ValueError('cannot overwrite immutable stage')
            self.db.execute('INSERT OR IGNORE INTO stages VALUES (?,?,?)', (name, canonical(value), digest(value)))

    def stage_order(self, name):
        if self.stage(name) is None:
            raise ValueError('missing immutable stage: ' + name)
        return self.db.execute('SELECT rowid FROM stages WHERE name=?', (name,)).fetchone()[0]

    def reserve(self, reservation_id, phase, amount):
        if not amount or set(amount) - set(DIMENSIONS) or any(type(v) is not int or v < 0 for v in amount.values()):
            raise ValueError('invalid reservation')
        if phase not in self.limits or not isinstance(self.limits[phase], dict):
            raise ValueError('unknown budget phase')
        with self.transaction():
            if self.db.execute('SELECT 1 FROM reservations WHERE id=?', (reservation_id,)).fetchone():
                raise ValueError('reservation already exists: reconcile, never replay blindly')
            self.db.execute('INSERT INTO reservations VALUES (?,?,?,?)', (reservation_id, phase, canonical(amount), 'pending'))

    def settle(self, reservation_id, actual):
        overrun = False
        with self.transaction():
            row = self.db.execute('SELECT amount,status FROM reservations WHERE id=?', (reservation_id,)).fetchone()
            if row is None:
                raise ValueError('unknown reservation')
            reserved = json.loads(row[0])
            if set(actual) != set(reserved) or any(type(v) is not int or v < 0 for v in actual.values()):
                raise ValueError('invalid actual usage')
            if row[1] in ('settled', 'overrun'):
                if actual != reserved:
                    raise ValueError('settlement conflict')
                return
            self.db.execute('UPDATE reservations SET amount=?,status=? WHERE id=?', (canonical(actual), 'overrun' if overrun else 'settled', reservation_id))

    def usage(self):
        rows = list(self.db.execute('SELECT amount,status FROM reservations'))
        result = {'charged_or_reserved': {k: sum(json.loads(a).get(k, 0) for a, _ in rows) for k in DIMENSIONS},
                'pending_reservations': sum(status == 'pending' for _, status in rows),
                'overruns': sum(status == 'overrun' for _, status in rows)}
        if self.stage('accounting:unpriced_authorization'):
            result['charged_or_reserved']['cost_micros_cny'] = None
            result['monetary_accounting'] = 'unpriced_user_authorized_not_zero_cost'
        if self.stage('accounting:gpu_estimate_policy'):
            result['gpu_accounting'] = 'training_window_estimates_plus_buffers_and_pending_reservations_not_billing'
        if self.stage('budget:teacher_input_unlimited'):
            result['teacher_input_budget'] = 'unlimited_for_diagnosis_and_candidates_usage_recorded'
        if self.stage('budget:api_tokens_unlimited:v1'):
            result['api_token_budget'] = 'unlimited_all_phases_actual_usage_recorded_unknown_usage_not_estimated'
        if self.stage('budget:teacher_output_unlimited'):
            result['teacher_output_budget'] = 'unlimited_for_diagnosis_and_candidates_usage_recorded'
        result['local_budget_enforcement'] = 'disabled_by_user_2026_11_29_usage_only'
        return result
