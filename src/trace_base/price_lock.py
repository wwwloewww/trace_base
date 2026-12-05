"""Bind verified conservative tariffs to the exact business-space endpoint/models."""
import json
from pathlib import Path

from .providers import Price, Unpriced


def load_prices(path, config, roles):
    if not Path(path).exists():
        return {role: Unpriced('User removed local authorization limits on 2026-11-29') for role in roles}
    lock = json.loads(Path(path).read_text())
    if lock.get('status') == 'unpriced_user_authorized':
        return {role: Unpriced(lock.get('evidence') or 'User removed local authorization limits on 2026-11-29') for role in roles}
    if (lock.get('status') != 'workspace_prices_verified'
            or lock.get('base_url') != config['api']['base_url']
            or not isinstance(lock.get('checked_at'), str) or not lock['checked_at']
            or not isinstance(lock.get('evidence'), str) or not lock['evidence']):
        return {role: Unpriced('No verified tariff; user removed local authorization limits') for role in roles}
    prices = {}
    for role in roles:
        model = config['api'][role]
        entry = lock['models'].get(model)
        if not isinstance(entry, dict) or entry.get('verified') is not True:
            prices[role] = Unpriced('No verified tariff for configured model; usage recorded')
            continue
        prices[role] = Price(**entry)
    return prices
