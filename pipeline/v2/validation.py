"""Strict local submission validation; no oracle or official scorer dependencies."""
import math
from numbers import Real


def validate_submission(sub, hidden, *, level=None, seed=None):
    if not isinstance(sub, dict):
        raise ValueError('submission must be an object')
    if sub.get('level') not in ('L1', 'L2', 'L3') or (level is not None and sub['level'] != level):
        raise ValueError('invalid or mismatched level')
    if type(sub.get('seed')) is not int or (seed is not None and sub['seed'] != seed):
        raise ValueError('invalid or mismatched seed')
    if type(sub.get('acquisitions')) is not int or sub['acquisitions'] < 0:
        raise ValueError('acquisitions must be a nonnegative integer')
    if not isinstance(sub.get('team'), str) or not sub['team'].strip():
        raise ValueError('team must be a nonempty string')
    estimates = sub.get('estimates')
    if not isinstance(estimates, dict) or set(estimates) != set(hidden):
        raise ValueError('estimate elements must match the public schema exactly')
    expected = set()
    for element, keys in hidden.items():
        if not isinstance(estimates[element], dict) or set(estimates[element]) != set(keys):
            raise ValueError(f'parameters do not match schema: {element}')
        for key in keys:
            pair = estimates[element][key]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f'{element}.{key} requires exactly [estimate, sigma]')
            if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(float(v)) for v in pair):
                raise ValueError(f'{element}.{key} requires finite numeric values')
            if pair[1] <= 0:
                raise ValueError(f'{element}.{key} requires positive sigma')
            expected.add(f'{element}.{key}')
    ident = sub.get('identifiability')
    if not isinstance(ident, dict) or set(ident) != expected or any(v not in ('well', 'coarse', 'not') for v in ident.values()):
        raise ValueError('identifiability must cover the exact public schema')
    return sub
