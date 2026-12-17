import json


def record_recovery(stage, error, *, setting=None, column=None, fallback=None):
    event = dict(event='measurement_recovery', stage=stage,
                 error_type=type(error).__name__, setting=setting, fallback=fallback)

    print(json.dumps(event, sort_keys=True, allow_nan=False), flush=True)
    recorder = getattr(column, 'record_observations', None) if column is not None else None
    if recorder is not None:
        recorder('legacy_recovery', [], recovery=event)
    return event
