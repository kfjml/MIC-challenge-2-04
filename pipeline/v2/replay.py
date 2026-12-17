from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid


def _json_value(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return value


def reject_blank(row, reason, **details):
    """Return an excluded fit view, retaining the original observation and stable identity."""
    return {**row, 'blank_original': row.get('blank_original', row.get('blank')),
            'blank': None, 'rejections': [*row.get('rejections', []),
                                         {'reason': reason, **details}]}


def record_stage(col, stage, rows, **metadata):
    recorder = getattr(col, 'record_observations', None)
    if recorder is not None:
        recorder(stage, rows, **metadata)


class RecordingColumn:
    """Transparent public client proxy with unique, non-overwriting run directory."""
    COMMANDS = frozenset(('reset', 'set_lens', 'set_deflector', 'set_specimen', 'set_ht_offset'))
    METADATA = frozenset(('pixel_size_m', 'binning', 'exposure_s', 'electrons',
                          'beam_current_A', 'note'))

    def __init__(self, column, directory):
        self._column = column
        self.directory = Path(directory) / uuid.uuid4().hex
        self.directory.mkdir(parents=True, exist_ok=False)
        self._sequence = 0
        self._frame = 0
        self._append({'event': 'manifest', 'schema_version': 1,
                      'scope': 'public frames, command history and staged observations; no truth'})

    def _append(self, event):
        event = {'sequence': self._sequence, **event}
        with (self.directory / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(_json_value(event), allow_nan=False) + '\n')
        self._sequence += 1

    def __getattr__(self, name):
        method = getattr(self._column, name)
        if name not in self.COMMANDS:
            return method
        def command(*args, **kwargs):
            self._append({'event': 'command', 'method': name, 'args': args, 'kwargs': kwargs})
            try:
                return method(*args, **kwargs)
            except Exception as exc:
                self._append({'event': 'command_failed', 'method': name, 'error_type': type(exc).__name__})
                raise
        return command

    def acquire(self, *args, **kwargs):
        import numpy as np
        frame_id = f'frame_{self._frame:06d}'
        self._frame += 1
        self._append({'event': 'acquire_request', 'frame_id': frame_id, 'args': args, 'kwargs': kwargs})
        try:
            snapshot = self._column.acquire(*args, **kwargs)
        except Exception as exc:
            self._append({'event': 'acquire_failed', 'frame_id': frame_id, 'error_type': type(exc).__name__})
            raise
        path = self.directory / f'{frame_id}.npz'
        np.savez_compressed(path, image=np.asarray(snapshot['image']))
        self._append({'event': 'frame', 'frame_id': frame_id, 'file': path.name,
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'metadata': {k: snapshot[k] for k in self.METADATA if k in snapshot}})

        return {**snapshot, '_replay_frame_id': frame_id}

    def record_observations(self, stage, rows, **metadata):

        self._append({'event': 'observations', 'stage': stage, 'rows': rows, **metadata})
