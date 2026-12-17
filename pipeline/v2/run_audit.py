"""Read-only provenance and public replay accounting; never opens an Oracle."""
import json
from pathlib import Path


def design_cache_status(root):
    """Match the exact profile and simulator sources used by the forward model."""
    from analytic import design, gun_map

    if Path(root).resolve() != design.ROOT.resolve():
        raise ValueError("Design cache belongs to another repository")
    return {**design.cache_status(), "gun_map": gun_map.cache_status()}


def acquisition_accounting(directory, backend_count=None, declared_count=None):
    counts = dict(attempted=0, saved_frames=0, failed_requests=0)
    try:
        with (Path(directory) / 'events.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line).get('event')
                key = {'acquire_request': 'attempted', 'frame': 'saved_frames',
                       'acquire_failed': 'failed_requests'}.get(event)
                if key: counts[key] += 1
    except (OSError, ValueError):
        return {'status': 'unavailable_or_incomplete', 'backend_acquisitions': backend_count,
                'declared_acquisitions': declared_count}
    counts.update(status='recorded', backend_acquisitions=backend_count,
                  declared_acquisitions=declared_count,
                  unresolved_requests=counts['attempted']-counts['saved_frames']-counts['failed_requests'],
                  scope='replay requests versus backend cumulative count; official charging unchanged')
    return counts
