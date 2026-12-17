import csv
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from pipeline.v2.run_audit import acquisition_accounting
from pipeline.v2.validation import validate_submission


def check(ok, label):
    if not ok:
        raise ValueError(label)


def audit(root, output):
    frozen = (root / 'frozen_cases.json').read_bytes()
    evaluation = json.loads((root / 'evaluation.json').read_text())
    check(hashlib.sha256(frozen).hexdigest() == evaluation['frozen_manifest_sha256']
          and evaluation['all84_terminal_before_truth'], 'freeze mismatch')
    levels = ('L1', 'L2', 'L3')
    expected = {(level, seed) for level in levels for seed in range(801, 829)}

    def index(rows):
        by_id = {(row['level'], row['seed']): row for row in rows}
        check(len(rows) == 84 and set(by_id) == expected, 'expected exactly DEV84')
        return by_id

    cases = index(json.loads(frozen)['cases'])
    scores = index(evaluation['scores'])
    table = []
    for level in levels:
        reference = Path('EDMORE/challenges/column-reverse-engineering/reference') / f'identifiability_{level}.json'
        hidden = defaultdict(list)
        counts = defaultdict(Counter)
        rows = json.loads(reference.read_text())['rows']
        for row in rows:
            element, key = row['parameter'].rsplit('.', 1)
            hidden[element].append(key)
        frames, failed, metrics = [], 0, []
        for seed in range(801, 829):
            case = cases[level, seed]
            folder = root / 'cases' / level / str(seed)
            raw = (folder / 'submission.json').read_bytes()
            check(case['status'] == 'completed' and hashlib.sha256(raw).hexdigest()
                  == case['submission_sha256'], folder)
            sub = validate_submission(json.loads(raw), hidden, level=level, seed=seed)
            events, = (folder / 'submission.replay').glob('*/events.jsonl')
            log = acquisition_accounting(events.parent)
            db = (folder / 'image_ledger.sqlite3').resolve().as_uri() + '?mode=ro'
            with closing(sqlite3.connect(db, uri=True)) as conn:
                (used,), = conn.execute('select used from budget')
            check(log['attempted'] == case['acquisition_attempts'] and not log['unresolved_requests']
                  and used == log['attempted'] and sub['acquisitions'] == case['backend_successful_acquisitions']
                  == case['saved_frames'] == log['saved_frames'], (folder, used, log))
            failed += log['failed_requests']
            frames.append(log['saved_frames'])
            metrics.append(scores[level, seed])
            for name, verdict in sub['identifiability'].items():
                counts[name][verdict] += 1
        for row in rows:
            name = row['parameter']
            table.append([level, name, row['verdict'], *(counts[name][v] for v in ('well','coarse','not'))])
        print(level, {k: round(mean(s[k] for s in metrics), 5) for k in metrics[0] if k not in ('level','seed')},
              'saved', sum(frames), 'max', max(frames), 'failed', failed)
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['level','parameter','reference','well','coarse','not'])
        writer.writerows(table)


if __name__ == '__main__':
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
