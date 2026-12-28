"""Relabel existing records after parser fixes, preserving originals and reviews."""
import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from parovoz_parser import Dataset, label_title, process_lock

HERE = Path(__file__).resolve().parent


def repair(out, backup, review_files, apply=False):
    out, backup = Path(out).resolve(), Path(backup).resolve()
    reviews = {}
    for file in review_files:
        if not Path(file).exists():
            continue
        with Path(file).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                value = row.get('content_verdict', '')
                decision = 'exclude' if value.startswith('exclude_') else 'needs_review' if value.startswith('needs_') else 'keep'
                pid = int(row['photo_id'])
                if pid not in reviews or decision == 'exclude' or reviews[pid]['decision'] == 'keep':
                    reviews[pid] = dict(decision=decision, reason=row.get('note', ''))
    with process_lock(out):
        data = Dataset(out)
        # Stored review decisions are newer than historical CSV audit proposals.
        for current in data.db.execute('SELECT photo_id,decision,reason FROM quality_review'):
            reviews[current['photo_id']] = dict(decision=current['decision'], reason=current['reason'])
        moves, changes = [], []
        try:
            rows = list(data.db.execute('SELECT * FROM photos'))
            for raw in rows:
                old = json.loads(raw['metadata'])
                new = dict(old)
                new['series'], new['vehicle'], new['selection'] = label_title(old['title'])
                review = reviews.get(raw['photo_id'])
                if review and review['decision'] in {'exclude', 'needs_review'}:
                    new['selection'] = 'manual_excluded' if review['decision'] == 'exclude' else 'needs_review'
                path = raw['path']
                if raw['status'] == 'saved' and new['series'] and new['series'] != old['series']:
                    source = (out / path).resolve()
                    relative = f"images/{new['series']}/{source.name}"
                    target = (out / relative).resolve()
                    if not source.is_relative_to(out / 'images') or not target.is_relative_to(out / 'images'):
                        raise ValueError('Image move would leave the dataset')
                    if target.exists():
                        raise FileExistsError(target)
                    if hashlib.sha256(source.read_bytes()).hexdigest() != raw['sha256']:
                        raise ValueError(f'Original checksum mismatch: {source}')
                    moves.append(dict(photo_id=raw['photo_id'], source=str(source), target=str(target), sha256=raw['sha256']))
                    path = relative
                if new != old or raw['selection'] != new['selection'] or review:
                    changes.append(dict(photo_id=raw['photo_id'], before=old, after=new, path=path,
                                        reviewed=1 if review and review['decision'] in {'keep', 'exclude'} else raw['reviewed']))
            result = dict(records=len(rows), changed=len(changes), moved_images=len(moves),
                          saved_label_changes=sum(c['before']['series'] != c['after']['series'] and any(m['photo_id'] == c['photo_id'] for m in moves) for c in changes),
                          review_decisions=dict(Counter(r['decision'] for r in reviews.values())), apply=apply)
            if not apply:
                return result
            backup.mkdir(parents=True, exist_ok=True)
            if not (backup / 'photos.sqlite').exists():
                with sqlite3.connect(backup / 'photos.sqlite') as target_db:
                    data.db.backup(target_db)
            for name in ['manifest.csv', 'manifest.jsonl', 'summary.json']:
                if (out / name).exists() and not (backup / name).exists():
                    shutil.copy2(out / name, backup / name)
            (backup / 'repair_plan.json').write_text(json.dumps(dict(moves=moves, changes=changes), ensure_ascii=False, indent=2), encoding='utf-8')
            completed = []
            try:
                data.db.execute('BEGIN IMMEDIATE')
                for move in moves:
                    target = Path(move['target'])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    Path(move['source']).rename(target)
                    completed.append(move)
                for change in changes:
                    after = change['after']
                    data.db.execute('UPDATE photos SET metadata=?,selection=?,path=?,reviewed=? WHERE photo_id=?',
                        (json.dumps(after, ensure_ascii=False), after['selection'], change['path'], change['reviewed'], change['photo_id']))
                stamp = datetime.now(timezone.utc).isoformat()
                for pid, review in reviews.items():
                    data.db.execute('INSERT OR REPLACE INTO quality_review VALUES(?,?,?,?,?)',
                        (pid, review['decision'], review['reason'], 'content_thumbnail', stamp))
                data.db.commit()
            except BaseException:
                data.db.rollback()
                for move in reversed(completed):
                    Path(move['target']).rename(move['source'])
                raise
            data.export()
            (out / 'repair_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            return result
        finally:
            data.db.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE / 'dataset')
    p.add_argument('--backup', type=Path, required=True)
    p.add_argument('--reviews', nargs='*', type=Path, default=[])
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    print(json.dumps(repair(a.out, a.backup, a.reviews, a.apply), ensure_ascii=False, indent=2))
