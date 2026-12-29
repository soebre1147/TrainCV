"""Re-evaluate a split from the original files without updating any published results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from inference import Final, read, ASSETS, CLASSES, open_rgb


def entries(part):
    if part in ('test', 'val'):
        return read(ROOT / 'research/TrainCV_7000/clean.json')['parts'][part]
    if part == 'extra':
        return read(ROOT / 'research/TrainCV_Independent500/test500.json')
    return read(ROOT / 'data' / (part + '.json'))


def run(part, folder):
    records = entries(part)
    with (ROOT / 'results' / (part + '.csv')).open(encoding='utf-8-sig') as file:
        expected = list(csv.DictReader(file, delimiter=';'))
    if len(records) != len(expected):
        raise ValueError('Different lengths of manifest and predictions')
    folder = folder.resolve(strict=True)
    rule = read(ASSETS / 'rule.json')
    model = Final()
    # Do not supply labels or file names to the inference function.
    actual = []
    for i, record in enumerate(records, 1):
        path = (folder / (record.get('path') or record['file'])).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise FileNotFoundError(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'File does not match the manifest: {path}')
        row, base, p, status = model.predict(open_rgb(path), rule)
        order = np.argsort(-p)
        actual.append(dict(prediction=CLASSES[order[0]], top2=CLASSES[order[1]], top3=CLASSES[order[2]],
                           focus=CLASSES[base['scores'].argmax()], status=status,
                           score=float(p.max()), hash=record['sha256']))
        if i % 50 == 0:
            print(f'{part}: {i}/{len(records)}', flush=True)
    mismatches = []
    for r, ref, item in zip(actual, expected, records, strict=True):
        if ref['hash'] != r['hash'] or ref['id'] != str(item['photo_id']):
            raise ValueError('Different order of predictions and manifest')
        fields = [k for k in ('prediction', 'top2', 'top3', 'focus', 'status') if r[k] != ref[k]]
        if fields:
            mismatches.append((ref['id'], fields))
    result = dict(part=part, n=len(actual), accepted=sum(r['status']=='accept' for r in actual),
                  mismatches=mismatches, max_score_difference=max(
                      abs(r['score'] - float(e['score'])) for r,e in zip(actual, expected)))
    if part not in ('unknown','coco'):
        labels = [r['series'] if part in ('val','test') else r['group'] for r in records]
        result['visual_correct'] = sum(r['focus']==y for r,y in zip(actual,labels))
        result['correct'] = sum(r['prediction']==y for r,y in zip(actual,labels))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(mismatches))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=['val','test','extra','fresh','unknown','coco'])
    parser.add_argument('images', type=Path, help='Root of the file/path entries in the manifest')
    args = parser.parse_args()
    raise SystemExit(run(args.part, args.images))
