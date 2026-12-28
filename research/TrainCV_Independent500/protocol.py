"""Lock model files and decision rules while still collecting photographs."""
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
APP=ROOT.parent/'TrainCV_Focus'
BASE=ROOT.parent/'TrainCV_7000'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_bytes())
def snapshot():
    cfg=read(APP/'assets/chosen.json')
    assert cfg['body_weight']==0.5
    hashes={name:sha(APP/name) for name in ['cab.py','segment.py','focus_engine.py','assets/labels.json','assets/chosen.json']+['assets/'+k for k in cfg['models']]}
    assert all(hashes['assets/'+k]==v for k,v in cfg['models'].items())
    return dict(model=hashes,base=sha(BASE/'clean.json'),reference=sha(APP/'results/predictions.csv'))
def check():
    p=read(ROOT/'protocol.json')
    assert p['snapshot']==snapshot()
if __name__=='__main__':
    dst=ROOT/'protocol.json'
    if not dst.exists():
        dump(dst,dict(utc=now(),snapshot=snapshot(),N=500,seed=50027,
        rule='Focus Engine.predict RGB, 0.5 body + 0.5 cab, all 24 outputs, argmax, no OCR or retries. Include all detection failures.',
        selection='New photos and new series + fleet number vs all 7000. One per unit. Unique ID, URL, SHA256, decoded pixels. pHash distance >8 including horizontally reflected query. Commons verified supplements first, then eligible Parovoz in seeded round robin. No predictions for screening.',
        manual='Exclude interior/detail, unassembled shells, ambiguous main subject, conflicting ID. Preserve weather, night, side views, distant and small trains, unusual paint, partial occlusions.',
        primary='Top-1 / 500. Wilson 95%. Secondary top-3, macro F1 over supported groups, per-class results, author bootstrap and descriptors. Previous test standardized by new class mix is descriptive only.'))
    check()
    print(read(dst)['utc'])
