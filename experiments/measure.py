"""Run fixed image transforms. No tuning on evaluation labels."""
from pathlib import Path
import sys,time,json,hashlib,os
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'app'))
from inference import *
O=Path(os.getenv('TRAINCV_OUTPUTS',root.parent/'outputs'))
W=root.parent/'work'
cache=root/'cache';cache.mkdir(exist_ok=True)
def source(part):
    if part in ('val','test','train'):
        src=O/'TrainCV_7000'
        return [(r['photo_id'],r['sha256'],CLASSES.index(r['series']),src/'data'/r['path']) for r in read(src/'clean.json')['parts'][part]]
    elif part=='extra':
        src=O/'TrainCV_Independent500'
        return [(r['photo_id'],r['sha256'],CLASSES.index(r['group']),src/r['path']) for r in read(src/'test500.json')]
    elif part=='fresh':
        return [(r['photo_id'],r['sha256'],CLASSES.index(r['group']),W/'final/fresh'/r['file']) for r in read(root/'data/fresh.json')]
    elif part=='unknown':
        return [(r['photo_id'],r['sha256'],-1,O/'parovoz_parser/dataset'/r['path']) for r in read(root/'data/unknown.json')]
    elif part=='coco':
        return [(r['photo_id'],r['sha256'],-1,W/'final/coco'/r['file']) for r in read(root/'data/coco.json')]
def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines()] if p.exists() else []
def run(net,part):
    src=source(part);start=time.monotonic()
    p=cache/(part+'.jsonl')
    done=lines(p)
    assert [r['sha'] for r in done]==[r[1] for r in src[:len(done)]]
    rule=read(ASSETS/'rule.json') if part in ['fresh','unknown','coco'] else None
    if rule:print('Locked',rule,flush=True)
    with p.open('a',encoding='utf-8') as f:
        for i,(pid,sha,y,path) in enumerate(src[len(done):],len(done)):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
            rgb=open_rgb(path);t=time.monotonic()
            row,_=net.measure(rgb,rule)
            row.update(id=pid,y=y,sha=sha,ms=round(1000*(time.monotonic()-t),2))
            print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
            if (i+1)%50==0 or i in (0,len(src)-1):print(part,i+1,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    net=Final()
    for part in sys.argv[1:]:run(net,part)
