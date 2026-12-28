"""Compute OCR without labels in the inference path. Join only by verified photo hashes."""
from pipeline import *
from annotate import SOURCE,RES
from text_reader import Reader
import hashlib,sys,time
OLD=ROOT.parent/'TrainCV_7000_GradCAM'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(path):return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
def signature():
    return {f.name:sha(f) for f in [ROOT/'text_reader.py',ROOT/'annotate.py',ROOT/'pipeline.py',ASSETS/'labels.json',ASSETS/'ensemble.json',*sorted(ASSETS.glob('*.onnx'))]}
def scan(part):
    assert part in ['val','test']
    rows=read(SOURCE/'clean.json')['parts'][part]
    original=load(OLD/'results'/(part+'.jsonl'))
    assert [r['sha256'] for r in rows]==[x['sha'] for x in original]
    assert sha(ASSETS/'detector.onnx')==read(ASSETS/'ensemble.json')['model_checksums']['detector']
    meta=signature()
    if part=='test':
        assert meta==read(RES/'val_inputs_v2.json')
        meta['rule']=sha(ASSETS/'rule.json')
        meta['fusion']=sha(ROOT/'fusion.py')
    path=RES/(part+'_inputs_v2.json')
    if not path.exists():write(path,meta)
    assert read(path)==meta
    reader=Reader()
    log=RES/(part+'_read_v2.jsonl')
    done=load(log) if log.exists() else []
    assert [q['sha'] for q in done]==[r['sha256'] for r in rows[:len(done)]]
    start=time.monotonic()
    with log.open('a',encoding='utf-8') as stream:
        for i in range(len(done),len(rows)):
            r=rows[i]
            p=SOURCE/'data'/r['path']
            assert sha(p)==r['sha256']
            with Image.open(p) as raw:photo=orient(raw)
            t=time.perf_counter()
            result=reader(photo,original[i]['loc'])
            result.update(sha=r['sha256'],id=r['photo_id'],seconds=time.perf_counter()-t)
            print(json.dumps(result,ensure_ascii=False,allow_nan=False),file=stream,flush=True)
            if i%100==0 or i==len(rows)-1:print(part,i+1,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':scan(sys.argv[1])

