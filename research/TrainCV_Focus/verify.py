"""Verify every test prediction directly from original pixels and package example photos."""
from focus_engine import *
from segment import SRC,CACHE,RES,getdata,write,read
import time,hashlib,shutil
if __name__=='__main__':
    rows=getdata()['parts']['test']
    m=Engine()
    expected=np.load(CACHE/'predictions.npz')
    scores=expected['z1']
    allz=expected['z']
    ex=[767941,42582,693274,720749,735901,734962]
    (ASSETS/'examples').mkdir(exist_ok=True)
    samples={}
    errors=[]
    ms=[]
    preds=[]
    for i,r in enumerate(rows):
        p=SRC/'data'/r['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        a=open_rgb(p)
        t=time.monotonic()
        result=m.predict(a)
        ms.append((time.monotonic()-t)*1000)
        z=result['scores']
        preds.append(int(z.argmax()))
        if not np.allclose(result['logits'],allz[i],atol=.0002) or int(z.argmax())!=int(scores[i].argmax()):
            errors.append(dict(id=r['photo_id'],distance=float(np.max(abs(z-scores[i])))))
        if r['photo_id'] in ex:
            name=str(r['photo_id'])+'.jpg'
            shutil.copyfile(p,ASSETS/'examples'/name)
            samples[r['photo_id']]=dict(file=name,label=r['vehicle'],author=r['author'],target=CLASSES.index(r['series']),
                predicted=int(z.argmax()),source=r['source_url'])
        if i%150==0:print(i,round(float(np.median(ms)),1),flush=True)
    write(ASSETS/'examples/index.json',[samples[j] for j in ex])
    report=dict(count=len(preds),correct=int((np.array(preds)==expected['y']).sum()),
                mismatch=errors,median_ms=float(np.median(ms)),p90_ms=float(np.percentile(ms,90)))
    write(RES/'verification.json',report)
    print(report,flush=True)
    assert not errors and report['correct']==read(RES/'test.json')['focus']['correct']

